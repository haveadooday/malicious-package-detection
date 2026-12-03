#!/usr/bin/env python3
"""표 3 (10종 모델) + 표 2 (CatBoost 특징군 제거). **dev 전용 — test 를 읽지 않는다.**

동결 86개 피처, release_v2 5겹, 각 라이브러리 기본 설정, 시드 42.
임계값 규칙은 FREEZE 와 같다: FPR<=상한 이 되는 가장 낮은 점수, score >= threshold,
동점 비분할.

전처리는 **학습 폴드에서만** 적합한다 (중위수 대치·표준화·인코딩 전부).
모델별로 무엇을 했는지 preprocessing.json 에 기록한다.

게이트: catboost 재현값이 동결 (a) 0.996237 과 다르면 **즉시 멈춘다**.

  $ python table3_table2.py --out table32
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_catboost as T
from ensemble_analysis import ComponentBootstrap

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
FROZEN_A_AUC = 0.9962370107684091
TOL = 1e-6
CAT_COL = "static_parse_method"
NAME7 = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
         "name_keyboard_typo", "name_contains_popular", "name_length",
         "name_digit_hyphen_ratio"]
PARSE_NARROW = ["static_parse_error_nodes", "static_parse_error_ratio"]
PARSE_WIDE = PARSE_NARROW + [CAT_COL, "static_files_parsed",
                             "static_files_truncated", "static_text_truncated"]
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def auc_ap(y, s):
    o = np.argsort(s, kind="mergesort")
    ys, ss = np.asarray(y)[o], np.asarray(s)[o]
    n = len(ss); r = np.empty(n); i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    n1, n0 = int((ys == 1).sum()), int((ys == 0).sum())
    a = float((r[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    # step-wise AP
    o2 = np.argsort(-np.asarray(s), kind="mergesort")
    yd = np.asarray(y)[o2]; sd = np.asarray(s)[o2]
    tp = np.cumsum(yd); fp = np.cumsum(1 - yd)
    last = np.r_[sd[1:] != sd[:-1], True]
    prec = tp / np.maximum(1, tp + fp); rec = tp / max(1, n1)
    pr = prec[last]; rc = rec[last]
    ap = float(np.sum(np.diff(np.r_[0.0, rc]) * pr))
    return a, ap


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s); c = N - np.searchsorted(neg, u, "left")
    k = np.flatnonzero(c <= lim * N)
    if not k.size:
        return float("nan")
    t = float(u[k[0]])
    al = s >= t
    return float(((al) & (y == 1)).sum() / max(1, (y == 1).sum()))


def at_limits(y, s):
    a, ap = auc_ap(y, s)
    return {"auc": a, "ap": ap,
            **{f"recall_fpr{l:g}": recall_at(y, s, l) for l in LIMS}}


# --------------------------------------------------- 전처리
def prep(df, feats, tr, te, mode):
    """학습 폴드에서만 적합. mode: 'native_nan_cat' / 'native_nan' /
    'impute' / 'impute_scale' / 'impute_scale_onehot'"""
    X = df[feats]
    num = [c for c in feats if c != CAT_COL]
    has_cat = CAT_COL in feats
    note = []

    if mode == "native_nan_cat":                      # CatBoost
        out = X.copy()
        if has_cat:
            out[CAT_COL] = out[CAT_COL].astype("string").fillna(T.NA_CAT).astype(str)
            note.append(f"범주형 {CAT_COL} 를 CatBoost native 로 전달(결측={T.NA_CAT})")
        for c in num:
            out[c] = T.to_f32(out[c])
        note.append("수치 결측은 CatBoost 가 자체 처리")
        return out.iloc[tr], out.iloc[te], note

    # 공통: 범주형을 정수 코드로 (학습 폴드 범주로만 적합, 미지값은 -1)
    M = np.empty((len(X), len(feats)), dtype=np.float64)
    for i, c in enumerate(feats):
        if c == CAT_COL:
            cats = pd.Index(sorted(X[c].iloc[tr].astype("string")
                                   .fillna(T.NA_CAT).astype(str).unique()))
            v = X[c].astype("string").fillna(T.NA_CAT).astype(str)
            M[:, i] = cats.get_indexer(v)
            note.append(f"범주형 {CAT_COL} 를 정수 코드화(학습 폴드 {len(cats)}개 범주, 미지=-1)")
        else:
            M[:, i] = pd.to_numeric(X[c], errors="coerce").to_numpy(np.float64)

    if mode == "native_nan":                          # lightgbm/xgboost/histgb
        note.append("수치 결측은 라이브러리 native 처리 (대치 없음)")
        return M[tr], M[te], note

    med = np.nanmedian(M[tr], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    M = np.where(np.isnan(M), med, M)
    note.append("수치 결측을 **학습 폴드 중위수**로 대치 (전량결측 열은 0)")
    if mode == "impute":
        return M[tr], M[te], note

    mu = M[tr].mean(axis=0); sd = M[tr].std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    note.append("학습 폴드 평균·표준편차로 표준화")
    Ms = (M - mu) / sd
    if mode == "impute_scale":
        return Ms[tr], Ms[te], note

    if has_cat:                                       # one-hot (선형·거리 기반)
        i = feats.index(CAT_COL)
        codes = M[:, i].astype(int)
        uniq = np.unique(codes[tr])
        oh = np.zeros((len(M), len(uniq)))
        for k, u in enumerate(uniq):
            oh[:, k] = (codes == u).astype(float)
        keep = [j for j in range(len(feats)) if j != i]
        Ms = np.column_stack([Ms[:, keep], oh])
        note.append(f"범주형을 one-hot {len(uniq)}열로 확장")
    return Ms[tr], Ms[te], note


# --------------------------------------------------- 모델
def make_models(lr_max_iter):
    from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  IsolationForest, RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    M = {}
    M["catboost"] = ("native_nan_cat", "cb", None)
    try:
        import lightgbm as lgb
        M["lightgbm"] = ("native_nan", "fitproba",
                         lgb.LGBMClassifier(random_state=SEED, verbose=-1))
    except ImportError:
        M["lightgbm"] = ("native_nan", "missing", None)
    try:
        import xgboost as xgb
        M["xgboost"] = ("native_nan", "fitproba",
                        xgb.XGBClassifier(random_state=SEED, verbosity=0))
    except ImportError:
        M["xgboost"] = ("native_nan", "missing", None)
    M["histgb"] = ("native_nan", "fitproba",
                   HistGradientBoostingClassifier(random_state=SEED))
    M["extra_trees"] = ("impute", "fitproba",
                        ExtraTreesClassifier(random_state=SEED, n_jobs=-1))
    M["random_forest"] = ("impute", "fitproba",
                          RandomForestClassifier(random_state=SEED, n_jobs=-1))
    M["logistic_regression"] = ("impute_scale_onehot", "fitproba",
                                LogisticRegression(random_state=SEED,
                                                   max_iter=lr_max_iter))
    M["naive_bayes"] = ("impute", "fitproba", GaussianNB())
    M["mlp"] = ("impute_scale_onehot", "fitproba",
                MLPClassifier(random_state=SEED))
    # kNN: 거리 기반이므로 학습 폴드 표준화 + 범주형 one-hot. 기본 k(=5), 전량.
    M["knn"] = ("impute_scale_onehot", "fitproba",
                KNeighborsClassifier(n_jobs=-1))
    # 이전 스크리닝(AUC 0.8051)과 이번(0.533)의 차이를 가리기 위해 두 변종을 모두 낸다.
    #   iforest_all    : 학습 폴드 전체로 적합 (악성 52% 포함)
    #   iforest_benign : 학습 폴드의 정상만으로 적합 (고전적 이상탐지 설정)
    M["isolation_forest"] = ("impute", "iforest_all",
                             IsolationForest(random_state=SEED, n_jobs=-1))
    M["isolation_forest_benign"] = ("impute", "iforest_benign",
                                    IsolationForest(random_state=SEED, n_jobs=-1))
    return M


def fit_predict(kind, est, Xtr, ytr, Xte, feats, cats):
    if kind == "cb":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1,
                               allow_writing_files=False)
        m.fit(Xtr, ytr, cat_features=cats)
        return m.predict_proba(Xte)[:, 1]
    if kind in ("iforest", "iforest_all"):
        from sklearn.base import clone
        e = clone(est); e.fit(Xtr)                     # 비지도: 라벨 안 씀
        return -e.decision_function(Xte)               # 높을수록 이상
    if kind == "iforest_benign":
        from sklearn.base import clone
        e = clone(est)
        e.fit(Xtr[ytr == 0])                           # 정상만으로 적합
        return -e.decision_function(Xte)
    from sklearn.base import clone
    e = clone(est); e.fit(Xtr, ytr)
    return e.predict_proba(Xte)[:, 1]


def run_oof(df, feats, y, fold, comp, kind, mode, est, tag):
    oof = np.full(len(y), np.nan); notes = []
    cats = [CAT_COL] if (kind == "cb" and CAT_COL in feats) else None
    for f in sorted(np.unique(fold)):
        te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f)
        Xtr, Xte, nt = prep(df, feats, tr, te, mode)
        notes = nt
        t0 = time.time()
        oof[te] = fit_predict(kind, est, Xtr, y[tr], Xte, feats, cats)
        print(f"    {tag} fold {f}: {time.time() - t0:.0f}s", flush=True)
    if np.isnan(oof).any():
        sys.exit(f"{tag}: OOF 결측")
    return oof, notes


def pick_lr_max_iter(df, feats, y, fold, cands=(1000, 5000, 20000, 100000)):
    """수렴 경고가 0이 되는 가장 작은 max_iter 를 고른다."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    tr = np.flatnonzero(fold != 0); te = np.flatnonzero(fold == 0)
    Xtr, _, _ = prep(df, feats, tr, te, "impute_scale_onehot")
    for mi in cands:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            LogisticRegression(random_state=SEED, max_iter=mi).fit(Xtr, y[tr])
            n = sum(1 for x in w if issubclass(x.category, ConvergenceWarning))
        print(f"    LR max_iter={mi}: 수렴경고 {n}건", flush=True)
        if n == 0:
            return mi, n
    return cands[-1], n


def load_ext_oof(path, dev_sha, y, fold, tag):
    """외부 잡이 만든 OOF 를 dev 행 순서로 정렬해 돌려준다.
    위치 기반 인덱싱(부트스트랩)을 쓰므로 정렬이 틀리면 조용히 잘못된 CI 가 나온다."""
    d = pd.read_parquet(path)
    need = {"sha256", "fold", "y_true", "score"}
    if not need.issubset(d.columns):
        sys.exit(f"{tag}: 스키마 부족 {sorted(need - set(d.columns))} ({path})")
    if len(d) != len(dev_sha):
        sys.exit(f"{tag}: 행수 {len(d):,} != dev {len(dev_sha):,}")
    d = d.drop_duplicates("sha256")
    if len(d) != len(dev_sha):
        sys.exit(f"{tag}: sha256 중복")
    m = pd.DataFrame({"sha256": dev_sha}).merge(d, on="sha256", how="left")
    if m["score"].isna().any():
        sys.exit(f"{tag}: dev 에 없는 sha256 {int(m.score.isna().sum()):,}건")
    if not (m["y_true"].to_numpy().astype(int) == y).all():
        sys.exit(f"{tag}: 라벨이 dev 와 다르다")
    if not (m["fold"].to_numpy() == fold).all():
        sys.exit(f"{tag}: 폴드가 dev 와 다르다")
    print(f"    {tag}: {path} 정렬 확인 (행 {len(m):,}, 라벨·폴드 일치)")
    return m["score"].to_numpy(float)


def save_model(outdir, nm, dev_sha, fold, y, o, metrics, prepro_note):
    """모델 하나가 끝날 때마다 즉시 쓴다. 중간에 죽어도 남는다."""
    od = os.path.join(outdir, "oof")
    os.makedirs(od, exist_ok=True)
    pd.DataFrame({"sha256": dev_sha, "fold": fold,
                  "y_true": y.astype(np.int8), "score": o}).to_parquet(
        os.path.join(od, f"{nm}.parquet"), index=False)
    rec = {"name": nm, **metrics, "preprocessing": prepro_note}
    pth = os.path.join(outdir, "point_estimates.jsonl")
    with open(pth, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")


def try_resume(outdir, nm, dev_sha, y, fold):
    """이미 저장된 OOF 가 있으면 읽어 쓴다 (다시 학습하지 않는다)."""
    q = os.path.join(outdir, "oof", f"{nm}.parquet")
    if not os.path.exists(q):
        return None
    try:
        o = load_ext_oof(q, dev_sha, y, fold, f"이어하기:{nm}")
    except SystemExit as e:
        print(f"    이어하기 실패({nm}): {e} -> 다시 학습한다")
        return None
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--oof-c", default="test_eval/dev_oof_c_static_name_old_37.parquet")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--out", default="table32")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--skip-table3", action="store_true")
    p.add_argument("--only", default="", help="쉼표로 모델 일부만")
    p.add_argument("--oof-svm", default="svm_full/dev_oof_svm_rbf_full.parquet",
                   help="별도 잡이 만든 SVM RBF 전량 OOF")
    p.add_argument("--resume", action="store_true",
                   help="저장된 OOF 가 있으면 다시 학습하지 않는다")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "oof"), exist_ok=True)

    fz = json.load(open(a.freeze, encoding="utf-8"))
    A = fz["models"]["a_default_86"]["features"]
    dev = pd.read_parquet(a.features)
    if "split" in dev.columns and set(dev["split"].unique()) != {"dev"}:
        sys.exit("dev 전용 파일이 아니다")
    feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    feat, cats = T.apply_drop(feat, cats, a.drop_cols)
    if list(feat) != A:
        sys.exit(f"피처셋이 동결 목록과 다르다: {len(feat)} vs {len(A)}")
    print(f"피처 {len(A)}개 확인 (목록 sha256 "
          f"{fz['models']['a_default_86']['feature_sha256'][:16]}…)")
    y = dev["label"].to_numpy().astype(int)
    fold = dev["fold"].to_numpy()
    dev_sha = dev["sha256"].to_numpy()
    comp = pd.factorize(dev["component_id"])[0]
    print(f"dev {len(dev):,}행 / 악성 {int((y == 1).sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")
    boot = ComponentBootstrap(comp, SEED)

    # ---------- LR max_iter 확정 ----------
    print("\n[LR] 수렴 경고 0 이 되는 max_iter 탐색")
    LR_MI, lr_warn = pick_lr_max_iter(dev, A, y, fold)
    print(f"  => max_iter={LR_MI} (경고 {lr_warn}건)")

    MODELS = make_models(LR_MI)
    missing = [k for k, v in MODELS.items() if v[1] == "missing"]
    if missing:
        print(f"\n!! 라이브러리 없음, 건너뜀: {missing}")

    only = [x for x in a.only.split(",") if x]
    prepro, res, oofs = {}, {}, {}

    # ---------- 게이트: catboost 재현 ----------
    print("\n[게이트] catboost 재현 -> 동결 (a) 와 비교")
    oc, nt = run_oof(dev, A, y, fold, comp, "cb", "native_nan_cat", None, "catboost")
    m = at_limits(y, oc)
    print(f"  재현 AUC {m['auc']:.10f}")
    print(f"  동결 (a) {FROZEN_A_AUC:.10f}")
    print(f"  차이 {m['auc'] - FROZEN_A_AUC:+.3e}")
    if abs(m["auc"] - FROZEN_A_AUC) > TOL:
        sys.exit(f"FATAL: catboost 재현값이 동결 (a) 와 다르다 "
                 f"(허용 {TOL:.0e}). 멈춘다.")
    print("  => 일치. 계속한다.")
    res["catboost"], oofs["catboost"], prepro["catboost"] = m, oc, nt
    # 게이트 모델의 OOF 도 저장한다. 표3 루프는 catboost 를 continue 로 건너뛰므로
    # 여기서 쓰지 않으면 oof/catboost.parquet 이 영구히 빠진다(스태킹에서 발견).
    save_model(a.out, "catboost", dev_sha, fold, y, oc, m, nt)
    print("  게이트 OOF 저장: oof/catboost.parquet")

    # ---------- 표 3 ----------
    if not a.skip_table3:
        for nm, (mode, kind, est) in MODELS.items():
            if nm == "catboost" or kind == "missing":
                continue
            if only and nm not in only:
                continue
            print(f"\n[표3] {nm} (전처리 {mode})")
            o = try_resume(a.out, nm, dev_sha, y, fold) if a.resume else None
            if o is None:
                o, nt = run_oof(dev, A, y, fold, comp, kind, mode, est, nm)
            else:
                nt = ["이어하기: 저장된 OOF 재사용"]
                print(f"    {nm}: 저장된 OOF 재사용 (학습 생략)")
            res[nm], oofs[nm], prepro[nm] = at_limits(y, o), o, nt
            if kind in ("iforest", "iforest_all", "iforest_benign"):
                # 부호 관례 진단: 이전 스크리닝은 AUC<0.5 면 뒤집어 보고했다
                res[nm]["auc_flipped"] = float(auc_ap(y, -o)[0])
                print(f"    (부호 뒤집은 AUC {res[nm]['auc_flipped']:.6f})")
            save_model(a.out, nm, dev_sha, fold, y, o, res[nm], nt)
            print(f"  AUC {res[nm]['auc']:.6f} AP {res[nm]['ap']:.6f} "
                  f"R@5% {res[nm]['recall_fpr0.05']:.6f}")

        # SVM RBF 전량: 별도 잡의 OOF 를 읽어 표 3 에 넣는다 (여기서 학습하지 않는다)
        if os.path.exists(a.oof_svm):
            print("\n[표3] svm_rbf (별도 잡 OOF 읽기)")
            o = load_ext_oof(a.oof_svm, dev_sha, y, fold, "svm_rbf")
            res["svm_rbf"] = at_limits(y, o)
            oofs["svm_rbf"] = o
            prepro["svm_rbf"] = ["별도 잡 svm_full.py: 중위수 대치 -> 학습 폴드 "
                                 "표준화 -> static_parse_method one-hot(89열), "
                                 "SVC(rbf, C=1.0, gamma=scale), decision_function",
                                 "출처 " + a.oof_svm + " sha256 " + sha(a.oof_svm)]
            save_model(a.out, "svm_rbf", dev_sha, fold, y, o, res["svm_rbf"],
                       prepro["svm_rbf"])
            print(f"  AUC {res['svm_rbf']['auc']:.6f} "
                  f"AP {res['svm_rbf']['ap']:.6f} "
                  f"R@5% {res['svm_rbf']['recall_fpr0.05']:.6f}")
        else:
            print("\n!! SVM OOF 없음: " + a.oof_svm + " — 표 3 에서 빠진다")

    # ---------- 표 2 ----------
    SETS = {
        "전체 86": A,
        "이름 7 제외": [c for c in A if c not in NAME7],
        "파서오류 제외(좁은 2)": [c for c in A if c not in PARSE_NARROW],
        "파서오류 제외(넓은 6)": [c for c in A if c not in PARSE_WIDE],
        "dyn_is_missing 제외": [c for c in A if c != "dyn_is_missing"],
        "세 군 동시 제외": [c for c in A
                       if c not in set(NAME7 + PARSE_NARROW + ["dyn_is_missing"])],
        "이름 7개만": NAME7,
    }
    ab = {}
    for sn, cols in SETS.items():
        ncat = 1 if CAT_COL in cols else 0
        print(f"\n[표2] {sn}: {len(cols)}개 피처 / 범주형 {ncat}개"
              + ("  (범주형 0개 — cat_features 비움)" if ncat == 0 else ""))
        if sn == "전체 86":
            ab[sn] = {"n_features": len(cols), "n_cat": ncat, **res["catboost"]}
            oofs["AB__" + sn] = oofs["catboost"]
            continue
        o = try_resume(a.out, "AB__" + sn, dev_sha, y, fold) if a.resume else None
        if o is None:
            o, _ = run_oof(dev, cols, y, fold, comp, "cb", "native_nan_cat",
                           None, sn)
        else:
            print(f"    {sn}: 저장된 OOF 재사용 (학습 생략)")
        ab[sn] = {"n_features": len(cols), "n_cat": ncat, **at_limits(y, o)}
        oofs["AB__" + sn] = o
        save_model(a.out, "AB__" + sn, dev_sha, fold, y, o, ab[sn],
                   ["표2 조건: " + sn])
        print(f"  AUC {ab[sn]['auc']:.6f} R@5% {ab[sn]['recall_fpr0.05']:.6f}")
    # 동적 전체 제외 = 모델 (c) 재사용
    C_KEY = "동적 전체 제외"
    if os.path.exists(a.oof_c):
        # 위치 기반 부트스트랩을 쓰므로 dev 행 순서로 정렬해야 한다
        oc_s = load_ext_oof(a.oof_c, dev_sha, y, fold, "모델 (c)")
        mm = at_limits(y, oc_s)
        # ab 키와 oofs 키를 반드시 같게 둔다 (이전 실패 원인: KeyError)
        ab[C_KEY] = {
            "n_features": 37, "n_cat": 1, **mm,
            "source": a.oof_c + " sha256 " + sha(a.oof_c),
            "note": "이 조건은 모델 (c) c_static_name_old_37 과 피처 구성이 동일하므로 "
                    "동결 산출물을 재사용했다. 새로 학습하지 않았다."}
        oofs["AB__" + C_KEY] = oc_s
        save_model(a.out, "AB__" + C_KEY, dev_sha, fold, y, oc_s, ab[C_KEY],
                   ["모델 (c) 재사용 — 새로 학습하지 않았다"])
        print(f"\n[표2] {C_KEY} = 모델 (c) 재사용: AUC {mm['auc']:.6f}")

    # ---------- 표 먼저 저장 (부트스트랩 전에) ----------
    #   이전 실패에서 18분의 학습이 버려졌다. 점추정치와 OOF 는 이미 모델별로
    #   기록됐고, 여기서 표까지 확정해 둔다. 부트스트랩이 터져도 남는다.
    pd.DataFrame(res).T.to_csv(os.path.join(a.out, "table3.csv"))
    pd.DataFrame(ab).T.to_csv(os.path.join(a.out, "table2.csv"))
    print("\ntable3.csv / table2.csv 저장 완료 (부트스트랩 전)")

    # ---------- 쌍대 CI: 조건 하나가 끝날 때마다 덧붙여 쓴다 ----------
    print(f"\n쌍대 component 부트스트랩 ({a.n_boot}회, 시드 {SEED})")
    base3 = oofs["catboost"]
    base2 = oofs["AB__전체 86"]
    # 키 정합성 선검사: 없는 키를 미리 잡아 부트스트랩 비용을 버리지 않는다
    bad = ([k for k in oofs if not k.startswith("AB__") and k not in res]
           + [k for k in oofs if k.startswith("AB__")
              and k.replace("AB__", "") not in ab])
    if bad:
        sys.exit(f"FATAL: oofs 키가 res/ab 에 없다 {bad} — 집계 전에 멈춘다")
    idxs = list(boot.rowsets(a.n_boot))
    cip = os.path.join(a.out, "paired_ci.jsonl")
    open(cip, "w", encoding="utf-8").close()
    rows = []
    for k in sorted(oofs):
        isab = k.startswith("AB__")
        nm = k.replace("AB__", "")
        base = base2 if isab else base3
        store, bname = (ab, "전체 86") if isab else (res, "catboost")
        if nm == bname:
            continue
        acc = {l: [] for l in LIMS}
        for idx in idxs:
            yb = y[idx]
            if len(set(yb.tolist())) < 2:
                continue
            ok = oofs[k][idx]
            bk = base[idx]
            for l in LIMS:
                acc[l].append(recall_at(yb, ok, l) - recall_at(yb, bk, l))
        for l in LIMS:
            lo, hi = Q(acc[l])
            dd = (store[nm][f"recall_fpr{l:g}"]
                  - store[bname][f"recall_fpr{l:g}"])
            r = {"group": bname, "name": nm, "limit": l, "delta": dd,
                 "lo": lo, "hi": hi,
                 "sig": "유의" if (lo > 0 or hi < 0) else "유의하지 않다"}
            rows.append(r)
            with open(cip, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        print(f"    {nm}: CI 완료 (기준 {bname})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "paired_ci.csv"), index=False)
    with open(os.path.join(a.out, "preprocessing.json"), "w",
              encoding="utf-8") as f:
        json.dump({"per_model": prepro, "lr_max_iter": LR_MI,
                   "lr_convergence_warnings": lr_warn,
                   "seed": SEED, "folds": "release_v2 5겹 그대로",
                   "threshold_rule": fz["threshold_rule"],
                   "feature_list_sha256":
                       fz["models"]["a_default_86"]["feature_sha256"],
                   "missing_libraries": missing,
                   "feature_groups": {"name7": NAME7,
                                      "parse_narrow": PARSE_NARROW,
                                      "parse_wide": PARSE_WIDE,
                                      "dyn_is_missing": ["dyn_is_missing"],
                                      "dyn_all": [c for c in A
                                                  if c.startswith("dyn_")]},
                   "dev_only": True},
                  f, ensure_ascii=False, indent=2)
    print(f"\n산출물: {a.out}/ (table3.csv, table2.csv, paired_ci.csv, "
          f"preprocessing.json, oof/*.parquet)")
    print("test 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
