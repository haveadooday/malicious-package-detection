"""같은 토큰열 표본을 한 그룹으로 묶어 다시 분할하고 학습한다 — 개발 데이터 전용.

R0  기존 폴드 그대로 (환경 검증)
R1  기존 그룹(component_id) + StratifiedGroupKFold(5, shuffle=True, random_state=42)
R2  새 그룹(component_id ∪ seq_hash 연결 성분) + 같은 분할

모델 설정은 동결 모델 (a) a_default_86 과 같다 — tune_catboost.oof_predict 를 그대로 쓰고
하이퍼파라미터를 지정하지 않는다(순수 CatBoost 기본값), seed 42, 특징 86개,
범주형 static_parse_method.

test 는 읽지 않는다. 신경망·결합 모델은 재학습하지 않는다.

  python run_regroup.py R0
  python run_regroup.py R1 R2
"""
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"C:\work\release_v2"
OUT = os.path.join(R, "regroup")
sys.path.insert(0, R)
os.chdir(R)
import tune_catboost as T  # noqa: E402
from ensemble_analysis import ComponentBootstrap, all_metrics  # noqa: E402

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
NB = 1000
PRE = 512

# 동결 기준값
REF = {"auc": 0.996237, "r": [0.987064, 0.964026, 0.907231, 0.874988]}
GATE = 0.0005


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    ok = np.flatnonzero(c <= lim * N)
    if not ok.size:
        return float("nan")
    t = u[ok[0]]
    return float(((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()))


def thr_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    ok = np.flatnonzero(c <= lim * N)
    if not ok.size:
        return float("inf"), float("nan"), 0
    t = float(u[ok[0]])
    fp = int(((s >= t) & (y == 0)).sum())
    return t, fp / max(1, N), fp


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def oof_predict_ckpt(dev, feat, cats, seed, tag, ckdir):
    """tune_catboost.oof_predict (165-184행) 와 같은 호출을 하면서 폴드마다 저장한다.

    모델 설정·seed·thread_count 는 그대로다. 바뀐 것은 폴드가 끝날 때마다 예측을
    npy 로 쓰고, 이미 있으면 다시 학습하지 않는 것뿐이다.
    """
    from catboost import CatBoostClassifier
    y = dev["label"].to_numpy()
    oof = np.zeros(len(dev))
    os.makedirs(ckdir, exist_ok=True)
    for f in sorted(dev["fold"].unique()):
        te = dev["fold"].to_numpy() == f
        ck = os.path.join(ckdir, "fold%d.npy" % f)
        if os.path.exists(ck):
            v = np.load(ck)
            assert v.size == int(te.sum()), (f, v.size, int(te.sum()))
            oof[te] = v
            print("  %sfold %d: 저장된 것 사용 (%d행)" % (tag, f, v.size), flush=True)
            continue
        t0 = time.time()
        mdl = CatBoostClassifier(random_seed=seed, verbose=0,
                                 thread_count=-1, allow_writing_files=False)
        mdl.fit(dev.loc[~te, feat], y[~te], cat_features=cats)
        oof[te] = mdl.predict_proba(dev.loc[te, feat])[:, 1]
        if f == 0:
            T.RESOLVED.update(mdl.get_all_params())
            keys = ("depth", "learning_rate", "l2_leaf_reg", "iterations",
                    "border_count", "random_strength", "bagging_temperature",
                    "loss_function", "random_seed", "thread_count")
            print("  해석된 기본값: "
                  + ", ".join(f"{k}={T.RESOLVED.get(k)}" for k in keys), flush=True)
        np.save(ck, oof[te])
        del mdl
        gc.collect()
        print("  %sfold %d: %.0fs (저장 %s)" % (tag, f, time.time() - t0,
                                               os.path.basename(ck)), flush=True)
    return oof


def main():
    runs = [a for a in sys.argv[1:] if a in ("R0", "R1", "R2")] or ["R0"]
    os.makedirs(OUT, exist_ok=True)

    dev = pd.read_parquet("dev_features.parquet")
    feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    feat, cats = T.apply_drop(feat, cats, ",".join(T.DROP_COLS))
    T.check_featset(feat, cats)
    assert len(feat) == 86 and cats == ["static_parse_method"], (len(feat), cats)
    assert len(dev) == T.DEV_ROWS, len(dev)
    y = dev["label"].to_numpy()
    print("dev %d행  악성 %d  정상 %d  특징 %d  범주형 %s"
          % (len(dev), int((y == 1).sum()), int((y == 0).sum()), len(feat), cats), flush=True)

    # 생태계 (보고용)
    eco = {}
    for f in ("final_malicious_all.parquet", "final_benign.parquet"):
        t = pq.read_table(f, columns=["sha256", "ecosystem"])
        eco.update(dict(zip(t.column("sha256").to_pylist(),
                            t.column("ecosystem").to_pylist())))
    dev["eco"] = dev.sha256.map(eco)

    # 토큰열 해시 (dup_audit 과 같은 방식). cnn_use=true 113,251행에만 있다.
    th = pd.read_parquet("dup_audit/token_hashes.parquet",
                         columns=["sha256", "seq_hash", "dup_other_fold"])
    dev = dev.merge(th, on="sha256", how="left")
    has_tok = dev.seq_hash.notna().to_numpy()
    print("토큰열 해시 있는 행 %d (기대 113,251) / 없는 행 %d (기대 3,990)"
          % (int(has_tok.sum()), int((~has_tok).sum())), flush=True)

    orig_fold = dev["fold"].to_numpy().copy()
    results = {}

    # ---------- 그룹 정의 ----------
    comp = dev["component_id"].to_numpy()
    # R2 새 그룹: component_id 로 묶고, 토큰열 해시가 같은 행끼리 추가로 묶는다
    d = DSU(len(dev))
    first = {}
    for i, c in enumerate(comp):
        if c in first:
            d.union(first[c], i)
        else:
            first[c] = i
    firsth = {}
    for i, h in enumerate(dev["seq_hash"].to_numpy()):
        if not has_tok[i]:
            continue
        if h in firsth:
            d.union(firsth[h], i)
        else:
            firsth[h] = i
    newg = np.array([d.find(i) for i in range(len(dev))])
    print("그룹 수: component_id %d  새 그룹 %d"
          % (len(set(comp.tolist())), len(set(newg.tolist()))), flush=True)

    GROUPS = {"R0": comp, "R1": comp, "R2": newg}

    for run in runs:
        print("\n" + "=" * 70)
        print(run)
        print("=" * 70, flush=True)
        t0 = time.time()

        split_file = None
        if run == "R0":
            fold = orig_fold
        else:
            sp = os.path.join(OUT, "split_%s.parquet" % run)
            if os.path.exists(sp):
                sv = pd.read_parquet(sp)
                assert (sv.sha256.to_numpy() == dev.sha256.to_numpy()).all(), "분할 파일 행 순서가 다르다"
                fold = sv.fold.to_numpy()
                print("  분할: 저장된 %s 를 읽어 쓴다 (다시 나누지 않는다)"
                      % os.path.basename(sp), flush=True)
            else:
                from sklearn.model_selection import StratifiedGroupKFold
                g = GROUPS[run]
                sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                fold = np.empty(len(dev), dtype=int)
                for k, (_, te) in enumerate(sgk.split(np.zeros(len(dev)), y, groups=g)):
                    fold[te] = k
                pd.DataFrame({"sha256": dev.sha256.to_numpy(), "fold": fold,
                              "group": GROUPS[run]}).to_parquet(sp, index=False)
                print("  분할: 새로 만들어 %s 에 저장" % os.path.basename(sp), flush=True)
            split_file = {"path": sp, "sha256": sha256_of(sp),
                          "bytes": os.path.getsize(sp)}
            print("  분할 파일 sha256 %s  (%d B)"
                  % (split_file["sha256"], split_file["bytes"]), flush=True)
        dev["fold"] = fold

        # ---------- 분할 검증 ----------
        chk = {}
        cf = pd.DataFrame({"c": comp, "f": fold}).groupby("c").f.nunique()
        chk["component_id_split_across_folds"] = int((cf > 1).sum())
        gg = GROUPS[run]
        gf = pd.DataFrame({"g": gg, "f": fold}).groupby("g").f.nunique()
        chk["group_split_across_folds"] = int((gf > 1).sum())
        chk["n_groups"] = int(len(set(gg.tolist())))
        vc = pd.Series(gg).value_counts()
        chk["largest_group"] = int(vc.iloc[0])
        big = vc.index[0]
        bm = gg == big
        chk["largest_group_label"] = {"pos": int((y[bm] == 1).sum()),
                                      "neg": int((y[bm] == 0).sum())}
        chk["largest_group_eco"] = dev.loc[bm, "eco"].value_counts().to_dict()
        sub = dev[has_tok]
        hf = sub.groupby("seq_hash").fold.nunique()
        dup_h = set(hf[hf > 1].index)
        dup_mask = sub.seq_hash.isin(dup_h)
        chk["rows_with_same_tokens_in_other_fold"] = int(dup_mask.sum())
        chk["same_tokens_other_fold_by_label"] = {
            "pos": int(((sub.label == 1) & dup_mask).sum()),
            "neg": int(((sub.label == 0) & dup_mask).sum())}
        chk["fold_rows"] = {int(k): int(v) for k, v in
                            pd.Series(fold).value_counts().sort_index().items()}
        chk["fold_pos_rate"] = {int(k): round(float(v), 6) for k, v in
                                pd.DataFrame({"f": fold, "y": y}).groupby("f").y.mean().items()}
        chk["fold_eco"] = {int(k): v for k, v in
                           pd.crosstab(fold, dev.eco).to_dict("index").items()}
        print("분할 검증:", json.dumps(chk, ensure_ascii=False), flush=True)

        # ---------- OOF ----------
        T.RESOLVED.clear()
        if run == "R0":
            oof = T.oof_predict(dev, feat, cats, {}, seed=SEED, tag=run + " ")
        else:
            oof = oof_predict_ckpt(dev, feat, cats, SEED, run + " ",
                                   os.path.join(OUT, "ck_" + run))
        pd.DataFrame({"sha256": dev.sha256, "fold": fold, "group": gg,
                      "y_true": y.astype(np.int8), "score": oof}).to_parquet(
            os.path.join(OUT, f"oof_{run}.parquet"), index=False)

        res = {"run": run, "split_check": chk, "split_file": split_file,
               "resolved_fold0": {k: T.RESOLVED.get(k) for k in
                                  ("learning_rate", "depth", "iterations", "l2_leaf_reg",
                                   "border_count", "bootstrap_type", "subsample",
                                   "grow_policy", "rsm", "random_seed")},
               "elapsed_s": round(time.time() - t0, 1)}

        for tag, m in (("all_117241", np.ones(len(dev), bool)), ("tok_113251", has_tok)):
            yy, ss = y[m], oof[m]
            auc, ap, _ = all_metrics(yy, ss, 0.05)
            blk = {"n": int(m.sum()), "pos": int((yy == 1).sum()), "auc": float(auc),
                   "ap": float(ap), "at": {}}
            for lim in LIMS:
                t, fpr, fp = thr_at(yy, ss, lim)
                blk["at"]["%g" % lim] = {"threshold": t, "recall": recall_at(yy, ss, lim),
                                         "fpr_actual": fpr, "fp": fp}
            res[tag] = blk
            print("  %-12s n=%d AUC %.6f AP %.6f  R@5/1/0.2/0.1%% %.6f %.6f %.6f %.6f"
                  % (tag, m.sum(), auc, ap,
                     *[blk["at"]["%g" % l]["recall"] for l in LIMS]), flush=True)

        # 생태계별
        res["eco"] = {}
        for e in sorted(dev.eco.dropna().unique()):
            m = (dev.eco == e).to_numpy()
            yy, ss = y[m], oof[m]
            auc, ap, _ = all_metrics(yy, ss, 0.05)
            t, fpr, fp = thr_at(yy, ss, 0.05)
            res["eco"][e] = {"n": int(m.sum()), "pos": int((yy == 1).sum()),
                             "auc": float(auc), "ap": float(ap),
                             "fpr05_threshold": t, "fpr05_actual": fpr, "fpr05_fp": fp,
                             "fpr05_recall": recall_at(yy, ss, 0.05)}
            print("  %-5s n=%-6d AUC %.6f  R@5%% %.6f  실제오탐률 %.6f  오탐 %d"
                  % (e, m.sum(), auc, res["eco"][e]["fpr05_recall"], fpr, fp), flush=True)

        # ---------- R0 게이트 ----------
        if run == "R0":
            a = res["all_117241"]["auc"]
            rs = [res["all_117241"]["at"]["%g" % l]["recall"] for l in LIMS]
            print("\n  동결 기준 대조:")
            print("    AUC   재현 %.6f  기준 %.6f  차이 %+.8f" % (a, REF["auc"], a - REF["auc"]))
            for l, r, rf in zip(LIMS, rs, REF["r"]):
                print("    R@%-5s 재현 %.6f  기준 %.6f  차이 %+.8f"
                      % ("%g%%" % (l * 100), r, rf, r - rf))
            frozen = pd.read_parquet("test_eval/dev_oof_a_default_86.parquet",
                                     columns=["sha256", "score"])
            mg = pd.DataFrame({"sha256": dev.sha256, "new": oof}).merge(frozen, on="sha256")
            from scipy.stats import spearmanr, pearsonr
            sp = spearmanr(mg.new, mg.score).statistic
            pe = pearsonr(mg.new, mg.score).statistic
            res["vs_frozen"] = {"auc_diff": a - REF["auc"], "spearman": float(sp),
                                "pearson": float(pe),
                                "max_abs_diff": float(np.abs(mg.new - mg.score).max()),
                                "mean_abs_diff": float(np.abs(mg.new - mg.score).mean())}
            print("    스피어만 %.8f  피어슨 %.8f  점수 최대차 %.6f  평균차 %.6f"
                  % (sp, pe, res["vs_frozen"]["max_abs_diff"],
                     res["vs_frozen"]["mean_abs_diff"]))
            if abs(a - REF["auc"]) > GATE:
                res["gate"] = "FAILED"
                results[run] = res
                with open(os.path.join(OUT, "results.json"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False, default=float) + "\n")
                print("\n  !! AUC 차이가 %.4f 를 넘었다 — R1·R2 를 돌리지 않고 멈춘다" % GATE)
                return
            res["gate"] = "PASSED"

        # ---------- 부트스트랩 (R1, R2) ----------
        if run in ("R1", "R2"):
            boot = ComponentBootstrap(gg, SEED)
            rowsets = list(boot.rowsets(NB))
            res["boot"] = {}
            for tag, m in (("all_117241", np.ones(len(dev), bool)), ("tok_113251", has_tok)):
                aucs, recs = [], {l: [] for l in LIMS}
                for idx in rowsets:
                    sel = idx[m[idx]]
                    yy, ss = y[sel], oof[sel]
                    if len(set(yy.tolist())) < 2:
                        continue
                    aucs.append(all_metrics(yy, ss, 0.05)[0])
                    for l in LIMS:
                        v = recall_at(yy, ss, l)
                        if np.isfinite(v):
                            recs[l].append(v)
                q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                res["boot"][tag] = {"auc_ci": q(aucs),
                                    **{"r%g_ci" % l: q(recs[l]) for l in LIMS}}
                print("  부트 %-12s AUC CI [%.6f, %.6f]" % (tag, *res["boot"][tag]["auc_ci"]),
                      flush=True)
                for l in LIMS:
                    print("       R@%-5s CI [%.6f, %.6f]"
                          % ("%g%%" % (l * 100), *res["boot"][tag]["r%g_ci" % l]), flush=True)

        results[run] = res
        with open(os.path.join(OUT, "results.json"), "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False, default=float) + "\n")
        print("  %s 끝 %.0fs" % (run, res["elapsed_s"]), flush=True)

    dev["fold"] = orig_fold
    print("\n저장: %s" % OUT)


if __name__ == "__main__":
    main()
