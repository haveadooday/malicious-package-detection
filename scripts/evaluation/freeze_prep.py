#!/usr/bin/env python3
"""1단계 고정 입력 생성. **dev만 읽는다. test 행은 열지 않는다.**

  python freeze_prep.py --seed 42 --out test_eval

읽는 파일:
  dev_features.parquet                     (split=dev 117,241행만 들어 있다)
  name_features_self_excluded.parquet      (모델 b의 이름 피처 재추출본)
test 28,994행은 어느 입력에도 포함되지 않으므로 test를 읽을 경로가 없다.

네 모델:
  (a) 순수 기본값 86개 = static_ 30 + dyn_ 49 + 이름 7 (기존 name_features)
      -> **주 보고 모델**. 스크리닝/앙상블/튜닝과 같은 조건이다
  (d) 전체+이름(재추출) 86개 = static_ 30 + dyn_ 49 + 이름 7 (재추출본)
      -> (a)와 **이름 피처 출처만** 다르다. **기준 목록 교체 민감도 분석**
  (c) 정적+이름(기존) 37개 = static_ 30 + 이름 7 (기존 name_features)
      -> (a)에서 dyn_ 49개만 뺀 것. **해석용이며 운영에 쓰지 않는다**
  (b) 정적+이름 전용 37개 = static_ 30 + 이름 7 (재추출본)
      -> **파이프라인에 쓰는 모델**

비교의 의미:
  (a) 대 (c) = 동적 피처를 뺀 효과              (이름 피처 출처 동일)
  (c) 대 (b) = 이름 피처를 재추출본으로 바꾼 효과   (피처 구성 동일)
  (a) 대 (d) = **기준(인기) 목록 교체에 대한 민감도** (피처 구성 동일)
(a)와 (b)를 직접 비교하면 두 효과가 섞이므로 (c), (d)를 둔다.
차이가 작으면 결과가 기준 목록 선택에 견고하다고 해석하고, 크면 그대로 보고한다.
이 역할 구분은 test 결과와 무관하게 유지한다.

하이퍼파라미터는 지정하지 않는다(순수 CatBoost 기본값). learning_rate는 학습 행
수에 따라 자동 결정되므로 **폴드 학습(93,793행)과 dev 전체 학습(117,241행)의
해석된 값이 다르다**. 둘 다 로그와 json에 남긴다.

dev 전체 학습 모델을 여기서 만들어 저장하고 sha256을 고정한다. 2단계는 이 파일을
그대로 적재해 test를 예측만 한다 (설정이 중간에 바뀔 경로를 없앤다).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_catboost as T
from ensemble_analysis import all_metrics

FPRS = [0.05, 0.01, 0.002, 0.001]
NAME7 = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
         "name_keyboard_typo", "name_contains_popular", "name_length",
         "name_digit_hyphen_ratio"]
SHA_B_EXPECT = "f8600b75dd145729e22f5dba78e15012950659c9b2f6ad43869fb95baf269240"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def feat_hash(names):
    """정규형: 사용 순서 그대로 줄바꿈(LF) 결합, UTF-8, 끝에 LF 1개."""
    return hashlib.sha256(("\n".join(names) + "\n").encode("utf-8")).hexdigest()


def nir_audit(dev, nb):
    """기존 name_in_reference 와 contains_popular 의 관계, 자기 포함 여부 감사.

    자기 포함이 있었다면 자기 이름과의 편집거리 0 / 자카드 1.0 이 대량으로
    나타난다. 그 증거가 없으면 재추출로 값이 바뀐 원인은 자기 제외가 아니라
    기준 목록 차이다. FREEZE.md 가 인용할 숫자를 여기서 고정한다.
    """
    y = dev["label"].to_numpy()
    nir = dev["name_in_reference"].astype(bool).to_numpy()
    cpo = pd.to_numeric(dev["name_contains_popular"], errors="coerce").to_numpy()
    mlo = pd.to_numeric(dev["name_min_levenshtein"], errors="coerce").to_numpy()
    jao = pd.to_numeric(dev["name_jaccard_max"], errors="coerce").to_numpy()
    m = dev[["sha256"]].merge(
        nb[["sha256", "name_contains_popular", "name_min_levenshtein",
            "name_jaccard_max"]], on="sha256", how="left")
    cpn = pd.to_numeric(m["name_contains_popular"], errors="coerce").to_numpy()
    mln = pd.to_numeric(m["name_min_levenshtein"], errors="coerce").to_numpy()
    jan = pd.to_numeric(m["name_jaccard_max"], errors="coerce").to_numpy()

    def tab(mask):
        return {"cp_old_0": int(((cpo == 0) & mask).sum()),
                "cp_old_1": int(((cpo == 1) & mask).sum())}

    out = {
        "crosstab_by_label": {
            "benign": {"in_reference_false": tab(~nir & (y == 0)),
                       "in_reference_true": tab(nir & (y == 0))},
            "malicious": {"in_reference_false": tab(~nir & (y == 1)),
                          "in_reference_true": tab(nir & (y == 1))}},
        "in_reference_true_rows": int(nir.sum()),
        "in_reference_true_cp_old_1": int(((cpo == 1) & nir).sum()),
        "in_reference_true_cp_old_1_pct":
            float(((cpo == 1) & nir).sum() / max(nir.sum(), 1) * 100),
        "of_those_changed_to_0": int(((cpo == 1) & nir & (cpn == 0)).sum()),
        "of_those_changed_to_0_pct":
            float(((cpo == 1) & nir & (cpn == 0)).sum()
                  / max(((cpo == 1) & nir).sum(), 1) * 100),
        "in_reference_false_cp_old_1": int(((cpo == 1) & ~nir).sum()),
        "in_reference_false_changed_to_0_pct":
            float(((cpo == 1) & ~nir & (cpn == 0)).sum()
                  / max(((cpo == 1) & ~nir).sum(), 1) * 100),
        "self_inclusion_evidence": {
            "old_min_levenshtein_eq0_pct": float((mlo == 0).mean() * 100),
            "new_min_levenshtein_eq0_pct": float((mln == 0).mean() * 100),
            "old_jaccard_eq1_pct": float((jao == 1.0).mean() * 100),
            "new_jaccard_eq1_pct": float((jan == 1.0).mean() * 100),
            "old_min_lev_eq0_in_reference_true":
                int(((mlo == 0) & nir).sum())},
        "name_in_reference_rate": {
            "benign_pct": float(nir[y == 0].mean() * 100),
            "malicious_pct": float(nir[y == 1].mean() * 100)},
        "verdict": ("기존 파일에 자기 포함 없음. in_reference=True 행 중 "
                    "cp_old=1 비율이 전부가 아니고, 그 행의 변경률이 "
                    "in_reference=False 쪽보다 낮으며, 편집거리 0 행이 0건이다. "
                    "재추출로 값이 바뀐 원인은 기준 목록 차이로 판단한다."),
        "name_in_reference_exclusion_reason":
            ("정상 대비 악성에서 비율이 30배 이상 차이나는 라벨 대리변수에 "
             "가까워 피처셋에서 제외한다.")}
    print("자기 포함 감사:")
    print(f"  in_reference=True {out['in_reference_true_rows']:,}행 중 cp_old=1 "
          f"{out['in_reference_true_cp_old_1']:,} "
          f"({out['in_reference_true_cp_old_1_pct']:.2f}%)")
    print(f"  그 행의 0 전환 {out['of_those_changed_to_0']:,} "
          f"({out['of_those_changed_to_0_pct']:.2f}%) vs "
          f"in_reference=False 쪽 {out['in_reference_false_changed_to_0_pct']:.2f}%")
    e = out["self_inclusion_evidence"]
    print(f"  기존 거리0 {e['old_min_levenshtein_eq0_pct']:.3f}% / "
          f"자카드1 {e['old_jaccard_eq1_pct']:.3f}% "
          f"(재추출 {e['new_min_levenshtein_eq0_pct']:.3f}% / "
          f"{e['new_jaccard_eq1_pct']:.3f}%)")
    r = out["name_in_reference_rate"]
    print(f"  name_in_reference 비율: 정상 {r['benign_pct']:.2f}% / "
          f"악성 {r['malicious_pct']:.2f}%", flush=True)
    return out


def matrix_hash(df, feat, cats):
    """피처 **값**의 해시. 목록 해시는 컬럼 이름만 덮으므로 (b)와 (c)를 구분하지
    못한다 (둘은 같은 37개 이름, 다른 값). 행 순서는 dev_features.parquet 순서다."""
    h = hashlib.sha256()
    sep = bytes([0])
    for c in feat:
        h.update(c.encode("utf-8"))
        h.update(sep)
        col = df[c]
        if c in cats:
            h.update(chr(10).join(col.astype(str)).encode("utf-8"))
        else:
            h.update(np.ascontiguousarray(col.to_numpy(np.float32)).tobytes())
    return h.hexdigest()



def lowest_threshold_at_fpr(y, s, lim):
    """FPR<=lim을 만족하는 **가장 낮은 점수**. 규칙은 score >= threshold.

    동점 행은 쪼개지 않는다: 같은 점수는 전부 포함되거나 전부 제외된다.
    만족하는 점수가 없으면 +inf (아무것도 경보하지 않음).
    """
    y = np.asarray(y)
    s = np.asarray(s, float)
    neg = s[y == 0]
    N = neg.size
    if N == 0:
        return np.inf
    uniq = np.unique(s)                       # 오름차순, 동점은 하나로 묶인다
    # score >= t 로 경보할 때의 오탐 수 = (neg >= t).sum()
    cnt = N - np.searchsorted(np.sort(neg), uniq, side="left")
    ok = np.flatnonzero(cnt <= lim * N)
    return float(uniq[ok[0]]) if ok.size else np.inf


def verify_threshold(y, s, thr, lim):
    """규칙이 실제로 성립하는지 검사한다. 어긋나면 중단."""
    y = np.asarray(y)
    s = np.asarray(s, float)
    N = int((y == 0).sum())
    if not np.isfinite(thr):
        assert (s[y == 0] >= np.min(s)).sum() / N > lim
        return {"fpr": 0.0, "tp": 0, "fp": 0, "recall": 0.0}
    flag = s >= thr
    fp = int((flag & (y == 0)).sum())
    tp = int((flag & (y == 1)).sum())
    fpr = fp / N
    assert fpr <= lim + 1e-12, (fpr, lim)
    assert flag[s == thr].all(), "동점 행이 쪼개졌다"
    lower = s[s < thr]
    if lower.size:
        nxt = float(lower.max())
        fp2 = int(((s >= nxt) & (y == 0)).sum())
        assert fp2 / N > lim, "더 낮은 점수도 상한 이하 — 가장 낮은 점수가 아니다"
    return {"fpr": fpr, "tp": tp, "fp": fp,
            "recall": tp / int((y == 1).sum())}


def fit_one(X, y, cats, seed, verbose_tag, save_to=None):
    """순수 기본값으로 학습. 해석된 파라미터를 함께 돌려준다."""
    from catboost import CatBoostClassifier
    mdl = CatBoostClassifier(random_seed=seed, verbose=0, thread_count=-1,
                             allow_writing_files=False)
    mdl.fit(X, y, cat_features=cats)
    ap = mdl.get_all_params()
    keep = ("learning_rate", "depth", "iterations", "l2_leaf_reg", "border_count",
            "bootstrap_type", "subsample", "grow_policy", "loss_function",
            "random_seed", "rsm")
    res = {k: ap.get(k) for k in keep}
    res["train_rows"] = int(len(X))
    res["tree_count"] = int(mdl.tree_count_)
    print(f"  {verbose_tag} 학습 {len(X):,}행 -> 해석된 learning_rate="
          f"{res['learning_rate']}, depth={res['depth']}, "
          f"iterations={res['iterations']}, trees={res['tree_count']}", flush=True)
    if save_to:
        mdl.save_model(save_to)
    return mdl, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--name-b", default="name_features_self_excluded.parquet")
    p.add_argument("--name-b-sha256", default=SHA_B_EXPECT)
    p.add_argument("--name-a", default="name_features.parquet",
                   help="모델 a의 이름 피처 출처 (해시 기록용)")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--out", default="test_eval")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mdir = os.path.join(a.out, "models")
    os.makedirs(mdir, exist_ok=True)

    # ---- dev 입력 (test 미포함 확인) ----
    dev = pd.read_parquet(a.features)
    if "split" in dev.columns and set(dev["split"].unique()) != {"dev"}:
        sys.exit(f"dev 전용 파일이 아니다: split={set(dev['split'].unique())}")
    if len(dev) != T.DEV_ROWS:
        sys.exit(f"dev 행수 {len(dev)}, 기대 {T.DEV_ROWS}")
    feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    feat, cats = T.apply_drop(feat, cats, a.drop_cols)
    T.check_featset(feat, cats)
    A = list(feat)
    if len(A) != 86 or cats != ["static_parse_method"]:
        sys.exit(f"(a) 피처셋이 기대와 다르다: {len(A)}개, cats={cats}")
    y = dev["label"].to_numpy()
    print(f"dev {len(dev):,}행 / 악성 {int((y == 1).sum()):,} / 정상 "
          f"{int((y == 0).sum()):,}", flush=True)

    # ---- 모델 b의 이름 피처: 재추출본 ----
    if not os.path.exists(a.name_b):
        sys.exit(f"재추출본이 없다: {a.name_b}")
    got = sha256_file(a.name_b)
    print(f"{a.name_b} sha256 {got}")
    if a.name_b_sha256 and got != a.name_b_sha256:
        sys.exit(f"재추출본 sha256 불일치\n  기대 {a.name_b_sha256}\n  실제 {got}")
    nb = pd.read_parquet(a.name_b)
    miss = [c for c in ["sha256"] + NAME7 if c not in nb.columns]
    if miss:
        sys.exit(f"{a.name_b}: 컬럼 없음 {miss} (있는 컬럼: {list(nb.columns)})")
    dup = int(nb["sha256"].duplicated().sum())
    if dup:
        print(f"  주의: sha256 중복 {dup}건 -> 첫 행만 남긴다")
        nb = nb.drop_duplicates(subset="sha256", keep="first")
    nb = nb[["sha256"] + NAME7]

    static30 = [c for c in A if c.startswith("static_")]
    assert len(static30) == 30, len(static30)
    devB = dev[["sha256", "label", "fold"] + static30].merge(nb, on="sha256",
                                                             how="left")
    nmiss = int(devB[NAME7].isna().all(axis=1).sum())
    if nmiss:
        sys.exit(f"재추출본에 없는 dev 행 {nmiss:,}개 — 전 dev를 덮어야 한다")
    if len(devB) != len(dev):
        sys.exit(f"조인 후 행수 {len(devB)} != {len(dev)}")
    for c in NAME7:                              # dev와 같은 처리: 수치 float32
        devB[c] = T.to_f32(devB[c])
    B = static30 + NAME7
    assert len(B) == 37, len(B)

    # 기존 이름 피처와 얼마나 달라졌는지 (근거 기록)
    diff = {}
    for c in NAME7:
        o = T.to_f32(dev[c]).to_numpy()
        n = devB[c].to_numpy()
        both = ~(np.isnan(o) & np.isnan(n))
        ne = int(np.sum((o != n) & both & ~(np.isnan(o) | np.isnan(n))))
        diff[c] = {"rows_changed": ne,
                   "pct": round(ne / len(dev) * 100, 4)}
    print("  재추출본 vs 기존 이름 피처 변경 행수: "
          + ", ".join(f"{c}={v['rows_changed']:,}({v['pct']}%)"
                      for c, v in diff.items()), flush=True)

    print(f"(a) {len(A)}개 sha256 {feat_hash(A)}")
    print(f"(b) {len(B)}개 sha256 {feat_hash(B)}", flush=True)

    info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dev_rows": int(len(dev)), "dev_pos": int((y == 1).sum()),
            "dev_neg": int((y == 0).sum()), "seed": a.seed,
            "na_cat": T.NA_CAT, "numeric_dtype": "float32",
            "feature_hash_canonical_form":
                "ordered names joined by LF, UTF-8, single trailing LF "
                "(이름만 덮는다 — b와 c는 이 해시가 같다. "
                "feature_matrix_sha256 와 name_feature_sources 로 구분한다)",
            "threshold_rule":
                "FPR<=limit을 만족하는 가장 낮은 점수. 경보 규칙 score >= threshold. "
                "동점 행은 쪼개지 않는다. 만족하는 점수가 없으면 +inf.",
            "comparison_semantics": {
                "a_vs_c": "동적(dyn_) 피처를 뺀 효과. 이름 피처 출처는 동일(기존)",
                "c_vs_b": "이름 피처를 재추출본으로 바꾼 효과. 피처 구성은 동일(37개)",
                "a_vs_d": "기준(인기) 목록 교체에 대한 민감도. 피처 구성 동일(86개). "
                          "차이가 작으면 결과가 기준 목록 선택에 견고하다고 보고, "
                          "크면 그 차이를 그대로 보고한다",
                "primary_report_model": "a_default_86 — 스크리닝/앙상블/튜닝과 동일 조건",
                "sensitivity_model": "d_full_name_new_86",
                "pipeline_model": "b_static_name_37",
                "interpretive_only": "c_static_name_old_37 — 운영에 쓰지 않는다",
                "roles_fixed": "이 역할 구분은 test 결과와 무관하게 유지한다"},
            "name_feature_sources": {
                "a_default_86": {"file": os.path.basename(a.name_a),
                                 "sha256": sha256_file(a.name_a)
                                 if os.path.exists(a.name_a) else None,
                                 "note": "기존 파일. 스크리닝과의 비교용"},
                "c_static_name_old_37": {"file": os.path.basename(a.name_a),
                                         "sha256": sha256_file(a.name_a)
                                         if os.path.exists(a.name_a) else None,
                                         "note": "기존 파일. (a)와 동일 출처"},
                "b_static_name_37": {"file": os.path.basename(a.name_b),
                                     "sha256": got,
                                     "note": "재추출본. 운영에서 재계산 가능",
                                     "vs_old_rows_changed": diff}},
            "models": {}}

    C = static30 + NAME7
    assert len(C) == 37
    devC = dev[["sha256", "label", "fold"] + C]
    # (d): (a)와 같은 86개 구성, 이름 7개만 재추출본
    sd79 = [c for c in A if c.startswith(("static_", "dyn_"))]
    assert len(sd79) == 79, len(sd79)
    D = sd79 + NAME7
    assert len(D) == 86 and feat_hash(D) == feat_hash(A), "(d) 목록이 (a)와 달라졌다"
    devD = dev[["sha256", "label", "fold"] + sd79].merge(nb, on="sha256", how="left")
    for c in NAME7:
        devD[c] = T.to_f32(devD[c])
    if len(devD) != len(dev):
        sys.exit(f"(d) 조인 후 행수 {len(devD)} != {len(dev)}")

    info["name_in_reference_audit"] = nir_audit(dev, nb)
    info["name_feature_sources"]["d_full_name_new_86"] = {
        "file": os.path.basename(a.name_b), "sha256": got,
        "note": "재추출본. (a)와 이름 출처만 다르다 (기준 목록 교체 민감도)"}

    specs = {"a_default_86": (dev, A),
             "d_full_name_new_86": (devD, D),
             "c_static_name_old_37": (devC, C),
             "b_static_name_37": (devB, B)}
    for name, (df, fl) in specs.items():
        print(f"\n[{name}] {len(fl)}개 피처", flush=True)
        cf = [c for c in cats if c in fl]
        o = np.zeros(len(df))
        folds_resolved = []
        for f in sorted(df["fold"].unique()):
            te = df["fold"].to_numpy() == f
            mdl, rp = fit_one(df.loc[~te, fl], y[~te], cf, a.seed,
                              f"{name} fold{f}")
            o[te] = mdl.predict_proba(df.loc[te, fl])[:, 1]
            folds_resolved.append(rp)
        auc, ap, _ = all_metrics(y, o, 0.05)
        print(f"  dev OOF  AUC={auc:.6f}  AP={ap:.6f}", flush=True)

        thr = {}
        for lim in FPRS:
            t = lowest_threshold_at_fpr(y, o, lim)
            v = verify_threshold(y, o, t, lim)
            thr[f"fpr{lim:g}"] = {"threshold": t, "rule": "score >= threshold",
                                  "dev_recall": v["recall"], "dev_tp": v["tp"],
                                  "dev_fp": v["fp"], "dev_fpr_actual": v["fpr"]}
            print(f"  FPR<={lim*100:g}%: thr={t:.10f} recall={v['recall']:.6f} "
                  f"tp={v['tp']:,} fp={v['fp']:,} 실제FPR={v['fpr']*100:.4f}%")

        # dev 전체 학습 모델 (2단계가 그대로 적재해 쓴다)
        mp = os.path.join(mdir, f"{name}_full.cbm")
        _, rp_full = fit_one(df[fl], y, cf, a.seed, f"{name} FULL", mp)
        info["models"][name] = {
            "features": fl, "n_features": len(fl),
            "feature_sha256": feat_hash(fl),
            "feature_matrix_sha256": matrix_hash(df, fl, cf),
            "cat_features": cf,
            "dev_oof_auc": auc, "dev_oof_ap": ap, "thresholds": thr,
            "resolved_params_folds": folds_resolved,
            "resolved_params_full_dev": rp_full,
            "full_model_file": os.path.basename(mp),
            "full_model_sha256": sha256_file(mp),
            "full_model_bytes": os.path.getsize(mp)}
        pd.DataFrame({"sha256": df["sha256"], "fold": df["fold"],
                      "y_true": y.astype(np.int8), "score": o}).to_parquet(
            os.path.join(a.out, f"dev_oof_{name}.parquet"), index=False)

    fj = os.path.join(a.out, "freeze_inputs.json")
    with open(fj, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"\nfreeze_inputs.json sha256 {sha256_file(fj)}")
    print("test 행은 읽지 않았다 (입력에 dev만 들어 있다)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
