#!/usr/bin/env python3
"""폴드 간 동일 토큰열을 뺀 "처음 보는 토큰열" 행에서 결합 이득이 남는지 본다.
**dev 전용 — test 를 읽지 않는다.**

세 조건을 같은 표로 낸다.
  all      : 전체 113,251행 (원래 결과)
  first    : 완전 일치 중복 제외 (dup_other_fold=False)
  first512 : 앞 512토큰 일치 중복까지 제외 (dup_other_fold_512=False)

각 조건에서 catboost (a) / cnn1d / 로지스틱 결합의 지표와,
결합 - catboost 의 **쌍대** component 부트스트랩 CI 를 낸다.

  $ python compare_firstseen.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_analysis import (ComponentBootstrap, all_metrics, logit_fit,
                               logit_predict, rankdata_avg)

FPR = 0.05
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def blend_oof(sc, st, y, fold):
    """폴드별 백분위 순위 2개를 입력으로, 메타러너는 leave-one-fold-out."""
    F = np.empty((len(y), 2))
    for f in np.unique(fold):
        m = fold == f
        F[m, 0] = rankdata_avg(sc[m]) / m.sum()
        F[m, 1] = rankdata_avg(st[m]) / m.sum()
    out = np.empty(len(y))
    coefs = {}
    for f in np.unique(fold):
        te = fold == f
        w = logit_fit(F[~te], y[~te], 1.0)
        out[te] = logit_predict(F[te], w)
        coefs[int(f)] = [round(float(x), 4) for x in w]
    return out, coefs


def run(tag, y, fold, comp, sc, st, n_boot, seed):
    bl, coefs = blend_oof(sc, st, y, fold)
    boot = ComponentBootstrap(comp, seed)
    sets = {"catboost_a": sc, "cnn1d": st, "blend": bl}
    pt = {k: all_metrics(y, v, FPR) for k, v in sets.items()}

    # 같은 재표본으로 세 모델 + 차이를 동시에 (쌍대)
    acc = {k: {"auc": [], "ap": [], "rec": []} for k in sets}
    dif = {"auc": [], "ap": [], "rec": []}
    dif_cnn = {"auc": [], "ap": [], "rec": []}
    for idx in boot.rowsets(n_boot):
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        m = {k: all_metrics(yy, v[idx], FPR) for k, v in sets.items()}
        for k, mm in m.items():
            acc[k]["auc"].append(mm[0]); acc[k]["ap"].append(mm[1])
            acc[k]["rec"].append(mm[2])
        for i, nm in enumerate(("auc", "ap", "rec")):
            dif[nm].append(m["blend"][i] - m["catboost_a"][i])
            dif_cnn[nm].append(m["cnn1d"][i] - m["catboost_a"][i])

    rows = []
    print(f"\n{'=' * 86}")
    print(f"[{tag}] n={len(y):,} / 악성 {int((y == 1).sum()):,} / "
          f"정상 {int((y == 0).sum()):,} / 성분 {len(np.unique(comp)):,}")
    print(f"  {'모델':12}{'AUC':>10} {'[95% CI]':>22}{'AP':>10}{'R@5%':>10} {'[95% CI]':>22}")
    for k in ("catboost_a", "cnn1d", "blend"):
        a_, p_, r_ = pt[k]
        ca, cp, cr = Q(acc[k]["auc"]), Q(acc[k]["ap"]), Q(acc[k]["rec"])
        print(f"  {k:12}{a_:>10.6f} [{ca[0]:.6f}, {ca[1]:.6f}]{p_:>10.6f}"
              f"{r_:>10.6f} [{cr[0]:.6f}, {cr[1]:.6f}]")
        rows.append({"cond": tag, "model": k, "rows": len(y), "auc": a_,
                     "auc_lo": ca[0], "auc_hi": ca[1], "ap": p_,
                     "ap_lo": cp[0], "ap_hi": cp[1], "recall_fpr0.05": r_,
                     "recall_lo": cr[0], "recall_hi": cr[1]})
    for lab, dd, base in (("결합-catboost", dif, "blend"),
                          ("CNN-catboost", dif_cnn, "cnn1d")):
        print(f"  -- {lab} (쌍대) --")
        for i, nm in enumerate(("auc", "ap", "rec")):
            d = pt[base][i] - pt["catboost_a"][i]
            lo, hi = Q(dd[nm])
            sig = "유의" if (lo > 0 or hi < 0) else "유의하지 않다"
            print(f"     Δ{nm:4} {d:+.6f}  CI [{lo:+.6f}, {hi:+.6f}]  {sig}")
            rows.append({"cond": tag, "model": f"{lab}_d{nm}", "rows": len(y),
                         "delta": d, "lo": lo, "hi": hi, "sig": sig})
    print(f"  결합 계수(절편, catboost순위, cnn순위): {coefs}")
    return rows, coefs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--cnn", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cat", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="firstseen")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    H = pd.read_parquet(a.hashes)
    cnn = pd.read_parquet(a.cnn)[["sha256", "fold", "y_true", "score"]]
    cat = pd.read_parquet(a.cat)[["sha256", "score"]]
    j = H.merge(cnn.rename(columns={"score": "s_cnn", "fold": "f_cnn",
                                    "y_true": "y_cnn"}), on="sha256")
    j = j.merge(cat.rename(columns={"score": "s_cat"}), on="sha256")
    if len(j) != len(H):
        sys.exit(f"조인 손실: {len(H)} -> {len(j)}")
    if (j["y_true"].to_numpy() != j["y_cnn"].to_numpy()).any():
        sys.exit("라벨 불일치")
    if (j["fold"].to_numpy() != j["f_cnn"].to_numpy()).any():
        sys.exit("fold 불일치")
    print(f"감사표 {len(j):,}행 / catboost·CNN OOF 조인 완료")

    y = j["y_true"].to_numpy().astype(int)
    fold = j["fold"].to_numpy()
    comp = pd.factorize(j["component_code"])[0]
    sc, st = j["s_cat"].to_numpy(), j["s_cnn"].to_numpy()

    conds = {
        "all (전체)": np.ones(len(j), bool),
        "first (완전일치 제외)": ~j["dup_other_fold"].to_numpy(),
        "first512 (앞512 일치까지 제외)": ~j["dup_other_fold_512"].to_numpy(),
    }
    allrows, allco = [], {}
    for tag, m in conds.items():
        print(f"\n조건 '{tag}': {int(m.sum()):,}행 "
              f"({m.mean() * 100:.2f}%) / 제외 {int((~m).sum()):,}")
        r, c = run(tag, y[m], fold[m], comp[m], sc[m], st[m], a.n_boot, a.seed)
        allrows += r; allco[tag] = c

    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(a.out, "firstseen_metrics.csv"), index=False)
    with open(os.path.join(a.out, "firstseen_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump({"n_boot": a.n_boot, "boot_seed": a.seed,
                   "coefs": allco, "rows": allrows}, f,
                  ensure_ascii=False, indent=2, default=float)

    print(f"\n{'=' * 86}")
    print("요약: 결합 이득 (Recall@FPR≤5%) 이 조건별로 얼마나 남는가")
    print(f"  {'조건':34}{'행수':>9}{'Δrecall':>11}{'CI 하한':>11}"
          f"{'CI 상한':>11}  판정")
    for tag in conds:
        r = df[(df["cond"] == tag) & (df["model"] == "결합-catboost_drec")].iloc[0]
        n = int(df[(df["cond"] == tag) & (df["model"] == "blend")]["rows"].iloc[0])
        print(f"  {tag:34}{n:>9,}{r['delta']:>+11.6f}{r['lo']:>+11.6f}"
              f"{r['hi']:>+11.6f}  {r['sig']}")
    print(f"\n{a.out}/firstseen_metrics.csv, firstseen_summary.json")
    print("test 행은 읽지 않았다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
