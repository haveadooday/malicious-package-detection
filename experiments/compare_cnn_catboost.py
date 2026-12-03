#!/usr/bin/env python3
"""1D-CNN(뉴론) 과 catboost (a)(한강) 의 dev OOF 비교. **dev 전용 — test 를 읽지 않는다.**

네 가지를 낸다.
  1. 같은 행 집합(CNN 이 쓴 113,251행)으로 정렬한 지표 나란히 + component 부트스트랩 CI
  2. 점수 상관 / catboost 가 놓친 악성을 CNN 이 몇 개 더 잡고 오탐을 몇 개 더하나
  3. 두 점수를 로지스틱으로 결합 vs catboost 단독 — 쌍대 component 부트스트랩 CI
  4. 묶음당 1행 (dedup_unit_id)

  $ python compare_cnn_catboost.py --cnn cnn_980103/cnn1d.parquet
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


def pct(v):
    return f"{v * 100:.3f}%"


def ci(boot, y, s, n_boot, fpr=FPR):
    """component 단위 부트스트랩 CI (AUC, AP, Recall@FPR)."""
    a, p, r = [], [], []
    for idx in boot.rowsets(n_boot):
        yy, ss = y[idx], s[idx]
        if len(set(yy.tolist())) < 2:
            continue
        m = all_metrics(yy, ss, fpr)
        a.append(m[0]); p.append(m[1]); r.append(m[2])
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(a), q(p), q(r)


def thr_at_fpr(y, s, lim):
    """FPR<=lim 을 만족하는 가장 낮은 점수 (FREEZE.md 와 같은 규칙)."""
    neg = np.sort(s[y == 0]); N = neg.size
    uniq = np.unique(s)
    cnt = N - np.searchsorted(neg, uniq, side="left")
    ok = np.flatnonzero(cnt <= lim * N)
    return float(uniq[ok[0]]) if ok.size else np.inf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cnn", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cat", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--contrast", default="cnn_980103/contrast_len_oov.parquet")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="cnn_vs_catboost")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cnn = pd.read_parquet(a.cnn)[["sha256", "fold", "y_true", "score"]]
    cat = pd.read_parquet(a.cat)[["sha256", "fold", "y_true", "score"]]
    print(f"CNN OOF      {len(cnn):,}행")
    print(f"catboost OOF {len(cat):,}행")

    j = cnn.rename(columns={"score": "s_cnn"}).merge(
        cat.rename(columns={"score": "s_cat", "y_true": "y_cat",
                            "fold": "f_cat"}), on="sha256", how="inner")
    print(f"교집합       {len(j):,}행  (CNN 전용 {len(cnn) - len(j):,} / "
          f"catboost 전용 {len(cat) - len(j):,})")
    if (j["y_true"].to_numpy() != j["y_cat"].to_numpy()).any():
        sys.exit("라벨 불일치")
    if (j["fold"].to_numpy() != j["f_cat"].to_numpy()).any():
        sys.exit("fold 불일치")
    y = j["y_true"].to_numpy().astype(int)
    fold = j["fold"].to_numpy()

    fa = pd.read_parquet(a.folds, columns=["sha256", "component_id", "split"])
    if set(fa.loc[fa["sha256"].isin(j["sha256"]), "split"].unique()) != {"dev"}:
        sys.exit("입력에 dev 외 split 이 섞였다")
    comp = j[["sha256"]].merge(fa, on="sha256", how="left")["component_id"]
    if comp.isna().any():
        sys.exit(f"component_id 결측 {int(comp.isna().sum())}행")
    comp = pd.factorize(comp)[0]
    print(f"성분 {len(np.unique(comp)):,}개 / 악성 {int((y == 1).sum()):,} / "
          f"정상 {int((y == 0).sum()):,}")
    boot = ComponentBootstrap(comp, a.seed)

    # ---------------- 1. 같은 행으로 정렬한 지표 ----------------
    print("\n=== 1. 같은 113,251행 정렬 지표 (component 부트스트랩 "
          f"{a.n_boot}회, 시드 {a.seed}) ===")
    scores = {"catboost_a": j["s_cat"].to_numpy(),
              "cnn1d": j["s_cnn"].to_numpy()}
    if os.path.exists(a.contrast):
        ct = pd.read_parquet(a.contrast)[["sha256", "score"]]
        cj = j[["sha256"]].merge(ct, on="sha256", how="left")["score"]
        if not cj.isna().any():
            scores["contrast_len_oov"] = cj.to_numpy()

    rows = []
    print(f"{'모델':18}{'AUC':>10} {'[95% CI]':>22}{'AP':>10} "
          f"{'[95% CI]':>22}{'R@5%':>9} {'[95% CI]':>22}")
    for nm, s in scores.items():
        m = all_metrics(y, s, FPR)
        (al, ah), (pl, ph), (rl, rh) = ci(boot, y, s, a.n_boot)
        print(f"{nm:18}{m[0]:>10.6f} [{al:.6f}, {ah:.6f}]{m[1]:>10.6f} "
              f"[{pl:.6f}, {ph:.6f}]{m[2]:>9.6f} [{rl:.6f}, {rh:.6f}]")
        rows.append({"model": nm, "block": "all_rows", "rows": len(y),
                     "auc": m[0], "auc_lo": al, "auc_hi": ah,
                     "ap": m[1], "ap_lo": pl, "ap_hi": ph,
                     "recall_fpr0.05": m[2], "recall_lo": rl, "recall_hi": rh})

    # ---------------- 2. 상관 / 보완성 ----------------
    print("\n=== 2. 점수 상관과 보완성 ===")
    sc, st = scores["catboost_a"], scores["cnn1d"]
    rc, rt = rankdata_avg(sc) / len(sc), rankdata_avg(st) / len(st)
    print(f"Pearson(원점수) {np.corrcoef(sc, st)[0, 1]:.6f}   "
          f"Spearman(순위)  {np.corrcoef(rc, rt)[0, 1]:.6f}")

    comp_rows = []
    for lim in (0.05, 0.01, 0.002, 0.001):
        tc, tt = thr_at_fpr(y, sc, lim), thr_at_fpr(y, st, lim)
        ac, at = sc >= tc, st >= tt
        miss_c = (y == 1) & ~ac                    # catboost 가 놓친 악성
        caught = int((miss_c & at).sum())          # 그중 CNN 이 잡은 것
        miss_t = (y == 1) & ~at
        add_fp = int(((y == 0) & ~ac & at).sum())  # CNN 이 더하는 오탐
        print(f"  FPR<={lim * 100:g}%: catboost 놓친 악성 {int(miss_c.sum()):,} -> "
              f"CNN 이 {caught:,}개 잡는다 ({caught / max(1, miss_c.sum()) * 100:.1f}%), "
              f"오탐 +{add_fp:,}  |  CNN 놓친 악성 {int(miss_t.sum()):,}, "
              f"그중 catboost 가 {int((miss_t & ac).sum()):,}")
        comp_rows.append({"limit": lim, "cat_thr": tc, "cnn_thr": tt,
                          "cat_missed_mal": int(miss_c.sum()),
                          "cnn_catches_of_those": caught,
                          "cnn_adds_fp": add_fp,
                          "cnn_missed_mal": int(miss_t.sum()),
                          "cat_catches_of_those": int((miss_t & ac).sum())})
    pd.DataFrame(comp_rows).to_csv(
        os.path.join(a.out, "complementarity.csv"), index=False)

    # ---------------- 3. 로지스틱 결합 (OOF 위 OOF) ----------------
    print("\n=== 3. 두 점수 로지스틱 결합 vs catboost 단독 ===")
    # 척도가 다르므로 폴드별 백분위 순위로 맞춘다 (ensemble_analysis 와 같은 방식)
    F = np.empty((len(y), 2))
    for f in np.unique(fold):
        m = fold == f
        F[m, 0] = rankdata_avg(sc[m]) / m.sum()
        F[m, 1] = rankdata_avg(st[m]) / m.sum()
    blend = np.empty(len(y))
    coefs = {}
    for f in np.unique(fold):                      # 메타러너도 leave-one-fold-out
        te = fold == f
        w = logit_fit(F[~te], y[~te], 1.0)
        blend[te] = logit_predict(F[te], w)
        coefs[int(f)] = [float(x) for x in w]
    for f, w in coefs.items():
        print(f"  fold {f} 계수 (절편, catboost순위, cnn순위): "
              f"[{w[0]:.4f}, {w[1]:.4f}, {w[2]:.4f}]")

    mb, mc = all_metrics(y, blend, FPR), all_metrics(y, sc, FPR)
    d = {"auc": mb[0] - mc[0], "ap": mb[1] - mc[1], "recall": mb[2] - mc[2]}
    da, dp, dr = [], [], []
    for idx in boot.rowsets(a.n_boot):             # 같은 재표본 = 쌍대
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        m1 = all_metrics(yy, blend[idx], FPR)
        m2 = all_metrics(yy, sc[idx], FPR)
        da.append(m1[0] - m2[0]); dp.append(m1[1] - m2[1]); dr.append(m1[2] - m2[2])
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    print(f"  결합      AUC={mb[0]:.6f} AP={mb[1]:.6f} R@5%={mb[2]:.6f}")
    print(f"  catboost  AUC={mc[0]:.6f} AP={mc[1]:.6f} R@5%={mc[2]:.6f}")
    for k, v, cc in (("AUC", d["auc"], q(da)), ("AP", d["ap"], q(dp)),
                     ("R@5%", d["recall"], q(dr))):
        sig = "유의" if (cc[0] > 0) or (cc[1] < 0) else "유의하지 않다"
        print(f"  Δ{k:5} {v:+.6f}  쌍대 CI [{cc[0]:+.6f}, {cc[1]:+.6f}]  {sig}")
        rows.append({"model": f"blend_vs_catboost_d{k}", "block": "all_rows",
                     "rows": len(y), "delta": v, "lo": cc[0], "hi": cc[1]})

    # ---------------- 4. 묶음당 1행 ----------------
    # catboost 쪽과 같은 기준을 쓴다: (group_id, version), 버전이 ^[vV]?\d 에
    # 맞지 않는 묶음은 합치지 않는다. eval_test.dedup_keep_mask 를 그대로 재사용.
    print("\n=== 4. 묶음당 1행 ((group_id, version)) ===")
    import eval_test as E
    dv = E.assemble("dev", ".", a.folds)
    dv = j[["sha256"]].merge(dv, on="sha256", how="left")
    if dv["group_id"].isna().any():
        sys.exit(f"조립에서 못 찾은 행 {int(dv['group_id'].isna().sum())}개")
    keep, dstat = E.dedup_keep_mask(dv)
    print(f"  {dstat}")
    b2 = ComponentBootstrap(comp[keep], a.seed)
    for nm, s_ in scores.items():
        m = all_metrics(y[keep], s_[keep], FPR)
        (al, ah), (pl, ph), (rl, rh) = ci(b2, y[keep], s_[keep], a.n_boot)
        print(f"  {nm:18}AUC={m[0]:.6f} [{al:.6f}, {ah:.6f}] "
              f"AP={m[1]:.6f} R@5%={m[2]:.6f}")
        rows.append({"model": nm, "block": "dedup_one_per_unit",
                     "rows": int(keep.sum()), "auc": m[0],
                     "auc_lo": al, "auc_hi": ah, "ap": m[1],
                     "ap_lo": pl, "ap_hi": ph,
                     "recall_fpr0.05": m[2], "recall_lo": rl, "recall_hi": rh})

    pd.DataFrame(rows).to_csv(os.path.join(a.out, "metrics.csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": len(y), "n_boot": a.n_boot, "boot_seed": a.seed,
                   "pearson": float(np.corrcoef(sc, st)[0, 1]),
                   "spearman": float(np.corrcoef(rc, rt)[0, 1]),
                   "blend_coefs": coefs, "complementarity": comp_rows,
                   "metrics": rows}, f, ensure_ascii=False, indent=2,
                  default=float)
    print(f"\n{a.out}/metrics.csv, complementarity.csv, summary.json")
    print("test 행은 읽지 않았다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
