#!/usr/bin/env python3
"""(e) 대 (a) 쌍대 component 부트스트랩 CI — test 1·2차 열람 산출물로 계산.

**새로 채점하지 않는다.** 이미 기록된 예측 파일을 읽어 재집계만 한다.
  test_result/pred_a_default_86.parquet   (1차 열람, 2026-11-14)
  test_result_e/pred_e_tuned_86.parquet   (2차 열람, 2026-11-16)

같은 재표본으로 두 모델을 동시에 평가해 차이의 분포를 낸다 (쌍대).
항목: AUC, AP, test 자체 FPR<=5% 지점 Recall, 고정 임계값 4개 각각의 Recall.

  $ python paired_e_vs_a.py
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_test as E
from ensemble_analysis import ComponentBootstrap, all_metrics

LIMS = [0.05, 0.01, 0.002, 0.001]
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def own_fpr_recall(y, s, lim=0.05):
    """test 자체에서 FPR<=lim 이 되는 지점의 Recall (고정 임계값과 구분)."""
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan")
    uniq = np.unique(s)
    cnt = N - np.searchsorted(neg, uniq, side="left")
    ok = np.flatnonzero(cnt <= lim * N)
    if not ok.size:
        return float("nan")
    t = uniq[ok[0]]
    return float(((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-a", default="test_result/pred_a_default_86.parquet")
    p.add_argument("--pred-e", default="test_result_e/pred_e_tuned_86.parquet")
    p.add_argument("--freeze-a", default="test_eval/freeze_inputs.json")
    p.add_argument("--freeze-e", default="test_eval/freeze_inputs_e.json")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="paired_e_vs_a")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("입력 (재집계만 한다 — 새 채점 없음)")
    for q in (a.pred_a, a.pred_e, a.freeze_a, a.freeze_e):
        print(f"  {sha(q)}  {q}")

    fa = json.load(open(a.freeze_a, encoding="utf-8"))
    fe = json.load(open(a.freeze_e, encoding="utf-8"))
    thr_a = {k: v["threshold"]
             for k, v in fa["models"]["a_default_86"]["thresholds"].items()}
    thr_e = {k: v["threshold"]
             for k, v in fe["models"]["e_tuned_86"]["thresholds"].items()}
    print(f"\n고정 임계값 (a) {thr_a}")
    print(f"고정 임계값 (e) {thr_e}")

    pa = pd.read_parquet(a.pred_a)
    pe = pd.read_parquet(a.pred_e)
    j = pa.rename(columns={"score": "s_a"}).merge(
        pe.rename(columns={"score": "s_e", "y_true": "y_e"}),
        on="sha256", how="inner")
    if len(j) != len(pa) or len(j) != len(pe):
        sys.exit(f"조인 손실 {len(pa)}/{len(pe)} -> {len(j)}")
    if (j["y_true"].to_numpy() != j["y_e"].to_numpy()).any():
        sys.exit("라벨 불일치")
    y = j["y_true"].to_numpy().astype(int)
    sa, se = j["s_a"].to_numpy(), j["s_e"].to_numpy()

    fam = pd.read_parquet(a.folds, columns=["sha256", "component_id", "split"])
    sub = fam[fam["sha256"].isin(j["sha256"])]
    if set(sub["split"].unique()) != {"test"}:
        sys.exit(f"입력이 test 가 아니다: {set(sub['split'].unique())}")
    comp = j[["sha256"]].merge(fam, on="sha256", how="left")["component_id"]
    if comp.isna().any():
        sys.exit("component_id 결측")
    comp = pd.factorize(comp)[0]
    print(f"\ntest {len(y):,}행 / 악성 {int((y == 1).sum()):,} / "
          f"정상 {int((y == 0).sum()):,} / 성분 {len(np.unique(comp)):,}")

    def rec_at(yy, ss, t):
        npos = int((yy == 1).sum())
        return float(((ss >= t) & (yy == 1)).sum() / npos) if npos else float("nan")

    # 점추정
    ma, me = all_metrics(y, sa, 0.05), all_metrics(y, se, 0.05)
    pt = {
        "auc": (ma[0], me[0]), "ap": (ma[1], me[1]),
        "own_fpr0.05_recall": (own_fpr_recall(y, sa), own_fpr_recall(y, se)),
    }
    for lim in LIMS:
        k = f"fpr{lim:g}"
        pt[f"fixed_{k}_recall"] = (rec_at(y, sa, thr_a[k]), rec_at(y, se, thr_e[k]))

    # 같은 재표본으로 동시 평가 => 쌍대
    boot = ComponentBootstrap(comp, a.seed)
    acc = {k: [] for k in pt}
    n_used = 0
    for idx in boot.rowsets(a.n_boot):
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        n_used += 1
        xa, xe = sa[idx], se[idx]
        m1, m2 = all_metrics(yy, xa, 0.05), all_metrics(yy, xe, 0.05)
        acc["auc"].append(m2[0] - m1[0])
        acc["ap"].append(m2[1] - m1[1])
        acc["own_fpr0.05_recall"].append(
            own_fpr_recall(yy, xe) - own_fpr_recall(yy, xa))
        for lim in LIMS:
            k = f"fpr{lim:g}"
            acc[f"fixed_{k}_recall"].append(
                rec_at(yy, xe, thr_e[k]) - rec_at(yy, xa, thr_a[k]))

    print(f"부트스트랩 {n_used}/{a.n_boot}회 사용 (시드 {a.seed}, component 단위)\n")
    print(f"{'항목':26}{'(a)':>11}{'(e)':>11}{'Δ(e-a)':>12}"
          f"{'쌍대 95% CI':>26}  판정")
    rows = []
    for k, (va, ve) in pt.items():
        lo, hi = Q(acc[k])
        sig = "유의" if (lo > 0 or hi < 0) else "유의하지 않다"
        print(f"{k:26}{va:>11.6f}{ve:>11.6f}{ve - va:>+12.6f}"
              f"  [{lo:+.6f}, {hi:+.6f}]  {sig}")
        rows.append({"metric": k, "a": va, "e": ve, "delta": ve - va,
                     "lo": lo, "hi": hi, "significant": sig == "유의"})

    df = pd.DataFrame(rows)
    p1 = os.path.join(a.out, "paired_e_vs_a.csv")
    df.to_csv(p1, index=False)
    meta = {"n_boot": a.n_boot, "n_used": n_used, "boot_seed": a.seed,
            "unit": "component_id", "rows": int(len(y)),
            "pos": int((y == 1).sum()), "neg": int((y == 0).sum()),
            "inputs": {q: sha(q) for q in
                       (a.pred_a, a.pred_e, a.freeze_a, a.freeze_e)},
            "thresholds_a": thr_a, "thresholds_e": thr_e,
            "note": ("기록된 예측 파일의 재집계. 새로 채점하지 않았다. "
                     "고정 임계값 비교는 각 모델의 자기 동결 임계값을 쓴다."),
            "results": rows}
    p2 = os.path.join(a.out, "paired_e_vs_a.json")
    with open(p2, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n산출물 sha256")
    sums = []
    for q in (p1, p2):
        h = sha(q); print(f"  {h}  {os.path.basename(q)}"); sums.append(f"{h}  {os.path.basename(q)}")
    with open(os.path.join(a.out, "SHA256SUMS"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(sums) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
