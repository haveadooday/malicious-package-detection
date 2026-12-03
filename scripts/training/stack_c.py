#!/usr/bin/env python3
"""표 모델 스태킹을 C 방식(학습 폴드 평균·표준편차 표준화)으로 재확인.
**dev OOF 만. test 미사용.**

원래 스태킹은 폴드별 백분위 순위를 썼다(평가 폴드 분포 사용 = 전도적).
C 는 학습 폴드 통계만 쓴다.

구성
  5모델 : catboost, random_forest, mlp, svm_rbf, logistic_regression
  6모델 : + isolation_forest
  +튜닝본 : 위에 (e) 튜닝본(v2 설정 재현, dev OOF AUC 0.996678) 추가

기준 CatBoost 를 두 가지로 모두 낸다.
  스크리닝본 : oof/catboost.parquet (AUC 0.996355, 외부 학습 후 업로드)
  동결 (a)   : test_eval/dev_oof_a_default_86.parquet (AUC 0.996237, 86피처 재현)

  $ python stack_c.py
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_analysis import ComponentBootstrap, logit_fit, logit_predict

LIMS = [0.05, 0.01, 0.002, 0.001]
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
FIVE = ["catboost", "random_forest", "mlp", "svm_rbf", "logistic_regression"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s); c = N - np.searchsorted(neg, u, "left")
    k = np.flatnonzero(c <= lim * N)
    if not k.size:
        return float("nan")
    t = u[k[0]]
    return float(((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()))


def stack_c(M, y, fold):
    """M: (n, k) 점수 행렬. 학습 폴드 평균·표준편차로 표준화 + LOFO 메타러너."""
    out = np.empty(len(y)); coefs = {}
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        mu, sd = M[tr].mean(axis=0), M[tr].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Ftr, Fte = (M[tr] - mu) / sd, (M[te] - mu) / sd
        w = logit_fit(Ftr, y[tr], 1.0)
        out[te] = logit_predict(Fte, w)
        coefs[int(f)] = [round(float(x), 4) for x in w]
    return out, coefs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof-dir", default="screening/oof")
    p.add_argument("--frozen-a", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--tuned-e", default="test_eval/dev_oof_e_tuned_86.parquet")
    p.add_argument("--tuned-v1",
                   default="screening/extra/tuning_report__oof_tuned__catboost_tuned.parquet")
    p.add_argument("--tuned-v2",
                   default="screening/extra/tuning_v2__oof_tuned_v2__catboost_v2.parquet")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="stack_c")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- 적재 ----
    S = {}
    print("입력")
    for nm in FIVE + ["isolation_forest"]:
        q = os.path.join(a.oof_dir, f"{nm}.parquet")
        d = pd.read_parquet(q)[["sha256", "fold", "y_true", "score"]]
        S[nm] = d.rename(columns={"score": nm})
        print(f"  {sha(q)}  {nm}.parquet  ({len(d):,}행)")
    for nm, q in (("frozen_a", a.frozen_a), ("tuned_e", a.tuned_e),
                  ("tuned_v1", a.tuned_v1), ("tuned_v2", a.tuned_v2)):
        d = pd.read_parquet(q)[["sha256", "score"]]
        S[nm] = d.rename(columns={"score": nm})
        print(f"  {sha(q)}  {os.path.basename(q)}  ({len(d):,}행)")

    base = S["catboost"][["sha256", "fold", "y_true"]].copy()
    for nm in FIVE + ["isolation_forest", "frozen_a", "tuned_e",
                      "tuned_v1", "tuned_v2"]:
        cols = ["sha256", nm]
        base = base.merge(S[nm][cols], on="sha256", how="inner")
    if len(base) != 117241:
        sys.exit(f"조인 행수 {len(base)} != 117,241")
    y = base["y_true"].to_numpy().astype(int)
    fold = base["fold"].to_numpy()
    fa = pd.read_parquet(a.folds, columns=["sha256", "component_id", "split"])
    sub = fa[fa["sha256"].isin(base["sha256"])]
    if set(sub["split"].unique()) != {"dev"}:
        sys.exit("입력이 dev 가 아니다")
    comp = pd.factorize(base[["sha256"]].merge(fa, on="sha256",
                                               how="left")["component_id"])[0]
    print(f"\ndev {len(y):,}행 / 악성 {int((y == 1).sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")
    print("isolation_forest 는 이상점수다 — 표준화로 척도를 맞춘다 "
          "(확률과 직접 평균하지 않는다)")

    # ---- 단독 성능 ----
    print(f"\n{'=' * 92}\n단독 dev OOF\n{'=' * 92}")
    print(f"  {'모델':24}" + "".join(f"{'R@' + str(l * 100) + '%':>11}" for l in LIMS))
    solo = {}
    for nm in FIVE + ["isolation_forest", "frozen_a", "tuned_e",
                      "tuned_v1", "tuned_v2"]:
        s = base[nm].to_numpy()
        rs = [recall_at(y, s, l) for l in LIMS]
        solo[nm] = rs
        print(f"  {nm:24}" + "".join(f"{r:>11.6f}" for r in rs))

    # ---- 스태킹 구성 ----
    SETS = {
        "5모델": FIVE,
        "6모델 (+iforest)": FIVE + ["isolation_forest"],
        "5모델+v1튜닝본": FIVE + ["tuned_v1"],
        "6모델+v1튜닝본": FIVE + ["isolation_forest", "tuned_v1"],
        "5모델+v2튜닝본": FIVE + ["tuned_v2"],
        "6모델+v2튜닝본": FIVE + ["isolation_forest", "tuned_v2"],
    }
    BASES = {"스크리닝 catboost": "catboost", "동결 (a)": "frozen_a"}
    boot = ComponentBootstrap(comp, a.seed)
    stacks = {}
    for sname, cols in SETS.items():
        M = np.column_stack([base[c].to_numpy() for c in cols])
        stacks[sname], co = stack_c(M, y, fold)
        print(f"\n[{sname}] C 계수 fold0 (절편 + {len(cols)}개): {co[0]}")

    # ---- 쌍대 CI ----
    rows = []
    for bname, bcol in BASES.items():
        bs = base[bcol].to_numpy()
        print(f"\n{'=' * 92}\n기준 = {bname} "
              f"(dev OOF R@5% {recall_at(y, bs, 0.05):.6f})\n{'=' * 92}")
        acc = {(s, l): [] for s in SETS for l in LIMS}
        for idx in boot.rowsets(a.n_boot):
            yb = y[idx]
            if len(set(yb.tolist())) < 2:
                continue
            for l in LIMS:
                r0 = recall_at(yb, bs[idx], l)
                for s in SETS:
                    acc[(s, l)].append(recall_at(yb, stacks[s][idx], l) - r0)
        for s in SETS:
            print(f"  [{s}]")
            for l in LIMS:
                d = recall_at(y, stacks[s], l) - recall_at(y, bs, l)
                lo, hi = Q(acc[(s, l)])
                sig = ("유의(개선)" if lo > 0 else
                       "유의(악화)" if hi < 0 else "유의하지 않다")
                print(f"    @FPR{l * 100:>5.1f}%  Δ {d:+.6f}  "
                      f"CI [{lo:+.6f}, {hi:+.6f}]  {sig}")
                rows.append({"baseline": bname, "stack": s, "limit": l,
                             "delta": d, "lo": lo, "hi": hi, "sig": sig})

    df = pd.DataFrame(rows)
    p1 = os.path.join(a.out, "stack_c.csv")
    df.to_csv(p1, index=False)
    p2 = os.path.join(a.out, "stack_c.json")
    with open(p2, "w", encoding="utf-8") as f:
        json.dump({"scheme": "C_train_zscore", "n_boot": a.n_boot,
                   "boot_seed": a.seed, "sets": {k: v for k, v in SETS.items()},
                   "baselines": BASES, "solo_recalls": solo,
                   "limits": LIMS, "rows": rows, "dev_only": True,
                   "note": ("원래 스태킹은 폴드별 백분위 순위(전도적)였다. "
                            "여기서는 학습 폴드 평균·표준편차로만 표준화했다. "
                            "isolation_forest 는 이상점수이므로 표준화로 척도를 맞췄다.")},
                  f, ensure_ascii=False, indent=2, default=float)
    print(f"\n산출물 sha256")
    sums = []
    for q in (p1, p2):
        h = sha(q); print(f"  {h}  {os.path.basename(q)}")
        sums.append(f"{h}  {os.path.basename(q)}")
    with open(os.path.join(a.out, "SHA256SUMS"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(sums) + "\n")
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
