#!/usr/bin/env python3
"""스태킹을 **튜닝본 단독** 기준으로도 비교한다. **dev OOF 만. test 미사용.**

주 구성은 5모델로 고정한다. 6모델(+iforest)은 민감도로만 남긴다.
변환은 C(학습 폴드 평균·표준편차 표준화), 메타러너는 leave-one-fold-out.

낸다
  1. v1/v2 튜닝본 단독의 Recall@FPR 5/1/0.2/0.1%
  2. 튜닝본 단독 − 동결 (a) : 차이 + 쌍대 CI
  3. (5모델+튜닝본 스태킹) − 튜닝본 단독 : 차이 + 쌍대 CI
  4. 구성별 스태킹 계수 (fold 0)

  $ python stack_vs_tuned.py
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
SEED = 42
FIVE = ["catboost", "random_forest", "mlp", "svm_rbf", "logistic_regression"]
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
EX = "screening/extra"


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
    return float(((s >= float(u[k[0]])) & (y == 1)).sum() / max(1, (y == 1).sum()))


def stack_c(M, y, fold):
    out = np.empty(len(y)); coefs = {}
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        mu, sd = M[tr].mean(axis=0), M[tr].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        w = logit_fit((M[tr] - mu) / sd, y[tr], 1.0)
        out[te] = logit_predict((M[te] - mu) / sd, w)
        coefs[int(f)] = [round(float(x), 4) for x in w]
    return out, coefs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof-dir", default="screening/oof")
    p.add_argument("--frozen-a", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out", default="stack_vs_tuned")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    SRC = {n: os.path.join(a.oof_dir, f"{n}.parquet")
           for n in FIVE + ["isolation_forest"]}
    SRC["frozen_a"] = a.frozen_a
    SRC["tuned_v1"] = f"{EX}/tuning_report__oof_tuned__catboost_tuned.parquet"
    SRC["tuned_v2"] = f"{EX}/tuning_v2__oof_tuned_v2__catboost_v2.parquet"
    print("입력")
    for n, q in SRC.items():
        print(f"  {sha(q)}  {n}")
    print("  ※ svm_rbf 는 **기존 95피처 OOF** 다 (SVM 재실행 보류). 표에 명시.")

    base = None
    for n, q in SRC.items():
        d = pd.read_parquet(q)
        keep = ["sha256", n]
        d = d.rename(columns={"score": n})
        if base is None:
            base = d[["sha256", "fold", "y_true", n]].copy()
        else:
            base = base.merge(d[keep], on="sha256", how="inner")
    if len(base) != 117241:
        sys.exit(f"조인 {len(base)} != 117,241")
    y = base["y_true"].to_numpy().astype(int)
    fold = base["fold"].to_numpy()
    fa = pd.read_parquet(a.folds, columns=["sha256", "component_id", "split"])
    if set(fa[fa["sha256"].isin(base["sha256"])]["split"].unique()) != {"dev"}:
        sys.exit("dev 아님")
    comp = pd.factorize(base[["sha256"]].merge(fa, on="sha256",
                                               how="left")["component_id"])[0]
    print(f"\ndev {len(y):,}행 / 악성 {int((y == 1).sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")
    boot = ComponentBootstrap(comp, SEED)

    # ---- 1. 단독 ----
    print(f"\n{'=' * 90}\n1. 단독 dev OOF Recall@FPR\n{'=' * 90}")
    print(f"  {'모델':22}" + "".join(f"{'@' + str(l * 100) + '%':>12}" for l in LIMS))
    solo = {}
    for n in ["frozen_a", "tuned_v1", "tuned_v2", "catboost"]:
        s = base[n].to_numpy()
        solo[n] = {f"recall_fpr{l:g}": recall_at(y, s, l) for l in LIMS}
        print(f"  {n:22}" + "".join(f"{solo[n][f'recall_fpr{l:g}']:>12.6f}"
                                    for l in LIMS))

    # ---- 스태킹 구성 ----
    SETS = {
        "5모델 (주)": FIVE,
        "5모델+v1튜닝본 (주)": FIVE + ["tuned_v1"],
        "5모델+v2튜닝본 (주)": FIVE + ["tuned_v2"],
        "6모델 (민감도)": FIVE + ["isolation_forest"],
        "6모델+v1튜닝본 (민감도)": FIVE + ["isolation_forest", "tuned_v1"],
        "6모델+v2튜닝본 (민감도)": FIVE + ["isolation_forest", "tuned_v2"],
    }
    st, co = {}, {}
    for sn, cols in SETS.items():
        M = np.column_stack([base[c].to_numpy() for c in cols])
        st[sn], co[sn] = stack_c(M, y, fold)

    print(f"\n{'=' * 90}\n4. 스태킹 계수 (fold 0) — 표준화 단위이므로 크기 비교 가능"
          f"\n{'=' * 90}")
    for sn, cols in SETS.items():
        w = co[sn][0]
        print(f"  [{sn}]")
        print(f"    절편 {w[0]:+.4f}  " + "  ".join(
            f"{c}={v:+.4f}" for c, v in zip(cols, w[1:])))

    # ---- 2·3. 쌍대 CI ----
    pairs = [("tuned_v1", "frozen_a", "v1튜닝본 단독 − 동결 (a)"),
             ("tuned_v2", "frozen_a", "v2튜닝본 단독 − 동결 (a)")]
    for sn in SETS:
        if "v1" in sn:
            pairs.append((("S", sn), "tuned_v1", f"{sn} − v1튜닝본 단독"))
        elif "v2" in sn:
            pairs.append((("S", sn), "tuned_v2", f"{sn} − v2튜닝본 단독"))
        else:
            pairs.append((("S", sn), "frozen_a", f"{sn} − 동결 (a)"))
    get = lambda k: st[k[1]] if isinstance(k, tuple) else base[k].to_numpy()

    acc = {i: {l: [] for l in LIMS} for i in range(len(pairs))}
    for idx in boot.rowsets(a.n_boot):
        yb = y[idx]
        if len(set(yb.tolist())) < 2:
            continue
        for i, (A_, B_, _) in enumerate(pairs):
            sa_, sb_ = get(A_)[idx], get(B_)[idx]
            for l in LIMS:
                acc[i][l].append(recall_at(yb, sa_, l) - recall_at(yb, sb_, l))

    print(f"\n{'=' * 90}\n2·3. 차이와 쌍대 95% CI (component 단위 {a.n_boot}회, 시드 {SEED})"
          f"\n{'=' * 90}")
    rows = []
    for i, (A_, B_, lab) in enumerate(pairs):
        print(f"  [{lab}]")
        for l in LIMS:
            d = recall_at(y, get(A_), l) - recall_at(y, get(B_), l)
            lo, hi = Q(acc[i][l])
            sig = ("유의(개선)" if lo > 0 else
                   "유의(악화)" if hi < 0 else "유의하지 않다")
            print(f"    @FPR{l * 100:>5.1f}%  Δ {d:+.6f}  "
                  f"CI [{lo:+.6f}, {hi:+.6f}]  {sig}")
            rows.append({"comparison": lab, "limit": l, "delta": d,
                         "lo": lo, "hi": hi, "sig": sig})

    p1 = os.path.join(a.out, "stack_vs_tuned.csv")
    pd.DataFrame(rows).to_csv(p1, index=False)
    p2 = os.path.join(a.out, "stack_vs_tuned.json")
    with open(p2, "w", encoding="utf-8") as f:
        json.dump({"scheme": "C_train_zscore", "n_boot": a.n_boot,
                   "boot_seed": SEED, "primary_set": "5모델",
                   "sensitivity_set": "6모델 (+isolation_forest)",
                   "solo": solo, "coefs_fold0": {k: co[k][0] for k in SETS},
                   "sets": SETS, "rows": rows, "dev_only": True,
                   "svm_rbf_note": ("기존 95피처 OOF 사용 (SVM 전량 재실행 보류). "
                                    "sha256 " + sha(SRC["svm_rbf"])),
                   "inputs": {n: sha(q) for n, q in SRC.items()}},
                  f, ensure_ascii=False, indent=2, default=float)
    print(f"\n산출물 sha256")
    for q in (p1, p2):
        print(f"  {sha(q)}  {os.path.basename(q)}")
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
