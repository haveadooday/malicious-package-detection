#!/usr/bin/env python3
"""5모델 스태킹 최종값 + 모델 간 점수 상관. dev OOF 만. test 미사용.

구성: catboost, random_forest, mlp, svm_rbf, logistic_regression (새 86피처 OOF)
C 방식(학습 폴드 평균·표준편차 표준화) + 평가 폴드 제외(LOFO) 메타러너.

비교 세 가지
  1) 스태킹 - 동결 (a)
  2) 튜닝본 (e) 단독 - 동결 (a)
  3) (5모델 + 튜닝본) 스태킹 - 튜닝본 단독

  $ python stack_final.py
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_analysis import ComponentBootstrap, logit_fit, logit_predict

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
LAB = {0.05: "R@5%", 0.01: "R@1%", 0.002: "R@0.2%", 0.001: "R@0.1%"}
FIVE = ["catboost", "random_forest", "mlp", "svm_rbf", "logistic_regression"]
CORR12 = FIVE + ["lightgbm", "xgboost", "histgb", "extra_trees", "knn",
                 "naive_bayes", "isolation_forest_benign"]
BOOST = ["catboost", "lightgbm", "xgboost", "histgb"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def Q(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def rankdata_avg(x):
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    r = np.empty(len(x), float)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0])
    N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    k = np.flatnonzero(c <= lim * N)
    if not k.size:
        return float("nan")
    return float(((s >= float(u[k[0]])) & (y == 1)).sum() / max(1, (y == 1).sum()))


def load_oof(path, dev_sha, y, fold, tag):
    d = pd.read_parquet(path)
    need = {"sha256", "fold", "y_true", "score"}
    if not need.issubset(d.columns):
        sys.exit(f"{tag}: 스키마 부족 {sorted(need - set(d.columns))}")
    m = pd.DataFrame({"sha256": dev_sha}).merge(
        d.drop_duplicates("sha256"), on="sha256", how="left")
    if m["score"].isna().any():
        sys.exit(f"{tag}: 결측 {int(m.score.isna().sum()):,}")
    if not (m["y_true"].to_numpy().astype(int) == y).all():
        sys.exit(f"{tag}: 라벨 불일치")
    if not (m["fold"].to_numpy() == fold).all():
        sys.exit(f"{tag}: 폴드 불일치")
    return m["score"].to_numpy(float)


def stack_c(cols, y, fold):
    """C 방식 + 평가 폴드 제외 메타러너."""
    M = np.column_stack(cols)
    out = np.empty(len(y))
    coefs = {}
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        mu, sd = M[tr].mean(axis=0), M[tr].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        w = logit_fit((M[tr] - mu) / sd, y[tr], 1.0)
        out[te] = logit_predict((M[te] - mu) / sd, w)
        coefs[int(f)] = [round(float(x), 4) for x in w]
    return out, coefs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof-dir", default="t32_final/table32/oof")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--frozen-a", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--tuned-e", default="test_eval/dev_oof_e_tuned_86.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out", default="stack_final")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dev = pd.read_parquet(a.features,
                          columns=["sha256", "label", "fold", "component_id"])
    y = dev["label"].to_numpy().astype(int)
    fold = dev["fold"].to_numpy()
    dev_sha = dev["sha256"].to_numpy()
    comp = pd.factorize(dev["component_id"])[0]
    print(f"dev {len(dev):,}행 / 악성 {int(y.sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")

    s_a = load_oof(a.frozen_a, dev_sha, y, fold, "동결 (a)")
    s_e = load_oof(a.tuned_e, dev_sha, y, fold, "튜닝본 (e)")

    S = {}
    for nm in CORR12:
        q = os.path.join(a.oof_dir, nm + ".parquet")
        if nm == "catboost" and not os.path.exists(q):
            # 표3 잡은 게이트 모델(catboost)을 저장하지 않았다(루프에서 continue).
            # 게이트가 재현 AUC == 동결 (a) 를 1e-6 안에서 확인했으므로 (a) 를 쓴다.
            S[nm] = s_a
            print(f"  {nm}: 표3 저장분 없음 -> 동결 (a) 사용 "
                  f"({a.frozen_a} sha256 {sha(a.frozen_a)[:16]}…)")
            continue
        if not os.path.exists(q):
            sys.exit(f"없음: {q}")
        S[nm] = load_oof(q, dev_sha, y, fold, nm)
    print(f"OOF {len(S)}종 + 동결 (a) + 튜닝본 (e) 정렬 확인")
    d = float(np.abs(S["catboost"] - s_a).max())
    print(f"catboost 구성원 vs 동결 (a) 최대 절대차 {d:.3e}")

    # ---------- 스태킹 ----------
    st5, c5 = stack_c([S[n] for n in FIVE], y, fold)
    st6, c6 = stack_c([S[n] for n in FIVE] + [s_e], y, fold)

    boot = ComponentBootstrap(comp, SEED)
    idxs = list(boot.rowsets(a.n_boot))

    def compare(new, base, tag):
        rows = []
        pt = {l: (recall_at(y, new, l), recall_at(y, base, l)) for l in LIMS}
        acc = {l: [] for l in LIMS}
        for ii in idxs:
            yb = y[ii]
            if len(set(yb.tolist())) < 2:
                continue
            for l in LIMS:
                acc[l].append(recall_at(yb, new[ii], l)
                              - recall_at(yb, base[ii], l))
        for l in LIMS:
            lo, hi = Q(acc[l])
            n_, b_ = pt[l]
            sig = "유의(개선)" if lo > 0 else (
                "유의(악화)" if hi < 0 else "유의하지 않다")
            print(f"{tag} @{LAB[l]:<7} {b_:.6f} -> {n_:.6f}  "
                  f"{n_-b_:+.6f}  CI[{lo:+.6f}, {hi:+.6f}]  {sig}")
            rows.append({"비교": tag, "상한": l, "기준": b_, "대상": n_,
                         "차이": n_ - b_, "CI하한": lo, "CI상한": hi, "유의": sig})
        return rows

    print("\n" + "=" * 104)
    print("5모델 스태킹 최종값 (C 방식 + 평가 폴드 제외 메타러너, "
          f"component 쌍대 부트스트랩 {a.n_boot}회, 시드 {SEED})")
    print("=" * 104)
    print(f"\n[스태킹 계수 fold 0] (절편, {', '.join(FIVE)}) = {c5[0]}")
    print(f"[6입력 계수 fold 0] (절편, {', '.join(FIVE)}, 튜닝본) = {c6[0]}\n")

    rows = []
    rows += compare(st5, s_a, "[1] 5모델 스태킹 - 동결 (a)")
    print()
    rows += compare(s_e, s_a, "[2] 튜닝본 (e) 단독 - 동결 (a)")
    print()
    rows += compare(st6, s_e, "[3] (5모델+튜닝본) 스태킹 - 튜닝본 단독")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "stack_final.csv"),
                              index=False, encoding="utf-8-sig")

    # ---------- 상관 ----------
    print("\n" + "=" * 104)
    print("모델 간 점수 상관 (스피어만, dev OOF 12종)")
    print("=" * 104)
    R = {nm: rankdata_avg(S[nm]) for nm in CORR12}
    C = pd.DataFrame(index=CORR12, columns=CORR12, dtype=float)
    for i in CORR12:
        for j in CORR12:
            C.loc[i, j] = float(np.corrcoef(R[i], R[j])[0, 1])
    C.to_csv(os.path.join(a.out, "spearman.csv"), encoding="utf-8-sig")

    bp = [(i, j, C.loc[i, j]) for k, i in enumerate(BOOST)
          for j in BOOST[k + 1:]]
    v = [x[2] for x in bp]
    print(f"부스팅 계열({', '.join(BOOST)}) 쌍 {len(bp)}개 범위: "
          f"{min(v):.4f} ~ {max(v):.4f} (중앙 {np.median(v):.4f})")
    for i, j, x in sorted(bp, key=lambda t: -t[2]):
        print(f"  {i} vs {j}: {x:.4f}")
    for other in ("svm_rbf", "logistic_regression", "isolation_forest_benign"):
        print(f"catboost vs {other}: {C.loc['catboost', other]:.4f}")

    json.dump({"scheme": "C_train_zscore", "meta": "LOFO logistic L2=1.0",
               "five": FIVE, "n_boot": a.n_boot, "seed": SEED,
               "rows": int(len(dev)), "dev_only": True,
               "coef_fold0_5": c5[0], "coef_fold0_6": c6[0],
               "gate_catboost_vs_frozen_a_maxabs": d},
              open(os.path.join(a.out, "stack_final.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\n산출물 sha256")
    for f in sorted(os.listdir(a.out)):
        print(f"  {sha(os.path.join(a.out, f))}  {f}")
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
