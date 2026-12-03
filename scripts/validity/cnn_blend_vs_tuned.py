#!/usr/bin/env python3
"""CNN 결합을 **튜닝본 단독** 기준으로 비교한다. **dev OOF 만. test 미사용.**

113,251행(토큰 입력 있는 행)에서 C 방식(학습 폴드 평균·표준편차 표준화) +
leave-one-fold-out 메타러너.

두 결합을 같은 기준(v2 튜닝본 (e) 단독)과 비교한다.
  결합A = (e) 튜닝본 + CNN
  결합B = (a) 기본값  + CNN
세 입력 결합((a)+(e)+CNN)은 하지 않는다.

조건 네 가지
  원래        CNN 980103(전역 어휘), 전체 행
  중복 제외    CNN 980103,          폴드 간 완전일치 제외
  폴드별 어휘  CNN 980508,          전체 행
  둘 다       CNN 980508,          완전일치 제외

  $ python cnn_blend_vs_tuned.py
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
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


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


def blend_c(cols, y, fold):
    """cols: 점수 배열 리스트. 학습 폴드 통계로 표준화 + LOFO 메타러너."""
    M = np.column_stack(cols)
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
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--cnn-global", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cnn-foldvocab", default="cnn_980508/cnn1d.parquet")
    p.add_argument("--frozen-a", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--tuned-e", default="test_eval/dev_oof_e_tuned_86.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out", default="cnn_blend_tuned")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("입력")
    for q in (a.hashes, a.cnn_global, a.cnn_foldvocab, a.frozen_a, a.tuned_e):
        print(f"  {sha(q)}  {q}")

    H = pd.read_parquet(a.hashes)
    j = H.copy()
    for nm, q in (("s_g", a.cnn_global), ("s_f", a.cnn_foldvocab),
                  ("s_a", a.frozen_a), ("s_e", a.tuned_e)):
        d = pd.read_parquet(q)[["sha256", "score"]].rename(columns={"score": nm})
        j = j.merge(d, on="sha256", how="inner")
    if len(j) != len(H):
        sys.exit(f"조인 손실 {len(H)} -> {len(j)}")
    y = j["y_true"].to_numpy().astype(int)
    fold = j["fold"].to_numpy()
    comp = pd.factorize(j["component_code"])[0]
    sa, se = j["s_a"].to_numpy(), j["s_e"].to_numpy()
    CNN = {"global": j["s_g"].to_numpy(), "foldvocab": j["s_f"].to_numpy()}
    first = ~j["dup_other_fold"].to_numpy()
    print(f"\ndev {len(y):,}행 / 악성 {int((y == 1).sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")

    CONDS = [("원래", "global", np.ones(len(j), bool)),
             ("중복 제외", "global", first),
             ("폴드별 어휘", "foldvocab", np.ones(len(j), bool)),
             ("둘 다", "foldvocab", first)]

    print(f"\n{'=' * 90}\n결합 계수 (fold 0) — 표준화 단위\n{'=' * 90}")
    blends, coefs = {}, {}
    for cn, ck, _ in CONDS:
        st = CNN[ck]
        bA, cA = blend_c([se, st], y, fold)      # 튜닝본(e) + CNN
        bB, cB = blend_c([sa, st], y, fold)      # 기본값(a) + CNN
        blends[(cn, "A")] = bA; blends[(cn, "B")] = bB
        coefs[(cn, "A")] = cA[0]; coefs[(cn, "B")] = cB[0]
        print(f"  [{cn}] 결합A (e)+CNN : 절편 {cA[0][0]:+.4f}  "
              f"tuned_e {cA[0][1]:+.4f}  cnn {cA[0][2]:+.4f}")
        print(f"  [{cn}] 결합B (a)+CNN : 절편 {cB[0][0]:+.4f}  "
              f"frozen_a {cB[0][1]:+.4f}  cnn {cB[0][2]:+.4f}")

    print(f"\n{'=' * 90}\n단독 참조 (각 조건 행 집합에서)\n{'=' * 90}")
    for cn, ck, cm in CONDS:
        yy = y[cm]
        line = f"  [{cn}] n={int(cm.sum()):,}  "
        for nm, s in (("(e)튜닝본", se), ("(a)기본값", sa), ("CNN", CNN[ck])):
            line += f"{nm} " + "/".join(
                f"{recall_at(yy, s[cm], l):.6f}" for l in LIMS) + "  "
        print(line)
    print("  (각 칸은 @5%/@1%/@0.2%/@0.1% 순서)")

    print(f"\n{'=' * 90}\n차이와 쌍대 95% CI (component 단위 {a.n_boot}회, 시드 {SEED})"
          f"\n기준 = v2 튜닝본 (e) 단독\n{'=' * 90}")
    rows = []
    for cn, ck, cm in CONDS:
        yy, cc = y[cm], comp[cm]
        boot = ComponentBootstrap(cc, SEED)
        ref = se[cm]
        acc = {(k, l): [] for k in ("A", "B") for l in LIMS}
        for idx in boot.rowsets(a.n_boot):
            yb = yy[idx]
            if len(set(yb.tolist())) < 2:
                continue
            for l in LIMS:
                r0 = recall_at(yb, ref[idx], l)
                for k in ("A", "B"):
                    acc[(k, l)].append(
                        recall_at(yb, blends[(cn, k)][cm][idx], l) - r0)
        for k, lab in (("A", "결합(튜닝본+CNN) − 튜닝본 단독"),
                       ("B", "결합(기본값+CNN) − 튜닝본 단독")):
            for l in LIMS:
                d = (recall_at(yy, blends[(cn, k)][cm], l)
                     - recall_at(yy, ref, l))
                lo, hi = Q(acc[(k, l)])
                sig = ("유의(개선)" if lo > 0 else
                       "유의(악화)" if hi < 0 else "유의하지 않다")
                print(f"[{cn}] {lab} @FPR{l * 100:g}%: {d:+.6f}  "
                      f"CI [{lo:+.6f}, {hi:+.6f}]  {sig}")
                rows.append({"cond": cn, "cnn": ck, "blend": lab, "limit": l,
                             "delta": d, "lo": lo, "hi": hi, "sig": sig})
        print()

    p1 = os.path.join(a.out, "cnn_blend_tuned.csv")
    pd.DataFrame(rows).to_csv(p1, index=False)
    p2 = os.path.join(a.out, "cnn_blend_tuned.json")
    with open(p2, "w", encoding="utf-8") as f:
        json.dump({"scheme": "C_train_zscore", "n_boot": a.n_boot,
                   "boot_seed": SEED, "reference": "v2 튜닝본 (e) 단독",
                   "blends": {"A": "(e) 튜닝본 + CNN",
                              "B": "(a) 기본값 + CNN"},
                   "not_done": "세 입력 결합 ((a)+(e)+CNN) 은 하지 않았다",
                   "coefs_fold0": {f"{k[0]}|{k[1]}": v for k, v in coefs.items()},
                   "rows": rows, "dev_only": True,
                   "inputs": {q: sha(q) for q in
                              (a.hashes, a.cnn_global, a.cnn_foldvocab,
                               a.frozen_a, a.tuned_e)}},
                  f, ensure_ascii=False, indent=2, default=float)
    print("산출물 sha256")
    for q in (p1, p2):
        print(f"  {sha(q)}  {os.path.basename(q)}")
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
