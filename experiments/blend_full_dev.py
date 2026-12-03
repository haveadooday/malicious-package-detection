#!/usr/bin/env python3
"""결측 대체 포함 **dev 전체 117,241행** 기준 결합 평가. **test 미사용.**

결측 규칙 (제안 A)
  토큰 입력이 없는 3,990행은 **CatBoost 점수만 입력으로 받는 1입력 메타러너**로
  점수를 낸다. 2입력 메타러너와 같은 C 방식(학습 폴드 평균·표준편차 표준화),
  같은 leave-one-fold-out 폴드 구조를 쓴다.
  두 메타러너 모두 로지스틱 회귀이므로 출력이 **같은 로그오즈 척도**다 —
  그래서 두 집합의 점수를 바로 합쳐 정렬할 수 있다.
  1입력 메타러너는 폴드 k 를 뺀 **모든 학습 행**(결측·비결측 전부)으로 적합한다.

"중복 제외" 계열 조건의 결측 행 처리 규칙
  결측 행은 토큰열이 없으므로 **폴드 간 토큰열 중복이 정의되지 않는다.**
  기본 규칙: **first-seen 으로 보아 포함한다.** 근거는 두 가지다.
    (1) 토큰이 없으므로 토큰 경로로 암기될 수 없다. CNN 은 이 행을 본 적이 없다.
    (2) 제외하면 "중복"과 "입력 결측"이라는 서로 다른 두 사유가 한 조건에 섞인다.
  단서: 이 행들이 **정적 피처 수준**에서 중복일 수는 있다. 여기서 "first-seen"은
  **토큰열 기준**이라는 뜻이다. 민감도로 '결측 행 제외' 변형도 함께 낸다.

  $ python blend_full_dev.py
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_analysis import (ComponentBootstrap, all_metrics, logit_fit,
                               logit_predict, rankdata_avg)

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def auc_ap(y, s):
    """순위 기반 AUC + 계단형 AP. 동점 순위는 numpy 로 벡터화한다
    (파이썬 루프를 쓰면 부트스트랩에서 수십억 반복이 된다)."""
    y = np.asarray(y); s = np.asarray(s, float)
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan"), float("nan")
    r = rankdata_avg(s)                       # 벡터화 (ensemble_analysis)
    a = float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    o = np.argsort(-s, kind="mergesort")
    yd, sd = y[o], s[o]
    tp = np.cumsum(yd); fp = np.cumsum(1 - yd)
    last = np.r_[sd[1:] != sd[:-1], True]
    prec = tp / np.maximum(1, tp + fp); rec = tp / n1
    ap = float(np.sum(np.diff(np.r_[0.0, rec[last]]) * prec[last]))
    return a, ap


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s); c = N - np.searchsorted(neg, u, "left")
    k = np.flatnonzero(c <= lim * N)
    if not k.size:
        return float("nan")
    return float(((s >= float(u[k[0]])) & (y == 1)).sum() / max(1, (y == 1).sum()))


def blend_with_fallback(sc, st, has, y, fold):
    """has=True 행은 2입력(CatBoost+CNN), has=False 행은 1입력(CatBoost) 메타러너.
    둘 다 C 방식 + LOFO. 반환 (점수, 2입력 계수 fold0, 1입력 계수 fold0)."""
    out = np.empty(len(y)); c2 = c1 = None
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        # 2입력: 학습은 '학습 폴드 ∩ CNN 있는 행'
        tr2 = tr & has; te2 = te & has
        if tr2.sum() and te2.sum():
            M = np.column_stack([sc, st])
            mu, sd = M[tr2].mean(axis=0), M[tr2].std(axis=0)
            sd = np.where(sd < 1e-12, 1.0, sd)
            w = logit_fit((M[tr2] - mu) / sd, y[tr2], 1.0)
            out[te2] = logit_predict((M[te2] - mu) / sd, w)
            if c2 is None:
                c2 = [round(float(x), 4) for x in w]
        # 1입력: 학습은 '학습 폴드 전체' (결측·비결측 모두)
        te1 = te & ~has
        if te1.sum():
            M1 = sc.reshape(-1, 1)
            mu, sd = M1[tr].mean(axis=0), M1[tr].std(axis=0)
            sd = np.where(sd < 1e-12, 1.0, sd)
            w1 = logit_fit((M1[tr] - mu) / sd, y[tr], 1.0)
            out[te1] = logit_predict((M1[te1] - mu) / sd, w1)
            if c1 is None:
                c1 = [round(float(x), 4) for x in w1]
    return out, c2, c1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--cnn-global", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cnn-foldvocab", default="cnn_980508/cnn1d.parquet")
    p.add_argument("--cat", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out", default="blend_full_dev")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("입력")
    for q in (a.hashes, a.cnn_global, a.cnn_foldvocab, a.cat):
        print(f"  {sha(q)}  {q}")

    cat = pd.read_parquet(a.cat)
    if len(cat) != 117241:
        sys.exit(f"CatBoost OOF {len(cat)} != 117,241")
    y = cat["y_true"].to_numpy().astype(int)
    fold = cat["fold"].to_numpy()
    sc = cat["score"].to_numpy()
    fa = pd.read_parquet(a.folds, columns=["sha256", "component_id", "split"])
    if set(fa[fa["sha256"].isin(cat["sha256"])]["split"].unique()) != {"dev"}:
        sys.exit("dev 아님")
    comp = pd.factorize(cat[["sha256"]].merge(fa, on="sha256",
                                              how="left")["component_id"])[0]
    H = pd.read_parquet(a.hashes)[["sha256", "dup_other_fold"]]
    idx = pd.Series(np.arange(len(cat)), index=cat["sha256"])
    pos = idx.reindex(H["sha256"]).to_numpy()
    has = np.zeros(len(cat), bool); has[pos] = True
    dupf = np.zeros(len(cat), bool); dupf[pos] = H["dup_other_fold"].to_numpy()
    print(f"\ndev {len(y):,}행 / 악성 {int((y == 1).sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")
    print(f"  CNN 점수 있는 행 {int(has.sum()):,} / 없는 행 {int((~has).sum()):,} "
          f"(결측 중 악성 {int((y[~has] == 1).sum()):,} / "
          f"정상 {int((y[~has] == 0).sum()):,})")

    CNN = {}
    for k, q in (("global", a.cnn_global), ("foldvocab", a.cnn_foldvocab)):
        d = pd.read_parquet(q)[["sha256", "score"]]
        v = np.zeros(len(cat))
        v[idx.reindex(d["sha256"]).to_numpy()] = d["score"].to_numpy()
        CNN[k] = v

    # 조건: (이름, CNN키, 평가 마스크)
    #   "둘 다" 의 결측 행은 기본 규칙대로 first-seen 포함
    first_incl = ~dupf                     # 결측 행은 dupf=False -> 포함
    first_excl = (~dupf) & has             # 민감도: 결측 행 제외
    CONDS = [("원래 (전체 117,241)", "global", np.ones(len(cat), bool)),
             ("폴드별 어휘 (전체 117,241)", "foldvocab", np.ones(len(cat), bool)),
             ("둘 다 (결측=first-seen 포함)", "foldvocab", first_incl),
             ("둘 다 (민감도: 결측 제외)", "foldvocab", first_excl),
             ("중복 제외 (결측=first-seen 포함)", "global", first_incl),
             ("중복 제외 (민감도: 결측 제외)", "global", first_excl)]

    rows = []
    for cn, ck, cm in CONDS:
        bl, c2, c1 = blend_with_fallback(sc, CNN[ck], has, y, fold)
        yy, cc = y[cm], comp[cm]
        boot = ComponentBootstrap(cc, SEED)
        ba, bp = auc_ap(yy, sc[cm]); la, lp = auc_ap(yy, bl[cm])
        print(f"\n{'=' * 92}\n[{cn}]  n={int(cm.sum()):,}  CNN={ck}"
              f"\n{'=' * 92}")
        print(f"  2입력 계수 fold0 (절편, catboost, cnn): {c2}")
        print(f"  1입력 계수 fold0 (절편, catboost)     : {c1}")
        print(f"  {'':14}{'AUC':>11}{'AP':>11}"
              + "".join(f"{'R@' + str(l * 100) + '%':>11}" for l in LIMS))
        for nm, s_, (aa, pp) in (("catboost 단독", sc[cm], (ba, bp)),
                                 ("결합(대체포함)", bl[cm], (la, lp))):
            print(f"  {nm:14}{aa:>11.6f}{pp:>11.6f}"
                  + "".join(f"{recall_at(yy, s_, l):>11.6f}" for l in LIMS))
        # 쌍대 CI
        acc = {"auc": [], "ap": [], **{f"r{l:g}": [] for l in LIMS}}
        for ix in boot.rowsets(a.n_boot):
            yb = yy[ix]
            if len(set(yb.tolist())) < 2:
                continue
            a1, p1 = auc_ap(yb, sc[cm][ix]); a2, p2 = auc_ap(yb, bl[cm][ix])
            acc["auc"].append(a2 - a1); acc["ap"].append(p2 - p1)
            for l in LIMS:
                acc[f"r{l:g}"].append(recall_at(yb, bl[cm][ix], l)
                                      - recall_at(yb, sc[cm][ix], l))
        print(f"  -- 결합 − catboost 단독 (쌍대 95% CI) --")
        for key, lab, d in (("auc", "AUC", la - ba), ("ap", "AP", lp - bp),
                            *[(f"r{l:g}", f"R@{l * 100:g}%",
                               recall_at(yy, bl[cm], l) - recall_at(yy, sc[cm], l))
                              for l in LIMS]):
            lo, hi = Q(acc[key])
            sig = ("유의(개선)" if lo > 0 else
                   "유의(악화)" if hi < 0 else "유의하지 않다")
            print(f"     {lab:7} {d:+.6f}  CI [{lo:+.6f}, {hi:+.6f}]  {sig}")
            rows.append({"cond": cn, "cnn": ck, "rows": int(cm.sum()),
                         "metric": lab, "delta": d, "lo": lo, "hi": hi,
                         "sig": sig})

    p1_ = os.path.join(a.out, "blend_full_dev.csv")
    pd.DataFrame(rows).to_csv(p1_, index=False)
    p2_ = os.path.join(a.out, "blend_full_dev.json")
    with open(p2_, "w", encoding="utf-8") as f:
        json.dump({"scheme": "C_train_zscore", "n_boot": a.n_boot,
                   "boot_seed": SEED,
                   "missing_rule": ("제안 A: 토큰 입력 없는 3,990행은 CatBoost "
                                    "점수만 받는 1입력 메타러너(같은 C 방식·같은 "
                                    "LOFO)로 점수. 두 메타러너 모두 로지스틱 "
                                    "회귀라 출력이 같은 로그오즈 척도다."),
                   "first_seen_rule": ("결측 행은 토큰열이 없어 폴드 간 중복이 "
                                       "정의되지 않으므로 first-seen 으로 보아 "
                                       "포함한다. 민감도로 제외 변형도 냈다."),
                   "rows": rows, "dev_only": True,
                   "inputs": {q: sha(q) for q in
                              (a.hashes, a.cnn_global, a.cnn_foldvocab, a.cat)}},
                  f, ensure_ascii=False, indent=2, default=float)
    print(f"\n산출물 sha256")
    for q in (p1_, p2_):
        print(f"  {sha(q)}  {os.path.basename(q)}")
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
