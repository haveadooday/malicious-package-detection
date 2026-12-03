#!/usr/bin/env python3
"""결합기 입력 변환의 전도성(transductive) 영향 측정. **dev OOF 만. test 미사용.**

현재 결합기는 평가 폴드 **자신의** 점수 분포로 백분위 순위를 만든다
(`rankdata_avg(sc[m])/m.sum()`, m = 평가 폴드). 라벨은 안 쓰지만 행 i 의 입력이
같은 배치의 다른 행에 의존한다 => 운영(한 건씩 채점)에서 재현 불가.

네 가지 변환을 같은 메타러너·같은 폴드로 비교한다.
  A_transductive : 평가 폴드 안에서 순위 (현재 방식)
  B_train_ecdf   : **학습 폴드**의 경험분포에 매핑 (귀납적)
  C_train_zscore : 학습 폴드의 평균·표준편차로 표준화 (귀납적)
  D_raw          : 변환 없음 (귀납적)

추가로 A 를 배치 크기 1/10/100/1000 으로 쪼개 운영 상황을 재현한다.

  $ python blend_transduction.py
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

FPR = 0.05
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ecdf_map(ref, x):
    """ref 의 경험분포에서 x 의 백분위. 동점은 중간값(-0.5) 처리."""
    r = np.sort(ref)
    lo = np.searchsorted(r, x, side="left")
    hi = np.searchsorted(r, x, side="right")
    return (lo + hi) / 2.0 / max(1, r.size)


def build(scheme, sc, st, y, fold, rng=None, batch=None):
    """변환 + leave-one-fold-out 메타러너. 반환 (결합 점수, 계수)."""
    out = np.empty(len(y)); coefs = {}
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        if scheme == "A_transductive":
            # 학습: 각 학습 폴드 안에서 순위 / 평가: 평가 폴드(또는 배치) 안에서 순위
            F = np.empty((len(y), 2))
            for g in np.unique(fold[tr]):          # 학습 폴드들은 각자 안에서
                mg = fold == g
                n = int(mg.sum())
                F[mg, 0] = rankdata_avg(sc[mg]) / n
                F[mg, 1] = rankdata_avg(st[mg]) / n
            ei = np.flatnonzero(te)
            if batch is None:
                F[ei, 0] = rankdata_avg(sc[ei]) / ei.size
                F[ei, 1] = rankdata_avg(st[ei]) / ei.size
            else:
                perm = rng.permutation(ei.size)
                for s0 in range(0, ei.size, batch):
                    sl = ei[perm[s0:s0 + batch]]
                    n = sl.size
                    F[sl, 0] = rankdata_avg(sc[sl]) / n
                    F[sl, 1] = rankdata_avg(st[sl]) / n
            Ftr, Fte, ytr = F[tr], F[te], y[tr]
        else:
            if scheme == "B_train_ecdf":
                Ftr = np.column_stack([ecdf_map(sc[tr], sc[tr]),
                                       ecdf_map(st[tr], st[tr])])
                Fte = np.column_stack([ecdf_map(sc[tr], sc[te]),
                                       ecdf_map(st[tr], st[te])])
            elif scheme == "C_train_zscore":
                z = lambda ref, x: (x - ref.mean()) / max(1e-12, ref.std())
                Ftr = np.column_stack([z(sc[tr], sc[tr]), z(st[tr], st[tr])])
                Fte = np.column_stack([z(sc[tr], sc[te]), z(st[tr], st[te])])
            else:  # D_raw
                Ftr = np.column_stack([sc[tr], st[tr]])
                Fte = np.column_stack([sc[te], st[te]])
            ytr = y[tr]
        w = logit_fit(Ftr, ytr, 1.0)
        out[te] = logit_predict(Fte, w)
        coefs[int(f)] = [round(float(x), 4) for x in w]
    return out, coefs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--cnn", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cat", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="transduction")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("입력")
    for q in (a.hashes, a.cnn, a.cat):
        print(f"  {sha(q)}  {q}")

    H = pd.read_parquet(a.hashes)
    cnn = pd.read_parquet(a.cnn)[["sha256", "fold", "y_true", "score"]]
    cat = pd.read_parquet(a.cat)[["sha256", "score"]]
    # y_true·fold 가 양쪽에 있다. 해시표를 정본으로 쓰고 일치만 확인한다.
    chk = H[["sha256", "fold", "y_true"]].merge(
        cnn[["sha256", "fold", "y_true"]], on="sha256", suffixes=("", "_c"))
    if (chk["fold"].to_numpy() != chk["fold_c"].to_numpy()).any():
        sys.exit("fold 불일치")
    if (chk["y_true"].to_numpy() != chk["y_true_c"].to_numpy()).any():
        sys.exit("라벨 불일치")
    print(f"  해시표 vs CNN OOF: fold·라벨 {len(chk):,}행 전부 일치")
    j = H.merge(cnn[["sha256", "score"]].rename(columns={"score": "s_cnn"}),
                on="sha256")
    j = j.merge(cat.rename(columns={"score": "s_cat"}), on="sha256")
    if len(j) != len(H):
        sys.exit("조인 손실")
    y = j["y_true"].to_numpy().astype(int)
    fold = j["fold"].to_numpy()
    comp = pd.factorize(j["component_code"])[0]
    sc, st = j["s_cat"].to_numpy(), j["s_cnn"].to_numpy()
    print(f"dev {len(y):,}행 / 악성 {int((y == 1).sum()):,} / 성분 "
          f"{len(np.unique(comp)):,}")

    SCHEMES = ["A_transductive", "B_train_ecdf", "C_train_zscore", "D_raw"]
    conds = {"all": np.ones(len(j), bool),
             "first": ~j["dup_other_fold"].to_numpy()}
    rows = []
    blends = {s: build(s, sc, st, y, fold)[0] for s in SCHEMES}
    coefs = {s: build(s, sc, st, y, fold)[1] for s in SCHEMES}

    for cname, cm in conds.items():
        yy, cc = y[cm], comp[cm]
        boot = ComponentBootstrap(cc, a.seed)
        base = sc[cm]
        mb = all_metrics(yy, base, FPR)
        print(f"\n{'=' * 96}\n[{cname}] n={int(cm.sum()):,}   "
              f"catboost 단독: AUC {mb[0]:.6f} AP {mb[1]:.6f} "
              f"R@5% {mb[2]:.6f}\n{'=' * 96}")
        print(f"  {'변환':18}{'AUC':>10}{'AP':>10}{'R@5%':>10}"
              f"{'Δrec vs catboost':>18}{'쌍대 95% CI':>26}  판정")
        # 같은 재표본으로 전 변환 + 기준선 동시 평가
        acc = {s: [] for s in SCHEMES}
        for idx in boot.rowsets(a.n_boot):
            yb = yy[idx]
            if len(set(yb.tolist())) < 2:
                continue
            r0 = all_metrics(yb, base[idx], FPR)[2]
            for s in SCHEMES:
                acc[s].append(all_metrics(yb, blends[s][cm][idx], FPR)[2] - r0)
        for s in SCHEMES:
            m = all_metrics(yy, blends[s][cm], FPR)
            lo, hi = Q(acc[s])
            d = m[2] - mb[2]
            sig = "유의" if (lo > 0 or hi < 0) else "유의하지 않다"
            print(f"  {s:18}{m[0]:>10.6f}{m[1]:>10.6f}{m[2]:>10.6f}"
                  f"{d:>+18.6f}  [{lo:+.6f}, {hi:+.6f}]  {sig}")
            rows.append({"cond": cname, "scheme": s, "rows": int(cm.sum()),
                         "auc": m[0], "ap": m[1], "recall_fpr0.05": m[2],
                         "delta_recall_vs_catboost": d, "lo": lo, "hi": hi,
                         "significant": sig == "유의"})

    # ---- 운영 재현: A 를 배치 단위로 ----
    print(f"\n{'=' * 96}\n운영 재현: A_transductive 를 배치 크기별로"
          f"\n(운영에서는 한 건씩 채점한다 -> 배치 1)\n{'=' * 96}")
    rng = np.random.default_rng(a.seed)
    print(f"  {'배치':10}{'AUC':>11}{'AP':>11}{'R@5%':>11}  비고")
    for b in (1, 10, 100, 1000, None):
        bl, _ = build("A_transductive", sc, st, y, fold,
                      rng=np.random.default_rng(a.seed), batch=b)
        m = all_metrics(y, bl, FPR)
        tag = "폴드 전체" if b is None else f"{b}건"
        note = "" if b is None else ("← 운영 상황" if b == 1 else "")
        print(f"  {tag:10}{m[0]:>11.6f}{m[1]:>11.6f}{m[2]:>11.6f}  {note}")
        rows.append({"cond": "all", "scheme": f"A_batch{b or 'fold'}",
                     "rows": len(y), "auc": m[0], "ap": m[1],
                     "recall_fpr0.05": m[2]})

    print(f"\n메타러너 계수 (절편, catboost, cnn) — 변환별 fold 0")
    for s in SCHEMES:
        print(f"  {s:18}{coefs[s][0]}")

    df = pd.DataFrame(rows)
    p1 = os.path.join(a.out, "transduction.csv")
    df.to_csv(p1, index=False)
    p2 = os.path.join(a.out, "transduction.json")
    with open(p2, "w", encoding="utf-8") as f:
        json.dump({"n_boot": a.n_boot, "boot_seed": a.seed,
                   "schemes": SCHEMES, "coefs_fold0": {s: coefs[s][0] for s in SCHEMES},
                   "rows": rows, "dev_only": True,
                   "inputs": {q: sha(q) for q in (a.hashes, a.cnn, a.cat)}},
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
