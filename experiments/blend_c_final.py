#!/usr/bin/env python3
"""결합기를 C(학습 폴드 평균·표준편차 표준화)로 확정하고 네 조건 표를 다시 낸다.
**dev OOF 만. test 미사용.**

선택 근거 (수치 때문이 아니다):
  평가 폴드의 분포를 쓰지 않는 방식이어야 하고, 학습 폴드 통계로 표준화하는 것이
  로지스틱 회귀 입력의 표준 처리이기 때문이다. A/B/D 는 민감도 분석으로 병기한다.

  A_transductive : 평가 폴드 안에서 백분위 순위  (전도적 — 운영 재현 불가)
  B_train_ecdf   : 학습 폴드 경험분포에 매핑
  C_train_zscore : 학습 폴드 평균·표준편차로 표준화   <= 확정
  D_raw          : 변환 없음

조건 네 가지
  원래        : CNN 980103 (전역 어휘),  전체 행
  중복 제외    : CNN 980103,            폴드 간 완전일치 제외
  폴드별 어휘  : CNN 980508 (폴드별 어휘), 전체 행
  둘 다       : CNN 980508,            완전일치 제외

  $ python blend_c_final.py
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
SCHEMES = ["A_transductive", "B_train_ecdf", "C_train_zscore", "D_raw"]
Q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ecdf_map(ref, x):
    r = np.sort(ref)
    return (np.searchsorted(r, x, "left") +
            np.searchsorted(r, x, "right")) / 2.0 / max(1, r.size)


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    ok = np.flatnonzero(c <= lim * N)
    if not ok.size:
        return float("nan")
    t = u[ok[0]]
    return float(((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()))


def blend(scheme, sc, st, y, fold):
    out = np.empty(len(y)); coefs = {}
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        if scheme == "A_transductive":
            F = np.empty((len(y), 2))
            for g in np.unique(fold):
                mg = fold == g; n = int(mg.sum())
                F[mg, 0] = rankdata_avg(sc[mg]) / n
                F[mg, 1] = rankdata_avg(st[mg]) / n
            Ftr, Fte = F[tr], F[te]
        elif scheme == "B_train_ecdf":
            Ftr = np.column_stack([ecdf_map(sc[tr], sc[tr]), ecdf_map(st[tr], st[tr])])
            Fte = np.column_stack([ecdf_map(sc[tr], sc[te]), ecdf_map(st[tr], st[te])])
        elif scheme == "C_train_zscore":
            z = lambda r, x: (x - r.mean()) / max(1e-12, r.std())
            Ftr = np.column_stack([z(sc[tr], sc[tr]), z(st[tr], st[tr])])
            Fte = np.column_stack([z(sc[tr], sc[te]), z(st[tr], st[te])])
        else:
            Ftr = np.column_stack([sc[tr], st[tr]])
            Fte = np.column_stack([sc[te], st[te]])
        w = logit_fit(Ftr, y[tr], 1.0)
        out[te] = logit_predict(Fte, w)
        coefs[int(f)] = [round(float(x), 4) for x in w]
    return out, coefs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--cnn-global", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cnn-foldvocab", default="cnn_980508/cnn1d.parquet")
    p.add_argument("--cat", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="blend_c")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("입력")
    for q in (a.hashes, a.cnn_global, a.cnn_foldvocab, a.cat):
        print(f"  {sha(q)}  {q}")

    H = pd.read_parquet(a.hashes)
    cat = pd.read_parquet(a.cat)[["sha256", "score"]].rename(
        columns={"score": "s_cat"})
    cg = pd.read_parquet(a.cnn_global)[["sha256", "score"]].rename(
        columns={"score": "s_g"})
    cf = pd.read_parquet(a.cnn_foldvocab)[["sha256", "score"]].rename(
        columns={"score": "s_f"})
    j = H.merge(cat, on="sha256").merge(cg, on="sha256").merge(cf, on="sha256")
    if len(j) != len(H):
        sys.exit("조인 손실")
    y = j["y_true"].to_numpy().astype(int)
    fold = j["fold"].to_numpy()
    comp = pd.factorize(j["component_code"])[0]
    sc = j["s_cat"].to_numpy()
    CNN = {"global": j["s_g"].to_numpy(), "foldvocab": j["s_f"].to_numpy()}
    first = ~j["dup_other_fold"].to_numpy()
    print(f"dev {len(y):,}행 / 악성 {int((y == 1).sum()):,}")

    # ---------- 1. 불일치 재현: 부분집합에서 재적합 vs 전체 적합 ----------
    print(f"\n{'=' * 98}\n1. 이전 보고(+0.008911) 와 이번(+0.009605) 차이의 원인"
          f"\n{'=' * 98}")
    st0 = CNN["global"]
    boot_f = ComponentBootstrap(comp[first], a.seed)
    # (i) 부분집합 재적합
    bi, _ = blend("A_transductive", sc[first], st0[first], y[first], fold[first])
    # (ii) 전체 적합 -> 부분집합 평가
    ball, _ = blend("A_transductive", sc, st0, y, fold)
    bii = ball[first]
    r0 = recall_at(y[first], sc[first], 0.05)
    for tag, b in (("(i) 부분집합에서 결합기 재적합", bi),
                   ("(ii) 전체로 적합 후 부분집합만 평가", bii)):
        d = recall_at(y[first], b, 0.05) - r0
        ds = []
        for idx in boot_f.rowsets(a.n_boot):
            yb = y[first][idx]
            if len(set(yb.tolist())) < 2:
                continue
            ds.append(recall_at(yb, b[idx], 0.05)
                      - recall_at(yb, sc[first][idx], 0.05))
        lo, hi = Q(ds)
        print(f"  {tag:46} Δrec {d:+.6f}  CI [{lo:+.6f}, {hi:+.6f}]")
    print("  => 두 값이 각각 이전/이번 보고와 일치하면 원인이 확정된다")

    # ---------- 2. C 로 네 조건 표 ----------
    CONDS = [("원래", "global", np.ones(len(y), bool)),
             ("중복 제외", "global", first),
             ("폴드별 어휘", "foldvocab", np.ones(len(y), bool)),
             ("둘 다", "foldvocab", first)]
    rows, comp_rows = [], []
    for cname, ck, cm in CONDS:
        st = CNN[ck]
        yy, cc = y[cm], comp[cm]
        boot = ComponentBootstrap(cc, a.seed)
        bl = {s: blend(s, sc, st, y, fold)[0] for s in SCHEMES}
        co = blend("C_train_zscore", sc, st, y, fold)[1]
        print(f"\n{'=' * 98}\n[{cname}]  CNN={ck}  n={int(cm.sum()):,} "
              f"(악성 {int((yy == 1).sum()):,} / 정상 {int((yy == 0).sum()):,})"
              f"\n{'=' * 98}")
        print(f"  {'모델':22}{'AUC':>10}{'AP':>10}"
              + "".join(f"{'R@' + str(l * 100) + '%':>10}" for l in LIMS))
        series = {"catboost_a": sc[cm], "cnn1d": st[cm],
                  "blend_C": bl["C_train_zscore"][cm]}
        for nm, s in series.items():
            m = all_metrics(yy, s, 0.05)
            recs = [recall_at(yy, s, l) for l in LIMS]
            print(f"  {nm:22}{m[0]:>10.6f}{m[1]:>10.6f}"
                  + "".join(f"{r:>10.6f}" for r in recs))
            rows.append({"cond": cname, "cnn": ck, "model": nm,
                         "rows": int(cm.sum()), "auc": m[0], "ap": m[1],
                         **{f"recall_fpr{l:g}": r for l, r in zip(LIMS, recs)}})
        # 쌍대 CI: blend(각 변환) - catboost, cnn - catboost
        acc = {s: [] for s in SCHEMES}; acc["cnn1d"] = []
        for idx in boot.rowsets(a.n_boot):
            yb = yy[idx]
            if len(set(yb.tolist())) < 2:
                continue
            r0 = recall_at(yb, sc[cm][idx], 0.05)
            acc["cnn1d"].append(recall_at(yb, st[cm][idx], 0.05) - r0)
            for s in SCHEMES:
                acc[s].append(recall_at(yb, bl[s][cm][idx], 0.05) - r0)
        print(f"\n  {'비교 (R@5%)':22}{'Δ':>12}{'쌍대 95% CI':>26}  판정")
        base_r = recall_at(yy, sc[cm], 0.05)
        for key, label in [("cnn1d", "CNN 단독 − catboost")] + \
                          [(s, f"결합 {s} − catboost") for s in SCHEMES]:
            s_ = st[cm] if key == "cnn1d" else bl[key][cm]
            d = recall_at(yy, s_, 0.05) - base_r
            lo, hi = Q(acc[key])
            sig = "유의" if (lo > 0 or hi < 0) else "유의하지 않다"
            mark = "  <= 확정" if key == "C_train_zscore" else ""
            print(f"  {label:22}{d:>+12.6f}  [{lo:+.6f}, {hi:+.6f}]  {sig}{mark}")
            rows.append({"cond": cname, "cnn": ck, "model": f"delta_{key}",
                         "rows": int(cm.sum()), "delta_recall_fpr0.05": d,
                         "lo": lo, "hi": hi, "significant": sig == "유의"})
        print(f"  C 계수 fold0 (절편, catboost, cnn): {co[0]}")

        # 보완성: catboost 가 놓친 악성 중 CNN 이 잡은 건수
        print(f"\n  {'상한':8}{'catboost 놓친 악성':>18}{'CNN 이 잡음':>12}"
              f"{'비율':>8}{'추가 오탐':>10}")
        for l in LIMS:
            def thr(s):
                neg = np.sort(s[yy == 0]); N = neg.size
                u = np.unique(s); c = N - np.searchsorted(neg, u, "left")
                k = np.flatnonzero(c <= l * N)
                return u[k[0]] if k.size else np.inf
            ta, tt = thr(sc[cm]), thr(st[cm])
            aa, at = sc[cm] >= ta, st[cm] >= tt
            miss = (yy == 1) & ~aa
            caught = int((miss & at).sum())
            addfp = int(((yy == 0) & ~aa & at).sum())
            print(f"  {l * 100:>6.1f}%{int(miss.sum()):>18,}{caught:>12,}"
                  f"{caught / max(1, miss.sum()) * 100:>7.1f}%{addfp:>10,}")
            comp_rows.append({"cond": cname, "cnn": ck, "limit": l,
                              "cat_missed": int(miss.sum()),
                              "cnn_caught": caught, "added_fp": addfp})

    df = pd.DataFrame(rows); cf2 = pd.DataFrame(comp_rows)
    p1 = os.path.join(a.out, "blend_c_metrics.csv")
    p2 = os.path.join(a.out, "complementarity_4cond.csv")
    df.to_csv(p1, index=False); cf2.to_csv(p2, index=False)
    p3 = os.path.join(a.out, "blend_c.json")
    with open(p3, "w", encoding="utf-8") as f:
        json.dump({"chosen_scheme": "C_train_zscore",
                   "rationale": ("평가 폴드의 분포를 쓰지 않는 방식이어야 하고, "
                                 "학습 폴드 통계로 표준화하는 것이 로지스틱 회귀 "
                                 "입력의 표준 처리이기 때문이다. 수치가 가장 높아서 "
                                 "고른 것이 아니다. A/B/D 는 민감도 분석으로 병기한다."),
                   "schemes": SCHEMES, "n_boot": a.n_boot, "boot_seed": a.seed,
                   "metrics": rows, "complementarity": comp_rows,
                   "dev_only": True,
                   "inputs": {q: sha(q) for q in
                              (a.hashes, a.cnn_global, a.cnn_foldvocab, a.cat)}},
                  f, ensure_ascii=False, indent=2, default=float)
    print(f"\n산출물 sha256")
    sums = []
    for q in (p1, p2, p3):
        h = sha(q); print(f"  {h}  {os.path.basename(q)}")
        sums.append(f"{h}  {os.path.basename(q)}")
    with open(os.path.join(a.out, "SHA256SUMS"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(sums) + "\n")
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
