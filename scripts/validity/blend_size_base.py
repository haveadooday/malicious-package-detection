#!/usr/bin/env python3
"""CNN 결합을 88피처(크기신호 포함) 와 86피처 재학습본 기준으로 각각 비교한다.
dev OOF 만. test 미사용.

두 차이의 차이가 "CNN 이득 중 크기 신호로 설명되는 몫" 이다.
  결합88 = 88피처 + CNN   vs  88피처 단독
  결합86 = 86피처 + CNN   vs  86피처 단독      (같은 113,251행)

조건 네 가지는 cnn_blend_vs_tuned.py 와 동일하다.
  $ python blend_size_base.py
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
LAB = {"auc": "AUC", "ap": "AP", "r0.05": "R@5%", "r0.01": "R@1%",
       "r0.002": "R@0.2%", "r0.001": "R@0.1%"}


def Q(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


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


def auc(y, s):
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata_avg(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(y, s):
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    last = np.r_[ss[1:] != ss[:-1], True]
    prec, rec = (tp / k)[last], (tp / max(1, y.sum()))[last]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def allm(y, s):
    d = {"auc": auc(y, s), "ap": ap(y, s)}
    for L in LIMS:
        d["r" + str(L)] = recall_at(y, s, L)
    return d


def blend_c(cols, y, fold):
    """C 방식: 학습 폴드 평균·표준편차로 표준화 + LOFO 메타러너."""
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
    p.add_argument("--oof86",
                   default="size_control_hg/size_control/dev_oof_cat86_subset.parquet")
    p.add_argument("--oof88",
                   default="size_control_hg/size_control/dev_oof_cat88_size.parquet")
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--cnn-global", default="cnn_980103/cnn1d.parquet")
    p.add_argument("--cnn-foldvocab", default="cnn_980508/cnn1d.parquet")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out", default="blend_size_base")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for q in (a.oof86, a.oof88, a.hashes, a.cnn_global, a.cnn_foldvocab):
        if not os.path.exists(q):
            sys.exit("없음: " + q)
        print("  " + sha(q) + "  " + q)

    b86 = pd.read_parquet(a.oof86)[["sha256", "fold", "y_true", "score"]]
    b88 = pd.read_parquet(a.oof88)[["sha256", "score"]]
    j = b86.rename(columns={"score": "s86"}).merge(
        b88.rename(columns={"score": "s88"}), on="sha256")
    for nm, q in (("s_g", a.cnn_global), ("s_f", a.cnn_foldvocab)):
        d = pd.read_parquet(q)
        sc = "score" if "score" in d.columns else [
            c for c in d.columns if c != "sha256"][0]
        j = j.merge(d[["sha256", sc]].rename(columns={sc: nm}), on="sha256")
    H = pd.read_parquet(a.hashes)
    j = j.merge(H[["sha256", "dup_other_fold"]], on="sha256", how="left")
    j["dup_other_fold"] = j["dup_other_fold"].fillna(False)
    fe = pd.read_parquet(a.features, columns=["sha256", "component_id"])
    j = j.merge(fe, on="sha256", how="left")
    if j["component_id"].isna().any():
        sys.exit("component_id 결측 %d" % int(j.component_id.isna().sum()))
    if len(j) != 113251:
        sys.exit("행수 %d != 113,251" % len(j))
    print("\n%,d행 (악성 %,d / 정상 %,d)".replace("%,d", "{:,}").format(
        len(j), int(j.y_true.sum()), int((1 - j.y_true).sum())))

    y = j["y_true"].to_numpy().astype(int)
    fold = j["fold"].to_numpy()
    S = {"86": j["s86"].to_numpy(), "88": j["s88"].to_numpy()}
    CNN = {"global": j["s_g"].to_numpy(), "foldvocab": j["s_f"].to_numpy()}
    first = ~j["dup_other_fold"].to_numpy()

    CONDS = [("원래", "global", np.ones(len(j), bool)),
             ("중복 제외", "global", first),
             ("폴드별 어휘", "foldvocab", np.ones(len(j), bool)),
             ("둘 다", "foldvocab", first)]

    blends, coefs = {}, {}
    for cn, ck, _ in CONDS:
        for base in ("86", "88"):
            b, c = blend_c([S[base], CNN[ck]], y, fold)
            blends[(cn, base)] = b
            coefs[(cn, base)] = c[0]

    comp_all = j["component_id"].to_numpy()
    names = ["auc", "ap"] + ["r" + str(L) for L in LIMS]
    rows = []

    print("\n" + "=" * 96)
    print("한 줄에 한 조건: [조건] 기준 @지표  단독 -> 결합  차이  CI[하한, 상한]")
    print("=" * 96)
    for cn, ck, cm in CONDS:
        # 조건 행으로 자른 뒤 그 부분집합의 component 로 부트스트랩한다
        yy = y[cm]
        boot = ComponentBootstrap(comp_all[cm], SEED)
        sets = list(boot.rowsets(a.n_boot))
        for base in ("86", "88"):
            ss = S[base][cm]
            sb = blends[(cn, base)][cm]
            m_solo = allm(yy, ss)
            m_bl = allm(yy, sb)
            D = {n: [] for n in names}
            for ii in sets:
                yb = yy[ii]
                if yb.sum() == 0 or yb.sum() == len(yb):
                    continue
                ms = allm(yb, ss[ii])
                mb = allm(yb, sb[ii])
                for n in names:
                    D[n].append(mb[n] - ms[n])
            print("\n  [{}] {}피처 기준  (n={:,})  결합계수 fold0 (절편, {}, cnn) = {}"
                  .format(cn, base, int(cm.sum()), base, coefs[(cn, base)]))
            for n in names:
                d = np.array(D[n])
                lo, hi = Q(d)
                sig = ("유의(개선)" if lo > 0
                       else ("유의(악화)" if hi < 0 else "유의하지 않음"))
                print("    [{}] {}피처+CNN @{:<7} {:.6f} -> {:.6f}  {:+.6f}  "
                      "CI[{:+.6f}, {:+.6f}]  {}".format(
                          cn, base, LAB[n], m_solo[n], m_bl[n],
                          m_bl[n] - m_solo[n], lo, hi, sig))
                rows.append({"조건": cn, "기준": base + "피처", "지표": LAB[n],
                             "n": int(cm.sum()), "단독": m_solo[n],
                             "결합": m_bl[n], "차이": m_bl[n] - m_solo[n],
                             "CI하한": lo, "CI상한": hi, "유의": sig})

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "blend_size_base.csv"), index=False,
             encoding="utf-8-sig")

    print("\n" + "=" * 96)
    print("크기 신호로 설명되는 몫 = 1 - (88기준 결합이득 / 86기준 결합이득)")
    print("=" * 96)
    shr = []
    for cn, _, _ in CONDS:
        for n in names:
            d86 = R[(R["조건"] == cn) & (R["기준"] == "86피처")
                    & (R["지표"] == LAB[n])]["차이"].iloc[0]
            d88 = R[(R["조건"] == cn) & (R["기준"] == "88피처")
                    & (R["지표"] == LAB[n])]["차이"].iloc[0]
            frac = (1 - d88 / d86) * 100 if abs(d86) > 1e-12 else float("nan")
            print("  [{}] @{:<7} 86기준 {:+.6f} / 88기준 {:+.6f} "
                  "-> 크기 신호 몫 {:5.1f}%".format(cn, LAB[n], d86, d88, frac))
            shr.append({"조건": cn, "지표": LAB[n], "d86": d86, "d88": d88,
                        "크기신호몫_pct": frac})
    pd.DataFrame(shr).to_csv(os.path.join(a.out, "size_share.csv"), index=False,
                             encoding="utf-8-sig")

    json.dump({"scheme": "C_train_zscore", "n_boot": a.n_boot, "seed": SEED,
               "rows": int(len(j)), "dev_only": True,
               "coefs_fold0": {k[0] + "|" + k[1] + "피처": v
                               for k, v in coefs.items()},
               "inputs": {q: sha(q) for q in (a.oof86, a.oof88, a.hashes,
                                              a.cnn_global, a.cnn_foldvocab)},
               "note": "88피처 = 86 + seq_len + oov_ratio. 두 기준 모두 같은 113,251행."},
              open(os.path.join(a.out, "blend_size_base.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\n산출물 sha256")
    for f in sorted(os.listdir(a.out)):
        print("  " + sha(os.path.join(a.out, f)) + "  " + f)
    print("\ntest 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
