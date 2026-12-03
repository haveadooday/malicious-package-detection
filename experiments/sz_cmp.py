#!/usr/bin/env python3
"""86 vs 88 (크기 신호 2개 추가) 쌍대 비교. dev OOF 만 쓴다. 결합 이득과 비교한다."""
import json
import numpy as np
import pandas as pd

LIMITS = [0.05, 0.01, 0.002, 0.001]
B, SEED = 1000, 42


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
        return np.nan
    return (rankdata_avg(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, s):
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    last = np.r_[ss[1:] != ss[:-1], True]       # 동점 그룹의 끝
    prec, rec = (tp / k)[last], (tp / max(1, y.sum()))[last]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def rec_at(y, s, lim):
    neg = np.sort(s[y == 0])[::-1]
    if len(neg) == 0:
        return np.nan
    k = int(np.floor(lim * len(neg)))
    thr = neg[k - 1] if k >= 1 else np.inf   # FPR <= lim 을 만족하는 최저 점수
    if k >= 1:
        while k < len(neg) and neg[k] == thr:
            k += 1
        if k / len(neg) > lim:
            hi = neg[neg > thr]
            thr = hi[-1] if len(hi) else np.inf
    return float((s[y == 1] >= thr).mean()) if np.isfinite(thr) else 0.0


def allm(y, s):
    d = {"auc": auc(y, s), "ap": ap(y, s)}
    for L in LIMITS:
        d[f"r{L}"] = rec_at(y, s, L)
    return d


A = pd.read_parquet("size_control_hg/size_control/dev_oof_cat86_subset.parquet")
Bf = pd.read_parquet("size_control_hg/size_control/dev_oof_cat88_size.parquet")
M = A.merge(Bf[["sha256", "score"]], on="sha256", suffixes=("_86", "_88"))
assert len(M) == len(A) == 113251, len(M)
assert (M.y_true.isin([0, 1])).all()
y = M.y_true.values.astype(int)
s86, s88 = M.score_86.values, M.score_88.values
print(f"{len(M):,}행 (악성 {int(y.sum()):,} / 정상 {int((1-y).sum()):,})")

m86, m88 = allm(y, s86), allm(y, s88)
names = ["auc", "ap"] + [f"r{L}" for L in LIMITS]
lab = {"auc": "AUC", "ap": "AP", "r0.05": "R@5.0%", "r0.01": "R@1.0%",
       "r0.002": "R@0.2%", "r0.001": "R@0.1%"}
print(f"\n{'':<10}{'86피처':>12}{'88피처':>12}{'차이':>12}")
for n in names:
    print(f"  {lab[n]:<8}{m86[n]:>12.6f}{m88[n]:>12.6f}{m88[n]-m86[n]:>+12.6f}")

# component 단위 쌍대 부트스트랩
fe = pd.read_parquet("dev_features.parquet", columns=["sha256", "component_id"])
M = M.merge(fe, on="sha256", how="left")
assert M.component_id.notna().all(), int(M.component_id.isna().sum())
comp = M.component_id.values
uc = np.unique(comp)
idx = {c: np.where(comp == c)[0] for c in uc}
rng = np.random.default_rng(SEED)
D = {n: [] for n in names}
for _ in range(B):
    pick = rng.choice(uc, len(uc), replace=True)
    ii = np.concatenate([idx[c] for c in pick])
    yy = y[ii]
    if yy.sum() == 0 or yy.sum() == len(yy):
        continue
    a_, b_ = allm(yy, s86[ii]), allm(yy, s88[ii])
    for n in names:
        D[n].append(b_[n] - a_[n])

print(f"\n-- 88 − 86 (component 단위 쌍대 95% CI, {B}회, 시드 {SEED}) --")
out = {"rows": int(len(M)), "m86": m86, "m88": m88, "B": B, "seed": SEED, "ci": {}}
for n in names:
    d = np.array(D[n])
    lo, hi = np.percentile(d, [2.5, 97.5])
    sig = "유의(개선)" if lo > 0 else ("유의(악화)" if hi < 0 else "유의하지 않음")
    print(f"  {lab[n]:<8}{m88[n]-m86[n]:>+10.6f}  CI [{lo:+.6f}, {hi:+.6f}]  {sig}")
    out["ci"][n] = {"delta": m88[n] - m86[n], "lo": float(lo), "hi": float(hi), "sig": sig}
json.dump(out, open("size_control_hg/size_cmp.json", "w"), ensure_ascii=False, indent=2)
print("\nsize_control_hg/size_cmp.json 저장. test 는 읽지 않았다.")
