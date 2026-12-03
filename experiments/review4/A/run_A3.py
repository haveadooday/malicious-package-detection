# -*- coding: utf-8 -*-
"""[A3] R2 분할에서 CatBoost + CNN 결합 — blend_c_final.py 의 Scheme C 와 같은 방법.

학습 폴드 평균·표준편차로 표준화, 평가 폴드를 뺀 메타러너, l2=1.0.
개발 데이터만. test 는 열지 않는다. 결과를 보고 설정을 바꾸지 않는다.
"""
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"C:\work\release_v2"
OUT = os.path.join(R, "review4", "A")
CNN = os.path.join(OUT, "neuron_out", "cnn1d.parquet")
sys.path.insert(0, R)
os.chdir(R)
from ensemble_analysis import (ComponentBootstrap, all_metrics, logit_fit,  # noqa: E402
                               logit_predict)

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
NB = 1000

# 기존 분할(동결)의 값 — 나란히 적는다. blend_c/blend_c.json, cnn=foldvocab, Scheme C
REF = {
    "all_113251": {
        "catboost": {"auc": 0.996241, "ap": 0.997134,
                     "r": [0.987248, 0.964374, 0.908125, 0.874699]},
        "cnn":      {"auc": 0.995920, "ap": 0.996846,
                     "r": [0.983639, 0.964752, 0.933835, 0.899189]},
        "blend":    {"auc": 0.998012, "ap": 0.998500,
                     "r": [0.993057, 0.983622, 0.959064, 0.946793]}},
    "first_seen_80961": {
        "catboost": {"auc": 0.993051, "ap": 0.990823,
                     "r": [0.976699, 0.937657, 0.849969, 0.807750]},
        "cnn":      {"auc": 0.991833, "ap": 0.988825,
                     "r": [0.966546, 0.928308, 0.873891, 0.833644]},
        "blend":    {"auc": 0.995989, "ap": 0.994715,
                     "r": [0.985793, 0.966984, 0.924254, 0.899310]}},
}
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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


def thr_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    ok = np.flatnonzero(c <= lim * N)
    if not ok.size:
        return float("nan"), float("nan"), 0
    t = float(u[ok[0]])
    fp = int(((s >= t) & (y == 0)).sum())
    return t, fp / max(1, N), fp


def blend_C(sc, st, y, fold):
    """blend_c_final.py 의 C_train_zscore 와 같은 계산."""
    out = np.empty(len(y)); coefs = {}; stats = {}
    for f in np.unique(fold):
        te = fold == f; tr = ~te
        z = lambda r, x: (x - r.mean()) / max(1e-12, r.std())
        Ftr = np.column_stack([z(sc[tr], sc[tr]), z(st[tr], st[tr])])
        Fte = np.column_stack([z(sc[tr], sc[te]), z(st[tr], st[te])])
        w = logit_fit(Ftr, y[tr], 1.0)
        out[te] = logit_predict(Fte, w)
        coefs[int(f)] = [float(x) for x in w]
        stats[int(f)] = {"cat_mean": float(sc[tr].mean()), "cat_std": float(sc[tr].std()),
                         "cnn_mean": float(st[tr].mean()), "cnn_std": float(st[tr].std())}
    return out, coefs, stats


def block(y, s):
    au, ap, _ = all_metrics(y, s, 0.05)
    o = {"n": int(y.size), "pos": int((y == 1).sum()), "auc": float(au), "ap": float(ap),
         "at": {}}
    for l in LIMS:
        t, fpr, fp = thr_at(y, s, l)
        o["at"]["%g" % l] = {"threshold": t, "recall": recall_at(y, s, l),
                             "fpr_actual": fpr, "fp": fp}
    return o


def main():
    if not os.path.exists(CNN):
        sys.exit("CNN OOF 가 없다: %s (뉴론 회수 뒤에 돌린다)" % CNN)
    rep = {"inputs": {}}

    cat = pd.read_parquet("regroup/oof_R2.parquet")        # sha256, fold, group, y_true, score
    cnn = pd.read_parquet(CNN)                             # sha256, fold, y_true, score, ...
    sp = pd.read_parquet("regroup/split_R2.parquet")
    eco = {}
    for f in ("final_malicious_all.parquet", "final_benign.parquet"):
        t = pq.read_table(f, columns=["sha256", "ecosystem"])
        eco.update(dict(zip(t.column("sha256").to_pylist(),
                            t.column("ecosystem").to_pylist())))
    for f in ("regroup/oof_R2.parquet", "regroup/split_R2.parquet", CNN):
        rep["inputs"][f] = {"sha256": sha256_of(f), "bytes": os.path.getsize(f)}

    print("CatBoost OOF %d행  CNN OOF %d행" % (len(cat), len(cnn)))
    j = cat.rename(columns={"score": "s_cat"}).merge(
        cnn[["sha256", "fold", "y_true", "score"]].rename(
            columns={"score": "s_cnn", "fold": "fold_cnn", "y_true": "y_cnn"}),
        on="sha256", how="inner")
    print("조인 %d행 (기대 113,251)" % len(j))
    assert len(j) == 113251, len(j)
    assert int((j.fold.to_numpy() != j.fold_cnn.to_numpy()).sum()) == 0, "폴드 불일치"
    assert int((j.y_true.to_numpy() != j.y_cnn.to_numpy()).sum()) == 0, "라벨 불일치"
    j["eco"] = j.sha256.map(eco)
    y = j.y_true.to_numpy().astype(int)
    fold = j.fold.to_numpy()
    g = j.group.to_numpy()
    sc, st = j.s_cat.to_numpy(), j.s_cnn.to_numpy()
    print("폴드별 행수 %s" % pd.Series(fold).value_counts().sort_index().to_dict())
    print("새 그룹 수(113,251행 안) %d  최대 %d"
          % (len(set(g.tolist())), int(pd.Series(g).value_counts().iloc[0])))

    bl, coefs, stats = blend_C(sc, st, y, fold)
    rep["blend"] = {"scheme": "C_train_zscore", "l2": 1.0,
                    "coefs_per_fold": coefs, "standardize_per_fold": stats}
    print("\n폴드별 결합 계수 (절편, catboost_z, cnn_z):")
    for f in sorted(coefs):
        print("  fold %d  %s" % (f, " ".join("%.6f" % x for x in coefs[f])))

    S = {"CatBoost": sc, "CNN": st, "Blend": bl}
    rep["all_113251"] = {}
    print("\n=== 토큰 입력이 있는 113,251행 ===")
    print("%-9s %9s %9s %9s %9s %9s %9s" % ("모델", "AUC", "AP", "R@5%", "R@1%", "R@0.2%", "R@0.1%"))
    for k, v in S.items():
        b = block(y, v)
        rep["all_113251"][k] = b
        print("%-9s %9.6f %9.6f %9.6f %9.6f %9.6f %9.6f"
              % (k, b["auc"], b["ap"], *[b["at"]["%g" % l]["recall"] for l in LIMS]))
    print("-- 기존 분할(동결) 값 --")
    for k, kk in (("CatBoost", "catboost"), ("CNN", "cnn"), ("Blend", "blend")):
        r = REF["all_113251"][kk]
        print("%-9s %9.6f %9.6f %s" % (k + "*", r["auc"], r["ap"],
              " ".join("%9.6f" % x for x in r["r"])))

    # 차이 + 쌍대 CI
    print("\n=== 차이와 쌍대 신뢰구간 (새 그룹 단위 부트스트랩 %d회, 시드 %d) ===" % (NB, SEED))
    boot = ComponentBootstrap(g, SEED)
    rowsets = list(boot.rowsets(NB))
    rep["deltas"] = {}
    for a, b in (("Blend", "CatBoost"), ("CNN", "CatBoost")):
        o = {}
        da = all_metrics(y, S[a], 0.05)[0] - all_metrics(y, S[b], 0.05)[0]
        ds, skip = [], 0
        for i in rowsets:
            yi = y[i]
            if len(set(yi.tolist())) < 2:
                skip += 1
                continue
            v = all_metrics(yi, S[a][i], 0.05)[0] - all_metrics(yi, S[b][i], 0.05)[0]
            if np.isfinite(v):
                ds.append(v)
        o["AUC"] = {"delta": float(da), "lo": float(np.percentile(ds, 2.5)),
                    "hi": float(np.percentile(ds, 97.5)), "n_boot_used": len(ds)}
        print("  %s - %s  AUC %+.6f  CI [%+.6f, %+.6f]  (%d/%d 재표집)"
              % (a, b, da, o["AUC"]["lo"], o["AUC"]["hi"], len(ds), NB))
        for l in LIMS:
            dr = recall_at(y, S[a], l) - recall_at(y, S[b], l)
            dd = []
            for i in rowsets:
                yi = y[i]
                if len(set(yi.tolist())) < 2:
                    continue
                v = recall_at(yi, S[a][i], l) - recall_at(yi, S[b][i], l)
                if np.isfinite(v):
                    dd.append(v)
            o["R@%g" % l] = {"delta": float(dr), "lo": float(np.percentile(dd, 2.5)),
                             "hi": float(np.percentile(dd, 97.5)), "n_boot_used": len(dd)}
            print("  %s - %s  R@%-5s %+.6f  CI [%+.6f, %+.6f]  (%d/%d)"
                  % (a, b, "%g%%" % (l * 100), dr, o["R@%g" % l]["lo"],
                     o["R@%g" % l]["hi"], len(dd), NB))
        rep["deltas"]["%s-%s" % (a, b)] = o

    # 폴드별
    print("\n=== 폴드별 (기준을 폴드 안에서 산출) ===")
    rep["by_fold"] = {}
    print("%-5s %7s %-9s %9s %9s %9s" % ("폴드", "n", "모델", "AUC", "R@0.2%", "실제오탐"))
    for f in sorted(set(fold.tolist())):
        m = fold == f
        rep["by_fold"][int(f)] = {"n": int(m.sum())}
        for k, v in S.items():
            b = block(y[m], v[m])
            rep["by_fold"][int(f)][k] = b
            print("%-5d %7d %-9s %9.6f %9.6f %9.6f"
                  % (f, int(m.sum()), k, b["auc"], b["at"]["0.002"]["recall"],
                     b["at"]["0.002"]["fpr_actual"]))

    # 생태계별 (참고)
    rep["by_eco"] = {}
    print("\n=== 생태계별 (참고) ===")
    for e in sorted(j.eco.dropna().unique()):
        m = (j.eco == e).to_numpy()
        rep["by_eco"][e] = {}
        row = []
        for k, v in S.items():
            b = block(y[m], v[m])
            rep["by_eco"][e][k] = b
            row.append("%s AUC %.6f R@5%% %.6f" % (k, b["auc"], b["at"]["0.05"]["recall"]))
        print("  %-5s n=%6d  %s" % (e, int(m.sum()), " | ".join(row)))

    rep["note_first_seen"] = (
        "R2 분할에서는 '같은 토큰열이 다른 폴드에 없는 행'(first-seen) 이 토큰 보유 "
        "113,251행 전부다(교차 폴드 중복 0건). 따라서 기존 분할의 first-seen 80,961행과 "
        "같은 종류의 양이 아니다. 기존 값은 참고로만 적는다.")
    rep["ref_frozen_split"] = REF
    print("\n%s" % rep["note_first_seen"])
    print("-- 기존 분할 first-seen 80,961행 (참고) --")
    for k, kk in (("CatBoost", "catboost"), ("CNN", "cnn"), ("Blend", "blend")):
        r = REF["first_seen_80961"][kk]
        print("  %-9s AUC %.6f  AP %.6f  R %s"
              % (k, r["auc"], r["ap"], " ".join("%.6f" % x for x in r["r"])))

    op = os.path.join(OUT, "blend_R2.parquet")
    pd.DataFrame({"sha256": j.sha256, "fold": fold, "group": g,
                  "y_true": y.astype(np.int8), "s_catboost": sc, "s_cnn": st,
                  "s_blend": bl}).to_parquet(op, index=False)
    jp = os.path.join(OUT, "A_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False,
                                                        indent=2, default=float))
    print("\n저장 %s  %d B  sha256 %s" % (op, os.path.getsize(op), sha256_of(op)))
    print("저장 %s  %d B  sha256 %s" % (jp, os.path.getsize(jp), sha256_of(jp)))


if __name__ == "__main__":
    main()
