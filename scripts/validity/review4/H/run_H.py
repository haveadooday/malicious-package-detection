# -*- coding: utf-8 -*-
"""[H] 생태계별 판정 기준을 Full 과 결합 모델에 적용 — ANNEX_H 대로.

기준은 개발 데이터에서만 산출한다. test 는 새로 채점하지 않는다.
결과를 보고 기준이나 모델을 바꾸지 않는다. 한 번만 한다.
"""
import hashlib
import io
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"C:\work\release_v2"
OUT = os.path.join(R, "review4", "H")
sys.path.insert(0, R)
os.chdir(R)
from blend_full_dev import blend_with_fallback  # noqa: E402
from ensemble_analysis import all_metrics  # noqa: E402

LIMS = [0.05, 0.01, 0.002, 0.001]
ECOS = ["gem", "npm", "pypi"]
Z = 1.959963985
# ANNEX_F §5 / FREEZE 전역 임계값
GLOBAL = {"Full": [0.1341301855, 0.5716714724, 0.9027026171, 0.9515769704],
          "Blend": [0.07933347026111208, 0.5105153547330731,
                    0.9440399075379472, 0.9755097640701852]}
# 검증 관문 (test/blend_final_dev.json)
GATE = {"auc": 0.9979258211043338, "ap": 0.9984676636436989,
        "thr": [0.07933347026111208, 0.5105153547330731,
                0.9440399075379472, 0.9755097640701852]}
TOL = 1e-9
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


def thr_at(y, s, lim):
    """FPR<=lim 을 만족하는 가장 낮은 점수. 없으면 +inf. (FREEZE 규칙)"""
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("inf")
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")   # score>=u 인 정상 행 수
    ok = np.flatnonzero(c <= lim * N)
    return float(u[ok[0]]) if ok.size else float("inf")


def apply_thr(y, s, thr):
    pos = int((y == 1).sum()); neg = int((y == 0).sum())
    tp = int(((s >= thr) & (y == 1)).sum()); fp = int(((s >= thr) & (y == 0)).sum())
    return {"n": int(y.size), "pos": pos, "neg": neg, "tp": tp, "fp": fp,
            "recall": tp / pos if pos else float("nan"),
            "fpr_actual": fp / neg if neg else float("nan")}


def wilson(x, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    d = 1.0 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / d
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (center - half, center + half)


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"annex_h_sha256": sha256_of(os.path.join(R, "review4", "ANNEX_H.md")),
           "inputs": {}, "gate": {}, "dev_thresholds": {}, "test": {}, "dev": {}}

    # ================= 개발 데이터 =================
    cat = pd.read_parquet("test_eval/dev_oof_a_default_86.parquet")
    assert len(cat) == 117241, len(cat)
    cnn = pd.read_parquet("cnn_980508/cnn1d.parquet", columns=["sha256", "score"]) \
        .rename(columns={"score": "s_cnn"})
    fa = pd.read_parquet("fold_assignment.parquet",
                         columns=["sha256", "split", "fold"])
    fa = fa[fa.split == "dev"][["sha256", "fold"]]
    eco = {}
    for f in ("final_malicious_all.parquet", "final_benign.parquet"):
        t = pq.read_table(f, columns=["sha256", "ecosystem"])
        eco.update(dict(zip(t.column("sha256").to_pylist(),
                            t.column("ecosystem").to_pylist())))
    d = cat.merge(cnn, on="sha256", how="left").merge(fa, on="sha256", how="left",
                                                      suffixes=("", "_fa"))
    assert len(d) == 117241
    d["eco"] = d.sha256.map(eco)
    assert d.eco.notna().all() and d.fold_fa.notna().all()
    for f in ("test_eval/dev_oof_a_default_86.parquet", "cnn_980508/cnn1d.parquet",
              "fold_assignment.parquet", "test/blend_final_dev.json"):
        rep["inputs"][f] = {"sha256": sha256_of(f), "bytes": os.path.getsize(f)}

    yd = d.y_true.to_numpy().astype(int)
    sc = d.score.to_numpy()
    has = d.s_cnn.notna().to_numpy()
    st = np.nan_to_num(d.s_cnn.to_numpy(), nan=0.0)
    fold = d.fold_fa.to_numpy().astype(int)
    print("dev %d행  CNN 점수 있는 행 %d (기대 113,251)" % (len(d), int(has.sum())))
    assert int(has.sum()) == 113251

    # ---- 결합 dev OOF 재구성 + 검증 관문 ----
    bl, c2, c1 = blend_with_fallback(sc, st, has, yd, fold)
    auc, ap, _ = all_metrics(yd, bl, 0.05)
    g = {"n": int(len(bl)), "auc": float(auc), "ap": float(ap),
         "auc_ref": GATE["auc"], "ap_ref": GATE["ap"],
         "auc_diff": float(auc - GATE["auc"]), "ap_diff": float(ap - GATE["ap"]),
         "thresholds": [], "fold0_coef_2input": c2, "fold0_coef_1input": c1}
    print("\n=== 검증 관문: 결합 dev OOF 재구성 ===")
    print("  n %d  AUC %.16f (기록 %.16f, 차이 %+.3e)" % (len(bl), auc, GATE["auc"],
                                                      auc - GATE["auc"]))
    print("  AP  %.16f (기록 %.16f, 차이 %+.3e)" % (ap, GATE["ap"], ap - GATE["ap"]))
    ok = abs(auc - GATE["auc"]) <= TOL and abs(ap - GATE["ap"]) <= TOL
    for lim, ref in zip(LIMS, GATE["thr"]):
        t = thr_at(yd, bl, lim)
        same = abs(t - ref) <= TOL
        ok &= bool(same)
        g["thresholds"].append({"limit": lim, "got": t, "ref": ref,
                                "diff": float(t - ref), "match": bool(same)})
        print("  전역 임계값 %5g%%  재구성 %.17f  기록 %.17f  차이 %+.3e  일치 %s"
              % (lim * 100, t, ref, t - ref, same))
    g["passed"] = bool(ok)
    rep["gate"] = g
    print("  관문: %s" % ("통과" if ok else "실패"))
    if not ok:
        io.open(os.path.join(OUT, "H_report.json"), "w", encoding="utf-8").write(
            json.dumps(rep, ensure_ascii=False, indent=2, default=float))
        sys.exit("검증 관문을 통과하지 못했다 — ANNEX_H §1 대로 중단한다")
    print("  폴드0 계수 2입력 %s / 1입력 %s" % (c2, c1))

    SD = {"Full": sc, "Blend": bl}

    # ---- 생태계별 기준 산출 (개발 데이터만) ----
    print("\n=== 생태계별 판정 기준 (개발 데이터에서만 산출) ===")
    print("%-6s %-6s %-6s %-22s %9s %9s %7s" %
          ("모델", "생태계", "상한", "임계값", "dev탐지율", "dev오탐률", "dev오탐"))
    TH = {}
    for mn, s in SD.items():
        TH[mn] = {}
        rep["dev_thresholds"][mn] = {}
        for e in ECOS:
            m = (d.eco == e).to_numpy()
            TH[mn][e] = []
            rep["dev_thresholds"][mn][e] = []
            for lim in LIMS:
                t = thr_at(yd[m], s[m], lim)
                r = apply_thr(yd[m], s[m], t)
                TH[mn][e].append(t)
                rep["dev_thresholds"][mn][e].append({"limit": lim, "threshold": t, **r})
                print("%-6s %-6s %-6s %-22s %9.6f %9.6f %7d"
                      % (mn, e, "%g%%" % (lim * 100), "%.17g" % t,
                         r["recall"], r["fpr_actual"], r["fp"]))

    # ---- dev: 생태계별 vs 전역 ----
    print("\n=== 개발 데이터 전체 — 생태계별 기준 vs 전역 기준 ===")
    print("%-6s %-6s %-10s %9s %9s %7s %12s" %
          ("모델", "상한", "기준방식", "탐지율", "오탐률", "오탐", "탐지율차이"))
    rep["dev"]["compare"] = []
    for mn, s in SD.items():
        for li, lim in enumerate(LIMS):
            per = np.empty(len(d))
            for e in ECOS:
                m = (d.eco == e).to_numpy()
                per[m] = TH[mn][e][li]
            flag_e = s >= per
            tp_e = int((flag_e & (yd == 1)).sum()); fp_e = int((flag_e & (yd == 0)).sum())
            pos = int((yd == 1).sum()); neg = int((yd == 0).sum())
            gthr = GLOBAL[mn][li]
            tp_g = int(((s >= gthr) & (yd == 1)).sum())
            fp_g = int(((s >= gthr) & (yd == 0)).sum())
            rec_e, rec_g = tp_e / pos, tp_g / pos
            row = {"model": mn, "limit": lim,
                   "per_eco": {"recall": rec_e, "fpr_actual": fp_e / neg,
                               "tp": tp_e, "fp": fp_e},
                   "global": {"threshold": gthr, "recall": rec_g,
                              "fpr_actual": fp_g / neg, "tp": tp_g, "fp": fp_g},
                   "recall_diff_per_minus_global": rec_e - rec_g}
            rep["dev"]["compare"].append(row)
            print("%-6s %-6s %-10s %9.6f %9.6f %7d %12s"
                  % (mn, "%g%%" % (lim * 100), "생태계별", rec_e, fp_e / neg, fp_e,
                     "%+.6f" % (rec_e - rec_g)))
            print("%-6s %-6s %-10s %9.6f %9.6f %7d %12s"
                  % ("", "", "전역", rec_g, fp_g / neg, fp_g, "—"))

    # ================= test =================
    pa = pd.read_parquet("test_result/pred_a_default_86.parquet")
    bcv = pd.read_parquet(os.path.join(R, "review4", "B", "blend_cv5_test.parquet"),
                          columns=["sha256", "s_blend5"])
    tok = pq.read_table("test/out_all/sequences_L2048_test.parquet",
                        columns=["sha256", "ecosystem"]).to_pandas()
    t = pa.rename(columns={"score": "s_full"}).merge(bcv, on="sha256").merge(
        tok, on="sha256")
    assert len(t) == 28994, len(t)
    for f in ("test_result/pred_a_default_86.parquet",
              os.path.join(R, "review4", "B", "blend_cv5_test.parquet"),
              "test/out_all/sequences_L2048_test.parquet"):
        rep["inputs"][f] = {"sha256": sha256_of(f), "bytes": os.path.getsize(f)}
    yt = t.y_true.to_numpy().astype(int)
    ST = {"Full": t.s_full.to_numpy(), "Blend": t.s_blend5.to_numpy()}
    print("\ntest %d행 (악성 %d / 정상 %d)"
          % (len(t), int((yt == 1).sum()), int((yt == 0).sum())))
    print("생태계별 행수:", {e: int((t.ecosystem == e).sum()) for e in ECOS})

    print("\n=== 표 1. test 생태계 × 모델 × 상한 (dev 기준 적용) ===")
    print("%-6s %-6s %-6s %-22s %9s %9s %6s  %s"
          % ("생태계", "모델", "상한", "임계값", "탐지율", "실제오탐률", "오탐",
             "Wilson 95% CI"))
    rep["test"]["per_eco"] = []
    for e in ECOS:
        m = (t.ecosystem == e).to_numpy()
        for mn in ("Full", "Blend"):
            for li, lim in enumerate(LIMS):
                th = TH[mn][e][li]
                r = apply_thr(yt[m], ST[mn][m], th)
                lo, hi = wilson(r["fp"], r["neg"])
                r.update({"ecosystem": e, "model": mn, "limit": lim,
                          "threshold": th, "wilson_lo": lo, "wilson_hi": hi})
                rep["test"]["per_eco"].append(r)
                print("%-6s %-6s %-6s %-22s %9.6f %9.6f %6d  [%.6f, %.6f]"
                      % (e, mn, "%g%%" % (lim * 100), "%.17g" % th,
                         r["recall"], r["fpr_actual"], r["fp"], lo, hi))

    print("\n=== 표 2. test 전체 — 생태계별 기준 vs 전역 기준 ===")
    print("%-6s %-6s %-10s %9s %9s %6s %12s  %s"
          % ("모델", "상한", "기준방식", "탐지율", "오탐률", "오탐", "탐지율차이",
             "Wilson 95% CI"))
    rep["test"]["compare"] = []
    for mn in ("Full", "Blend"):
        s = ST[mn]
        for li, lim in enumerate(LIMS):
            per = np.empty(len(t))
            for e in ECOS:
                m = (t.ecosystem == e).to_numpy()
                per[m] = TH[mn][e][li]
            fe = s >= per
            tp_e = int((fe & (yt == 1)).sum()); fp_e = int((fe & (yt == 0)).sum())
            pos = int((yt == 1).sum()); neg = int((yt == 0).sum())
            gthr = GLOBAL[mn][li]
            tp_g = int(((s >= gthr) & (yt == 1)).sum())
            fp_g = int(((s >= gthr) & (yt == 0)).sum())
            le, he = wilson(fp_e, neg); lg, hg = wilson(fp_g, neg)
            row = {"model": mn, "limit": lim,
                   "per_eco": {"recall": tp_e / pos, "fpr_actual": fp_e / neg,
                               "tp": tp_e, "fp": fp_e,
                               "wilson_lo": le, "wilson_hi": he},
                   "global": {"threshold": gthr, "recall": tp_g / pos,
                              "fpr_actual": fp_g / neg, "tp": tp_g, "fp": fp_g,
                              "wilson_lo": lg, "wilson_hi": hg},
                   "recall_diff_per_minus_global": tp_e / pos - tp_g / pos}
            rep["test"]["compare"].append(row)
            print("%-6s %-6s %-10s %9.6f %9.6f %6d %12s  [%.6f, %.6f]"
                  % (mn, "%g%%" % (lim * 100), "생태계별", tp_e / pos, fp_e / neg,
                     fp_e, "%+.6f" % (tp_e / pos - tp_g / pos), le, he))
            print("%-6s %-6s %-10s %9.6f %9.6f %6d %12s  [%.6f, %.6f]"
                  % ("", "", "전역", tp_g / pos, fp_g / neg, fp_g, "—", lg, hg))

    # ---- 표 4. (참고) Static-N (b) 기존 기준 ----
    eb = json.load(io.open("eco_thresholds/eco_thresholds_b.json", encoding="utf-8"))
    rep["static_n_b_reference"] = {
        "file": "eco_thresholds/eco_thresholds_b.json",
        "sha256": sha256_of("eco_thresholds/eco_thresholds_b.json"),
        "limits_in_file": eb["limits"],
        "note": ("상한 집합이 다르다 — 파일은 1%/0.5%/0.2%/0.1%, ANNEX_H 는 "
                 "5%/1%/0.2%/0.1%. 겹치는 1%/0.2%/0.1% 만 참고로 옮긴다. "
                 "다시 산출하지 않았다."),
        "eco_thresholds": {e: {k: v for k, v in eb["eco_thresholds"][e].items()
                               if k in ("fpr0.01", "fpr0.002", "fpr0.001")}
                           for e in ECOS},
        "global_thresholds": {k: v for k, v in eb["global_thresholds"].items()
                              if k in ("fpr0.01", "fpr0.002", "fpr0.001")}}
    print("\n=== 표 4. (참고) Static-N (b) 기존 생태계별 기준 — 겹치는 상한만 ===")
    for e in ECOS:
        print("  %-5s %s" % (e, rep["static_n_b_reference"]["eco_thresholds"][e]))
    print("  전역 %s" % rep["static_n_b_reference"]["global_thresholds"])

    # 저장
    op = os.path.join(OUT, "dev_oof_blend_reconstructed.parquet")
    pd.DataFrame({"sha256": d.sha256, "fold": fold, "y_true": yd.astype(np.int8),
                  "eco": d.eco, "s_full": sc, "s_blend": bl}).to_parquet(op, index=False)
    cp = os.path.join(OUT, "H_thresholds.csv")
    rows = []
    for mn in SD:
        for e in ECOS:
            for li, lim in enumerate(LIMS):
                rows.append({"model": mn, "ecosystem": e, "limit": lim,
                             "threshold": TH[mn][e][li],
                             "global_threshold": GLOBAL[mn][li]})
    pd.DataFrame(rows).to_csv(cp, index=False, encoding="utf-8")
    jp = os.path.join(OUT, "H_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False,
                                                        indent=2, default=float))
    for p in (op, cp, jp):
        print("\n저장 %s  %d B  sha256 %s" % (p, os.path.getsize(p), sha256_of(p)))


if __name__ == "__main__":
    main()
