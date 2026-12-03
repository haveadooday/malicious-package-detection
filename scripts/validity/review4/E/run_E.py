# -*- coding: utf-8 -*-
"""[E] Table 5 의 모델 간 차이에 신뢰구간 — ANNEX_G §2 대로.

기존 test 점수만 읽는다. 새로 채점하지 않는다. 모델을 적재하지 않는다.
비교: Full−Static, Full−Static-N, Tuned−Full.
쌍대 부트스트랩: component_id 묶음, 1,000회, 시드 42. 같은 재표집 집합을 두 모델에 쓴다.
"""
import csv
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"C:\work\release_v2"
OUT = os.path.join(R, "review4", "E")
sys.path.insert(0, R)
os.chdir(R)
from ensemble_analysis import ComponentBootstrap, all_metrics  # noqa: E402

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
NB = 1000
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 논문 표기 -> (FREEZE ID, 점수 파일, 개발 데이터에서 정한 고정 임계값 5/1/0.2/0.1%)
MODELS = {
    "Full":     ("(a) a_default_86", "test_result/pred_a_default_86.parquet",
                 [0.1341301855, 0.5716714724, 0.9027026171, 0.9515769704]),
    "Static-N": ("(b) b_static_name_37", "test_result/pred_b_static_name_37.parquet",
                 [0.2398054848, 0.6926987028, 0.9266847744, 0.9652409205]),
    "Static":   ("(c) c_static_name_old_37", "test_result/pred_c_static_name_old_37.parquet",
                 [0.2448666295, 0.6945545515, 0.9313465724, 0.9619192397]),
    "Full-N":   ("(d) d_full_name_new_86", "test_result/pred_d_full_name_new_86.parquet",
                 [0.1256190595, 0.5627233904, 0.9103167219, 0.9565308208]),
    "Tuned":    ("(e) e_tuned_86", "test_result_e/pred_e_tuned_86.parquet",
                 [0.0209372703, 0.4171589168, 0.9455487581, 0.9824005799]),
}
PAIRS = [("Full", "Static"), ("Full", "Static-N"), ("Tuned", "Full")]


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def recall_at(y, s, lim):
    """그 집합 안에서 오탐률 <= lim 을 만족하는 임계값에서의 탐지율."""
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


def at_fixed(y, s, thr):
    pos = int((y == 1).sum()); neg = int((y == 0).sum())
    tp = int(((s >= thr) & (y == 1)).sum()); fp = int(((s >= thr) & (y == 0)).sum())
    return {"recall": tp / max(1, pos), "fpr_actual": fp / max(1, neg),
            "tp": tp, "fp": fp}


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"inputs": {}, "models": {}, "note": {}, "sets": {}, "fixed": [],
           "same_fpr": [], "diff": []}

    # ---------- 점수 (정렬해 행을 맞춘다) ----------
    S, base = {}, None
    for nm, (fid, path, thrs) in MODELS.items():
        d = pd.read_parquet(path)
        assert sorted(d.columns) == ["score", "sha256", "y_true"], (nm, list(d.columns))
        assert len(d) == 28994, (nm, len(d))
        d = d.sort_values("sha256").reset_index(drop=True)
        if base is None:
            base = d[["sha256", "y_true"]].copy()
        else:
            assert (d.sha256.to_numpy() == base.sha256.to_numpy()).all(), nm
            assert (d.y_true.to_numpy() == base.y_true.to_numpy()).all(), nm
        S[nm] = d.score.to_numpy()
        rep["inputs"][path] = {"sha256": sha256_of(path), "bytes": os.path.getsize(path)}
        rep["models"][nm] = {"freeze_id": fid, "file": path, "fixed_thresholds": thrs}
        print("%-9s %-26s %s" % (nm, fid, os.path.basename(path)))

    y = base.y_true.to_numpy().astype(int)
    sha = base.sha256.to_numpy()
    print("\ntest %d행 (악성 %d / 정상 %d)"
          % (len(y), int((y == 1).sum()), int((y == 0).sum())))

    # ---------- 집합 (3차 열람과 같은 정의) ----------
    tok = pq.read_table("test/out_all/sequences_L2048_test.parquet",
                        columns=["sha256", "ecosystem", "has_tokens"]).to_pandas()
    fs = pq.read_table("test/firstseen/test_token_hashes_v2.parquet",
                       columns=["sha256", "seq_hash"]).to_pandas()
    cmp_set = pd.read_parquet("test/firstseen/dev_compare_set.parquet",
                              columns=["seq_hash"])
    rule = {r[0] for r in csv.reader(
        io.open("test/rule_cnn_excluded_datadog_pypi.csv", encoding="utf-8"))
        if r and r[0] != "dataset_sha256"}
    fa = pd.read_parquet("fold_assignment.parquet",
                         columns=["sha256", "split", "component_id"])
    fa = fa[fa.split == "test"][["sha256", "component_id"]]

    m = pd.DataFrame({"sha256": sha}).merge(tok, on="sha256", how="left") \
        .merge(fs, on="sha256", how="left").merge(fa, on="sha256", how="left")
    assert len(m) == 28994 and m.component_id.notna().all() and m.has_tokens.notna().all()
    use_nn = (m.has_tokens.to_numpy().astype(bool) & ~m.sha256.isin(rule).to_numpy())
    seen = m.seq_hash.isin(set(cmp_set.seq_hash)).to_numpy()
    first_seen = use_nn & ~seen
    comp = m.component_id.to_numpy()
    eco = m.ecosystem.to_numpy()
    print("신경망 사용 행 %d  first-seen %d" % (use_nn.sum(), first_seen.sum()))

    SETS = [("test 전체", np.ones(len(y), bool)),
            ("first-seen test", first_seen)]
    for nm, msk in SETS:
        rep["sets"][nm] = {"n": int(msk.sum()), "pos": int((y[msk] == 1).sum()),
                           "neg": int((y[msk] == 0).sum())}
    rep["note"]["sets"] = ("주 집합은 test 전체 28,994. 보조는 first-seen test "
                           "(3차 열람과 같은 정의: 토큰 있고 DataDog PyPI 규칙 대상이 아니며 "
                           "개발 비교집합에 같은 토큰열이 없는 행). E 의 다섯 모델은 모두 "
                           "표 형식 모델이라 '신경망 사용 행' 제한을 두지 않는다.")
    rep["note"]["naming"] = (
        "논문 표기와 FREEZE ID: Full=(a) a_default_86, Static-N=(b) b_static_name_37, "
        "Static=(c) c_static_name_old_37, Full-N=(d) d_full_name_new_86, "
        "Tuned=(e) e_tuned_86. ANNEX_F §5 는 (b) 를 'Static' 이라고 적고 있어 어긋난다 — "
        "고치지 않고 두 표기를 함께 적는다.")

    # ---------- (가) 고정 임계값 ----------
    print("\n" + "=" * 78)
    print("(가) 고정 임계값 — 개발 데이터에서 정한 값")
    print("=" * 78)
    for sname, msk in SETS:
        yy = y[msk]
        print("\n--- %s  n=%d (악성 %d / 정상 %d) ---"
              % (sname, msk.sum(), int((yy == 1).sum()), int((yy == 0).sum())))
        for nm in MODELS:
            ss = S[nm][msk]
            auc, ap, _ = all_metrics(yy, ss, 0.05)
            print("  %-9s %-26s AUC %.6f  AP %.6f"
                  % (nm, MODELS[nm][0], auc, ap))
            rep["fixed"].append({"set": sname, "model": nm,
                                 "freeze_id": MODELS[nm][0], "auc": float(auc),
                                 "ap": float(ap)})
            for lim, thr in zip(LIMS, MODELS[nm][2]):
                r = at_fixed(yy, ss, thr)
                print("    FPR<=%-6s 임계값 %-14s 탐지율 %.6f  실제오탐률 %.6f  오탐 %d  탐지 %d"
                      % ("%g%%" % (lim * 100), "%.10f" % thr, r["recall"],
                         r["fpr_actual"], r["fp"], r["tp"]))
                rep["fixed"].append({"set": sname, "model": nm,
                                     "freeze_id": MODELS[nm][0], "limit": lim,
                                     "threshold": thr, **r})

    # ---------- (나) 같은 오탐률 ----------
    print("\n" + "=" * 78)
    print("(나) 같은 오탐률에서의 탐지율")
    print("=" * 78)
    for sname, msk in SETS:
        yy = y[msk]
        print("\n--- %s ---" % sname)
        for nm in MODELS:
            ss = S[nm][msk]
            rs = [recall_at(yy, ss, l) for l in LIMS]
            print("  %-9s %s" % (nm, " ".join("R@%-6s %.6f" % ("%g%%" % (l * 100), r)
                                              for l, r in zip(LIMS, rs))))
            rep["same_fpr"].append({"set": sname, "model": nm,
                                    "freeze_id": MODELS[nm][0],
                                    **{"r%g" % l: float(r) for l, r in zip(LIMS, rs)}})

    # ---------- 차이와 쌍대 CI ----------
    print("\n" + "=" * 78)
    print("차이와 쌍대 신뢰구간 (component_id 묶음 부트스트랩 %d회, 시드 %d)" % (NB, SEED))
    print("=" * 78)
    for sname, msk in SETS:
        yy = y[msk]
        cm = comp[msk]
        boot = ComponentBootstrap(cm, SEED)
        rowsets = list(boot.rowsets(NB))
        print("\n--- %s  n=%d  (재표집 %d개) ---" % (sname, msk.sum(), len(rowsets)))
        Sm = {nm: S[nm][msk] for nm in MODELS}
        for a, b in PAIRS:
            # AUC 차이
            da = all_metrics(yy, Sm[a], 0.05)[0] - all_metrics(yy, Sm[b], 0.05)[0]
            ds, skip = [], 0
            for i in rowsets:
                yi = yy[i]
                if len(set(yi.tolist())) < 2:
                    skip += 1
                    continue
                v = (all_metrics(yi, Sm[a][i], 0.05)[0]
                     - all_metrics(yi, Sm[b][i], 0.05)[0])
                if np.isfinite(v):
                    ds.append(v)
                else:
                    skip += 1
            lo, hi = ci(ds)
            print("  %-8s − %-8s  AUC         차이 %+.6f  CI [%+.6f, %+.6f]  (쓴 재표집 %d, 제외 %d)"
                  % (a, b, da, lo, hi, len(ds), skip))
            rep["diff"].append({"set": sname, "pair": "%s-%s" % (a, b),
                                "pair_freeze": "%s - %s" % (MODELS[a][0], MODELS[b][0]),
                                "kind": "AUC", "metric": "AUC", "delta": float(da),
                                "lo": lo, "hi": hi, "n_used": len(ds), "n_skipped": skip})
            # 고정 임계값 탐지율 차이
            for li, lim in enumerate(LIMS):
                ta, tb = MODELS[a][2][li], MODELS[b][2][li]
                ra, rb = at_fixed(yy, Sm[a], ta), at_fixed(yy, Sm[b], tb)
                dr = ra["recall"] - rb["recall"]
                dd, sk = [], 0
                for i in rowsets:
                    yi = yy[i]
                    if (yi == 1).sum() == 0:
                        sk += 1
                        continue
                    va = ((Sm[a][i] >= ta) & (yi == 1)).sum() / (yi == 1).sum()
                    vb = ((Sm[b][i] >= tb) & (yi == 1)).sum() / (yi == 1).sum()
                    dd.append(va - vb)
                lo, hi = ci(dd)
                print("  %-8s − %-8s  고정 R@%-6s 차이 %+.6f  CI [%+.6f, %+.6f]  "
                      "실제오탐 %.6f vs %.6f  (쓴 재표집 %d, 제외 %d)"
                      % (a, b, "%g%%" % (lim * 100), dr, lo, hi,
                         ra["fpr_actual"], rb["fpr_actual"], len(dd), sk))
                rep["diff"].append({
                    "set": sname, "pair": "%s-%s" % (a, b),
                    "pair_freeze": "%s - %s" % (MODELS[a][0], MODELS[b][0]),
                    "kind": "fixed_threshold", "metric": "R@%g%%" % (lim * 100),
                    "limit": lim, "threshold_a": ta, "threshold_b": tb,
                    "delta": float(dr), "lo": lo, "hi": hi,
                    "fpr_actual_a": ra["fpr_actual"], "fpr_actual_b": rb["fpr_actual"],
                    "n_used": len(dd), "n_skipped": sk})
            # 같은 오탐률 탐지율 차이
            for lim in LIMS:
                dr = recall_at(yy, Sm[a], lim) - recall_at(yy, Sm[b], lim)
                dd, sk = [], 0
                for i in rowsets:
                    yi = yy[i]
                    if len(set(yi.tolist())) < 2:
                        sk += 1
                        continue
                    v = recall_at(yi, Sm[a][i], lim) - recall_at(yi, Sm[b][i], lim)
                    if np.isfinite(v):
                        dd.append(v)
                    else:
                        sk += 1
                lo, hi = ci(dd)
                print("  %-8s − %-8s  같은오탐 R@%-6s 차이 %+.6f  CI [%+.6f, %+.6f]  "
                      "(쓴 재표집 %d, 제외 %d)"
                      % (a, b, "%g%%" % (lim * 100), dr, lo, hi, len(dd), sk))
                rep["diff"].append({
                    "set": sname, "pair": "%s-%s" % (a, b),
                    "pair_freeze": "%s - %s" % (MODELS[a][0], MODELS[b][0]),
                    "kind": "same_fpr", "metric": "R@%g%%" % (lim * 100), "limit": lim,
                    "delta": float(dr), "lo": lo, "hi": hi,
                    "n_used": len(dd), "n_skipped": sk})

    # 생태계별 참고 (차이 없이 값만)
    rep["by_eco"] = []
    for e in sorted(pd.unique(eco[pd.notna(eco)])):
        msk = (eco == e)
        yy = y[msk]
        for nm in MODELS:
            auc, ap, _ = all_metrics(yy, S[nm][msk], 0.05)
            rep["by_eco"].append({"ecosystem": e, "model": nm,
                                  "freeze_id": MODELS[nm][0], "n": int(msk.sum()),
                                  "pos": int((yy == 1).sum()), "auc": float(auc),
                                  "ap": float(ap)})

    jp = os.path.join(OUT, "E_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False,
                                                        indent=2, default=float))
    print("\n저장 %s  %d B  sha256 %s" % (jp, os.path.getsize(jp), sha256_of(jp)))
    print("비교 줄 수 %d (기대 3쌍 x 9양 x 2집합 = 54)"
          % len([r for r in rep["diff"]]))


if __name__ == "__main__":
    main()
