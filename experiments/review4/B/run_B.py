# -*- coding: utf-8 -*-
"""[B] 교차검증 CNN 5개 평균 점수로 ANNEX_G §1.6 의 표를 낸다.

결합 계수·표준화 통계·임계값은 ANNEX_F 의 고정값을 그대로 쓴다. 다시 맞추지 않는다.
온도 조정 등 보정을 하지 않는다. 한 번만 계산한다.
read3.py 와 같은 집합 정의·같은 부트스트랩 규격을 쓴다.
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
OUT = os.path.join(R, "review4", "B")
CV5 = os.path.join(OUT, "neuron_out", "test_scores_cv5.parquet")
sys.path.insert(0, R)
os.chdir(R)
from ensemble_analysis import ComponentBootstrap, all_metrics  # noqa: E402

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42
NB = 1000

# ---- ANNEX_F §4 고정값 (read3.py 와 같다) ----
MU2 = np.array([0.50502339978591493, 1.7382833747455597])
SD2 = np.array([0.4799238767978255, 14.030876302283776])
W2 = np.array([1.932836672975808, 2.7455840023603, 5.2786127101307887])
MU1, SD1 = 0.5144641893690175, 0.47968440707125831
W1 = np.array([0.85214547599630419, 4.6730159845746497])
# ---- ANNEX_F §5 고정 임계값 ----
TH = {"Full": [0.1341301855, 0.5716714724, 0.9027026171, 0.9515769704],
      "CNN": [-3.7460997104644775, -0.37095093727111816, 2.7113595008850098,
              4.4193525314331055],
      "Blend": [0.07933347026111208, 0.51051535473307308, 0.9440399075379472,
                0.97550976407018519]}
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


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


def at_fixed(y, s, thr):
    pos = int((y == 1).sum()); neg = int((y == 0).sum())
    tp = int(((s >= thr) & (y == 1)).sum()); fp = int(((s >= thr) & (y == 0)).sum())
    return {"recall": tp / max(1, pos), "fpr_actual": fp / max(1, neg),
            "tp": tp, "fp": fp}


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    if not os.path.exists(CV5):
        sys.exit("CV5 점수가 없다: %s (뉴론 회수 뒤에 돌린다)" % CV5)
    os.makedirs(OUT, exist_ok=True)
    rep = {"inputs": {}, "note": {}}

    # ---------- 입력 (read3.py 와 같은 파일) ----------
    pa = pq.read_table("test_result/pred_a_default_86.parquet").to_pandas()
    cv5 = pd.read_parquet(CV5).rename(columns={"score": "s_cnn5"})
    assert list(cv5.columns) == ["sha256", "s_cnn5"], list(cv5.columns)
    cnn1 = pq.read_table("test/cnn_final/test_scores.parquet").to_pandas().rename(
        columns={"score": "s_cnn1"})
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

    d = pa[["sha256", "y_true", "score"]].rename(columns={"score": "s_full"})
    d = (d.merge(cv5, on="sha256").merge(cnn1, on="sha256").merge(tok, on="sha256")
           .merge(fs, on="sha256")
           .merge(fa[fa.split == "test"][["sha256", "component_id"]], on="sha256"))
    assert len(d) == 28994, len(d)
    for f in (CV5, "test_result/pred_a_default_86.parquet",
              "test/cnn_final/test_scores.parquet"):
        rep["inputs"][f] = {"sha256": sha256_of(f), "bytes": os.path.getsize(f)}

    d["in_rule"] = d.sha256.isin(rule)
    d["use_nn"] = d.has_tokens & ~d.in_rule
    d["first_seen"] = d.use_nn & ~d.seq_hash.isin(set(cmp_set.seq_hash))
    y = d.y_true.to_numpy().astype(int)
    print("test %d행  악성 %d  정상 %d | 신경망 사용 행 %d  first-seen %d"
          % (len(d), int((y == 1).sum()), int((y == 0).sum()),
             int(d.use_nn.sum()), int(d.first_seen.sum())))

    # ---------- 1. 점수 분포 (라벨 미사용 진단) ----------
    QS = [1, 5, 25, 50, 75, 95, 99]
    s5 = d.s_cnn5.to_numpy(); s1 = d.s_cnn1.to_numpy()
    oof = pd.read_parquet("cnn_980508/cnn1d.parquet", columns=["score"]).score.to_numpy()
    rep["dist"] = {}
    for nm, v in (("B: 5개 평균 (test)", s5), ("3차 열람: 최종모델 1개 (test)", s1),
                  ("개발 데이터 OOF (980508 폴드 모델)", oof)):
        rep["dist"][nm] = {"n": int(v.size), "mean": float(v.mean()),
                           "std": float(v.std(ddof=0)),
                           "min": float(v.min()), "max": float(v.max()),
                           "quantiles": {str(q): float(np.percentile(v, q)) for q in QS}}
    rep["dist"]["ANNEX_F §4 기준값"] = {"mean": 1.7382833747455597,
                                      "std": 14.030876302283776}
    print("\n=== 1. CNN 점수 분포 (라벨 미사용) ===")
    print("%-34s %10s %10s %s" % ("", "평균", "표준편차", " ".join("%9s" % ("%d%%" % q) for q in QS)))
    for nm in ("B: 5개 평균 (test)", "3차 열람: 최종모델 1개 (test)",
               "개발 데이터 OOF (980508 폴드 모델)"):
        o = rep["dist"][nm]
        print("%-34s %10.6f %10.6f %s"
              % (nm, o["mean"], o["std"],
                 " ".join("%9.4f" % o["quantiles"][str(q)] for q in QS)))
    print("%-34s %10.6f %10.6f  (ANNEX_F §4 표준화 통계)"
          % ("기준값", 1.7382833747455597, 14.030876302283776))
    pr = float(np.corrcoef(s5, s1)[0, 1])
    from scipy.stats import spearmanr
    sp = float(spearmanr(s5, s1).statistic)
    rep["dist"]["cv5_vs_single"] = {"pearson": pr, "spearman": sp,
                                    "max_abs_diff": float(np.abs(s5 - s1).max()),
                                    "mean_abs_diff": float(np.abs(s5 - s1).mean())}
    print("5개 평균 vs 최종모델 1개: 피어슨 %.6f  스피어만 %.6f  최대차 %.4f  평균차 %.4f"
          % (pr, sp, np.abs(s5 - s1).max(), np.abs(s5 - s1).mean()))

    # ---------- 2. 결합 (ANNEX_F 고정값) ----------
    cat = d.s_full.to_numpy()
    m2 = d.use_nn.to_numpy()
    Z = (np.column_stack([cat, s5]) - MU2) / SD2
    blend = np.empty(len(d))
    blend[m2] = sigmoid(W2[0] + Z[m2, 0] * W2[1] + Z[m2, 1] * W2[2])
    z1 = (cat - MU1) / SD1
    blend[~m2] = sigmoid(W1[0] + z1[~m2] * W1[1])
    d["s_blend5"] = blend
    print("\n결합: 2입력 %d행 / 1입력 %d행 (ANNEX_F §4 고정 계수, 재적합 없음)"
          % (int(m2.sum()), int((~m2).sum())))

    SETS = [("test 전체", np.ones(len(d), bool), ["Blend", "Full"]),
            ("신경망 사용 행", d.use_nn.to_numpy(), ["Blend", "CNN", "Full"]),
            ("first-seen test", d.first_seen.to_numpy(), ["Blend", "CNN", "Full"])]
    SC = {"Blend": blend, "CNN": s5, "Full": cat}

    # 3차 열람 값 (나란히 적기)
    r3 = json.load(io.open("test/read3_results.json", encoding="utf-8"))
    r3f = {(x["set"], x["model"], x.get("limit")): x for x in r3["fixed"]}
    r3s = {(x["set"], x["pair"], x["metric"]): x for x in r3["same_fpr"]}

    # ---------- 3. 고정 임계값 ----------
    print("\n=== 2. 고정 임계값 (ANNEX_F §5, 재산출 없음) ===")
    rep["fixed"] = []
    for sname, mask, mlist in SETS:
        yy = y[mask]
        print("\n--- %s  n=%d (악성 %d / 정상 %d) ---"
              % (sname, mask.sum(), int((yy == 1).sum()), int((yy == 0).sum())))
        for mn in mlist:
            if mn == "Full":
                continue
            ss = SC[mn][mask]
            auc, ap, _ = all_metrics(yy, ss, 0.05)
            print("  %-6s AUC %.6f  AP %.6f" % (mn, auc, ap))
            rep["fixed"].append({"set": sname, "model": mn, "auc": float(auc),
                                 "ap": float(ap)})
            for lim, thr in zip(LIMS, TH[mn]):
                r = at_fixed(yy, ss, thr)
                old = r3f.get((sname, mn, lim))
                extra = ("   3차: 탐지율 %.6f 오탐률 %.6f 오탐 %d"
                         % (old["recall"], old["fpr"], old["fp"])) if old else ""
                print("    FPR<=%-6s 탐지율 %.6f  실제오탐률 %.6f  오탐 %d%s"
                      % ("%g%%" % (lim * 100), r["recall"], r["fpr_actual"],
                         r["fp"], extra))
                rep["fixed"].append({"set": sname, "model": mn, "limit": lim,
                                     "threshold": thr, **r,
                                     "read3": {k: old[k] for k in
                                               ("recall", "fpr", "fp", "tp")} if old else None})
    # 생태계별 (test 전체)
    rep["by_eco"] = []
    print("\n--- 생태계별 (test 전체, 고정 임계값) ---")
    for e in sorted(d.ecosystem.dropna().unique()):
        mk = (d.ecosystem == e).to_numpy()
        yy = y[mk]
        for mn in ("Blend", "CNN"):
            ss = SC[mn][mk]
            auc = all_metrics(yy, ss, 0.05)[0]
            row = {"ecosystem": e, "model": mn, "n": int(mk.sum()),
                   "pos": int((yy == 1).sum()), "auc": float(auc), "at": {}}
            cells = []
            for lim, thr in zip(LIMS, TH[mn]):
                r = at_fixed(yy, ss, thr)
                row["at"]["%g" % lim] = r
                cells.append("R@%g%% %.6f(오탐률 %.6f, %d건)"
                             % (lim * 100, r["recall"], r["fpr_actual"], r["fp"]))
            rep["by_eco"].append(row)
            print("  %-5s %-6s n=%6d AUC %.6f  %s" % (e, mn, mk.sum(), auc,
                                                      " ".join(cells[:2])))

    # ---------- 4. 같은 오탐률 + 쌍대 CI ----------
    print("\n=== 3. 같은 오탐률에서의 비교 ===")
    rep["same_fpr"] = []
    PAIRS = [("Blend", "Full"), ("CNN", "Full")]
    for sname, mask, mlist in SETS[1:]:
        yy = y[mask]
        comp = d.component_id.to_numpy()[mask]
        boot = ComponentBootstrap(comp, SEED)
        rowsets = list(boot.rowsets(NB))
        print("\n--- %s  n=%d ---" % (sname, mask.sum()))
        Sm = {mn: SC[mn][mask] for mn in SC}
        for mn in mlist:
            print("  %-6s AUC %.6f" % (mn, all_metrics(yy, Sm[mn], 0.05)[0]), end="")
            for lim in LIMS:
                print("  R@%g%% %.6f" % (lim * 100, recall_at(yy, Sm[mn], lim)), end="")
            print()
        for a, b in PAIRS:
            da = all_metrics(yy, Sm[a], 0.05)[0] - all_metrics(yy, Sm[b], 0.05)[0]
            ds, sk = [], 0
            for i in rowsets:
                yi = yy[i]
                if len(set(yi.tolist())) < 2:
                    sk += 1
                    continue
                v = (all_metrics(yi, Sm[a][i], 0.05)[0]
                     - all_metrics(yi, Sm[b][i], 0.05)[0])
                ds.append(v) if np.isfinite(v) else None
            lo, hi = ci(ds)
            old = r3s.get((sname, "%s-%s" % (a, b), "AUC"))
            ex = ("   3차: %+.6f [%+.6f, %+.6f]" % (old["delta"], old["lo"], old["hi"])
                  ) if old else ""
            print("  %s − %s  AUC    차이 %+.6f  CI [%+.6f, %+.6f]%s"
                  % (a, b, da, lo, hi, ex))
            rep["same_fpr"].append({"set": sname, "pair": "%s-%s" % (a, b),
                                    "metric": "AUC", "delta": float(da),
                                    "lo": lo, "hi": hi, "n_used": len(ds),
                                    "n_skipped": sk,
                                    "read3": {k: old[k] for k in ("delta", "lo", "hi")}
                                    if old else None})
            for lim in LIMS:
                dr = recall_at(yy, Sm[a], lim) - recall_at(yy, Sm[b], lim)
                dd, sk2 = [], 0
                for i in rowsets:
                    yi = yy[i]
                    if len(set(yi.tolist())) < 2:
                        sk2 += 1
                        continue
                    v = recall_at(yi, Sm[a][i], lim) - recall_at(yi, Sm[b][i], lim)
                    if np.isfinite(v):
                        dd.append(v)
                    else:
                        sk2 += 1
                lo, hi = ci(dd)
                mkey = "R@%g%%" % (lim * 100)
                old = r3s.get((sname, "%s-%s" % (a, b), mkey))
                ex = ("   3차: %+.6f [%+.6f, %+.6f]"
                      % (old["delta"], old["lo"], old["hi"])) if old else ""
                print("  %s − %s  %-7s 차이 %+.6f  CI [%+.6f, %+.6f]%s"
                      % (a, b, mkey, dr, lo, hi, ex))
                rep["same_fpr"].append({"set": sname, "pair": "%s-%s" % (a, b),
                                        "metric": mkey, "delta": float(dr),
                                        "lo": lo, "hi": hi, "n_used": len(dd),
                                        "n_skipped": sk2,
                                        "read3": {k: old[k] for k in ("delta", "lo", "hi")}
                                        if old else None})

    op = os.path.join(OUT, "blend_cv5_test.parquet")
    pd.DataFrame({"sha256": d.sha256, "s_cnn5": s5, "s_blend5": blend}).to_parquet(
        op, index=False)
    jp = os.path.join(OUT, "B_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False,
                                                        indent=2, default=float))
    print("\n저장 %s  %d B  sha256 %s" % (op, os.path.getsize(op), sha256_of(op)))
    print("저장 %s  %d B  sha256 %s" % (jp, os.path.getsize(jp), sha256_of(jp)))


if __name__ == "__main__":
    main()
