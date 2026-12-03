# -*- coding: utf-8 -*-
"""[C] 수집 경로 교란 점검 표 — 개발 데이터 동결 OOF (a) a_default_86 만 쓴다.

읽기만 한다. test 는 열지 않는다. 모델을 다시 돌리지 않는다.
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
OUT = os.path.join(R, "review4", "C")
SM = r"D:\professor\gdrive_dl\staging_manifest_20261021.csv"
sys.path.insert(0, R)
os.chdir(R)
from ensemble_analysis import all_metrics  # noqa: E402

LIMS = [0.05, 0.01, 0.002, 0.001]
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
    """그 집합 안에서 오탐률 <= lim 을 만족하는 가장 낮은 임계값."""
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return float("nan"), float("nan"), 0, float("nan")
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    ok = np.flatnonzero(c <= lim * N)
    if not ok.size:
        return float("nan"), float("nan"), 0, float("nan")
    t = float(u[ok[0]])
    fp = int(((s >= t) & (y == 0)).sum())
    rec = float(((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()))
    return t, fp / N, fp, rec


def auc_ap(y, s):
    if len(set(y.tolist())) < 2:
        return float("nan"), float("nan")
    a, p, _ = all_metrics(y, s, 0.05)
    return float(a), float(p)


def at_global(y, s, t):
    """전체 기준 t 를 적용했을 때의 실제 오탐률·탐지율."""
    neg = int((y == 0).sum()); pos = int((y == 1).sum())
    fp = int(((s >= t) & (y == 0)).sum()); tp = int(((s >= t) & (y == 1)).sum())
    return {"n": int(y.size), "pos": pos, "neg": neg, "fp": fp, "tp": tp,
            "fpr_actual": (fp / neg) if neg else float("nan"),
            "recall": (tp / pos) if pos else float("nan")}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"inputs": {}, "note": {}}

    # ---------------- 입력 ----------------
    oof = pd.read_parquet("test_eval/dev_oof_a_default_86.parquet")
    assert len(oof) == 117241, len(oof)
    cols = ["sha256", "ecosystem", "package_name", "version", "archive_name", "label",
            "static_file_count", "static_code_file_count", "dyn_is_missing",
            "dyn_inst_present", "dyn_imp_present", "dyn_exec_present"]
    lab = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in
                     ("final_malicious_all.parquet", "final_benign.parquet")],
                    ignore_index=True)
    pb = pd.read_parquet("inventory/path_bucket.parquet")
    pb = pb[pb.split == "dev"][["sha256", "bkt"]]
    tok = pq.read_table("seqlen_nunk.parquet", columns=["sha256"]).to_pandas()

    d = oof.merge(lab, on="sha256", how="left").merge(pb, on="sha256", how="left")
    assert len(d) == 117241 and d.label.notna().all() and d.bkt.notna().all()
    assert int((d.y_true.to_numpy() != d.label.to_numpy()).sum()) == 0, "라벨 불일치"
    d["has_tok"] = d.sha256.isin(set(tok.sha256))
    d["base"] = d.archive_name.map(lambda s: os.path.basename(s) if isinstance(s, str) else "")
    y = d.y_true.to_numpy().astype(int); s = d.score.to_numpy()

    for f in ("test_eval/dev_oof_a_default_86.parquet", "final_malicious_all.parquet",
              "final_benign.parquet", "inventory/path_bucket.parquet",
              "seqlen_nunk.parquet"):
        rep["inputs"][f] = {"sha256": sha256_of(f), "bytes": os.path.getsize(f)}
    rep["inputs"][SM] = {"sha256": sha256_of(SM), "bytes": os.path.getsize(SM)}

    # ---------------- 전체 기준 ----------------
    GT = {}
    for l in LIMS:
        t, fpr, fp, rec = thr_at(y, s, l)
        GT["%g" % l] = {"threshold": t, "fpr_actual": fpr, "fp": fp, "recall": rec}
    a, p = auc_ap(y, s)
    rep["overall"] = {"n": len(d), "pos": int((y == 1).sum()), "auc": a, "ap": p,
                      "global_thresholds": GT}
    print("전체 117,241행  AUC %.6f  AP %.6f" % (a, p))
    for l in LIMS:
        g = GT["%g" % l]
        print("  전체 기준 %5g%%  임계값 %.9f  실제오탐률 %.6f  오탐 %d  탐지율 %.6f"
              % (l * 100, g["threshold"], g["fpr_actual"], g["fp"], g["recall"]))

    def strat_block(m, name):
        yy, ss = y[m], s[m]
        au, ap_ = auc_ap(yy, ss)
        o = {"name": name, "n": int(m.sum()),
             "pos": int((yy == 1).sum()), "neg": int((yy == 0).sum()),
             "auc": au, "ap": ap_, "within": {}, "global": {}}
        for l in LIMS:
            t, fpr, fp, rec = thr_at(yy, ss, l)
            o["within"]["%g" % l] = {"threshold": t, "fpr_actual": fpr,
                                     "fp": fp, "recall": rec}
            o["global"]["%g" % l] = at_global(yy, ss, GT["%g" % l]["threshold"])
        return o

    # ---------------- C1 파일 수 층화 ----------------
    print("\n[C1] 파일 수 층화 — 특징 static_file_count (정적 분석이 센 아카이브 내 파일 수)")
    fc = d.static_file_count.to_numpy()
    rep["note"]["file_count_feature"] = (
        "static_file_count — 86개 특징 중 하나. 정적 분석기가 아카이브 안에서 센 파일 수다. "
        "참고로 static_code_file_count(코드 파일 수)도 따로 있다. 층화 기준은 "
        "static_file_count <= 5 / > 5 다.")
    rep["C1"] = {"feature": "static_file_count", "strata": [], "by_eco": []}
    print("  static_file_count 결측 %d  최소 %s  중앙 %s  최대 %s"
          % (int(pd.isna(fc).sum()), np.nanmin(fc), np.nanmedian(fc), np.nanmax(fc)))
    low = (fc <= 5); high = (fc > 5)
    for nm, m in (("파일 5개 이하", low), ("파일 5개 초과", high)):
        b = strat_block(m, nm)
        rep["C1"]["strata"].append(b)
        print("  %-12s n=%6d (악성 %6d 정상 %6d)  AUC %.6f" % (nm, b["n"], b["pos"], b["neg"], b["auc"]))
        for l in (0.05, 0.002):
            w = b["within"]["%g" % l]; gl = b["global"]["%g" % l]
            print("      층내 %5g%% 탐지율 %.6f (실제오탐 %.6f)   전체기준 적용시 실제오탐 %.6f 탐지율 %.6f"
                  % (l * 100, w["recall"], w["fpr_actual"], gl["fpr_actual"], gl["recall"]))
    for e in sorted(d.ecosystem.dropna().unique()):
        for nm, m in (("파일 5개 이하", low), ("파일 5개 초과", high)):
            mm = m & (d.ecosystem == e).to_numpy()
            b = strat_block(mm, "%s / %s" % (e, nm))
            b["ecosystem"] = e; b["stratum"] = nm
            rep["C1"]["by_eco"].append(b)
            print("  %-5s %-12s n=%6d (악성 %6d 정상 %6d) AUC %.6f  층내5%% %.6f  전체기준 실제오탐 %.6f"
                  % (e, nm, b["n"], b["pos"], b["neg"], b["auc"],
                     b["within"]["0.05"]["recall"], b["global"]["0.05"]["fpr_actual"]))

    # ---------------- C2 악성 출처별 ----------------
    print("\n[C2] 악성 출처별 — path_bucket + staging_manifest")
    rows = []
    with io.open(SM, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            src = r["source"] or ""
            tag = ("datadog" if "datadog" in src else
                   "malregistry" if "malregistry" in src else "benign_src")
            rows.append((os.path.basename(r["staged"]), r["label"], tag))
    sm = pd.DataFrame(rows, columns=["base", "mlab", "src"])
    smm = sm[sm.mlab == "malicious"]
    base2src = smm.groupby("base").src.agg(lambda v: "+".join(sorted(set(v))))
    dd_set = set(base2src[base2src == "datadog"].index)
    mr_set = set(base2src[base2src == "malregistry"].index)
    both = set(base2src[base2src.str.contains(r"\+")].index)
    rep["C2"] = {"manifest_rows": int(len(sm)), "manifest_malicious": int(len(smm)),
                 "manifest_unique_base": int(smm.base.nunique()),
                 "manifest_base_in_two_sources": int(len(both)),
                 "bkt_counts": {str(k): int(v) for k, v in d.bkt.value_counts().items()},
                 "groups": [], "by_eco": []}

    def src_of(row):
        tags = []
        if row.bkt.startswith("BKC"):
            tags.append("BKC")
        b = row.base
        if b in dd_set:
            tags.append("DataDog")
        if b in mr_set:
            tags.append("malregistry")
        if b in both:
            tags.append("DataDog"); tags.append("malregistry")
        if not tags:
            tags.append("미분류")
        return "+".join(sorted(set(tags)))

    mal = d[d.y_true == 1].copy()
    mal["src"] = [src_of(r) for r in mal.itertuples()]
    print("  악성 %d행 출처 구성: %s" % (len(mal), mal.src.value_counts().to_dict()))
    rep["C2"]["src_counts"] = {str(k): int(v) for k, v in mal.src.value_counts().items()}
    for g in sorted(mal.src.unique()):
        sel = mal[mal.src == g]
        o = {"source": g, "n": int(len(sel)), "at": {}}
        for l in LIMS:
            t = GT["%g" % l]["threshold"]
            tp = int((sel.score.to_numpy() >= t).sum())
            o["at"]["%g" % l] = {"tp": tp, "recall": tp / len(sel)}
        o["eco"] = {str(k): int(v) for k, v in sel.ecosystem.value_counts().items()}
        rep["C2"]["groups"].append(o)
        print("  %-22s n=%6d  eco %s  전체기준 탐지율 5/1/0.2/0.1%% %s"
              % (g, len(sel), o["eco"],
                 " ".join("%.6f" % o["at"]["%g" % l]["recall"] for l in LIMS)))
    for g in sorted(mal.src.unique()):
        for e in sorted(mal.ecosystem.dropna().unique()):
            sel = mal[(mal.src == g) & (mal.ecosystem == e)]
            if not len(sel):
                continue
            o = {"source": g, "ecosystem": e, "n": int(len(sel)), "at": {}}
            for l in LIMS:
                t = GT["%g" % l]["threshold"]
                tp = int((sel.score.to_numpy() >= t).sum())
                o["at"]["%g" % l] = {"tp": tp, "recall": tp / len(sel)}
            rep["C2"]["by_eco"].append(o)
            print("    %-22s %-5s n=%6d  %s" % (g, e, len(sel),
                  " ".join("%.6f" % o["at"]["%g" % l]["recall"] for l in LIMS)))

    # ---------------- C3 동적 분석 결측 ----------------
    print("\n[C3] 동적 분석 결측 dyn_is_missing")
    t = pd.crosstab([d.ecosystem, d.y_true], d.dyn_is_missing.astype(bool),
                    normalize="index")
    cnt = pd.crosstab([d.ecosystem, d.y_true], d.dyn_is_missing.astype(bool))
    rep["C3"] = {"rate": {}, "count": {}, "present_rate": {}}
    print("  생태계 라벨   전체    결측    결측비율")
    for (e, lb) in cnt.index:
        c = cnt.loc[(e, lb)]
        tot = int(c.sum()); miss = int(c.get(True, 0))
        rep["C3"]["count"]["%s/%d" % (e, lb)] = {"n": tot, "missing": miss}
        rep["C3"]["rate"]["%s/%d" % (e, lb)] = miss / tot
        print("  %-5s %d  %7d %7d  %.6f" % (e, lb, tot, miss, miss / tot))
    for c in ("dyn_inst_present", "dyn_imp_present", "dyn_exec_present"):
        g = d.groupby(["ecosystem", "y_true"])[c].mean()
        rep["C3"]["present_rate"][c] = {"%s/%d" % (k[0], k[1]): float(v)
                                        for k, v in g.items()}
    print("  단계별 present 비율:")
    for c in ("dyn_inst_present", "dyn_imp_present", "dyn_exec_present"):
        print("    %-18s %s" % (c, {k: round(v, 4) for k, v in
                                    rep["C3"]["present_rate"][c].items()}))
    rep["C3"]["timeout_record"] = ("없음 — release_v2 산출물(문서·csv·json·parquet)에 "
                                   "동적 분석 실행 제한 시간(180초/300초) 기록이 없다. "
                                   "dyn_* 특징에도 소요 시간 항목이 없다.")
    print("  실행 제한 시간 기록: %s" % rep["C3"]["timeout_record"])

    # ---------------- C4 RubyGems ----------------
    print("\n[C4] RubyGems")
    gem = d[d.ecosystem == "gem"]
    notok = gem[~gem.has_tok]
    rep["C4"] = {"n": int(len(gem)),
                 "by_label": {int(k): int(v) for k, v in gem.y_true.value_counts().items()},
                 "no_token_by_label": {int(k): int(v) for k, v in
                                       notok.y_true.value_counts().items()},
                 "no_token_total": int(len(notok)),
                 "status_distribution": ("개발 데이터의 토큰화 status 는 PC 에 없다 — "
                                         "뉴론의 sequences_dev_L2048_slim.parquet 안에만 있다. "
                                         "읽기 전용 조회가 따로 필요하다."),
                 "exclude_reason_all_eco": {"empty_input": 3074,
                                            "datadog_pypi_unverified": 639,
                                            "datadog_pypi_unverified+empty_input": 277},
                 "exclude_reason_note": ("cnn_980508/excluded_by_reason.csv 의 값이고 "
                                         "생태계로 나뉘어 있지 않다. gem 제외 1,547행"
                                         "(정상 103 / 악성 1,444) 은 "
                                         "excluded_by_label_ecosystem.csv 의 값이다.")}
    print("  gem 전체 %d (악성 %d 정상 %d)" % (len(gem), int((gem.y_true == 1).sum()),
                                           int((gem.y_true == 0).sum())))
    print("  토큰 없음 %d  (악성 %d 정상 %d)" % (len(notok),
          int((notok.y_true == 1).sum()), int((notok.y_true == 0).sum())))
    print("  status 분포: %s" % rep["C4"]["status_distribution"])
    for nm, m in (("gem 전체", (d.ecosystem == "gem").to_numpy()),
                  ("gem 토큰 있는 행", ((d.ecosystem == "gem") & d.has_tok).to_numpy())):
        b = strat_block(m, nm)
        rep["C4"].setdefault("blocks", []).append(b)
        print("  %-16s n=%6d (악성 %5d 정상 %5d)  AUC %.6f  AP %.6f"
              % (nm, b["n"], b["pos"], b["neg"], b["auc"], b["ap"]))
        print("      층내 탐지율 5/1/0.2/0.1%%  %s"
              % " ".join("%.6f" % b["within"]["%g" % l]["recall"] for l in LIMS))
        print("      전체기준 실제오탐 %s"
              % " ".join("%.6f" % b["global"]["%g" % l]["fpr_actual"] for l in LIMS))
        print("      전체기준 탐지율   %s"
              % " ".join("%.6f" % b["global"]["%g" % l]["recall"] for l in LIMS))

    jp = os.path.join(OUT, "C_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False,
                                                        indent=2, default=float))
    print("\n저장 %s  %d B  sha256 %s" % (jp, os.path.getsize(jp), sha256_of(jp)))


if __name__ == "__main__":
    main()
