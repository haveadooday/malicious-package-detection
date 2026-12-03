#!/usr/bin/env python3
"""재현 검증 1: 동적 분석 결과를 추출기의 extract_dynamic 으로 읽어 49개 피처를 학습 값과 비교한다 (2026-11-25, 2판).
추출기 코드·피처 정의는 고치지 않는다. 결과 파일 이름은 실행기(dynamic_runner.safe_name)가 저장한 이름을 그대로 넘긴다.
일치 여부의 판단은 사용자가 한다. 이 스크립트는 세기만 한다.
사용: python -I -B dyn_compare.py EXTRACTOR_DIR TRAIN_CSV JOBS_IN DOWNLOAD_JSONL RUN_JSONL RESULTS_DIR OUT_DIR
"""
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

# 날짜(시점)에 따라 달라질 수 있는 것: 접속 주소·소켓·DNS (사용자 지정 부류)
NET_METRICS = ("ext_domain_count", "unique_ip_count", "dns_count", "nonstd_port", "socket_count")
ECOS = ("npm", "pypi", "gem")


def safe_name(eco, name):                     # dynamic_runner.py 와 같음
    n = name.replace("/", "@") if eco == "npm" else name
    return re.sub(r"[^A-Za-z0-9@._+-]", "_", n)


def num(v):
    if v is None:
        return np.nan
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "false"):
            return float(s == "true")
        if s in ("", "nan", "none"):
            return np.nan
        return float(s)
    f = float(v)
    return np.nan if math.isnan(f) else f


def same(a, b):
    return (np.isnan(a) & np.isnan(b)) | (a == b)


def q(s):
    s = pd.Series(s, dtype=float)
    return {"n": int(len(s)), "min": float(s.min()), "p25": float(s.quantile(.25)), "median": float(s.median()),
            "p75": float(s.quantile(.75)), "p95": float(s.quantile(.95)), "max": float(s.max())} if len(s) else {"n": 0}


def cause(stderr_file):
    """stderr 에서 OSSF 가 남긴 마지막 오류 문장을 뽑는다."""
    if not stderr_file or not os.path.exists(stderr_file):
        return None
    msgs = re.findall(r'"error": "([^"]{1,200})"', open(stderr_file, encoding="utf-8", errors="replace").read())
    return msgs[-1] if msgs else "(오류 문장 없음)"


def main():
    ext, train_csv, jobs_in, dl_p, run_p, res_dir, out = sys.argv[1:8]
    sys.path.insert(0, ext)
    from src.features.dynamic_features import extract_dynamic

    tr = pd.read_csv(train_csv, dtype={"version": str, "package_name": str})
    feats = [c for c in tr.columns if c.startswith("dyn_")]
    assert len(feats) == 49, len(feats)
    net = {f for f in feats if any(f.endswith("_" + m) for m in NET_METRICS)}
    other = [f for f in feats if f not in net]
    jobs = [json.loads(x) for x in open(jobs_in, encoding="utf-8")]
    dl = {r["key"]: r for r in map(json.loads, open(dl_p, encoding="utf-8"))}
    runs = {r["id"]: r for r in map(json.loads, open(run_p, encoding="utf-8"))} if os.path.exists(run_p) else {}

    recs = []
    for i, j in enumerate(jobs):
        t = tr.iloc[i]
        assert t.sha256.lower() == j["sha256"]
        rec = {"key": j["key"], "eco": j["eco"], "download": dl[j["key"]]["status"], "download_detail": dl[j["key"]].get("detail")}
        r = runs.get(j["key"])
        rec["run_status"] = r["status"] if r else None
        for k in ("seconds", "sb_peak_mem_mib", "sb_cpu_avg_cores", "sb_cpu_max_cores_1s", "sb_peak_tasks", "sb_oom_kill", "stderr_file"):
            rec[k] = r.get(k) if r else None
        rec["cause"] = cause(r.get("stderr_file")) if r and r["status"] != "ok" else None
        if r:
            got = extract_dynamic(j["eco"], safe_name(j["eco"], j["name"]), j["version"], res_dir, j["sha256"])
            for f in feats:
                rec["got__" + f] = num(got.get(f))
        for f in feats:
            rec["train__" + f] = num(t[f])
        recs.append(rec)
    df = pd.DataFrame(recs)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "dyn_compare_rows.csv"), index=False)

    ran = df[df.run_status.notna()].copy()
    rep = {"rows": int(len(df)),
           "download": df.groupby(["eco", "download"]).size().unstack(fill_value=0).to_dict("index"),
           "download_not_ok": df[df.download != "ok"].groupby(["eco", "download", "download_detail"]).size().reset_index().values.tolist(),
           "run_status": ran.groupby(["eco", "run_status"]).size().unstack(fill_value=0).to_dict("index"),
           "ran": int(len(ran)),
           "failures": ran[ran.run_status != "ok"][["key", "eco", "run_status", "seconds", "cause"]].values.tolist(),
           "seconds_by_eco": {e: q(ran[ran.eco == e].seconds) for e in ECOS},
           "seconds_all": q(ran.seconds),
           "sandbox_by_eco": {e: {"peak_mem_mib": q(ran[ran.eco == e].sb_peak_mem_mib), "cpu_avg_cores": q(ran[ran.eco == e].sb_cpu_avg_cores),
                                  "cpu_max_cores_1s_max": float(ran[ran.eco == e].sb_cpu_max_cores_1s.max()),
                                  "peak_tasks_max": float(ran[ran.eco == e].sb_peak_tasks.max()),
                                  "oom_kill_sum": int(ran[ran.eco == e].sb_oom_kill.sum())} for e in ECOS}}

    # dyn_is_missing
    gm, tm = ran["got__dyn_is_missing"], ran["train__dyn_is_missing"]
    rep["dyn_is_missing"] = {
        "train_missing": int((tm == 1).sum()), "got_missing": int((gm == 1).sum()),
        "changed": int((gm != tm).sum()),
        "train_present_got_missing": int(((tm == 0) & (gm == 1)).sum()),
        "train_missing_got_present": int(((tm == 1) & (gm == 0)).sum()),
        "by_eco": {e: {"n": int((ran.eco == e).sum()), "train_missing": int(((ran.eco == e) & (tm == 1)).sum()),
                       "got_missing": int(((ran.eco == e) & (gm == 1)).sum()),
                       "changed": int(((ran.eco == e) & (gm != tm)).sum())} for e in ECOS}}

    def feat_table(sub):
        rows = []
        for f in feats:
            a, b = sub["got__" + f].to_numpy(float), sub["train__" + f].to_numpy(float)
            s = same(a, b)
            d = ~s
            both = ~np.isnan(a) & ~np.isnan(b)
            row = {"feature": f, "group": "net" if f in net else "other", "n": int(len(sub)), "exact": int(s.sum()),
                   "exact_rate": float(s.mean()) if len(sub) else None, "different": int(d.sum()),
                   "got_higher": int((d & both & (a > b)).sum()), "got_lower": int((d & both & (a < b)).sum()),
                   "got_null_train_value": int((d & np.isnan(a) & ~np.isnan(b)).sum()),
                   "got_value_train_null": int((d & ~np.isnan(a) & np.isnan(b)).sum()),
                   "median_got_minus_train_when_both_differ": float(np.median((a - b)[d & both])) if (d & both).any() else None}
            for e in ECOS:
                m = (sub.eco == e).to_numpy()
                row[f"exact_{e}"] = int(s[m].sum()); row[f"n_{e}"] = int(m.sum())
            rows.append(row)
        return rows

    rep["features_all_ran"] = feat_table(ran)
    both = ran[(ran["got__dyn_is_missing"] == 0) & (ran["train__dyn_is_missing"] == 0)]
    rep["both_present_rows"] = int(len(both))
    rep["both_present_by_eco"] = {e: int((both.eco == e).sum()) for e in ECOS}
    rep["features_both_present"] = feat_table(both)
    fb = rep["features_both_present"]
    rep["summary_both_present"] = {
        "net_features": len(net), "other_features": len(other),
        "net_features_with_diff": sum(1 for r in fb if r["group"] == "net" and r["different"]),
        "other_features_with_diff": sum(1 for r in fb if r["group"] == "other" and r["different"]),
        "rows_with_any_other_diff": int(sum(1 for _, x in both.iterrows()
                                            if any(not ((pd.isna(x["got__" + f]) and pd.isna(x["train__" + f])) or x["got__" + f] == x["train__" + f]) for f in other))),
        "rows_with_any_net_diff": int(sum(1 for _, x in both.iterrows()
                                          if any(not ((pd.isna(x["got__" + f]) and pd.isna(x["train__" + f])) or x["got__" + f] == x["train__" + f]) for f in net))),
        "rows_all_49_exact": int(sum(1 for _, x in both.iterrows()
                                     if all(((pd.isna(x["got__" + f]) and pd.isna(x["train__" + f])) or x["got__" + f] == x["train__" + f]) for f in feats)))}
    with open(os.path.join(out, "repro1_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)
    pd.DataFrame(rep["features_both_present"]).to_csv(os.path.join(out, "features_both_present.csv"), index=False)
    pd.DataFrame(rep["features_all_ran"]).to_csv(os.path.join(out, "features_all_ran.csv"), index=False)
    print(json.dumps({k: rep[k] for k in ("rows", "download", "run_status", "ran", "dyn_is_missing", "both_present_rows",
                                         "summary_both_present", "seconds_by_eco")}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
