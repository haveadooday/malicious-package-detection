#!/usr/bin/env python3
"""본 가동 처리 지연 측정 (재현 검증 1 동안). state.sqlite 를 읽기 전용으로 연다.
처리 지연 = done_at - discovered_at (발견부터 채점 끝까지). 구간별·생태계별 건수, 중앙값, p95, 최대.
resources.csv 의 CPU 사용률·load1 도 구간별로 요약한다.
사용: python -I -B pipeline_delay.py STATE_DB RESOURCES_CSV NAME:START_EPOCH:END_EPOCH [...]
"""
import csv
import json
import sqlite3
import sys
import time


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))], 1)


def main():
    db, res = sys.argv[1], sys.argv[2]
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=60)
    rows = list(csv.DictReader(open(res, encoding="utf-8")))
    out = {}
    for spec in sys.argv[3:]:
        name, a, b = spec.split(":")
        a, b = float(a), float(b)
        w = {"from": time.strftime("%H:%M:%S", time.localtime(a)), "to": time.strftime("%H:%M:%S", time.localtime(b)),
             "minutes": round((b - a) / 60, 1)}
        for eco in ("npm", "pypi", "gem"):
            d = [r[0] for r in c.execute("SELECT done_at - discovered_at FROM items WHERE eco=? AND done_at>=? AND done_at<? "
                                         "AND discovered_at IS NOT NULL", (eco, a, b))]
            qw = [r[0] for r in c.execute("SELECT t_queue_wait FROM items WHERE eco=? AND done_at>=? AND done_at<? "
                                          "AND t_queue_wait IS NOT NULL", (eco, a, b))]
            w[eco] = {"n": len(d), "median_s": pct(d, .5), "p95_s": pct(d, .95), "max_s": round(max(d), 1) if d else None,
                      "queue_wait_median_s": pct(qw, .5), "queue_wait_p95_s": pct(qw, .95)}
        rs = [r for r in rows if a <= time.mktime(time.strptime(r["ts"], "%Y-%m-%d %H:%M:%S")) < b]
        cpu = [float(r["cpu_busy_pct"]) for r in rs]
        ld = [float(r["load1"]) for r in rs]
        av = [float(r["mem_avail_mb"]) for r in rs]
        w["resources"] = {"samples": len(rs), "cpu_busy_pct_median": pct(cpu, .5), "cpu_busy_pct_max": max(cpu) if cpu else None,
                          "load1_median": pct(ld, .5), "load1_max": max(ld) if ld else None,
                          "mem_avail_mb_min": min(av) if av else None}
        out[name] = w
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
