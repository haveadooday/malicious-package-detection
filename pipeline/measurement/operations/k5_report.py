#!/usr/bin/env python3
"""K5 보고 (2026-11-26). bench_workers.py 출력(/srv/detect/data/bench/w1, w2, w4)과 본 가동 DB(읽기 전용)만 읽는다."""
import json, os, sqlite3, sys
import numpy as np, pandas as pd
from tabulate import tabulate
B, OUT = "/srv/detect/data/bench", "/srv/detect/reports/paper/k5"
os.makedirs(OUT, exist_ok=True)
st = sqlite3.connect("file:/srv/detect/data/state.sqlite?mode=ro", uri=True)
rows, summ, base_tp = [], {}, None
MEMG_OF = {1: 4, 2: 8, 4: 16}
L = ["# K5 작업자 수에 따른 동적 분석 처리량", "",
     "- 정상 패키지 목록(inputs/repro/benign_repro_200.csv 중 받은 198건)만. 수집 패키지는 쓰지 않음. 작업자마다 샌드박스 이미지 저장소를 따로 둠",
     "- 측정하는 동안만 샌드박스 cgroup(libpod_parent, 모든 샌드박스가 함께 씀) 상한을 작업자 수에 맞춤. 스왑 0·pids 4096·차단 규칙은 그대로. 끝나면 CPU 2·4 GiB 로 되돌리고 확인한 뒤 본 대기열을 다시 엶",
     "- 측정 동안 본 가동 동적 분석은 멈춤(수집·1차 채점·2차 판정은 계속)", ""]
lat_rows = []
for w in (1, 2, 4):
    d = f"{B}/w{w}"
    if not os.path.exists(f"{d}/summary.json"):
        rows.append([w] + ["측정 안 됨"] + [""] * 16); continue
    S = json.load(open(f"{d}/summary.json")); summ[w] = S
    R = pd.DataFrame([json.loads(l) for l in open(f"{d}/run.jsonl")])
    H = pd.read_csv(f"{d}/host.csv")
    ok = R[R.status == "ok"]
    wall = S["wall_s"]
    tp = len(R) / wall * 3600
    if w == 1:
        base_tp = tp
    sec = ok.seconds
    cap = S["caps_applied"]
    cpu_cap = int(cap["cpu.max"].split()[0]) / 100000
    mem_cap = int(cap["memory.max"]) / 2**30
    rows.append([w, f"CPU {cpu_cap:g} / 메모리 {mem_cap:g} GiB", len(R), len(ok), len(R) - len(ok), f"{wall / 60:.1f}분", f"{tp:.1f}",
                 f"{tp / base_tp:.2f}배" if base_tp else "-", f"{sec.quantile(.5):.1f}", f"{sec.quantile(.95):.1f}", f"{sec.quantile(.99):.1f}",
                 f"{H.sb_cores.mean() / w:.2f}", f"{H.sb_cores.max():.2f}", f"{H.sb_mem_mib.max() / 1024:.2f}", f"{H.host_cpu_pct.mean():.0f}% / {H.host_cpu_pct.max():.0f}%",
                 f"{H.host_mem_used_mib.max() / 1024:.1f}",
                 f"{int(((R.sb_mem_max_events.fillna(0) > 0) | (R.sb_oom_kill.fillna(0) > 0)).sum())} ({int((R.sb_oom_kill.fillna(0) > 0).sum())})",
                 f"{int((H.sb_mem_mib >= MEMG_OF[w] * 1024 * 0.98).sum())}초"])
    fails = R[R.status != "ok"].status.value_counts().to_dict()
    # 수집 단계 처리 지연: 측정 중 vs 측정 직전 같은 길이
    t0, t1 = S["started"], S["ended"]
    def lat(a, b):
        v = [r[0] for r in st.execute("SELECT t_total FROM items WHERE status='done' AND done_at>=? AND done_at<? AND eco='npm'", (a, b))]
        return (float(np.median(v)) if v else None, float(np.percentile(v, 95)) if v else None, len(v))
    m1, m0 = lat(t0, t1), lat(t0 - (t1 - t0), t0)
    lat_rows.append([w, f"{m0[0]:.0f} / {m0[1]:.0f} ({m0[2]})" if m0[0] else "-", f"{m1[0]:.0f} / {m1[1]:.0f} ({m1[2]})" if m1[0] else "-",
                     json.dumps(fails, ensure_ascii=False) if fails else "0", ", ".join(S.get("stop_reason") or []) or "-",
                     "OK" if "LIBPOD_CG OK" in S.get("caps_restored_check", "") else S.get("caps_restored_check", "")[:60]])
L.append(tabulate(rows, headers=["작업자", "실제 걸린 상한", "실행", "완료(ok)", "실패", "걸린 시간", "시간당 처리", "1개 대비", "실행 p50(초)", "p95", "p99",
                                 "작업자당 평균 CPU(코어)", "샌드박스 CPU 최대(코어)", "샌드박스 메모리 최대(GiB)", "호스트 CPU 평균/최대", "호스트 메모리 최대(GiB)",
                                 "메모리 상한에 닿은 작업 (그중 OOM)", "상한 98% 이상인 시간"],
                  tablefmt="pipe", disable_numparse=True))
L += ["", "- 시간당 처리 = 실행한 건수 / 걸린 시간. 실행 시간은 완료(ok)만. CPU·메모리는 1초마다 잰 값(샌드박스 = libpod_parent 전체, 호스트 = 서버 전체)",
      "- 작업자당 평균 CPU = 측정 동안 샌드박스 전체 평균 코어 / 작업자 수",
      "- 메모리 상한에 닿은 작업 = 그 작업이 도는 동안 샌드박스 cgroup 의 memory.events max 또는 oom_kill 이 늘어난 작업. 상한은 모든 샌드박스가 함께 쓰므로, "
      "작업자 2·4 에서는 같은 사건이 그때 함께 돌던 작업에 겹쳐 셈된다. 작업자 1 에서만 작업 하나의 값이다. 상한 98% 이상인 시간 = 1초 표본 중 샌드박스 메모리가 상한의 98% 이상인 초 수", "",
      "수집 단계 처리 지연 (npm, 발견→1차 채점 끝, 초: 중앙값 / p95 (건수)) — 측정 직전 같은 길이 구간과 비교", "",
      tabulate(lat_rows, headers=["작업자", "측정 직전", "측정 중", "실패 내용", "측정 멈춤 사유", "상한 되돌림 확인"], tablefmt="pipe", disable_numparse=True), ""]
for w, S in summ.items():
    L.append(f"- 작업자 {w}: 적용 전 {S['caps_before']}, 적용 {S['caps_applied']}, 끝난 뒤 {S['caps_after']}, 남은 것 {S['leftovers_after'] or '없음'}, 볼륨 {S['volumes_ok']}")
open(f"{OUT}/k5_report.md", "w").write("\n".join(L) + "\n"); print(f"{OUT}/k5_report.md")
