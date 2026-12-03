"""상시 가동 자원 기록 (2026-11-24 [E] 24시간 보고용). 1분마다 logs/resources.csv 에 한 줄.
끝나는 조건: data/STOP 이 있고 run.py 가 없을 때, 또는 --hours 시간이 지났을 때(기본 26, 0 이면 끝없이 — 2026-11-26 상시 가동용). 읽기만 한다(대상 패키지에 손대지 않음).
사용: python -I -B resource_sampler.py [/srv/detect]"""
import os, shutil, subprocess, sys, time
R = sys.argv[1] if len(sys.argv) > 1 else "/srv/detect"
_H = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else 26.0   # 0 = 끝없이 (2026-11-26 상시 가동)
OUT, STOP, T_END = f"{R}/logs/resources.csv", f"{R}/data/STOP", (time.time() + _H * 3600) if _H > 0 else float("inf")
def cpu():
    v = list(map(int, open("/proc/stat").readline().split()[1:])); return sum(v), v[3] + v[4]
def mem():
    m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}; return m["MemTotal"] // 1024, m["MemAvailable"] // 1024
def procs():
    rows = [l.split(None, 1) for l in subprocess.run(["ps", "-eo", "rss=,args="], capture_output=True, text=True).stdout.splitlines()]
    run = [int(r[0]) for r in rows if len(r) == 2 and "pipeline/run.py" in r[1] and "--config" in r[1]]
    ext = [int(r[0]) for r in rows if len(r) == 2 and "extract_batch.py" in r[1]]
    return sum(run) // 1024, len(run), sum(ext) // 1024, len(ext)
def dsize(p):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs if os.path.isfile(os.path.join(d, f))) // 2**20
new = not os.path.exists(OUT)
with open(OUT, "a") as f:
    if new:
        f.write("ts,mem_total_mb,mem_avail_mb,mem_used_mb,cpu_busy_pct,load1,disk_avail_gib,downloads_mb,db_mb,run_rss_mb,run_procs,extract_rss_mb,extract_procs\n")
    t0, i0 = cpu()
    while time.time() < T_END:
        time.sleep(60)
        t1, i1 = cpu(); busy = 100 * (1 - (i1 - i0) / max(t1 - t0, 1)); t0, i0 = t1, i1
        tot, av = mem(); rr, rn, er, en = procs()
        db = os.path.getsize(f"{R}/data/state.sqlite") // 2**20 if os.path.exists(f"{R}/data/state.sqlite") else 0
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{tot},{av},{tot-av},{busy:.1f},{open('/proc/loadavg').read().split()[0]},"
                f"{shutil.disk_usage(R + '/data').free / 2**30:.1f},{dsize(R + '/data/downloads')},{db},{rr},{rn},{er},{en}\n"); f.flush()
        if os.path.exists(STOP) and rn == 0:
            break
