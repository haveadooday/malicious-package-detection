#!/usr/bin/env python3
"""K5 작업자 수에 따른 동적 분석 처리량 (2026-11-26 사용자 지시). root 로만. 본 가동 실행기(dynamic_runner.py)는 고치지 않고 함수만 가져다 쓴다.

- 작업자마다 샌드박스 이미지 저장소(podman 저장소 볼륨)를 따로 둔다: 작업자 1 = 본 볼륨 pkgsbx-containers,
  작업자 k(2~4) = pkgsbx-containers-bench<k> (본 가동이 멈춘 동안 만든 복사본, 같은 이미지·digest 하나뿐인지 측정 전후로 대조).
  11-25 에 작업자 2개가 같은 볼륨을 쓰다 충돌한 것을 피하려는 것.
- 샌드박스 cgroup 상한(libpod_parent: 메모리 4 GiB·스왑 0·CPU 2·pids 4096, 모든 샌드박스가 함께 씀)과 차단 규칙은 그대로.
- 정상 패키지 목록(inputs/repro/benign_repro_200.csv 중 받은 198건)만 돌린다. 수집 패키지는 쓰지 않는다.
- 작업 뒤 남은 것 확인: 동시에 돌므로 작업마다는 그 작업의 컨테이너·작업 폴더만 본다. 호스트 전체 확인은 측정이 끝난 뒤 한 번.
  그 밖의 멈춤 조건(작업 전 확인, 볼륨 바뀜, 1시간 실패율)은 본 가동 함수 그대로 — 걸리면 DYN_STOP 을 남기고 멈춘다.
- 본 가동 실행기는 측정 전에 멈춰 있어야 한다(같은 cgroup·볼륨을 쓰므로). 이 스크립트는 그것을 확인만 한다.
사용: bench_workers.py --workers N --jobs JOBS.jsonl --out DIR
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, "/srv/detect/ops")
import dynamic_runner as DR  # noqa: E402

BENCH_VOL = "pkgsbx-containers-bench{}"


def job_leftovers(jdir, wait_s=10):
    """그 작업의 컨테이너와 작업 폴더만 (동시 실행용)."""
    cname = "pkgsbx-" + os.path.basename(jdir)
    for _ in range(wait_s):
        issues = []
        if DR.sh(["docker", "ps", "-aq", "--filter", f"name=^{cname}$"]).stdout.strip():
            issues.append(f"컨테이너 {cname} 남음")
        if os.path.exists(jdir):
            issues.append(f"작업 폴더 남음 {jdir}")
        if not issues:
            return []
        time.sleep(1)
    return issues


class HostSampler(threading.Thread):
    """1초마다 호스트 CPU 사용률·사용 메모리, 샌드박스 cgroup 전체 메모리·CPU(코어)를 기록한다."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.halt, self.path = threading.Event(), path

    @staticmethod
    def cpu():
        a = list(map(int, open("/proc/stat").readline().split()[1:]))
        return sum(a), a[3] + a[4]

    def run(self):
        t0, (tot0, idle0) = time.monotonic(), self.cpu()
        u0 = DR._cg_kv("cpu.stat").get("usage_usec", 0)
        with open(self.path, "w") as f:
            f.write("ts,host_cpu_pct,host_mem_used_mib,sb_mem_mib,sb_cores,sb_tasks,npm_lat_med_s\n")
            k = 0
            while not self.halt.wait(1.0):
                tot, idle = self.cpu(); t = time.monotonic(); u = DR._cg_kv("cpu.stat").get("usage_usec", u0)
                mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split(":")[0] in ("MemTotal", "MemAvailable")}
                lat = DR.npm_latency("/srv/detect/data/state.sqlite")[0] if k % 30 == 0 else ""
                f.write(f"{time.time():.0f},{100 * (1 - (idle - idle0) / max(1, tot - tot0)):.1f},{(mi['MemTotal'] - mi['MemAvailable']) / 1024:.0f},"
                        f"{(DR._cg_int('memory.current') or 0) / 2**20:.0f},{(u - u0) / 1e6 / max(1e-6, t - t0):.2f},{DR._cg_int('pids.current') or 0},"
                        f"{'' if lat in ('', None) else round(lat)}\n")
                f.flush()
                tot0, idle0, u0, t0, k = tot, idle, u, t, k + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, required=True, choices=[1, 2, 4])
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seconds", type=float, default=6600, help="이 시간이 지나면 새 작업을 꺼내지 않는다(돌던 것은 끝낸다)")
    a = ap.parse_args()
    # 측정하는 동안만 샌드박스 cgroup 상한을 작업자 수에 맞춘다 (2026-11-26 사용자 지시 [K5 수정]). 스왑 0·pids 4096 은 그대로.
    CPU, MEMG = {1: (2, 4), 2: (4, 8), 4: (6, 16)}[a.workers]
    if os.geteuid() != 0:
        sys.exit("root 로만")
    if subprocess.run(["pgrep", "-f", "dynamic_runner.py --watch"], capture_output=True).returncode == 0:
        sys.exit("본 가동 실행기가 돌고 있다. 먼저 멈춘다(run_allowed false → 끝난 뒤 true).")
    cfg, D = DR.load_cfg()
    P = cfg["paths"]
    D["_data"], D["_logs"], D["_db"] = P["data"], P["logs"], P["db"]
    os.makedirs(a.out, exist_ok=True)
    D["_stderr_dir"] = os.path.join(a.out, "stderr")
    ok, msgs = DR.prechecks(D)
    if not ok:
        sys.exit("작업 전 확인 실패: " + " / ".join(msgs))
    lock = threading.Lock()
    stop_reason = []
    vols = ["pkgsbx-containers"] + [BENCH_VOL.format(k) for k in range(2, a.workers + 1)]
    for v in vols:
        good, imgs = DR.store_ok({**D, "container_cache_volume": v})
        if not good:
            sys.exit(f"볼륨 {v} 이미지 대조 실패 {imgs}")
    def cg_now():
        return {k: open(os.path.join(DR.SB_CG, k)).read().strip() for k in ("cpu.max", "memory.max", "memory.swap.max", "pids.max")}
    caps_before = cg_now()
    open(os.path.join(DR.SB_CG, "cpu.max"), "w").write(f"{CPU * 100000} 100000")
    open(os.path.join(DR.SB_CG, "memory.max"), "w").write(str(MEMG * 2**30))
    caps_applied = cg_now()
    if caps_applied["cpu.max"] != f"{CPU * 100000} 100000" or caps_applied["memory.max"] != str(MEMG * 2**30):
        r = subprocess.run([DR.CGCHK, "apply"], capture_output=True, text=True)
        sys.exit(f"측정용 상한이 걸리지 않음 {caps_applied} → 되돌림 {r.stdout.strip()}")
    DR.log(D, "INFO", f"bench caps applied {caps_applied} (before {caps_before})")
    DR.leftovers = job_leftovers                       # 이 프로세스 안에서만 바꾼다(본 가동 파일은 그대로)
    fails = []

    def bench_failure_rate(D_, status):               # 측정 중 실패율 20% 초과(5건 이상) → 측정만 멈춤(본 가동 멈춤 기록은 남기지 않음)
        with lock:
            fails.append(status in DR.FAIL_STATUSES)
            n, f = len(fails), sum(fails)
            if n >= 5 and f / n > 0.20 and not DR.STOP.is_set():
                stop_reason.append(f"측정 실패율 {f}/{n} > 20% → 측정 멈춤")
                DR.STOP.set()
    DR.failure_rate_check = bench_failure_rate
    todo = [json.loads(x) for x in open(a.jobs, encoding="utf-8")]
    res_dir = os.path.join(a.out, "results"); os.makedirs(res_dir, exist_ok=True)
    recf = open(os.path.join(a.out, "run.jsonl"), "a", encoding="utf-8")

    def record(job, status, detail, out_file, t0, t1, peak, extra=None):
        with lock:
            recf.write(json.dumps({"id": job["id"], "eco": job["eco"], "worker": job["_w"], "status": status, "detail": detail[:300],
                                   "seconds": round(t1 - t0, 1), "started": t0, "ended": t1, **(extra or {})}, ensure_ascii=False) + "\n")
            recf.flush()

    def worker(k):
        Dk = {**D, "container_cache_volume": vols[k - 1]}
        while not DR.STOP.is_set():
            with lock:
                if not todo:
                    return
                if time.time() - t0 > a.max_seconds:
                    if not stop_reason or "시간 상한" not in stop_reason[-1]:
                        stop_reason.append(f"측정 시간 상한 {a.max_seconds:.0f}초 → 새 작업 안 꺼냄")
                    return
                j = todo.pop(0)
            if os.path.exists(os.path.join(D["_data"], "DYN_STOP")):
                DR.STOP.set(); return
            med, n = DR.npm_latency(D["_db"])            # 본 가동 npm 지연 기준(5분)을 넘으면 측정을 멈춘다(본 가동 보호)
            if med is not None and n >= DR.LAT_MIN_N and med > DR.LAT_MAX_S:
                with lock:
                    stop_reason.append(f"본 가동 npm 지연 중앙값 {med:.0f}초 > {DR.LAT_MAX_S}초 → 측정 멈춤")
                DR.STOP.set(); return
            if not DR.sha_ok(j["path"], j["sha256"]):
                record({**j, "_w": k}, "sha_mismatch", "", None, time.time(), time.time(), (None, None), {}); continue
            DR.run_job(Dk, {**j, "_w": k}, j["path"], res_dir, record)

    samp = HostSampler(os.path.join(a.out, "host.csv")); samp.start()
    threading.Thread(target=DR.stats_monitor, daemon=True).start()
    DR.log(D, "INFO", f"bench start workers={a.workers} jobs={len(todo)} vols={vols}")
    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(k,)) for k in range(1, a.workers + 1)]
    try:
        [t.start() for t in ths]; [t.join() for t in ths]
    finally:
        t1 = time.time()
        r = subprocess.run([DR.CGCHK, "apply"], capture_output=True, text=True)      # 측정이 끝나면 CPU 2·4 GiB 로 되돌린다
        restored = r.stdout.strip()
        DR.log(D, "INFO", f"bench caps restored: {restored}")
    samp.halt.set(); samp.join(3); DR.STOP.set()
    recf.close()
    # 끝난 뒤: 호스트 전체 남은 것, 모든 볼륨 대조, 차단 규칙·cgroup
    import importlib
    importlib.reload(DR)
    left = DR.leftovers("/nonexistent-bench-jdir")
    vol_ok = {v: DR.store_ok({**D, "container_cache_volume": v})[0] for v in vols}
    ok2, msgs2 = DR.prechecks({**D, "run_allowed": True})
    summ = {"workers": a.workers, "caps_before": caps_before, "caps_applied": caps_applied, "caps_restored_check": restored,
            "caps_after": cg_now(), "started": t0, "ended": t1, "wall_s": round(t1 - t0, 1), "leftovers_after": left, "volumes_ok": vol_ok,
            "prechecks_after": msgs2, "dyn_stop": os.path.exists(os.path.join(D["_data"], "DYN_STOP")), "stop_reason": stop_reason,
            "jobs_left": len(todo)}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    DR.log(D, "INFO", f"bench end workers={a.workers} wall={t1 - t0:.0f}s leftovers={left} vols={vol_ok}")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
