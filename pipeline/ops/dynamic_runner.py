"""동적 분석 실행기 (2026-11-25 승인 2, 그림 5단계). OSSF package-analysis 로 돌리고
결과 JSON 을 {생태계}__{이름}__{버전}__{sha256 앞 12자}.json 으로 저장한다.

잠금 (둘 다 풀려야 실행한다):
  - pipeline.yaml dynamic.run_allowed: false (기본). 사용자가 켜라고 하기 전에는 켜지 않는다. 작업마다 다시 읽는다.
  - dynamic.network_policy 가 allow_logged / offline 이 아니면 실행하지 않는다.
작업마다 실행 직전 확인 (하나라도 아니면 그 자리에서 멈춘다):
  - 컨테이너 차단 규칙 (ops/sandbox_fw.sh check), 분석 이미지 digest, 디스크 여유, Docker 응답
  - 샌드박스 cgroup 상한 (ops/sandbox_cgroup.sh check, 2026-11-25 승인 8): podman 이 샌드박스 cgroup 을 호스트
    libpod_parent 아래에 만들어 docker 의 --cpus/--memory 가 샌드박스에 안 걸리므로 부모에 상한을 건다
  - 실패한 작업은 전체 stderr 를 남긴다(미끼 키 값 가림). 샌드박스 자원은 libpod_parent 에서 직접 잰다
  - 샌드박스 이미지 볼륨(pkgsbx-containers) 안 이미지가 고정한 샌드박스 이미지 하나뿐이고 digest 가 같은지.
    볼륨은 읽기 전용으로 넘길 수 없어(podman 이 상태 DB 를 씀, 2026-11-25 확인) 작업 전후로 대조한다. 작업 뒤 달라지면 멈춘다.
작업 처리:
  - 원본 sha256 대조 (다르거나 없으면 그 건만 '결과 없음')
  - 컨테이너에 넘기는 것: 그 패키지 파일(읽기 전용), 작업마다 새로 만든 결과·로그 폴더, 샌드박스 이미지 볼륨뿐.
    /root, /srv/detect 전체, 인증서·키 폴더는 넘기지 않는다.
  - 컨테이너마다 CPU·메모리·프로세스 수 상한, 제한 시간이 지나면 강제 종료. 끝나면 컨테이너와 임시 폴더를 지운다.
  - 실패·시간 초과는 '결과 없음'으로 남기고 다시 하지 않는다. 컨테이너별 최대 CPU·메모리를 기록한다.
실행: root 로만. systemd 등록 없음.
멈춤 조건 (2026-11-25 승인 10): 작업 전 확인 실패(차단 규칙 사라짐·이미지 digest 다름 등), 작업 뒤 이미지 볼륨이 바뀜,
  작업이 끝났는데 샌드박스(컨테이너·runsc/conmon/podman 프로세스·libpod_parent 의 프로세스·작업 폴더)가 남음,
  1시간 실패율 20% 초과(그 1시간에 끝난 작업 5건 이상일 때), 본 가동 npm 처리 지연 중앙값 5분 초과(최근 30분·30건 이상, 2026-11-25 추가).
  걸리면 run_allowed 를 false 로 바꾸고 data/DYN_STOP 에 사유를 남긴다. 결과 JSON 이 max_result_bytes 를 넘으면 result_too_large.
  DYN_STOP 이 있으면 실행하지 않는다(사용자가 확인하고 지울 때까지). workers 는 1 이어야 한다.
사용: dynamic_runner.py --check | --dry-run | --watch [--limit N]
      dynamic_runner.py --jobs-file J.jsonl --results-dir D --out O.jsonl [--limit N]
          대기열 대신 J 의 작업만 돈다(재현 검증용). 줄마다 {"id","eco","name","version","sha256","path"}. 결과 기록은 O 에 한 줄씩."""
import argparse, hashlib, json, os, re, shutil, sqlite3, subprocess, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
CFG_PATH = "/srv/detect/config/pipeline.yaml"
FW = "/srv/detect/ops/sandbox_fw.sh"
CGCHK = "/srv/detect/ops/sandbox_cgroup.sh"          # 샌드박스 cgroup 상한 (2026-11-25 승인 8)
SB_CG = "/sys/fs/cgroup/libpod_parent"              # podman 이 샌드박스 cgroup 을 만드는 호스트 위치
DECOYS = [(re.compile(r'(AWS_ACCESS_KEY_ID=)[^"\s,\]]+'), r"\1<decoy-redacted>"),   # OSSF 가 샌드박스에 넣는 무작위 미끼 키
          (re.compile(r'(AWS_SECRET_ACCESS_KEY=)[^"\s,\]]+'), r"\1<decoy-redacted>"),
          (re.compile(r"AKIA[0-9A-Z]{16}"), "<decoy-redacted>")]
ECO_OSSF = {"npm": "npm", "pypi": "pypi", "gem": "rubygems"}
POLICIES = {"allow_logged", "offline"}
RUN_COLS = [("run_started_at", "REAL"), ("run_ended_at", "REAL"), ("run_status", "TEXT"), ("run_detail", "TEXT"), ("result_file", "TEXT"),
            ("pkg_path", "TEXT"), ("run_stats", "TEXT")]
STOP = threading.Event()
# 멈춤 조건 (2026-11-25 승인 10): 걸리면 run_allowed 를 false 로 바꾸고 data/DYN_STOP 에 사유를 남긴다. 실행기는 다시 켜지 않는다
FAIL_STATUSES = {"timeout", "crash", "parse_error", "infra_error", "result_too_large"}    # 실제로 돈 작업의 실패 (원본 없음·sha 불일치는 세지 않음)
FAIL_WINDOW, FAIL_MAX_RATE, FAIL_MIN_N = 3600, 0.20, 5                   # 1시간, 20% 초과, 그 1시간에 끝난 작업이 5건 이상일 때 판단
RECENT, RECENT_LOCK = [], threading.Lock()
QUEUE_MAX_AGE_S = 48 * 3600                                              # 대기열에서 48시간 넘게 밀린 것은 버린다
LAT_WINDOW_S, LAT_MAX_S, LAT_MIN_N = 1800, 300, 30                        # 본 가동 npm 처리 지연: 최근 30분, 중앙값 300초 초과, 30건 이상일 때


def npm_latency(db_path):
    """본 가동 npm 처리 지연(발견→채점 끝, 초)의 최근 30분 중앙값과 건수. state.sqlite 를 읽기 전용으로 연다."""
    try:
        c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        v = sorted(r[0] for r in c.execute("SELECT done_at - discovered_at FROM items WHERE eco='npm' AND done_at > ? "
                                           "AND discovered_at IS NOT NULL", (time.time() - LAT_WINDOW_S,)))
        c.close()
    except Exception:
        return None, 0
    return (v[len(v) // 2] if v else None), len(v)
PEAK, PEAK_LOCK = {}, threading.Lock()          # 컨테이너 이름 -> (최대 CPU%, 최대 메모리 MiB)


def load_cfg():
    import yaml
    c = yaml.safe_load(open(CFG_PATH, encoding="utf-8"))
    return c, c.get("dynamic") or {}


def log(D, level, msg):
    with open(os.path.join(D["_logs"], "dynamic_runner.log"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} {level} {msg}\n")


def sh(cmd, timeout=60):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def store_images(D):
    """샌드박스 이미지 볼륨 안 이미지 목록 [(id, digest)] (호스트에서 podman 메타데이터 파일을 읽는다)."""
    r = sh(["docker", "volume", "inspect", D.get("container_cache_volume", "pkgsbx-containers"), "--format", "{{.Mountpoint}}"])
    if r.returncode != 0:
        return None
    p = os.path.join(r.stdout.strip(), "storage", "overlay-images", "images.json")
    try:
        return sorted((i["id"], i.get("digest")) for i in json.load(open(p, encoding="utf-8")))
    except Exception:
        return None


def store_records(D):
    """샌드박스 저장소(podman) 안에 남은 컨테이너 기록 [(id, 이름, 레이어)] — 호스트에서 메타데이터 파일을 읽는다 (2026-11-29)."""
    r = sh(["docker", "volume", "inspect", D.get("container_cache_volume", "pkgsbx-containers"), "--format", "{{.Mountpoint}}"])
    if r.returncode != 0:
        return None
    p = os.path.join(r.stdout.strip(), "storage", "overlay-containers", "containers.json")
    try:
        return [(c["id"], ",".join(c.get("names") or []), c.get("layer")) for c in json.load(open(p, encoding="utf-8"))]
    except FileNotFoundError:
        return []
    except Exception:
        return None


def store_clean(D):
    """기록만 남은 샌드박스 컨테이너를 지운다 (2026-11-29 사용자 결정 3). 시간 초과로 바깥 컨테이너를 강제로 끝내면 안쪽 podman 기록과
    그 쓰기 레이어가 저장소에 남는다(11-28: 8.8 GB). 같은 분석 이미지(digest 고정)를 네트워크 없이 띄워 podman rm -f 만 한다.
    반환 (지운 기록 수, 지운 레이어 바이트, 오류 또는 None)."""
    recs = store_records(D)
    if recs is None:
        return 0, 0, "저장소 기록을 읽지 못함"
    if not recs:
        return 0, 0, None
    mp = sh(["docker", "volume", "inspect", D.get("container_cache_volume", "pkgsbx-containers"), "--format", "{{.Mountpoint}}"]).stdout.strip()
    nbytes = 0
    for _, _, layer in recs:
        lp = os.path.join(mp, "storage", "overlay", layer or "")
        if layer and os.path.isdir(lp):
            r = sh(["du", "-sb", lp], timeout=300)
            try:
                nbytes += int(r.stdout.split()[0])
            except Exception:
                pass
    r = sh(["docker", "run", "--rm", "--privileged", "--network", "none", "--name", f"pkgsbx-storeclean-{uuid.uuid4().hex[:6]}",
            "-v", f"{D.get('container_cache_volume', 'pkgsbx-containers')}:/var/lib/containers", "--entrypoint", "podman",
            D["analysis_image"], "rm", "-f"] + [x[0] for x in recs], timeout=300)
    left = store_records(D)
    if r.returncode != 0 or left is None or left:
        return len(recs), nbytes, f"podman rm rc={r.returncode}, 남은 기록 {left if left is None else len(left)}: {r.stderr.strip()[-200:]}"
    return len(recs), nbytes, None


def store_ok(D):
    want = D.get("sandbox_image", "").rsplit("@", 1)[-1]
    imgs = store_images(D)
    return imgs is not None and len(imgs) == 1 and imgs[0][1] == want, imgs


def prechecks(D, need_unlocked=True, check_latency=True):
    """check_latency=False (2026-11-27 사용자 결정 2): npm 지연은 멈춤 조건이 아니라 '대기'로 run_pool 이 따로 다룬다."""
    msgs, ok = [], True
    if need_unlocked and D.get("run_allowed") is not True:
        ok = False; msgs.append("잠김: dynamic.run_allowed 가 true 가 아님")
    if os.path.exists(os.path.join(D["_data"], "DYN_STOP")):
        ok = False; msgs.append("멈춤 기록 있음: data/DYN_STOP (사용자가 확인하고 지울 때까지 실행하지 않음)")
    if int(D.get("workers", 1)) != 1:
        ok = False; msgs.append(f"workers 가 1 이 아님 ({D.get('workers')}) — 작업 뒤 남은 것 확인이 차례 실행을 전제로 한다")
    if D.get("_db") and check_latency:   # 본 가동 npm 처리 지연 (--check 표시용. 상시 실행은 run_pool 의 대기 규칙을 쓴다)
        med, n = npm_latency(D["_db"])
        if med is not None and n >= LAT_MIN_N and med > LAT_MAX_S:
            ok = False; msgs.append(f"본 가동 npm 처리 지연 중앙값 {med:.0f}초 > {LAT_MAX_S}초 (최근 {LAT_WINDOW_S // 60}분 {n}건)")
        else:
            msgs.append(f"본 가동 npm 지연 중앙값 {med if med is None else round(med)}초 ({n}건) OK")
    if need_unlocked and D.get("network_policy") not in POLICIES:
        ok = False; msgs.append(f"잠김: dynamic.network_policy 가 정해지지 않음 ({D.get('network_policy')!r})")
    r = sh([FW, "check"])
    if r.returncode != 0:
        ok = False; msgs.append("차단 규칙 없음 또는 바뀜")
    else:
        msgs.append("차단 규칙 OK")
    r = sh([CGCHK, "check"])
    if r.returncode != 0:
        ok = False; msgs.append("샌드박스 cgroup 상한 없음 또는 바뀜")
    else:
        msgs.append("샌드박스 cgroup 상한 OK")
    m = re.fullmatch(r"(.+)@(sha256:[0-9a-f]{64})", D.get("analysis_image", ""))
    if not m:
        ok = False; msgs.append("분석 이미지가 digest 고정 형식이 아님")
    else:
        r = sh(["docker", "image", "inspect", m.group(1) + ":latest", "--format", "{{json .RepoDigests}}"])
        have = json.loads(r.stdout or "[]") if r.returncode == 0 else []
        if not any(x.endswith(m.group(2)) for x in have):
            ok = False; msgs.append("분석 이미지 digest 불일치 또는 없음")
        else:
            msgs.append("분석 이미지 digest OK")
    good, imgs = store_ok(D)
    if not good:
        ok = False; msgs.append(f"샌드박스 이미지 볼륨이 고정값과 다름: {imgs}")
    else:
        msgs.append("샌드박스 이미지 볼륨 OK")
    free = shutil.disk_usage(D["_data"]).free / 2**30
    if free < float(D.get("min_free_gib", 80)):
        ok = False; msgs.append(f"디스크 여유 {free:.0f} GiB < {D.get('min_free_gib')} GiB")
    else:
        msgs.append(f"디스크 여유 {free:.0f} GiB")
    if sh(["docker", "info", "--format", "{{.ServerVersion}}"]).returncode != 0:
        ok = False; msgs.append("Docker 응답 없음")
    return ok, msgs


def safe_name(eco, name):
    n = name.replace("/", "@") if eco == "npm" else name
    return re.sub(r"[^A-Za-z0-9@._+-]", "_", n)


def sandbox_image_args(img):
    """OSSF 는 샌드박스 이미지 이름을 항상 '<이미지>:<태그>' 로 이어 붙인다(태그 없으면 latest, internal/sandbox/sandbox.go
    imageWithTag). digest 참조를 그대로 넘기면 '…@sha256:<hex>:latest' 가 되어 podman create 가 실패한다(2026-11-25 확인).
    digest 고정을 유지하려고 '<저장소>@sha256' 와 태그 '<hex>' 로 나눠 넘긴다 → '<저장소>@sha256:<hex>'."""
    m = re.fullmatch(r"([a-z0-9./_-]+)@sha256:([0-9a-f]{64})", img)
    if not m:
        raise ValueError(f"sandbox_image 는 '<저장소>@sha256:<64자리 hex>' 여야 한다: {img}")
    return ["-sandbox-image", m.group(1) + "@sha256", "-image-tag", m.group(2)]


def docker_cmd(D, job, cname, jdir, pkg_path):
    mount_pkg = "/" + os.path.basename(pkg_path)
    cmd = ["docker", "run", "--name", cname, "--rm", "--cgroupns=host", "--privileged",
           "--network", "none" if D["network_policy"] == "offline" else "bridge",
           "--cpus", str(D.get("cpus", 2)), "--memory", str(D.get("memory", "4g")), "--memory-swap", str(D.get("memory", "4g")),
           "--pids-limit", str(D.get("pids_limit", 4096)),
           "-v", f"{D.get('container_cache_volume', 'pkgsbx-containers')}:/var/lib/containers",
           "-v", f"{pkg_path}:{mount_pkg}:ro"]
    for sub, target in (("results", "/results"), ("staticResults", "/staticResults"), ("writeResults", "/writeResults"),
                        ("tmp", "/tmp"), ("analyzedPackages", "/analyzedPackages"), ("straceLogs", "/straceLogs")):
        cmd += ["-v", f"{os.path.join(jdir, sub)}:{target}"]
    cmd += [D["analysis_image"], "analyze", "-mode", "dynamic",
            "-dynamic-bucket", "file:///results/", "-file-writes-bucket", "file:///writeResults/",
            "-static-bucket", "file:///staticResults/", "-analyzed-pkg-bucket", "file:///analyzedPackages/",
            "-execution-log-bucket", "file:///results",
            "-ecosystem", ECO_OSSF[job["eco"]], "-package", job["name"], "-version", job["version"],
            "-local", mount_pkg] + sandbox_image_args(D["sandbox_image"])
    if D.get("nopull"):
        cmd.append("-nopull")
    if D["network_policy"] == "offline":
        cmd.append("-offline")
    return cmd


def find_result(jdir, cap):
    best = None
    for root, _, files in os.walk(os.path.join(jdir, "results")):
        for f in files:
            p = os.path.join(root, f)
            if not f.endswith(".json") or os.path.getsize(p) > cap:
                continue
            try:
                obj = json.load(open(p, encoding="utf-8"))
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("Analysis"), dict):
                best = p if best is None or os.path.getmtime(p) > os.path.getmtime(best) else best
    return best


def oversized_results(jdir, cap):
    """크기 상한을 넘어 읽지 않은 결과 JSON 크기들 (실행 기록 파일 제외). 내용은 열지 않는다."""
    out = []
    for root, _, files in os.walk(os.path.join(jdir, "results")):
        for f in files:
            p = os.path.join(root, f)
            if f.endswith(".json") and not f.startswith("execution-log") and os.path.getsize(p) > cap:
                out.append(os.path.getsize(p))
    return out


def _mem_mib(s):
    m = re.match(r"([\d.]+)\s*([KMG]i?B)", s)
    if not m:
        return 0.0
    return float(m.group(1)) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "KB": 1 / 1024, "MB": 1, "GB": 1024}.get(m.group(2), 1)


def stats_monitor():
    while not STOP.is_set():
        r = sh(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"], timeout=30)
        for line in r.stdout.splitlines():
            parts = line.split("|")
            if len(parts) == 3 and parts[0].startswith("pkgsbx-"):
                cpu = float(parts[1].rstrip("%") or 0); mem = _mem_mib(parts[2].split("/")[0].strip())
                with PEAK_LOCK:
                    c0, m0 = PEAK.get(parts[0], (0.0, 0.0)); PEAK[parts[0]] = (max(c0, cpu), max(m0, mem))
        STOP.wait(2)


def _cg_read(name):
    try:
        return open(os.path.join(SB_CG, name), encoding="utf-8").read()
    except Exception:
        return ""


def _cg_kv(name):
    out = {}
    for line in _cg_read(name).splitlines():
        p = line.split()
        if len(p) == 2 and p[1].isdigit():
            out[p[0]] = int(p[1])
    return out


def _cg_int(name):
    s = _cg_read(name).strip()
    return int(s) if s.isdigit() else None


class SandboxMonitor(threading.Thread):
    """샌드박스 쪽 자원(호스트 libpod_parent 전체)을 0.5초마다 읽는다. workers 1 이면 작업 하나의 값이다.
    docker stats 의 값은 바깥 분석 컨테이너만의 값이라 샌드박스가 빠진다(2026-11-25 확인)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.mem = self.pids = 0
        self.cores_max = 0.0
        self.c0, self.e0, self.p0 = _cg_kv("cpu.stat"), _cg_kv("memory.events"), _cg_kv("pids.events")
        self.t0 = time.monotonic()

    def run(self):
        last_u, last_t = self.c0.get("usage_usec", 0), self.t0
        while not self.halt.wait(0.5):
            m, p = _cg_int("memory.current"), _cg_int("pids.current")
            self.mem = max(self.mem, m or 0); self.pids = max(self.pids, p or 0)
            u, t = _cg_kv("cpu.stat").get("usage_usec", last_u), time.monotonic()
            if t - last_t >= 1.0:
                self.cores_max = max(self.cores_max, (u - last_u) / 1e6 / (t - last_t)); last_u, last_t = u, t

    def result(self):
        self.halt.set(); self.join(2)
        c1, e1, p1 = _cg_kv("cpu.stat"), _cg_kv("memory.events"), _cg_kv("pids.events")
        wall = max(time.monotonic() - self.t0, 1e-6)
        return {"sb_peak_mem_mib": round(self.mem / 2**20, 1), "sb_peak_tasks": self.pids,
                "sb_cpu_avg_cores": round((c1.get("usage_usec", 0) - self.c0.get("usage_usec", 0)) / 1e6 / wall, 2),
                "sb_cpu_max_cores_1s": round(self.cores_max, 2),
                "sb_throttled_s": round((c1.get("throttled_usec", 0) - self.c0.get("throttled_usec", 0)) / 1e6, 1),
                "sb_mem_max_events": e1.get("max", 0) - self.e0.get("max", 0),
                "sb_oom_kill": e1.get("oom_kill", 0) - self.e0.get("oom_kill", 0),
                "sb_pids_max_events": p1.get("max", 0) - self.p0.get("max", 0)}


def _txt(x):
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")


def save_stderr(D, job, text):
    """실패한 작업의 전체 stderr 를 남긴다(미끼 키 값은 가림, 2 MB 넘으면 앞뒤 1 MB 씩)."""
    d = D.get("_stderr_dir")
    if not d or not text:
        return None
    os.makedirs(d, mode=0o750, exist_ok=True)
    for rx, rep in DECOYS:
        text = rx.sub(rep, text)
    if len(text) > 2_000_000:
        text = text[:1_000_000] + "\n...[중략]...\n" + text[-1_000_000:]
    p = os.path.join(d, f"{job['id']}.stderr.txt")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(p + ".tmp", p)
    return p


def run_job(D, job, pkg_path, results_dir, record):
    """한 건 실행. record(job, status, detail, out_file, t0, t1, peak, extra) 로 결과를 남긴다."""
    t0 = time.time()
    status, detail, out_file, errfile = "no_result", "", None, None
    jid = f"{job['id']}-{uuid.uuid4().hex[:6]}"
    jdir = os.path.join(D["work_dir"], jid)
    cname = f"pkgsbx-{jid}"
    mon = SandboxMonitor(); mon.start()
    try:
        for sub in ("results", "staticResults", "writeResults", "tmp", "analyzedPackages", "straceLogs"):
            os.makedirs(os.path.join(jdir, sub), mode=0o700, exist_ok=True)
        try:
            r = subprocess.run(docker_cmd(D, job, cname, jdir, pkg_path), capture_output=True, text=True, timeout=float(D.get("kill_after_s", 330)))
            res = find_result(jdir, int(D.get("max_result_bytes", 5 * 2**20)))
            if res:
                out_file = os.path.join(results_dir, f"{job['eco']}__{safe_name(job['eco'], job['name'])}__{job['version']}__{job['sha256'][:12]}.json")
                shutil.copyfile(res, out_file + ".tmp"); os.replace(out_file + ".tmp", out_file)
                status = "ok"
            else:
                big = oversized_results(jdir, int(D.get("max_result_bytes", 5 * 2**20)))
                if big:       # 결과는 나왔지만 크기 상한을 넘어 받지 않음 (2026-11-25: 이전에는 parse_error 로 남았다)
                    status, detail = "result_too_large", f"rc={r.returncode} 결과 {max(big)} B > 상한 {int(D.get('max_result_bytes', 5 * 2**20))} B"
                else:
                    status, detail = ("crash" if r.returncode else "parse_error"), f"rc={r.returncode} {r.stderr[-300:]}"
                errfile = save_stderr(D, job, r.stderr + (("\n[stdout]\n" + r.stdout) if r.stdout else ""))
        except subprocess.TimeoutExpired as e:
            status, detail = "timeout", f">{D.get('kill_after_s', 330)}s"
            sh(["docker", "kill", cname])
            errfile = save_stderr(D, job, _txt(e.stderr) + (("\n[stdout]\n" + _txt(e.stdout)) if e.stdout else ""))
    except Exception as e:
        status, detail = "infra_error", f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        sh(["docker", "rm", "-f", cname])
        shutil.rmtree(jdir, ignore_errors=True)
    extra = mon.result()
    extra["stderr_file"] = errfile
    with PEAK_LOCK:
        peak = PEAK.pop(cname, (None, None))
    good, imgs = store_ok(D)                       # 작업 뒤 이미지 볼륨 대조 — 달라지면 전체 멈춤
    if not good:
        lock_off(D, f"작업 뒤 샌드박스 이미지 볼륨이 바뀜 {imgs} (job={job['id']})")
    left = leftovers(jdir)                         # 작업 뒤 호스트에 샌드박스가 남았는가
    extra["leftovers"] = left or None
    cleaned = None
    if not left:                                   # 살아 있는 것은 없고 저장소에 기록만 남은 경우 → 지운다 (2026-11-29 결정 3)
        n, nb, err = store_clean(D)
        if n or err:
            cleaned = {"records": n, "bytes": nb, "error": err}
            extra["store_cleaned"] = cleaned
            with open(os.path.join(D["_data"], "store_cleanup.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "job": job["id"], "eco": job["eco"], "status": status, **cleaned}, ensure_ascii=False) + "\n")
            log(D, "INFO" if not err else "ERROR", f"샌드박스 저장소에 남은 컨테이너 기록 {n}개 ({nb / 2**30:.2f} GiB) "
                                                  + ("지움" if not err else f"지우지 못함: {err}") + f" (job={job['id']} {status})")
            if not err:
                good2, imgs2 = store_ok(D)             # 지운 뒤 매번 이미지 수·digest 확인
                if not good2:
                    err = f"지운 뒤 이미지 대조 실패 {imgs2}"
                    log(D, "ERROR", err)
                    cleaned["error"] = err
    record(job, status, detail, out_file, t0, time.time(), peak, extra)
    log(D, "INFO", f"job={job['id']} {job['eco']} status={status} {time.time() - t0:.0f}s outer_peak_cpu={peak[0]} outer_peak_mem_mib={peak[1]} "
                   f"sb_mem_mib={extra['sb_peak_mem_mib']} sb_cpu_avg={extra['sb_cpu_avg_cores']} sb_oom_kill={extra['sb_oom_kill']} store_ok={good}")
    if left:
        lock_off(D, f"작업이 끝났는데 샌드박스가 남음: {left} (job={job['id']})")
    elif cleaned and cleaned.get("error"):
        lock_off(D, f"샌드박스 저장소의 남은 컨테이너 기록을 지우지 못했거나 지운 뒤 이미지가 달라짐: {cleaned['error']} (job={job['id']})")
    failure_rate_check(D, status)


def lock_off(D, reason):
    """멈춤 조건에 걸림: 멈추고, pipeline.yaml 의 run_allowed 를 false 로 바꾸고, data/DYN_STOP 에 사유를 남긴다. 다시 켜지 않는다."""
    STOP.set()
    try:
        with open(CFG_PATH, "r+", encoding="utf-8") as f:     # 제자리에서 고쳐 소유자·권한을 그대로 둔다
            s = f.read()
            s2 = re.sub(r"(?m)^(  run_allowed: )true(  )?", lambda m: m.group(1) + "false" + (" " if m.group(2) else ""), s, count=1)
            if s2 != s:
                f.seek(0); f.write(s2); f.truncate()
    except Exception as e:
        log(D, "ERROR", f"run_allowed 를 끄지 못함: {type(e).__name__}: {e}")
    with open(os.path.join(D["_data"], "DYN_STOP"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} {reason}\n")
    log(D, "ERROR", f"멈춤 조건: {reason} → run_allowed=false, data/DYN_STOP")


def leftovers(jdir, wait_s=10):
    """작업 뒤 호스트에 남은 것: pkgsbx 컨테이너, runsc·conmon·podman 프로세스, libpod_parent 아래 프로세스, 작업 폴더.
    workers 1 (차례 실행) 이 전제다. 정리가 끝나기를 최대 wait_s 초 기다린다."""
    me = os.getpid()
    for _ in range(wait_s):
        issues = []
        r = sh(["docker", "ps", "-aq", "--filter", "name=pkgsbx-"])
        if r.stdout.strip():
            issues.append(f"pkgsbx 컨테이너 {len(r.stdout.split())}개")
        procs = []
        for p in os.listdir("/proc"):
            if not p.isdigit() or int(p) == me:
                continue
            try:
                exe = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0", 1)[0].decode("utf-8", "replace").rsplit("/", 1)[-1]
            except Exception:
                continue
            if "runsc" in exe or exe in ("conmon", "podman"):
                procs.append(f"{p}:{exe}")
        if procs:
            issues.append(f"샌드박스 프로세스 {procs[:5]}")
        live = []
        for root, _, files in os.walk(SB_CG):
            if "cgroup.procs" in files:
                try:
                    if open(os.path.join(root, "cgroup.procs")).read().strip():
                        live.append(root)
                except Exception:
                    pass
        if live:
            issues.append(f"샌드박스 cgroup 에 프로세스 {live[:3]}")
        if os.path.exists(jdir):
            issues.append(f"작업 폴더 남음 {jdir}")
        if not issues:
            return []
        time.sleep(1)
    return issues


def failure_rate_check(D, status):
    now = time.time()
    with RECENT_LOCK:
        RECENT.append((now, status in FAIL_STATUSES))
        RECENT[:] = [x for x in RECENT if now - x[0] <= FAIL_WINDOW]
        n, f = len(RECENT), sum(1 for x in RECENT if x[1])
    if n >= FAIL_MIN_N and f / n > FAIL_MAX_RATE:
        lock_off(D, f"1시간 실패율 {f}/{n} = {f / n:.0%} > 20%")


def sha_ok(path, sha):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == sha


def run_pool(D0, P, get_jobs, record, results_dir, limit=None, stderr_dir=None, idle_wait=None):
    """잠금·확인을 매번 하며 작업을 돌린다. get_jobs(n) 은 다음 작업 목록.
    idle_wait 가 없으면(작업 파일 모드) 목록이 비면 끝. 있으면(대기열 상시 모드) 대기열이 비어도 끝내지 않고 idle_wait 초마다 다시 본다
    (2026-11-26 고침: 대기열이 잠깐 비었을 때 상시 실행기가 끝나 버렸다)."""
    threading.Thread(target=stats_monitor, daemon=True).start()
    done = 0
    with ThreadPoolExecutor(max_workers=int(D0.get("workers", 2))) as ex:
        running = set()
        hold = HoldGate(P)
        while not STOP.is_set():
            _, D = load_cfg(); D["_data"], D["_logs"], D["_db"] = P["data"], P["logs"], P["db"]
            D["_stderr_dir"] = stderr_dir
            ok, msgs = prechecks(D, check_latency=False)
            if not ok:
                bad = [m for m in msgs if not (m.endswith("OK") or m.startswith("디스크 여유 ") and "<" not in m)]
                if all(m.startswith("잠김: dynamic.run_allowed") or m.startswith("멈춤 기록 있음") for m in bad):
                    log(D, "INFO", "끝: " + " / ".join(bad))            # 잠금이 걸렸거나 이미 멈춤 기록이 있음
                else:
                    lock_off(D, "작업 전 확인 실패: " + " / ".join(bad))
                print("멈춤:", msgs); break
            running = {f for f in running if not f.done()}
            if hold.update(D):                  # 유입 급증으로 대기: 새 작업만 받지 않는다(돌던 작업은 끝까지)
                STOP.wait(10)
                continue
            free = int(D.get("workers", 2)) - len(running)
            if limit is not None:
                free = min(free, limit - done)
            jobs = get_jobs(free) if free > 0 else []
            if not jobs and not running:
                if idle_wait is None or (limit is not None and done >= limit):
                    break
                STOP.wait(idle_wait)
                continue
            for job, pkg in jobs:
                running.add(ex.submit(run_job, {**D}, job, pkg, results_dir, record)); done += 1
            time.sleep(3)
        for f in running:
            f.result()
        hold.close(D0 if "_logs" in D0 else {**D0, "_logs": P["logs"]})
    STOP.set()


class HoldGate:
    """유입 급증으로 대기 (2026-11-27 사용자 결정 2). 멈춤 기록(DYN_STOP)을 남기지 않는다.
    - 본 가동 npm 지연 중앙값(최근 30분, 30건 이상)이 300초를 넘으면 새 작업을 받지 않는다. 돌던 작업은 끝까지 돈다.
    - 지연이 180초 아래로 10분 동안 이어지면 다시 받는다. 30초마다 잰다.
    - 시작·끝을 로그에 '유입 급증으로 대기 시작/끝' 으로 남기고 data/dyn_hold.jsonl 에 한 줄씩, 대기 중에는 data/DYN_HOLD 를 둔다(상태 화면용).
    그 밖의 멈춤 조건(차단 규칙·digest·잔존 프로세스·실패율·디스크 등)은 그대로 DYN_STOP 을 남기고 사람을 기다린다."""
    ON_S, OFF_S, CLEAR_S, EVERY_S = LAT_MAX_S, 180, 600, 30

    def __init__(self, P):
        self.flag, self.rec = os.path.join(P["data"], "DYN_HOLD"), os.path.join(P["data"], "dyn_hold.jsonl")
        self.since = self.below = None
        self.t = 0.0
        self.med_max = 0.0
        if os.path.exists(self.flag):            # 이전 실행이 대기 중에 끝났으면 그 대기를 이어간다
            try:
                self.since = json.load(open(self.flag, encoding="utf-8"))["since"]
            except Exception:
                self.since = time.time()

    def update(self, D):
        now = time.time()
        if now - self.t < self.EVERY_S:
            return self.since is not None
        self.t = now
        med, n = npm_latency(D["_db"])
        high = med is not None and n >= LAT_MIN_N and med > self.ON_S
        low = med is None or n < LAT_MIN_N or med < self.OFF_S
        if self.since is None:
            if high:
                self.since, self.below, self.med_max = now, None, med
                json.dump({"since": now, "med": med, "n": n}, open(self.flag, "w", encoding="utf-8"))
                log(D, "INFO", f"유입 급증으로 대기 시작: 본 가동 npm 지연 중앙값 {med:.0f}초 > {self.ON_S}초 (최근 {LAT_WINDOW_S // 60}분 {n}건) — 새 작업을 받지 않음")
            return self.since is not None
        self.med_max = max(self.med_max, med or 0)
        if low:
            self.below = self.below or now
            if now - self.below >= self.CLEAR_S:
                self._end(D, now, f"지연 {self.OFF_S}초 아래로 {self.CLEAR_S // 60}분 유지 (지금 {med if med is None else round(med)}초)")
        else:
            self.below = None
        return self.since is not None

    def _end(self, D, now, why):
        with open(self.rec, "a", encoding="utf-8") as f:
            f.write(json.dumps({"start": self.since, "end": now, "seconds": round(now - self.since), "med_max": round(self.med_max), "end_reason": why}, ensure_ascii=False) + "\n")
        log(D, "INFO", f"유입 급증으로 대기 끝: {now - self.since:.0f}초 대기, 최대 지연 {self.med_max:.0f}초 — {why}. 다시 받음")
        self.since = self.below = None
        try:
            os.remove(self.flag)
        except FileNotFoundError:
            pass

    def close(self, D):
        """실행기가 끝날 때: 대기 중이었으면 DYN_HOLD 는 남겨 다음 실행이 이어받게 한다(로그만)."""
        if self.since is not None:
            log(D, "INFO", f"실행기 끝 — 유입 급증 대기 중({time.time() - self.since:.0f}초째), 다음 실행이 이어받음")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true"); g.add_argument("--dry-run", action="store_true"); g.add_argument("--watch", action="store_true")
    g.add_argument("--jobs-file")
    ap.add_argument("--results-dir"); ap.add_argument("--out"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("root 로만 실행한다")
    cfg, D = load_cfg()
    P = cfg["paths"]
    D["_data"], D["_logs"], D["_db"] = P["data"], P["logs"], P["db"]
    if a.jobs_file:                                                   # 재현 검증: 대기열을 건드리지 않는다
        if not (a.results_dir and a.out):
            sys.exit("--results-dir 와 --out 이 필요하다")
        os.makedirs(a.results_dir, exist_ok=True); os.makedirs(D["work_dir"], exist_ok=True)
        done_ids = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
        todo = [j for j in map(json.loads, open(a.jobs_file, encoding="utf-8")) if j["id"] not in done_ids]
        lock = threading.Lock()

        def get_jobs(n):
            out = []
            while todo and len(out) < n:
                j = todo.pop(0)
                if not os.path.isfile(j["path"]) or not sha_ok(j["path"], j["sha256"]):
                    record(j, "sha_mismatch", "원본 없음 또는 sha256 불일치", None, time.time(), time.time(), (None, None), {}); continue
                out.append((j, j["path"]))
            return out

        def record(job, status, detail, out_file, t0, t1, peak, extra=None):
            with lock, open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": job["id"], "eco": job["eco"], "status": status, "detail": detail[:300], "result_file": out_file,
                                    "seconds": round(t1 - t0, 1), "outer_peak_cpu_pct": peak[0], "outer_peak_mem_mib": peak[1],
                                    **(extra or {}), "started": t0, "ended": t1}, ensure_ascii=False) + "\n")
        log(D, "INFO", f"jobs-file start {a.jobs_file} todo={len(todo)} limit={a.limit}")
        run_pool(D, P, get_jobs, record, a.results_dir, a.limit,
                 stderr_dir=os.path.join(os.path.dirname(os.path.abspath(a.out)), "stderr"))
        log(D, "INFO", "jobs-file end")
        return
    qdb = os.path.join(P["data"], "dynamic_queue.sqlite")
    q = sqlite3.connect(qdb, timeout=60, check_same_thread=False)
    have = {r[1] for r in q.execute("PRAGMA table_info(queue)")}
    for c, t in RUN_COLS:
        if c not in have:
            q.execute(f"ALTER TABLE queue ADD COLUMN {c} {t}")
    q.commit()
    st = sqlite3.connect(f"file:{P['db']}?mode=ro", uri=True, timeout=60, check_same_thread=False)
    qlock = threading.Lock()

    def next_jobs(n):
        out = []
        with qlock:
            # 48시간 넘게 밀린 것은 버린다 (2026-11-25 승인 10 수정)
            cut = time.time() - QUEUE_MAX_AGE_S
            nd = q.execute("UPDATE queue SET status='dropped', run_status='expired_48h', run_ended_at=? WHERE status='queued' AND enqueued_at < ?",
                           (time.time(), cut)).rowcount
            if nd:
                log(D, "INFO", f"대기 48시간 넘은 {nd}건 버림")
            # 순서: 판 2 앞순위 → 행동 신호 많은 것 → 같으면 최근 것 (2026-11-25 승인 10 수정)
            rows = q.execute("SELECT qid, item_id, eco, name, version, sha256, pkg_path FROM queue WHERE status='queued' "
                             "ORDER BY (source='front') DESC, signals DESC, enqueued_at DESC, qid DESC LIMIT ?", (n,)).fetchall()
            for qid, iid, eco, name, ver, sha, pkg in rows:
                job = {"id": qid, "item_id": iid, "eco": eco, "name": name, "version": ver, "sha256": sha}
                if pkg:                                              # 무작위 유입 표본: 다시 받은 원본
                    p = pkg
                else:
                    r = st.execute("SELECT path FROM items WHERE id=?", (iid,)).fetchone()
                    p = r[0] if r else None
                if not p or not os.path.isfile(p) or not sha_ok(p, sha):
                    q.execute("UPDATE queue SET status='no_result', run_status=?, run_detail=?, run_ended_at=? WHERE qid=?",
                              ("missing_original" if not p or not os.path.isfile(p) else "sha_mismatch", "원본 없음 또는 sha256 불일치", time.time(), qid))
                    continue
                q.execute("UPDATE queue SET status='running', run_started_at=? WHERE qid=?", (time.time(), qid))
                out.append((job, p))
            q.commit()
        return out

    def record(job, status, detail, out_file, t0, t1, peak, extra=None):
        if extra and extra.get("stderr_file"):
            detail = f"{detail[:400]} | stderr={extra['stderr_file']}"
        stats = json.dumps({"seconds": round(t1 - t0, 1), "outer_peak_cpu_pct": peak[0], "outer_peak_mem_mib": peak[1],
                            **{k: v for k, v in (extra or {}).items() if k != "stderr_file"}}, ensure_ascii=False)
        with qlock:
            q.execute("UPDATE queue SET status=?, run_ended_at=?, run_status=?, run_detail=?, result_file=?, run_stats=? WHERE qid=?",
                      ("done" if status == "ok" else "no_result", t1, status, detail[:500], out_file, stats, job["id"])); q.commit()

    if a.check or a.dry_run:
        ok, msgs = prechecks(D)
        print("실행 가능" if ok else "실행 안 함", "|", " / ".join(msgs))
        if a.dry_run:
            with qlock:
                row = q.execute("SELECT qid, item_id, eco, name, version, sha256 FROM queue WHERE status='queued' ORDER BY (source='front') DESC, signals DESC, enqueued_at DESC, qid DESC LIMIT 1").fetchone()
            if row:
                job = dict(zip(("id", "item_id", "eco", "name", "version", "sha256"), row))
                r = st.execute("SELECT path FROM items WHERE id=?", (job["item_id"],)).fetchone()
                if r and r[0] and os.path.isfile(r[0]):
                    demo = {**D, "network_policy": D.get("network_policy") or "allow_logged"}
                    cmd = docker_cmd(demo, job, "pkgsbx-DRYRUN", os.path.join(D["work_dir"], "DRYRUN"), r[0])
                    print("docker 마운트:", [cmd[i + 1] for i, x in enumerate(cmd) if x == "-v"])
        return
    os.makedirs(D["work_dir"], exist_ok=True); os.makedirs(D["results_dir"], exist_ok=True)
    with qlock:                                                      # 실패율 판단: 지난 1시간 기록을 이어받는다
        for t_end, rs in q.execute("SELECT run_ended_at, run_status FROM queue WHERE run_ended_at > ? AND run_status NOT IN "
                                   "('missing_original','sha_mismatch')", (time.time() - FAIL_WINDOW,)):
            RECENT.append((t_end, rs in FAIL_STATUSES))
    log(D, "INFO", f"watch start limit={a.limit}")
    run_pool(D, P, next_jobs, record, D["results_dir"], limit=a.limit, stderr_dir=os.path.join(P["logs"], "dynamic_stderr"),
             idle_wait=None if a.limit else 30)
    log(D, "INFO", "watch end")


if __name__ == "__main__":
    main()
