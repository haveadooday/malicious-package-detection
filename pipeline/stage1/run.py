"""파이프라인 실행기. 수집 → 내려받기(크기 상한·해시 대조·중복 제외) → 정적 추출(venv_feat) → 이름 피처·채점 → 저장 → 보존 처리.
모든 패키지의 점수·피처를 저장한다(임계값 미만 포함). 경보 등급은 생태계별 임계값, 전체 임계값 4개 결과도 함께 저장.
보존: 1·2순위 원본만 남기고 나머지는 채점 직후 삭제한다(sha256·피처·점수·이름·버전·수집 시각은 DB에 남는다).
사용:
  시험 가동  run.py --config C --minutes 60 [--drain-minutes 15]
  상시 가동  run.py --config C --minutes 0 [--resume]      (SIGTERM/SIGINT 로 멈춘다)"""
import argparse, csv, glob, hashlib, json, logging, os, queue, re, shutil, signal, subprocess, sys, tempfile, threading, time
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yaml
from net import Http, SizeCap, HttpError, UrlNotAllowed
from store import Store
from thresholds import load_thresholds, tier_of
from scoring import Scorer
import feeds

KST = timezone(timedelta(hours=9))
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--minutes", type=float, default=60, help="0 = 상시 가동")
ap.add_argument("--drain-minutes", type=float, default=15)
ap.add_argument("--resume", action="store_true", help="직전 가동의 커서·대기열을 이어받는다(재시작용)")
args = ap.parse_args()
CONTINUOUS = args.minutes <= 0

cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
P = cfg["paths"]
for d in (P["data"], P["downloads"], P["logs"]):
    os.makedirs(d, exist_ok=True)
logging.basicConfig(filename=os.path.join(P["logs"], time.strftime("run_%Y%m%d_%H%M%S.log")), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(threadName)s %(message)s")
log = logging.getLogger("run")


class _ErrorCount(logging.Handler):     # [E] 최근 1시간 ERROR 로그 건수를 센다
    def __init__(self):
        super().__init__(logging.ERROR)
        self.ts = []

    def emit(self, record):
        self.ts.append(record.created)


ERRORS = _ErrorCount()
logging.getLogger().addHandler(ERRORS)
th = load_thresholds(cfg["thresholds_file"], cfg["threshold_changelog"])     # 변경 이력과 어긋나면 여기서 중단
store = Store(P["db"])
http = Http(cfg["http"]["user_agent"], cfg["rate_limit_min_interval"], cfg["http"]["timeout_seconds"], cfg["http"]["retries"],
            allowed_hosts=set(cfg["rate_limit_min_interval"]))      # 허용 호스트 = 요청 간격을 정한 호스트 6개
scorer = Scorer(cfg)
CAP = cfg["http"]["max_archive_bytes"]
SC = cfg.get("stop_conditions", {})                         # [E] 멈춤 조건 (설정)
KEEP_DAYS = float(cfg.get("retention", {}).get("tier1_keep_days", 0) or 0)   # [C] 보관 원본 기한(일). 0 이면 기한 없음
MIN_FREE_GIB = float(cfg.get("disk_min_free_gib", 60))      # 디스크 여유가 이 아래면 수집을 멈춘다 (2026-11-24 승인, 제안 5)
START = time.time()
END = float("inf") if CONTINUOUS else START + args.minutes * 60
stop_collect = threading.Event()
cfg_sha = hashlib.sha256(open(args.config, "rb").read()).hexdigest()

# 수집 기준 시각: 새로 시작하면 지금부터, 재시작이면 직전 심장박동 10분 전부터(겹치는 항목은 UNIQUE·cursor로 걸러진다)
hb = store.cursor("heartbeat")
if args.resume and hb:
    SINCE = float(hb) - 600
else:
    SINCE = START
    store.q("DELETE FROM cursors WHERE key='npm_seq'")       # npm 변경 피드를 현재 위치에서 시작
with store.lock:
    run_id = store.db.execute("INSERT INTO runs(started, mode, config_sha256, note) VALUES (?,?,?,?)",
                              (START, "continuous" if CONTINUOUS else "trial", cfg_sha,
                               f"minutes={args.minutes} resume={args.resume} since={SINCE}")).lastrowid
    store.db.commit()
log.info("run %s start mode=%s config_sha256=%s since=%s", run_id, "continuous" if CONTINUOUS else "trial", cfg_sha, SINCE)


def _stop(signum, frame):
    global END
    log.info("signal %s: stopping collection", signum)
    END = min(END, time.time())


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)

dl_q = {e: queue.Queue() for e in ("pypi", "npm", "gem")}
RETRY_404 = (60, 300)   # 초
ready = queue.Queue()
KEEP_TIERS = set(cfg.get("retention", {}).get("keep_tiers", [1, 2]))

if args.resume:   # 멈춘 시점에 남아 있던 항목을 다시 넣는다
    for iid, eco, name, ver, fn, url, exp, size, st, path in store.q(
            "SELECT id, eco, name, version, filename, url, expected_digest, size_reported, status, path FROM items "
            "WHERE status IN ('queued','downloaded')"):
        if st == "downloaded" and path and os.path.exists(path):
            ready.put(iid)
        else:
            dl_q[eco].put((iid, {"eco": eco, "name": name, "version": ver, "filename": fn, "url": url,
                                 "expected_digest": exp, "size": size}))
    log.info("resume: requeued %d download, %d extract", sum(q.qsize() for q in dl_q.values()), ready.qsize())


def discard(path):
    """원본 파일과 빈 상위 폴더(<sha256>/, <sha[:2]>/)를 지운다."""
    if not path:
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    d = os.path.dirname(path)
    for _ in range(2):
        try:
            os.rmdir(d)
        except OSError:
            break
        d = os.path.dirname(d)


def poller(eco):
    fc = cfg["feeds"][eco]
    prev = None
    while not stop_collect.is_set():
        t0 = time.time()
        try:
            if eco == "pypi":
                items = feeds.poll_pypi(http, fc, store, SINCE, prev)
            elif eco == "npm":
                items = feeds.poll_npm(http, fc, store, SINCE, cfg["http"]["max_packument_bytes"])
            else:
                items = feeds.poll_gem(http, fc, store, SINCE, prev)
            prev = t0
            for it in items:
                iid = store.add_item(it)
                if iid:
                    dl_q[eco].put((iid, it))
            log.info("%s poll: %d new items, dl queue %d", eco, len(items), dl_q[eco].qsize())
        except Exception as e:
            store.log_feed(eco, "poll_error", 1, f"{type(e).__name__}: {e}")
            log.warning("%s poll error %s", eco, e)
        stop_collect.wait(max(0, fc["poll_seconds"] - (time.time() - t0)))


def verify(expected, sha256, sha512_b64):
    if not expected:
        return True
    algo, val = expected.split(":", 1)
    if algo == "sha256":
        return val == sha256
    if algo == "sha512":
        return val == sha512_b64
    return True   # sha1(구형 npm shasum)은 계산하지 않음 — 기록만


def downloader(eco):
    while True:
        try:
            iid, it = dl_q[eco].get(timeout=2)
        except queue.Empty:
            if stop_collect.is_set() and time.time() > END + args.drain_minutes * 60:
                return
            continue
        t0 = time.time()
        store.update(iid, t_queue_wait=t0 - store.q("SELECT discovered_at FROM items WHERE id=?", (iid,))[0][0])
        try:
            if it.get("size") and it["size"] > CAP:
                raise SizeCap(f"reported size {it['size']} > {CAP}")
            path, sha, sha512, size = http.download(it["url"], os.path.join(P["downloads"], eco), it["filename"], CAP)
            if not verify(it.get("expected_digest"), sha, sha512):
                discard(path)
                store.update(iid, status="failed", fail_reason="digest_mismatch", sha256=sha, retained=0, deleted_at=time.time(),
                             t_download=time.time() - t0)
                continue
            if store.seen(eco, it["name"], it["version"], sha):
                keep = store.q("SELECT 1 FROM items WHERE path=? AND id<>?", (path, iid))
                if not keep:
                    discard(path)
                store.update(iid, status="duplicate", sha256=sha, retained=0, t_download=time.time() - t0)
                continue
            store.mark_seen(eco, it["name"], it["version"], sha)
            store.update(iid, status="downloaded", sha256=sha, path=path, size=size, t_download=time.time() - t0)
            ready.put(iid)
        except UrlNotAllowed as e:      # https·허용 호스트 밖 (리다이렉트 포함). 호스트는 fail_reason 에 남긴다
            store.update(iid, status="failed", fail_reason=f"url_not_allowed: {e.host}", t_download=time.time() - t0)
        except SizeCap as e:
            store.update(iid, status="failed", fail_reason=f"size_cap: {e}", t_download=time.time() - t0)
        except HttpError as e:
            n = it.get("_attempt", 0)
            if e.status == 404 and n < len(RETRY_404):     # 막 올라온 버전은 tarball이 늦게 뜰 수 있다
                store.update(iid, fail_reason=f"http_404_retry{n + 1}")
                threading.Timer(RETRY_404[n], dl_q[eco].put, (((iid, {**it, "_attempt": n + 1})),)).start()
                continue
            store.update(iid, status="failed", fail_reason=f"http_{e.status}" + ("_after_retries" if n else ""),
                         possibly_unpublished=1 if e.status == 404 else None, t_download=time.time() - t0)
        except Exception as e:
            store.update(iid, status="failed", fail_reason=f"download_{type(e).__name__}: {e}"[:300], t_download=time.time() - t0)


GLOBAL = th["global"]


def process_batch(ids):
    rows = {r[0]: r for r in store.q(f"SELECT id, eco, name, version, path, discovered_at FROM items WHERE id IN ({','.join('?' * len(ids))})", ids)}
    with tempfile.TemporaryDirectory(dir=P["data"]) as td:
        tp, op = os.path.join(td, "tasks.jsonl"), os.path.join(td, "out.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps({"id": i, "path": rows[i][4], "ecosystem": rows[i][1]}) + "\n")
        e = cfg["extractor"]
        subprocess.run([e["python"], "-I", "-B", os.path.join(HERE, "extract_batch.py"),
                        e["path"], tp, op, str(e["workers"]), str(e["task_timeout_seconds"])],
                       check=True, timeout=e["task_timeout_seconds"] * len(ids) + 600,
                       start_new_session=True)   # 터미널 Ctrl-C·그룹 신호가 추출 중인 배치를 죽이지 않게
        res = {r["id"]: r for r in map(json.loads, open(op, encoding="utf-8"))}
    good = [i for i in ids if res.get(i, {}).get("ok")]
    for i in ids:
        if i not in good:   # 채점 불가 → 1·2순위가 아니므로 원본은 지운다(실패 사유는 남긴다)
            err = res.get(i, {}).get("result", {}).get("error", "no result")
            discard(rows[i][4])
            store.update(i, status="failed", fail_reason=f"extract: {err}"[:300], t_extract=res.get(i, {}).get("seconds"),
                         done_at=time.time(), retained=0, deleted_at=time.time(), gem_meta=res.get(i, {}).get("gem_meta"))
    if not good:
        return
    t0 = time.time()
    nf, nf_failed = scorer.name_features_safe([rows[i][1] for i in good], [rows[i][2] for i in good])
    for k in sorted(nf_failed):          # 이름 피처 예외 → 그 패키지만 실패 ([A]-2, 제안 7)
        i = good[k]
        discard(rows[i][4])
        store.update(i, status="failed", fail_reason=f"name_features: {nf_failed[k]}"[:300], t_extract=res[i]["seconds"],
                     done_at=time.time(), retained=0, deleted_at=time.time(), gem_meta=res[i].get("gem_meta"))
    good = [i for k, i in enumerate(good) if k not in nf_failed]
    if not good:
        return
    X = scorer.matrix([res[i]["result"] for i in good], nf)
    s = scorer.score(X)
    per = (time.time() - t0) / len(good)
    now = time.time()
    for k, i in enumerate(good):
        eco = rows[i][1]
        tier = tier_of(th, eco, float(s[k]))
        feats = scorer.stored_features(X.iloc[k])      # 저장 형식만: NaN → null ([A]-1). 모델 입력 X 는 그대로
        keep = tier in KEEP_TIERS
        if not keep:
            discard(rows[i][4])
        store.update(i, status="done", score=float(s[k]), tier=tier,
                     global_alerts=json.dumps({n: bool(s[k] >= t) for n, t in GLOBAL.items()}),
                     features=json.dumps(feats, allow_nan=False), t_extract=res[i]["seconds"], t_name_score=per,
                     t_total=now - rows[i][5], done_at=now, retained=int(keep), deleted_at=None if keep else time.time(),
                     gem_meta=res[i].get("gem_meta"))


def processor():
    while True:
        batch, deadline = [], time.time() + 15
        while time.time() < deadline and len(batch) < 200:
            try:
                batch.append(ready.get(timeout=1))
            except queue.Empty:
                pass
        if batch:
            try:
                process_batch(batch)
                log.info("processed batch %d", len(batch))
            except Exception as e:
                log.exception("batch failed")
                stopping = time.time() >= END
                for i in batch:
                    if stopping:      # 멈추는 중에 깨진 배치 → 대기 상태로 되돌려 --resume 때 다시 처리
                        store.update(i, status="downloaded")
                        continue
                    p = store.q("SELECT path FROM items WHERE id=?", (i,))[0][0]
                    discard(p)
                    store.update(i, status="failed", fail_reason=f"batch_{type(e).__name__}: {e}"[:300], done_at=time.time(),
                                 retained=0, deleted_at=time.time())
        elif stop_collect.is_set() and all(q.empty() for q in dl_q.values()) and time.time() > END:
            if not any(t.is_alive() for t in dls):
                return
        if time.time() > END + args.drain_minutes * 60:
            return


def daily(argv):
    """일일 요약·검토 대상 선정 (별도 프로세스, 실패해도 수집은 계속)."""
    def go():
        try:
            r = subprocess.run([cfg["model"]["python"], "-I", "-B", os.path.join(HERE, "daily.py"), "--config", args.config] + argv,
                               capture_output=True, text=True, timeout=3600)
            log.log(logging.ERROR if r.returncode else logging.INFO, "daily %s rc=%s %s", argv, r.returncode, (r.stderr or "")[-500:])
        except Exception as e:
            log.warning("daily %s failed %s", argv, e)
    threading.Thread(target=go, name="daily", daemon=True).start()


def halt(reason, detail):
    """[E] 멈춤: 수집을 멈추고 data/STOP 을 남긴다(감시 루프가 다시 시작하지 않는다). 남은 건은 비우기 시간 안에 처리한다."""
    global END
    if END <= time.time():
        return
    log.error("STOP reason=%s %s", reason, detail)
    with open(os.path.join(P["logs"], "health.log"), "a", encoding="utf-8") as hf:
        hf.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} STOP reason={reason} {detail} run={run_id}\n")
    open(os.path.join(P["data"], "STOP"), "w").close()
    store.cursor(f"run{run_id}_stop", json.dumps({"ts": time.time(), "reason": reason, "detail": detail}))
    END = min(END, time.time())


def check_stop(now):
    """[E] 최근 1시간 기준 멈춤 조건: ERROR 로그, 피드 조회 오류, 추출 실패율(가동 1시간 뒤부터, 시도 건수 하한 이상일 때)."""
    h = now - 3600
    with ERRORS.lock:
        ERRORS.ts[:] = [t for t in ERRORS.ts if t >= h]
        n_err = len(ERRORS.ts)
    if n_err >= SC.get("error_logs_per_hour_max", 10):
        return halt("error_logs", f"errors_1h={n_err}")
    pe = store.q("SELECT count(*) FROM feed_log WHERE kind='poll_error' AND ts>=?", (h,))[0][0]
    if pe >= SC.get("poll_errors_per_hour_max", 60):
        return halt("poll_errors", f"poll_errors_1h={pe}")
    if now - START >= 3600:
        att, bad = store.q("SELECT count(*), coalesce(sum(fail_reason LIKE 'extract:%' OR fail_reason LIKE 'batch_%'), 0) FROM items "
                           "WHERE done_at>=? AND (status='done' OR fail_reason LIKE 'extract:%' OR fail_reason LIKE 'batch_%' "
                           "OR fail_reason LIKE 'name_features:%')", (h,))[0]
        if att >= SC.get("extract_fail_min_attempts", 100) and bad / att > SC.get("extract_fail_rate_max", 0.05):
            return halt("extract_fail_rate", f"failed_1h={bad} attempts_1h={att} rate={bad / att:.3f}")


def selected_ids():
    """[C] 일일 선정 20건의 id 와 선정이 끝난 날짜 (reports/daily/<YYYY-MM-DD>/internal/selection_key.csv)."""
    ids, days = set(), set()
    for p in glob.glob(os.path.join(P["reports"], "daily", "*", "internal", "selection_key.csv")):
        day = os.path.basename(os.path.dirname(os.path.dirname(p)))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):      # first24h·testset 은 날짜 선정이 아니다
            continue
        with open(p, newline="", encoding="utf-8") as f:
            ids.update(int(r["id"]) for r in csv.DictReader(f))
        days.add(day)
    return ids, days


def retention_sweep(now):
    """[C] 보관 원본은 채점 후 KEEP_DAYS 일이 지나면 지운다. 일일 선정 20건은 지우지 않는다.
    그날 선정 파일이 아직 없으면(일일 요약 실패 등) 지우지 않는다. 지운 건은 retained=0, deleted_at, deleted_reason 을 남긴다."""
    if KEEP_DAYS <= 0:
        return
    rows = store.q("SELECT id, path, discovered_at FROM items WHERE retained=1 AND done_at < ?", (now - KEEP_DAYS * 86400,))
    if not rows:
        return
    keep, days = selected_ids()
    n = {"deleted": 0, "selected_kept": 0, "no_selection_yet": 0}
    for iid, path, disc in rows:
        if iid in keep:
            n["selected_kept"] += 1
            continue
        if datetime.fromtimestamp(disc, KST).date().isoformat() not in days:
            n["no_selection_yet"] += 1
            continue
        discard(path)
        store.update(iid, retained=0, deleted_at=time.time(), deleted_reason=f"retention_{KEEP_DAYS:g}d")
        n["deleted"] += 1
    log.info("retention sweep %s", n)


threads = [threading.Thread(target=poller, args=(e,), name=f"poll-{e}", daemon=True) for e in dl_q]
dls = [threading.Thread(target=downloader, args=(e,), name=f"dl-{e}-{k}", daemon=True)
       for e, n in (("npm", 3), ("pypi", 2), ("gem", 1)) for k in range(n)]
proc = threading.Thread(target=processor, name="process", daemon=True)
for t in threads + dls + [proc]:
    t.start()
day = datetime.now(KST).date()
first24_done = store.cursor(f"run{run_id}_first24h") is not None
last_hb = last_chk = last_ret = 0
while time.time() < END:
    time.sleep(5)
    now = time.time()
    if now - last_hb >= 60:
        store.cursor("heartbeat", now)
        last_hb = now
        free_gib = shutil.disk_usage(P["data"]).free / 1024 ** 3
        if free_gib < MIN_FREE_GIB:     # 수집을 멈추고 STOP 을 남겨 감시 루프(run_continuous.sh)가 다시 시작하지 않게 한다
            halt("disk", f"free_gib={free_gib:.1f} min_gib={MIN_FREE_GIB}")
    if now - last_chk >= 300:          # [E] 5분마다 멈춤 조건 확인
        last_chk = now
        try:
            check_stop(now)
        except Exception:
            log.exception("stop check failed")
    if now - last_ret >= 3600:         # [C] 1시간마다 보관 정리
        last_ret = now
        try:
            retention_sweep(now)
        except Exception:
            log.exception("retention sweep failed")
    if CONTINUOUS:
        today = datetime.now(KST).date()
        if today != day:                    # KST 자정: 전날 요약 + 검토 대상 선정 (처리 지연을 감안해 30분 뒤)
            if now >= datetime.combine(today, datetime.min.time(), KST).timestamp() + 1800:
                daily(["--date", day.isoformat()])
                day = today
        if not first24_done and now >= START + 86400 + 1800:
            daily(["--start", str(START), "--end", str(START + 86400), "--label", "first24h"])
            store.cursor(f"run{run_id}_first24h", now)
            first24_done = True
stop_collect.set()
store.cursor(f"run{run_id}_collect_end", time.time())
log.info("collection stopped; draining up to %s min", args.drain_minutes)
proc.join(args.drain_minutes * 60 + 120)
store.q("UPDATE runs SET ended=? WHERE id=?", (time.time(), run_id))
store.cursor(f"run{run_id}_http_requests", json.dumps(http.requests))
store.cursor(f"run{run_id}_http_blocked", json.dumps(http.blocked))
log.info("blocked (not allowed) per scheme/host %s", http.blocked)
log.info("run %s end; requests per host %s", run_id, http.requests)
print("RUN_DONE", run_id, flush=True)
