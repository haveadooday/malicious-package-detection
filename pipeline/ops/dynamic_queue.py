"""동적 분석 대상 실시간 대기열 (2026-11-25 승인, 그림 4.5단계). 넣기만 한다. 꺼내서 실행하는 쪽은 없다.
- 1분마다 본 가동 DB(state.sqlite)를 읽기 전용으로 보고, 새로 채점된 tier1 에 판 2 조건을 적용한다.
    a 설치 훅·네트워크·실행(프로세스 생성) 중 하나 이상
    b 내용 없는 패키지가 아님 (코드0·파일≤5, 0.0.0-*, 플랫폼 바이너리). 단 설치 훅이 있으면 예외
    c 같은 범위(@scope)·접두어 묶음은 하루(KST 수집일) 1건. 실시간이라 '그날 그 묶음에서 먼저 a·b 를 통과한 1건'이다
      (일일 선정 판 2 는 하루치를 다 보고 최고 점수 1건을 고른다 — 이 점이 다르다). 묶음이 없는 이름은 (생태계, 이름)당 하루 1건
- 통과한 건만 data/dynamic_queue.sqlite 의 queue 표에 넣는다. 모든 판단은 decisions 표에 남는다(넣지 않은 이유 포함).
- run.py·daily.py 와 따로 돈다. 본 가동 DB 에는 쓰지 않는다. 실패하면 logs/dynamic_queue.log 에 ERROR 를 남긴다(같은 오류는 1시간에 한 번).
- 무작위 표본(일일 선정의 5건)은 그대로다.
- 뒷순위 표본 (2026-11-25 승인 3): 다음 날 00:40 이후 하루 한 번, 전날 판단했지만 넣지 않은 tier1 을 (생태계, 이름)당 최고 점수 1건으로 줄이고
  세 묶음에서 날짜 시드(YYYYMMDD)로 20건씩 넣는다 (source=back_sample). A 내용 없는 패키지, B 행동 신호 없음(내용 있음), C 묶음 규칙(c)으로 빠진 것.
  2차 채점의 실제 오탐률을 재기 위한 것이다. 이미 뽑은 날은 meta 에 표시해 다시 뽑지 않는다.
- 무작위 유입 표본(승인 12)은 2026-11-25 사용자 지시로 취소했다. random_sample() 은 부르지 않는다(--random-preview 로 건수만 볼 수 있음).
  queue 의 pkg_path 열과 random_log 표는 남아 있으나 쓰지 않는다.
사용: dynamic_queue.py --watch [--config /srv/detect/config/pipeline.yaml]
      dynamic_queue.py --random-preview 2026-11-25 (그날 무작위 유입 표본의 모집단·뽑을 수만 보여 준다. 받지도 쓰지도 않는다)
      dynamic_queue.py --simulate-hours 3      (지난 3시간 자료에 조건만 적용해 건수를 보여 준다. 쓰지 않는다)
      dynamic_queue.py --back-preview 2026-11-25   (그날 뒷순위 표본을 뽑아 건수만 보여 준다. 쓰지 않는다)"""
import argparse, json, os, re, sqlite3, sys, time
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
_OS = r"(win32|windows|win|darwin|macos|mac|osx|linux|freebsd|openbsd|netbsd|android|sunos|aix|ios)"
_CPU = r"(x64|x86_64|x86-64|amd64|arm64|aarch64|arm|armv6|armv7|armv7l|armhf|ia32|x86|i386|i686|riscv64|ppc64|ppc64le|s390x|loong64|mips64el|universal|wasm32)"
_ABI = r"([-_.](gnu|musl|msvc|gnueabihf|musleabihf|eabi|gnux32|android))?"
PLAT_RE = re.compile(rf"(^|[-_.]){_OS}([-_.]{_CPU})+{_ABI}$|(^|[-_.]){_CPU}[-_.]{_OS}{_ABI}$", re.I)   # daily.py 판 2 와 같은 정의
SCHEMA = """
CREATE TABLE IF NOT EXISTS queue (
  qid INTEGER PRIMARY KEY, item_id INTEGER UNIQUE NOT NULL, eco TEXT, name TEXT, version TEXT, sha256 TEXT, filename TEXT,
  enqueued_at REAL NOT NULL, kst_day TEXT, score REAL, signals INTEGER, s_hook INTEGER, s_net INTEGER, s_exec INTEGER,
  cond_a INTEGER, cond_b INTEGER, cond_c INTEGER, conditions TEXT, group_key TEXT, rule TEXT, source TEXT, status TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS queue_day ON queue(kst_day, group_key);
CREATE TABLE IF NOT EXISTS decisions (item_id INTEGER PRIMARY KEY, decided_at REAL, kst_day TEXT, eco TEXT, enqueued INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS random_log (item_id INTEGER, day TEXT, eco TEXT, status TEXT, detail TEXT, path TEXT, at REAL, PRIMARY KEY(item_id, day));
"""
RANDOM_QUOTA = {"npm": 20, "pypi": 15, "gem": 5}


def migrate(q):
    if "pkg_path" not in {r[1] for r in q.execute("PRAGMA table_info(queue)")}:
        q.execute("ALTER TABLE queue ADD COLUMN pkg_path TEXT")       # 무작위 유입 표본: 다시 받은 원본 위치
    q.commit()
SEL = ("SELECT id, eco, name, version, sha256, filename, score, discovered_at, done_at, "
       "json_extract(features,'$.static_install_hook'), json_extract(features,'$.static_network_api_count'), "
       "json_extract(features,'$.static_exec_eval_count'), json_extract(features,'$.static_subprocess_count'), "
       "json_extract(features,'$.static_code_file_count'), json_extract(features,'$.static_file_count') "
       "FROM items WHERE status='done' AND tier=1 AND done_at > ? ORDER BY done_at, id")


def group_key(eco, name):
    if name.startswith("@") and "/" in name:
        return f"{eco}:{name.split('/')[0]}"
    t = re.split(r"[-_.]", name)[0]
    return f"{eco}:pfx:{t.lower()}" if len(t) >= 3 else None


def judge(r):
    """판 2 의 a·b 와 행동 신호. 반환 dict."""
    iid, eco, name, version, sha, fn, score, disc, done, hook, net, ex, sp, cf, nf = r
    n = lambda v: float(v) if v is not None else 0.0
    s_hook, s_net, s_exec = n(hook) > 0, n(net) > 0, (n(ex) > 0 or n(sp) > 0)
    base = name.split("/", 1)[1] if name.startswith("@") and "/" in name else name
    stubs = [x for x, f in (("코드0·파일≤5", n(cf) == 0 and n(nf) <= 5), ("0.0.0-*", str(version).startswith("0.0.0-")),
                            ("플랫폼", bool(PLAT_RE.search(base)))) if f]
    sig = int(s_hook) + int(s_net) + int(s_exec)
    return {"item_id": iid, "eco": eco, "name": name, "version": version, "sha256": sha, "filename": fn, "score": score,
            "kst_day": datetime.fromtimestamp(disc, KST).date().isoformat(), "done_at": done, "signals": sig,
            "s_hook": int(s_hook), "s_net": int(s_net), "s_exec": int(s_exec), "cond_a": int(sig >= 1),
            "cond_b": int(not stubs or s_hook), "stubs": stubs, "group_key": group_key(eco, name)}


def decide(q, j):
    """c 조건(그날 묶음 1건, 묶음이 없으면 이름 1건)까지 보고 넣을지 정한다. 반환 (enqueue, cond_c, reason)."""
    if not j["cond_a"]:
        return False, 0, "a 불충족(행동 신호 없음)"
    if not j["cond_b"]:
        return False, 0, f"b 불충족({'·'.join(j['stubs'])})"
    if j["group_key"]:
        hit = q.execute("SELECT 1 FROM queue WHERE kst_day=? AND group_key=? LIMIT 1", (j["kst_day"], j["group_key"])).fetchone()
        if hit:
            return False, 0, "c 불충족(그날 같은 묶음이 이미 대기열에 있음)"
    else:
        hit = q.execute("SELECT 1 FROM queue WHERE kst_day=? AND eco=? AND name=? LIMIT 1", (j["kst_day"], j["eco"], j["name"])).fetchone()
        if hit:
            return False, 0, "c 불충족(그날 같은 이름이 이미 대기열에 있음)"
    return True, 1, "a,b" + (f"(설치훅 예외: {'·'.join(j['stubs'])})" if j["stubs"] else "") + ",c 충족"


def cycle(st, q, cursor):
    rows = st.execute(SEL, (cursor - 300,)).fetchall()             # 5분 겹쳐 읽고, 이미 판단한 건은 건너뛴다
    seen = {r[0] for r in q.execute(f"SELECT item_id FROM decisions WHERE item_id IN ({','.join('?' * len(rows))})", [r[0] for r in rows])} if rows else set()
    n_in = n_new = 0
    now = time.time()
    for r in rows:
        if r[0] in seen:
            continue
        j = judge(r)
        ok, c, why = decide(q, j)
        n_new += 1
        if ok:
            q.execute("INSERT OR IGNORE INTO queue(item_id, eco, name, version, sha256, filename, enqueued_at, kst_day, score, signals, s_hook, s_net, s_exec, "
                      "cond_a, cond_b, cond_c, conditions, group_key, rule, source, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (j["item_id"], j["eco"], j["name"], j["version"], j["sha256"], j["filename"], now, j["kst_day"], j["score"], j["signals"],
                       j["s_hook"], j["s_net"], j["s_exec"], j["cond_a"], j["cond_b"], c, why, j["group_key"], "v2-realtime", "front", "queued"))
            n_in += 1
        q.execute("INSERT OR IGNORE INTO decisions VALUES (?,?,?,?,?,?)", (j["item_id"], now, j["kst_day"], j["eco"], int(ok), why))
        cursor = max(cursor, j["done_at"])
    q.execute("INSERT OR REPLACE INTO meta VALUES ('cursor_done_at', ?)", (str(cursor),))
    q.commit()
    return cursor, n_new, n_in


BACK_PER_STRATUM = 20
STRATA = ("A 내용 없는 패키지", "B 행동 신호 없음", "C 묶음 규칙으로 빠짐")


def back_sample(st, q, day, write=True):
    """그날(KST 수집일) 판단했지만 넣지 않은 tier1 에서 세 묶음 20건씩. 반환 {묶음: (모집단, 뽑은 수)}."""
    import numpy as np
    rows = q.execute("SELECT item_id, reason FROM decisions WHERE kst_day=? AND enqueued=0", (day,)).fetchall()
    reason = dict(rows)
    if not rows:                                                     # 판단 기록이 없는 날도 '뽑음'으로 표시해 다시 시도하지 않는다
        if write:
            q.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"back_sampled:{day}", "{}")); q.commit()
        return {}
    ids = list(reason)
    got = []
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        got += st.execute(SEL.replace("WHERE status='done' AND tier=1 AND done_at > ?", f"WHERE id IN ({','.join('?' * len(chunk))})"), chunk).fetchall()
    queued = {r[0] for r in q.execute("SELECT item_id FROM queue")}
    best = {}
    for r in got:
        j = judge(r)
        if j["item_id"] in queued:
            continue
        why = reason.get(j["item_id"], "")
        k = STRATA[2] if why.startswith("c 불충족") else STRATA[0] if j["stubs"] else STRATA[1] if j["signals"] == 0 else None
        if k is None:
            continue
        key = (k, j["eco"], j["name"])
        if key not in best or (j["score"], -j["item_id"]) > (best[key][0]["score"], -best[key][0]["item_id"]):
            best[key] = (j, why)
    rng = np.random.default_rng(int(day.replace("-", "")))
    out, now = {}, time.time()
    for k in STRATA:
        pool = sorted((v for kk, v in best.items() if kk[0] == k), key=lambda v: v[0]["item_id"])
        n = min(BACK_PER_STRATUM, len(pool))
        pick = [pool[i] for i in sorted(rng.choice(len(pool), size=n, replace=False))] if n else []
        out[k] = (len(pool), n)
        if write:
            for j, why in pick:
                q.execute("INSERT OR IGNORE INTO queue(item_id, eco, name, version, sha256, filename, enqueued_at, kst_day, score, signals, s_hook, s_net, s_exec, "
                          "cond_a, cond_b, cond_c, conditions, group_key, rule, source, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (j["item_id"], j["eco"], j["name"], j["version"], j["sha256"], j["filename"], now, day, j["score"], j["signals"], j["s_hook"],
                           j["s_net"], j["s_exec"], j["cond_a"], j["cond_b"], 0, f"[뒷순위 표본 {k}] {why}", j["group_key"], "back-v1", "back_sample", "queued"))
    if write:
        q.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"back_sampled:{day}", json.dumps({k: list(v) for k, v in out.items()}, ensure_ascii=False)))
        q.commit()
    return out


def random_sample(st, q, day, cfg, write=True):
    """[승인 12] 그날(KST, done_at 기준) 채점이 끝난 tier1 이 아닌 새 유입(status=done, tier 2 또는 없음)에서 생태계별 정해진 수를
    날짜 시드(YYYYMMDD)로 뽑는다. write=True 면 같은 주소에서 다시 받아 sha256 이 같은 것만 넣는다. 반환 {생태계: {...}}."""
    import numpy as np
    d0 = datetime.fromisoformat(day).replace(tzinfo=KST)
    t0, t1 = d0.timestamp(), (d0 + timedelta(days=1)).timestamp()
    pop = st.execute("SELECT id, eco FROM items WHERE status='done' AND (tier IS NULL OR tier<>1) AND done_at>=? AND done_at<? ORDER BY id",
                     (t0, t1)).fetchall()
    rng = np.random.default_rng(int(day.replace("-", "")))
    picks, out = [], {}
    for eco, n in RANDOM_QUOTA.items():
        ids = [i for i, e in pop if e == eco]
        k = min(n, len(ids))
        sel = [ids[i] for i in sorted(rng.choice(len(ids), size=k, replace=False))] if k else []
        picks += [(eco, i) for i in sel]
        out[eco] = {"모집단": len(ids), "뽑음": k, "넣음": 0, "못받음": 0}
    if not write:
        return out
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))
    from net import Http
    h = cfg["http"]
    http = Http(h["user_agent"], cfg["rate_limit_min_interval"], h["timeout_seconds"], h["retries"],
                allowed_hosts=set(cfg["rate_limit_min_interval"]))      # 본 가동과 같은 허용 호스트·간격
    dest = os.path.join(cfg["paths"]["data"], "random_sample", day)
    now = time.time()
    for eco, iid in picks:
        r = st.execute(SEL.replace("WHERE status='done' AND tier=1 AND done_at > ? ORDER BY done_at, id", "WHERE id=?"), (iid,)).fetchone()
        url, fn = st.execute("SELECT url, filename FROM items WHERE id=?", (iid,)).fetchone()
        j = judge(r)
        status, detail, path = "enqueued", None, None
        try:
            if not url:
                raise ValueError("주소 없음")
            path, sha, _, size = http.download(url, os.path.join(dest, eco), fn or "archive", h["max_archive_bytes"])
            if sha != j["sha256"]:
                os.remove(path)
                status, detail, path = "sha_mismatch", f"받은 sha256 {sha[:12]} != 기록 {str(j['sha256'])[:12]}", None
        except Exception as e:
            status, detail, path = "download_failed", f"{type(e).__name__}: {str(e)[:200]}", None
        if status == "enqueued":
            q.execute("INSERT OR IGNORE INTO queue(item_id, eco, name, version, sha256, filename, enqueued_at, kst_day, score, signals, s_hook, s_net, "
                      "s_exec, cond_a, cond_b, cond_c, conditions, group_key, rule, source, status, pkg_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (j["item_id"], j["eco"], j["name"], j["version"], j["sha256"], j["filename"], now, day, j["score"], j["signals"], j["s_hook"],
                       j["s_net"], j["s_exec"], j["cond_a"], j["cond_b"], 0, "[무작위 유입 표본] tier1 아님", j["group_key"], "random-v1",
                       "random_sample", "queued", path))
            out[eco]["넣음"] += 1
        else:
            out[eco]["못받음"] += 1
        q.execute("INSERT OR REPLACE INTO random_log VALUES (?,?,?,?,?,?,?)", (iid, day, eco, status, detail, path, time.time()))
    q.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"random_sampled:{day}", json.dumps(out, ensure_ascii=False)))
    q.commit()
    return out


def log_line(path, level, msg):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} {level} {msg}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/srv/detect/config/pipeline.yaml")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--simulate-hours", type=float)
    ap.add_argument("--back-preview")
    ap.add_argument("--random-preview")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    P = cfg["paths"]
    st = sqlite3.connect(f"file:{P['db']}?mode=ro", uri=True, timeout=60)
    if a.random_preview:                                            # 받지도 쓰지도 않고 건수만
        print(json.dumps(random_sample(st, None, a.random_preview, cfg, write=False), ensure_ascii=False))
        return
    if a.back_preview:                                              # 쓰지 않고 건수만
        q = sqlite3.connect(f"file:{os.path.join(P['data'], 'dynamic_queue.sqlite')}?mode=ro", uri=True, timeout=60)
        print(json.dumps({k: {"모집단": v[0], "뽑음": v[1]} for k, v in back_sample(st, q, a.back_preview, write=False).items()}, ensure_ascii=False))
        return
    if a.simulate_hours:                                            # 쓰지 않고 건수만
        q = sqlite3.connect(":memory:"); q.executescript(SCHEMA)
        _, n_new, n_in = cycle(st, q, time.time() - a.simulate_hours * 3600 + 300)
        sig = dict(q.execute("SELECT signals, count(*) FROM queue GROUP BY 1").fetchall())
        why = q.execute("SELECT reason, count(*) FROM decisions WHERE enqueued=0 GROUP BY 1 ORDER BY 2 DESC").fetchall()
        eco = dict(q.execute("SELECT eco, count(*) FROM queue GROUP BY 1").fetchall())
        print(json.dumps({"hours": a.simulate_hours, "tier1_judged": n_new, "enqueued": n_in, "per_day_est": round(n_in / a.simulate_hours * 24),
                          "by_eco": eco, "by_signals": sig, "not_enqueued": why}, ensure_ascii=False))
        return
    if not a.watch:
        ap.error("--watch 또는 --simulate-hours 가 필요하다")
    qp, log, stop = os.path.join(P["data"], "dynamic_queue.sqlite"), os.path.join(P["logs"], "dynamic_queue.log"), os.path.join(P["data"], "STOP")
    q = sqlite3.connect(qp, timeout=60); q.executescript(SCHEMA); migrate(q)
    r = q.execute("SELECT value FROM meta WHERE key='cursor_done_at'").fetchone()
    cursor = float(r[0]) if r else time.time()                      # 처음 시작하면 지금부터 (실시간)
    log_line(log, "INFO", f"watch start cursor={datetime.fromtimestamp(cursor, KST):%Y-%m-%d %H:%M:%S}")
    last_err, last_err_t, last_sum, tot_new, tot_in = None, 0, time.time(), 0, 0
    while True:
        try:
            cursor, n_new, n_in = cycle(st, q, cursor)
            tot_new += n_new; tot_in += n_in
            now_k = datetime.now(KST)
            prev = (now_k - timedelta(days=1)).date().isoformat()
            if now_k.hour * 60 + now_k.minute >= 40 and not q.execute("SELECT 1 FROM meta WHERE key=?", (f"back_sampled:{prev}",)).fetchone():
                res = back_sample(st, q, prev)
                log_line(log, "INFO", f"back_sample day={prev} " + ", ".join(f"{k}: {v[1]}/{v[0]}" for k, v in res.items()))
            if time.time() - last_sum >= 3600:
                log_line(log, "INFO", f"last_hour tier1_judged={tot_new} enqueued={tot_in}")
                last_sum, tot_new, tot_in = time.time(), 0, 0
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            if msg != last_err or time.time() - last_err_t >= 3600:
                log_line(log, "ERROR", msg); last_err, last_err_t = msg, time.time()
        if os.path.exists(stop) and not any("pipeline/run.py" in open(f"/proc/{p}/cmdline", "rb").read().decode("utf-8", "replace").replace("\0", " ")
                                            for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline")):
            log_line(log, "INFO", "watch end (STOP, run.py 없음)")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
