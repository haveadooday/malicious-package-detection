"""1차 보관 원본을 채점 후 2일 지나면 지운다 (2026-12-02 사용자 결정 1: 3일 → 2일).
run.py 는 보관 기한(retention.tier1_keep_days)을 시작할 때만 읽으므로, 본 가동을 다시 시작하지 않고 이 작업이 따로 지운다.
지우는 규칙은 run.py retention_sweep 과 같다:
  - items.retained=1 이고 done_at 이 기한보다 오래된 건
  - 일일 선정 20건(reports/daily/<날짜>/internal/selection_key.csv)은 지우지 않는다
  - 발견 날짜의 선정 파일이 아직 없으면 지우지 않는다
  - 지운 건은 retained=0, deleted_at, deleted_reason='retention_2d' 를 남긴다. 파일과 빈 상위 폴더(<sha256>/, <sha[:2]>/)를 지운다
더 지키는 것 (이 작업만):
  - 동적 분석 대기열에서 아직 안 돈 건(queued·running 등 done/no_result 가 아닌 건)은 지우지 않는다
  - 동적 분석은 끝났지만 2차 채점(stage6.sqlite stage2)에 아직 없는 건은 지우지 않는다(2차 후보 원본 복사 전)
2차 후보 원본(data/candidates), K6 표본, 악성 아카이브는 다른 폴더라 건드리지 않는다.
실행: <ACCOUNT> 사용자로 (root screen detect_retention 이 1시간마다 runuser 로 부른다). systemd·cron 등록 없음.
  retention_2d.py [--dry-run] [--days 2]"""
import argparse, csv, glob, os, re, sqlite3, sys, time
from datetime import datetime, timedelta, timezone
import yaml

KST = timezone(timedelta(hours=9))
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="/srv/detect/config/pipeline.yaml")
ap.add_argument("--days", type=float, default=2.0)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
if a.days < 2:
    sys.exit("2일보다 짧게는 지우지 않는다(사용자 결정은 2일).")
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
P = cfg["paths"]
DATA, REPORTS = P["data"], P["reports"]
DOWNLOADS = os.path.realpath(os.path.join(DATA, "downloads"))
LOG = os.path.join(P.get("logs", "/srv/detect/logs"), "retention_2d.log")
REASON = f"retention_{a.days:g}d"


def log_line(level, msg):
    line = f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} {level} {msg}"
    print(line, flush=True)
    if not a.dry_run:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def selected_ids():
    """run.py selected_ids 와 같다."""
    ids, days = set(), set()
    for p in glob.glob(os.path.join(REPORTS, "daily", "*", "internal", "selection_key.csv")):
        day = os.path.basename(os.path.dirname(os.path.dirname(p)))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            ids.update(int(r["id"]) for r in csv.DictReader(f))
        days.add(day)
    return ids, days


def discard(path):
    """run.py discard 와 같다. downloads 밖의 경로는 지우지 않는다."""
    if not path:
        return 0
    rp = os.path.realpath(path)
    if not rp.startswith(DOWNLOADS + os.sep):
        raise ValueError(f"downloads 밖 경로: {path}")
    try:
        sz = os.path.getsize(rp)
        os.remove(rp)
    except FileNotFoundError:
        sz = 0
    d = os.path.dirname(rp)
    for _ in range(2):
        try:
            os.rmdir(d)
        except OSError:
            break
        d = os.path.dirname(d)
    return sz


now = time.time()
q = sqlite3.connect(f"file:{os.path.join(DATA, 'dynamic_queue.sqlite')}?mode=ro", uri=True, timeout=60)
busy_q = {r[0] for r in q.execute("SELECT item_id FROM queue WHERE status NOT IN ('done','no_result')")}
done_q = {r[0] for r in q.execute("SELECT item_id FROM queue WHERE status='done'")}
q.close()
s6 = sqlite3.connect(f"file:{os.path.join(DATA, 'stage6.sqlite')}?mode=ro", uri=True, timeout=60)
in_s6 = {r[0] for r in s6.execute("SELECT item_id FROM stage2")}
s6.close()
wait_s6 = done_q - in_s6

db = sqlite3.connect(os.path.join(DATA, "state.sqlite"), timeout=60)
rows = db.execute("SELECT id, path, discovered_at FROM items WHERE retained=1 AND done_at < ?", (now - a.days * 86400,)).fetchall()
keep, days = selected_ids()
n = {"deleted": 0, "selected_kept": 0, "no_selection_yet": 0, "dyn_queued_kept": 0, "s6_pending_kept": 0, "bytes": 0}
batch = 0
for iid, path, disc in rows:
    if iid in keep:
        n["selected_kept"] += 1; continue
    if datetime.fromtimestamp(disc, KST).date().isoformat() not in days:
        n["no_selection_yet"] += 1; continue
    if iid in busy_q:
        n["dyn_queued_kept"] += 1; continue
    if iid in wait_s6:
        n["s6_pending_kept"] += 1; continue
    if a.dry_run:
        try:
            n["bytes"] += os.path.getsize(path)
        except (OSError, TypeError):
            pass
        n["deleted"] += 1; continue
    n["bytes"] += discard(path)
    db.execute("UPDATE items SET retained=0, deleted_at=?, deleted_reason=? WHERE id=? AND retained=1", (time.time(), REASON, iid))
    n["deleted"] += 1; batch += 1
    if batch >= 200:
        db.commit(); batch = 0
db.commit()
db.close()
st = os.statvfs(DATA)
n["gib"] = round(n.pop("bytes") / 2**30, 2)
log_line("INFO", f"{'(시험) ' if a.dry_run else ''}{REASON} 지움 {n['deleted']}건 {n['gib']} GiB · 일일 선정 남김 {n['selected_kept']} · "
         f"선정 전 남김 {n['no_selection_yet']} · 동적 대기 남김 {n['dyn_queued_kept']} · 2차 채점 전 남김 {n['s6_pending_kept']} · "
         f"디스크 여유 {st.f_bavail * st.f_frsize / 2**30:.1f} GiB")
