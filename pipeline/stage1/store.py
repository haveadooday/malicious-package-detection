"""SQLite 상태 저장. 모든 패키지의 피처·점수를 남긴다(임계값 미만 포함)."""
import json, sqlite3, threading, time

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY, eco TEXT, name TEXT, version TEXT, filename TEXT, url TEXT,
  expected_digest TEXT, size_reported INTEGER, published_at TEXT, discovered_at REAL, first_name INTEGER,
  feed TEXT, other_files TEXT, status TEXT, fail_reason TEXT, sha256 TEXT, path TEXT, size INTEGER,
  t_queue_wait REAL, t_download REAL, t_extract REAL, t_name_score REAL, t_total REAL, done_at REAL,
  score REAL, tier INTEGER, global_alerts TEXT, features TEXT,
  UNIQUE(eco, name, version, filename));
CREATE TABLE IF NOT EXISTS seen (eco TEXT, name TEXT, version TEXT, sha256 TEXT, PRIMARY KEY (eco, name, version, sha256));
CREATE TABLE IF NOT EXISTS feed_log (ts REAL, eco TEXT, kind TEXT, n INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS cursors (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, started REAL, ended REAL, mode TEXT, config_sha256 TEXT, note TEXT);
"""

MIGRATE = [("retained", "INTEGER"),            # 1 = 원본 보관(1·2순위), 0 = 채점 직후 삭제
           ("deleted_at", "REAL"),
           ("possibly_unpublished", "INTEGER"),  # 1 = 재시도 뒤에도 404 → "등록 직후 삭제 가능"
           ("gem_meta", "TEXT"),               # gem metadata 상태 표시 (2026-11-24 [A]-3): ok/absent/too_large/corrupt/error:*
           ("deleted_reason", "TEXT")]         # 원본 삭제 사유 (2026-11-24 [C]): 예) retention_3d


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=60)
        self.db.executescript(SCHEMA)
        have = {r[1] for r in self.db.execute("PRAGMA table_info(items)")}
        for col, typ in MIGRATE:          # 상시 가동에서 추가한 열 (기존 DB에도 붙인다)
            if col not in have:
                self.db.execute(f"ALTER TABLE items ADD COLUMN {col} {typ}")
        self.db.execute("CREATE INDEX IF NOT EXISTS items_disc ON items(discovered_at)")
        self.db.execute("CREATE INDEX IF NOT EXISTS items_tier ON items(tier)")
        self.db.commit()
        self.lock = threading.Lock()

    def q(self, sql, args=(), many=False):
        with self.lock:
            cur = self.db.executemany(sql, args) if many else self.db.execute(sql, args)
            self.db.commit()
            return cur.fetchall()

    def add_item(self, it):
        """새 항목이면 id, 이미 있으면 None (같은 eco/name/version/filename 은 다시 처리하지 않음)."""
        with self.lock:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO items(eco,name,version,filename,url,expected_digest,size_reported,published_at,"
                "discovered_at,first_name,feed,other_files,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?, 'queued')",
                (it["eco"], it["name"], it["version"], it["filename"], it["url"], it.get("expected_digest"),
                 it.get("size"), it.get("published_at"), time.time(), int(bool(it.get("first_name"))), it["feed"],
                 json.dumps(it.get("other_files") or [])))
            self.db.commit()
            return cur.lastrowid if cur.rowcount else None

    def seen(self, eco, name, version, sha):
        return bool(self.q("SELECT 1 FROM seen WHERE eco=? AND name=? AND version=? AND sha256=?", (eco, name, version, sha)))

    def mark_seen(self, eco, name, version, sha):
        self.q("INSERT OR IGNORE INTO seen VALUES (?,?,?,?)", (eco, name, version, sha))

    def update(self, item_id, **kv):
        cols = ",".join(f"{k}=?" for k in kv)
        self.q(f"UPDATE items SET {cols} WHERE id=?", (*kv.values(), item_id))

    def log_feed(self, eco, kind, n, detail=None):
        self.q("INSERT INTO feed_log VALUES (?,?,?,?,?)", (time.time(), eco, kind, n, detail))

    def cursor(self, key, value=None):
        if value is None:
            r = self.q("SELECT value FROM cursors WHERE key=?", (key,))
            return r[0][0] if r else None
        self.q("INSERT OR REPLACE INTO cursors VALUES (?,?)", (key, str(value)))
