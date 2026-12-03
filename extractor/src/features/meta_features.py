"""Registry metadata with a small SQLite cache."""
import json
import logging
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

LOG = logging.getLogger(__name__)
_FIELDS = (
    "meta_downloads_total", "meta_maintainer_count", "meta_release_count",
    "meta_release_freq", "meta_pkg_age_days", "meta_days_since_last_release",
    "meta_has_repo_url",
)


class MetaClient:
    def __init__(self, cache_path, timeout=10.0, rate_limit=5.0):
        self.cache_path = str(cache_path)
        self.timeout = timeout
        self.rate_limit = rate_limit
        self._last_request = 0.0
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.cache_path, check_same_thread=False, timeout=30)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute("CREATE TABLE IF NOT EXISTS metadata (ecosystem TEXT, name TEXT, raw TEXT, fetched_at REAL, status INTEGER, PRIMARY KEY (ecosystem, name))")
        self._conn.commit()

    def _cached(self, ecosystem, name):
        row = self._conn.execute("SELECT raw, status FROM metadata WHERE ecosystem=? AND name=?", (ecosystem, name)).fetchone()
        if row is None:
            return False, None
        return True, json.loads(row[0]) if row[0] else None

    def _store(self, ecosystem, name, raw, status):
        self._conn.execute(
            "INSERT OR REPLACE INTO metadata VALUES (?, ?, ?, ?, ?)",
            (ecosystem, name, json.dumps(raw) if raw is not None else None, time.time(), status),
        )
        self._conn.commit()

    def _get_json(self, url):
        with self._lock:
            interval = 1.0 / self.rate_limit if self.rate_limit > 0 else 0.0
            wait = interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8")), response.status
            finally:
                self._last_request = time.monotonic()

    def fetch(self, ecosystem, package_name):
        hit, value = self._cached(ecosystem, package_name)
        if hit:
            return value
        quoted = urllib.parse.quote(package_name, safe="@")
        urls = {
            "pypi": f"https://pypi.org/pypi/{quoted}/json",
            "gem": f"https://rubygems.org/api/v1/gems/{quoted}.json",
            "npm": f"https://registry.npmjs.org/{quoted}",
        }
        try:
            raw, status = self._get_json(urls[ecosystem])
            if ecosystem == "gem":
                versions, _ = self._get_json(f"https://rubygems.org/api/v1/versions/{quoted}.json")
                raw = {"gem": raw, "versions": versions}
            self._store(ecosystem, package_name, raw, status)
            return raw
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                self._store(ecosystem, package_name, None, 404)
            else:
                LOG.warning("metadata request failed for %s/%s: %s", ecosystem, package_name, exc)
        except Exception as exc:
            LOG.warning("metadata request failed for %s/%s: %s", ecosystem, package_name, exc)
        return None


def _date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def extract_meta(ecosystem, package_name, client) -> dict:
    missing = {key: None for key in _FIELDS}
    if client is None:
        return {**missing, "meta_is_missing": True}
    raw = client.fetch(ecosystem, package_name)
    if raw is None:
        return {**missing, "meta_is_missing": True}
    downloads = None
    maintainers = []
    dates = []
    repo = False
    if ecosystem == "pypi":
        # PyPI's JSON API intentionally does not expose download totals.
        releases = raw.get("releases", {})
        dates = [_date(item.get("upload_time_iso_8601") or item.get("upload_time")) for files in releases.values() for item in files]
        maintainers = raw.get("info", {}).get("maintainers") or []
        urls = raw.get("info", {}).get("project_urls") or {}
        repo = bool(raw.get("info", {}).get("home_page") or any(k.lower() in ("source", "repository", "github") for k in urls))
        release_count = len(releases)
    elif ecosystem == "gem":
        gem, versions = raw.get("gem", {}), raw.get("versions", [])
        downloads = gem.get("downloads")
        maintainers = gem.get("owners") or gem.get("authors") or []
        dates = [_date(item.get("built_at") or item.get("created_at")) for item in versions]
        repo = bool(gem.get("source_code_uri") or gem.get("homepage_uri"))
        release_count = len(versions)
    else:
        versions = raw.get("versions", {})
        maintainers = raw.get("maintainers") or []
        times = raw.get("time", {})
        dates = [_date(times.get(version)) for version in versions]
        repo = bool(raw.get("repository"))
        release_count = len(versions)
    dates = [value for value in dates if value is not None]
    now = datetime.now(timezone.utc)
    age = max((now - min(dates)).days, 0) if dates else None
    since = max((now - max(dates)).days, 0) if dates else None
    maintainer_count = len(maintainers) if not isinstance(maintainers, str) else len([x for x in maintainers.split(",") if x.strip()])
    return {
        "meta_downloads_total": downloads,
        "meta_maintainer_count": maintainer_count,
        "meta_release_count": release_count,
        "meta_release_freq": release_count / max(age, 1) * 365 if age is not None else None,
        "meta_pkg_age_days": age,
        "meta_days_since_last_release": since,
        "meta_has_repo_url": repo,
        "meta_is_missing": False,
    }
