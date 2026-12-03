"""레지스트리 피드 수집. 이름·버전은 레지스트리가 주는 값을 쓴다(파일명에서 자르지 않는다).
각 poll_* 함수는 새로 발견한 배포 파일 항목 목록을 돌려준다."""
import email.utils, json, re, time, urllib.parse
from datetime import datetime, timezone
from xml.etree import ElementTree as ET


def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat()


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


# ---------------- PyPI ----------------
def _pick_pypi_file(urls):
    """sdist > py3-none-any wheel > 첫 wheel(파일명 순). 나머지는 목록만 남긴다."""
    live = [u for u in urls if not u.get("yanked")]
    sd = [u for u in live if u.get("packagetype") == "sdist"]
    wh = sorted((u for u in live if u.get("packagetype") == "bdist_wheel"), key=lambda u: u["filename"])
    pure = [u for u in wh if u["filename"].endswith("-py3-none-any.whl") or u["filename"].endswith("-py2.py3-none-any.whl")]
    pick = (sd or pure or wh or [None])[0]
    others = [u["filename"] for u in live if pick is None or u["filename"] != pick["filename"]]
    return pick, others


def poll_pypi(http, cfg, store, since_ts, prev_poll=None):
    out = []
    new_names = set()
    try:
        x = ET.fromstring(http.get_bytes(cfg["packages_rss"]))
        for item in x.iter("item"):
            m = re.search(r"/project/([^/]+)/", item.findtext("link") or "")
            if m:
                new_names.add(m.group(1).lower())
    except Exception as e:
        store.log_feed("pypi", "error", 0, f"packages_rss {type(e).__name__}: {e}")
    x = ET.fromstring(http.get_bytes(cfg["updates_rss"]))
    items = list(x.iter("item"))
    store.log_feed("pypi", "feed_items", len(items))
    oldest = None
    for item in items:
        pub = email.utils.parsedate_to_datetime(item.findtext("pubDate")).timestamp()
        oldest = pub if oldest is None else min(oldest, pub)
        if pub < since_ts:
            continue
        m = re.search(r"/project/([^/]+)/([^/]+)/", item.findtext("link") or "")
        if not m:
            continue
        link_name, link_ver = urllib.parse.unquote(m.group(1)), urllib.parse.unquote(m.group(2))
        key = f"pypi-rel:{link_name.lower()}=={link_ver}"
        if store.cursor(key):
            continue
        store.cursor(key, "1")
        try:
            j = json.loads(http.get_bytes(cfg["json_api"].format(name=urllib.parse.quote(link_name), version=urllib.parse.quote(link_ver))))
        except Exception as e:
            store.log_feed("pypi", "release_error", 1, f"{link_name} {link_ver}: {type(e).__name__}: {e}")
            if getattr(e, "status", None) == 404:       # RSS에는 있는데 JSON이 404 → 등록 직후 삭제 가능
                store.log_feed("pypi", "possibly_unpublished", 1, f"{link_name}=={link_ver}")
            continue
        name, version = j["info"]["name"], j["info"]["version"]
        store.log_feed("pypi", "new_release", 1, f"{name}=={version}")
        pick, others = _pick_pypi_file(j.get("urls", []))
        if pick is None:
            store.log_feed("pypi", "release_no_file", 1, f"{name}=={version}")
            continue
        out.append({"eco": "pypi", "name": name, "version": version, "filename": pick["filename"], "url": pick["url"],
                    "expected_digest": "sha256:" + pick["digests"]["sha256"], "size": pick.get("size"),
                    "published_at": pick.get("upload_time_iso_8601"), "first_name": link_name.lower() in new_names,
                    "feed": "pypi_updates_rss", "other_files": others})
    if prev_poll and oldest is not None and oldest > prev_poll:   # 직전 조회 이후 100건을 넘게 올라옴
        store.log_feed("pypi", "feed_gap_possible", 1, f"oldest item {oldest} > previous poll {prev_poll}")
    return out


# ---------------- npm ----------------
_NPM_RECHECK = {}          # pid -> (다음 확인 시각, 시도 횟수)
RECHECK_404 = (60, 300)
def poll_npm(http, cfg, store, since_ts, max_packument):
    seq = store.cursor("npm_seq")
    if seq is None:
        seq = json.loads(http.get_bytes(cfg["changes"].rsplit("/", 1)[0] + "/"))["update_seq"]
        store.cursor("npm_seq", seq)
        return []
    j = json.loads(http.get_bytes(f"{cfg['changes']}?since={seq}&limit={cfg.get('changes_limit', 500)}"))
    res = j.get("results", [])
    store.log_feed("npm", "changes", len(res))
    ids = list(dict.fromkeys(r["id"] for r in res if not r["id"].startswith("_design/") and not r.get("deleted")))
    now = time.time()
    due = [pid for pid, (t, _) in _NPM_RECHECK.items() if t <= now]   # 404였던 패키지 다시 확인
    ids = list(dict.fromkeys(due + ids))
    store.log_feed("npm", "deleted", sum(1 for r in res if r.get("deleted")))
    out = []
    for pid in ids:
        try:
            doc = json.loads(http.get_bytes(cfg["packument"].format(name=urllib.parse.quote(pid, safe="@")),
                                            headers={"Accept": "application/json"}, max_bytes=max_packument))
        except Exception as e:
            n = _NPM_RECHECK.pop(pid, (0, 0))[1]
            if getattr(e, "status", None) == 404 and n < len(RECHECK_404):
                _NPM_RECHECK[pid] = (time.time() + RECHECK_404[n], n + 1)
                store.log_feed("npm", "packument_404_retry", 1, f"{pid} attempt {n + 1}")
            else:
                store.log_feed("npm", "packument_error", 1, f"{pid}: {type(e).__name__}: {e}" + (" (after retries)" if n else ""))
                if getattr(e, "status", None) == 404:   # 재시도 뒤에도 404 → 등록 직후 삭제 가능
                    store.log_feed("npm", "possibly_unpublished", 1, pid)
            continue
        _NPM_RECHECK.pop(pid, None)
        t = doc.get("time", {})
        if "unpublished" in t:
            store.log_feed("npm", "unpublished", 1, pid)
            store.log_feed("npm", "possibly_unpublished", 1, pid)
            continue
        name = doc.get("name", pid)
        created = t.get("created")
        first = bool(created) and _ts(created) >= since_ts
        for ver, vdoc in (doc.get("versions") or {}).items():
            vt = t.get(ver)
            if not vt or _ts(vt) < since_ts:
                continue
            key = f"npm-ver:{name}@{ver}"
            if store.cursor(key):
                continue
            store.cursor(key, "1")
            dist = vdoc.get("dist", {})
            integ = dist.get("integrity") or ""
            exp = ("sha512:" + integ.split("-", 1)[1]) if integ.startswith("sha512-") else (f"sha1:{dist['shasum']}" if dist.get("shasum") else None)
            store.log_feed("npm", "new_version", 1, f"{name}@{ver}")
            out.append({"eco": "npm", "name": name, "version": ver, "filename": dist.get("tarball", "").rsplit("/", 1)[-1],
                        "url": dist.get("tarball"), "expected_digest": exp, "size": None, "published_at": vt,
                        "first_name": first, "feed": "npm_changes"})
    store.cursor("npm_seq", j.get("last_seq", seq))
    return out


# ---------------- RubyGems ----------------
def poll_gem(http, cfg, store, since_ts, prev_poll=None):
    new_names = set()
    try:
        new_names = {g["name"] for g in json.loads(http.get_bytes(cfg["latest"]))}
    except Exception as e:
        store.log_feed("gem", "error", 0, f"latest {type(e).__name__}: {e}")
    j = json.loads(http.get_bytes(cfg["just_updated"]))
    store.log_feed("gem", "feed_items", len(j))
    out, oldest = [], None
    for g in j:
        ts = _ts(g["version_created_at"])
        oldest = ts if oldest is None else min(oldest, ts)
        if ts < since_ts:
            continue
        key = f"gem-ver:{g['name']}-{g['version']}-{g.get('platform')}"
        if store.cursor(key):
            continue
        store.cursor(key, "1")
        store.log_feed("gem", "new_version", 1, f"{g['name']} {g['version']} {g.get('platform')}")
        out.append({"eco": "gem", "name": g["name"], "version": g["version"], "filename": g["gem_uri"].rsplit("/", 1)[-1],
                    "url": g["gem_uri"], "expected_digest": "sha256:" + g["sha"], "size": None,
                    "published_at": g["version_created_at"], "first_name": g["name"] in new_names, "feed": "gem_just_updated"})
    if prev_poll and oldest is not None and oldest > prev_poll:
        store.log_feed("gem", "feed_gap_possible", 1, f"oldest {oldest} > previous poll {prev_poll}")
    return out
