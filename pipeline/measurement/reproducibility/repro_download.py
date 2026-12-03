#!/usr/bin/env python3
"""재현 검증용 내려받기 (2026-11-25). 목록의 (생태계, 이름, 버전)을 레지스트리에서 받아 sha256 이 같은 것만 남긴다.

- 본 가동의 pipeline/net.py Http 를 그대로 쓴다: https·허용 호스트만, 리다이렉트도 검사, 호스트별 간격, 크기 상한, 스트리밍 해시.
- 받은 파일은 풀지도 열지도 않는다. 해시만 계산한다.
- 입력 JSONL 한 줄: {"key","eco","name","version","sha256"}  (eco: npm|pypi|gem)
- 출력 JSONL 한 줄: 입력 + {"status": ok|sha_mismatch|missing|size_cap|url_not_allowed|error, "detail", "path", "size", "got_sha256"}
  ok 가 아닌 것은 파일을 남기지 않는다.
사용: python -I -B repro_download.py IN.jsonl OUT.jsonl DEST_DIR
"""
import json
import os
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, "/srv/detect/pipeline")
from net import Http, HttpError, SizeCap, UrlNotAllowed  # noqa: E402

UA = "malware-pipeline-repro/1"          # 일반 이름. 연락처를 넣지 않는다
HOSTS = ["registry.npmjs.org", "pypi.org", "files.pythonhosted.org", "rubygems.org", "index.rubygems.org"]
INTERVAL = {h: 1.0 for h in HOSTS}       # 본 가동과 겹치므로 본 가동보다 느리게
MAX_ARCHIVE = 52428800                   # 본 가동 http.max_archive_bytes 와 같음 (50 MiB)
MAX_META = 32 * 1024 * 1024
MAX_PACKUMENT = 31457280                 # 본 가동 http.max_packument_bytes 와 같음 (30 MiB)


def npm_real_name(name):
    """'@scope@name' (입력 파일 표기) → '@scope/name'. 이미 '/' 가 있거나 범위 이름이 아니면 그대로."""
    if name.startswith("@") and "/" not in name and name.count("@") >= 2:
        return "@" + name[1:].replace("@", "/", 1)
    return name


def resolve(http, j):
    """(url, filename) 또는 예외. 레지스트리 메타데이터에서 같은 버전·같은 sha256 의 파일을 찾는다."""
    eco, name, ver, want = j["eco"], j["name"], j["version"], j["sha256"].lower()
    q = urllib.parse.quote
    if eco == "npm":
        # 본 가동(feeds.poll_npm)과 같은 요청: 전체 문서 registry.npmjs.org/{quote(name, safe="@")}, Accept: application/json,
        # 30 MiB 상한, versions[ver].dist.tarball. 입력의 '@scope@name' 표기는 실제 이름 '@scope/name' 으로 되돌린다
        # (npm 이름에는 맨 앞 말고 '@' 가 올 수 없어 모호하지 않다).
        real = npm_real_name(name)
        d = json.loads(http.get_bytes(f"https://registry.npmjs.org/{q(real, safe='@')}",
                                      headers={"Accept": "application/json"}, max_bytes=MAX_PACKUMENT))
        vdoc = (d.get("versions") or {}).get(ver)
        if not vdoc:
            raise LookupError("version_not_in_packument")
        url = (vdoc.get("dist") or {}).get("tarball")
        if not url:
            raise LookupError("no_tarball")
        return url, url.rsplit("/", 1)[-1], None
    if eco == "pypi":
        d = json.loads(http.get_bytes(f"https://pypi.org/pypi/{q(name, safe='')}/{q(ver, safe='')}/json",
                                      max_bytes=MAX_META))
        files = d.get("urls") or []
        hit = [f for f in files if (f.get("digests") or {}).get("sha256", "").lower() == want]
        if not hit:
            return None, None, f"registry_files={len(files)} none_with_same_sha256"
        return hit[0]["url"], hit[0]["filename"], None
    if eco == "gem":
        vs = json.loads(http.get_bytes(f"https://rubygems.org/api/v1/versions/{q(name, safe='')}.json",
                                       max_bytes=MAX_META))
        same_ver = [v for v in vs if v.get("number") == ver]
        if not same_ver:
            raise LookupError("version_not_listed")
        hit = [v for v in same_ver if (v.get("sha") or "").lower() == want]
        if not hit:
            return None, None, f"platforms={len(same_ver)} none_with_same_sha256"
        plat = hit[0].get("platform") or "ruby"
        fn = f"{name}-{ver}" + ("" if plat == "ruby" else f"-{plat}") + ".gem"
        return f"https://rubygems.org/downloads/{q(fn, safe='')}", fn, None
    raise ValueError(f"unknown eco {eco}")


def one(http, j, dest):
    r = dict(j, status=None, detail=None, path=None, size=None, got_sha256=None)
    try:
        url, fn, why = resolve(http, j)
        if url is None:
            r.update(status="sha_mismatch", detail=why)
            return r
        path, sha, _s512, size = http.download(url, os.path.join(dest, j["eco"]), fn, MAX_ARCHIVE)
        r.update(got_sha256=sha, size=size)
        if sha != j["sha256"].lower():
            os.remove(path)
            r.update(status="sha_mismatch", detail="downloaded_file_sha256_differs")
        else:
            r.update(status="ok", path=path)
    except HttpError as e:
        r.update(status="missing" if e.status in (404, 410) else "error", detail=f"http_{e.status}")
    except LookupError as e:
        r.update(status="missing", detail=str(e))
    except SizeCap as e:
        r.update(status="size_cap", detail=str(e)[:200])
    except UrlNotAllowed as e:
        r.update(status="url_not_allowed", detail=str(e.host) if hasattr(e, "host") else "blocked")
    except Exception as e:
        r.update(status="error", detail=f"{type(e).__name__}: {e}"[:300])
    return r


def main():
    inp, outp, dest = sys.argv[1:4]
    jobs = [json.loads(x) for x in open(inp, encoding="utf-8") if x.strip()]
    http = Http(UA, INTERVAL, timeout=60, retries=2, allowed_hosts=HOSTS)
    out, lock = [], threading.Lock()

    def worker(eco):
        for j in jobs:
            if j["eco"] != eco:
                continue
            t = time.time()
            r = one(http, j, dest)
            r["t_s"] = round(time.time() - t, 2)
            with lock:
                out.append(r)
    ths = [threading.Thread(target=worker, args=(e,)) for e in sorted({j["eco"] for j in jobs})]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    order = {j["key"]: i for i, j in enumerate(jobs)}
    out.sort(key=lambda r: order[r["key"]])
    with open(outp, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = {}
    for r in out:
        k = (r["eco"], r["status"])
        cnt[k] = cnt.get(k, 0) + 1
    print(json.dumps({f"{e}:{s}": n for (e, s), n in sorted(cnt.items())}), flush=True)
    print("blocked:", http.blocked, "requests:", http.requests, flush=True)


if __name__ == "__main__":
    main()
