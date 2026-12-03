"""HTTP: 연락처가 담긴 User-Agent, 호스트별 최소 요청 간격, 재시도(429/5xx, Retry-After), 크기 상한.
허용 목록(2026-11-24 승인, 제안 2): https + 허용 호스트만. 리다이렉트 대상도 같은 검사를 거친다. 막힌 건은 blocked 에 센다."""
import hashlib, os, threading, time, urllib.error, urllib.parse, urllib.request


class SizeCap(Exception):
    pass


class UrlNotAllowed(Exception):
    def __init__(self, url, key):
        super().__init__(f"url not allowed: {key}")
        self.host = key


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, check):
        super().__init__()
        self._check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            self._check(newurl)          # 허용 밖이면 따라가지 않는다
        except UrlNotAllowed:
            fp.close()
            raise
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpError(Exception):
    def __init__(self, status, url):
        super().__init__(f"HTTP {status} {url}")
        self.status = status


class Http:
    def __init__(self, user_agent, min_interval, timeout=60, retries=3, allowed_hosts=None):
        self.ua, self.min_interval, self.timeout, self.retries = user_agent, min_interval, timeout, retries
        self.allowed = {h.lower() for h in allowed_hosts} if allowed_hosts else None
        self.blocked = {}           # '<scheme>://<host>' -> 막힌 요청 수 (보고용)
        self._opener = urllib.request.build_opener(_CheckedRedirect(self._check))
        self._locks, self._next = {}, {}
        self._guard = threading.Lock()
        self.requests = {}          # host -> 요청 수 (보고용)

    def _check(self, url):
        if self.allowed is None:
            return
        p = urllib.parse.urlsplit(url)
        host = (p.hostname or "").lower()
        try:
            port = p.port
        except ValueError:
            port = -1
        if p.scheme != "https" or host not in self.allowed or port not in (None, 443):
            key = f"{p.scheme}://{host or '(none)'}" + (f":{port}" if port not in (None, 443) else "")
            with self._guard:
                self.blocked[key] = self.blocked.get(key, 0) + 1
            raise UrlNotAllowed(url, key)

    def _wait(self, host):
        with self._guard:
            lock = self._locks.setdefault(host, threading.Lock())
        with lock:                  # 같은 호스트 요청은 간격을 두고 차례로 시작
            now = time.monotonic()
            delay = self._next.get(host, 0) - now
            if delay > 0:
                time.sleep(delay)
            self._next[host] = time.monotonic() + self.min_interval.get(host, 1.0)
            self.requests[host] = self.requests.get(host, 0) + 1

    def _open(self, url, headers):
        self._check(url)
        host = urllib.parse.urlsplit(url).hostname
        last = None
        for attempt in range(self.retries + 1):
            self._wait(host)
            req = urllib.request.Request(url, headers={"User-Agent": self.ua, **(headers or {})})
            try:
                return self._opener.open(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    ra = e.headers.get("Retry-After")
                    time.sleep(min(float(ra), 300) if ra and ra.isdigit() else 2 ** (attempt + 1))
                    last = e
                    continue
                raise HttpError(e.code, url)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                if attempt < self.retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        raise last

    def get_bytes(self, url, headers=None, max_bytes=None):
        with self._open(url, headers) as r:
            n = r.headers.get("Content-Length")
            if max_bytes and n and int(n) > max_bytes:
                raise SizeCap(f"content-length {n} > {max_bytes}")
            data = r.read((max_bytes or 0) + 1 if max_bytes else -1)
            if max_bytes and len(data) > max_bytes:
                raise SizeCap(f"body > {max_bytes}")
            return data

    def download(self, url, dest_dir, filename, max_bytes):
        """스트리밍으로 받아 sha256/sha512를 계산한다. 상한을 넘으면 지운다. 반환: (path, sha256, sha512_b64, size)."""
        import base64
        os.makedirs(dest_dir, exist_ok=True)
        tmp = os.path.join(dest_dir, ".part-" + os.urandom(6).hex())
        h256, h512, size = hashlib.sha256(), hashlib.sha512(), 0
        try:
            with self._open(url, None) as r, open(tmp, "wb") as f:
                n = r.headers.get("Content-Length")
                if n and int(n) > max_bytes:
                    raise SizeCap(f"content-length {n} > {max_bytes}")
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    size += len(chunk)
                    if size > max_bytes:
                        raise SizeCap(f"body > {max_bytes}")
                    h256.update(chunk); h512.update(chunk); f.write(chunk)
            sha = h256.hexdigest()
            final_dir = os.path.join(dest_dir, sha[:2], sha)
            os.makedirs(final_dir, exist_ok=True)
            path = os.path.join(final_dir, os.path.basename(filename) or "archive")
            os.replace(tmp, path)
            return path, sha, base64.b64encode(h512.digest()).decode(), size
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
