"""검토 묶음 (2026-11-25 승인 [I]). 일일 선정 20건마다 검토자가 읽을 글자 파일 1개를 만든다.
  reports/daily/<날짜>/review/packets/<review_id>.txt      검토자용 (점수 외 선정 정보 없음)
  reports/daily/<날짜>/internal/packets_manifest.csv      줄 수·상한 기록 (운영용)
- 아카이브는 메모리에서만 읽는다. 디스크에 풀지 않고, 패키지 코드를 실행·import 하지 않는다.
- 건마다 자식 프로세스에서 읽는다: 주소 공간 2 GiB, CPU 120초, 파일 쓰기 0, 코어 덤프 0. 결과 글은 파이프로 부모에게 넘긴다.
- 상한: 파일당 200줄, 묶음당 2,000줄, 한 줄 500자(넘으면 자르고 원래 길이를 적는다). 바이너리는 경로·크기·sha256 만.
- daily.py·run.py 와 따로 돈다. 실패해도 선정 결과와 원본 보관에 영향이 없고, 실패하면 logs/packets.log 에 ERROR 한 줄을 남긴다.
사용:
  감시(상시):  review_packets.py --watch [--from 2026-11-25] [--config /srv/detect/config/pipeline.yaml]
  하루 한 번:  review_packets.py --day-dir <reports/daily/날짜> [--db <state.sqlite>] [--log <packets.log>] [--force]"""
import argparse, csv, gzip, hashlib, io, json, multiprocessing as mp, os, posixpath, re, resource, sqlite3, stat, sys, tarfile, time, zipfile, zlib
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
FILE_LINES, PACKET_LINES, LINE_CHARS, CONTEXT = 200, 2000, 500, 5
FILE_LIST_LINES = 300                     # 파일 목록 줄 상한 (바이너리 → 코드 → 그 밖 순)
MAX_MEMBERS, MAX_READ, MAX_HASH, TOTAL_READ = 20000, 8 * 2**20, 64 * 2**20, 256 * 2**20
GEM_META_MAX_GZ, GEM_META_MAX_OUT, GEM_DATA_MAX = 8 * 2**20, 16 * 2**20, 64 * 2**20
SCAN_BYTES = 4 * 2**20                    # 파일 하나에서 호출을 찾는 범위
CHILD_AS, CHILD_CPU, CHILD_WALL = 2 * 2**30, (120, 130), 180
CODE_EXT = {".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx", ".py", ".pyw", ".pth", ".rb", ".rake", ".gemspec", ".sh", ".bash", ".zsh",
            ".ps1", ".psm1", ".bat", ".cmd", ".php", ".pl", ".lua", ".vbs"}
BIN_EXT = {".so", ".dll", ".exe", ".dylib", ".pyd", ".node", ".wasm", ".bin", ".o", ".a", ".jar", ".class", ".pyc", ".png", ".jpg",
           ".jpeg", ".gif", ".ico", ".webp", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".zip", ".gz", ".tgz", ".xz", ".bz2", ".7z", ".pdf"}
PAT = [("네트워크", re.compile(
            r"\brequire\(\s*['\"](?:node:)?(?:https?|net|dns|tls|dgram|http2)['\"]|\bfetch\s*\(|\baxios\b|XMLHttpRequest|WebSocket|"
            r"\bsocket\.|\bnew\s+Socket\b|urllib|\brequests\.(?:get|post|put|request|Session)\b|urlopen|http\.client|httpx\.|aiohttp|"
            r"Net::HTTP|open-uri|TCPSocket|\bcurl\b|\bwget\b|Invoke-WebRequest|discord(?:app)?\.com/api/webhooks|api\.telegram\.org|"
            r"ngrok|pastebin|\bdns\.(?:resolve|lookup)|\.onion\b|\b(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}\b", re.I)),
       ("실행·프로세스", re.compile(
            r"child_process|\bexecSync\b|\bexecFile(?:Sync)?\b|\bspawn(?:Sync)?\s*\(|\bfork\s*\(|\beval\s*\(|new\s+Function\s*\(|vm\.runIn|"
            r"subprocess|os\.system|os\.popen|os\.exec|os\.spawn|\bexec\s*\(|\bcompile\s*\(|__import__|importlib|\bsystem\s*\(|"
            r"Kernel\.exec|IO\.popen|Open3|%x[\(\{\[]|powershell|cmd\.exe|/bin/(?:ba)?sh\b|\bbash\s+-c\b", re.I)),
       ("인코딩", re.compile(
            r"\batob\s*\(|\bbtoa\s*\(|Buffer\.from\([^)]*['\"](?:base64|hex)['\"]|b64decode|b64encode|base64\.|fromCharCode|"
            r"\\x[0-9a-fA-F]{2}(?:\\x[0-9a-fA-F]{2}){7,}|\b_0x[0-9a-f]{4,}|marshal\.loads|zlib\.(?:decompress|inflate)|codecs\.decode|"
            r"bytes\.fromhex|\[::-1\]|unpack\(['\"]m|Base64\.|decode64|[A-Za-z0-9+/]{200,}={0,2}"))]
_BIDI = re.compile("[‪-‮⁦-⁩‎‏؜​-‍﻿]")
_CTRL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")      # 탭(\x09)만 그대로 둔다


def visible(s):
    s = _BIDI.sub(lambda m: f"⟦U+{ord(m.group()):04X}⟧", s)
    return _CTRL.sub(lambda m: f"⟦0x{ord(m.group()):02X}⟧", s)


def safe_name(n):
    n = (n or "").replace("\\", "/")
    return bool(n) and not n.startswith("/") and not (len(n) >= 2 and n[1] == ":") and ".." not in n.split("/")


# ---------------- 아카이브 읽기 (메모리에서만) ----------------
class Reader:
    def __init__(self):
        self.entries, self.read_total = [], 0
        self.members_capped = self.total_capped = False
        self.gem_meta, self.gem_meta_status = None, None

    def _add(self, path, size, kind, getter=None):
        e = {"path": path, "size": size, "kind": kind, "data": None, "sha256": None, "binary": False, "big": False}
        if kind == "file" and getter is not None:
            if self.read_total >= TOTAL_READ:
                self.total_capped = True
                e["big"] = True
            else:
                f = getter()
                if f is not None:
                    data = f.read(MAX_READ + 1)
                    self.read_total += len(data)
                    ext = posixpath.splitext(path)[1].lower()
                    e["binary"] = b"\x00" in data[:8192] or ext in BIN_EXT
                    if len(data) > MAX_READ:
                        e["big"] = True
                        if e["binary"] and size <= MAX_HASH:             # 큰 바이너리는 흘려 읽으며 sha256 만
                            h = hashlib.sha256(data)
                            for chunk in iter(lambda: f.read(2**20), b""):
                                h.update(chunk); self.read_total += len(chunk)
                            e["sha256"] = h.hexdigest()
                        data = data[:MAX_READ]
                    elif e["binary"]:
                        e["sha256"] = hashlib.sha256(data).hexdigest()
                    e["data"] = None if e["binary"] else data
        self.entries.append(e)

    def _tar(self, tf):
        n = 0
        for m in tf:
            n += 1
            if n > MAX_MEMBERS:
                self.members_capped = True
                return
            if m.isdir():
                continue
            if not safe_name(m.name):
                self._add(m.name, m.size, "unsafe")
            elif m.issym() or m.islnk():
                self._add(m.name, 0, "link")
            elif m.isfile():
                self._add(m.name, m.size, "file", lambda m=m: tf.extractfile(m))
            else:
                self._add(m.name, 0, "special")

    def read(self, path):
        low = path.lower()
        if low.endswith(".gem"):
            with tarfile.open(path, "r:*") as outer:
                for m in outer:
                    base = m.name.lstrip("./")
                    if not m.isfile():
                        continue
                    if base == "metadata.gz" and self.gem_meta_status is None:
                        if m.size > GEM_META_MAX_GZ:
                            self.gem_meta_status = "too_large"; continue
                        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        try:
                            out = d.decompress(outer.extractfile(m).read(GEM_META_MAX_GZ), GEM_META_MAX_OUT)
                            self.gem_meta_status = "too_large" if d.unconsumed_tail else ("ok" if d.eof else "corrupt")
                            if self.gem_meta_status == "ok":
                                self.gem_meta = out.decode("utf-8", "replace")
                        except zlib.error:
                            self.gem_meta_status = "corrupt"
                    elif base == "data.tar.gz":
                        if m.size > GEM_DATA_MAX:
                            self._add("data.tar.gz", m.size, "toobig")
                            continue
                        with tarfile.open(fileobj=io.BytesIO(outer.extractfile(m).read(GEM_DATA_MAX)), mode="r:*") as inner:
                            self._tar(inner)
            if self.gem_meta_status is None:
                self.gem_meta_status = "absent"
        elif low.endswith((".whl", ".zip", ".egg")):
            with zipfile.ZipFile(path) as zf:
                for n, info in enumerate(zf.infolist()):
                    if n >= MAX_MEMBERS:
                        self.members_capped = True; break
                    if info.is_dir():
                        continue
                    if not safe_name(info.filename):
                        self._add(info.filename, info.file_size, "unsafe")
                    elif stat.S_ISLNK(info.external_attr >> 16):
                        self._add(info.filename, info.file_size, "link")
                    else:
                        self._add(info.filename, info.file_size, "file", lambda info=info: zf.open(info))
        else:
            with tarfile.open(path, "r:*") as tf:
                self._tar(tf)


# ---------------- 묶음 쓰기 ----------------
class Out:
    def __init__(self):
        self.lines, self.capped = [], False
        self.long_lines = self.files_capped = 0

    def room(self):
        return PACKET_LINES - 1 - len(self.lines)           # 마지막 한 줄은 상한 안내용

    def add(self, s=""):
        if self.room() <= 0:
            self.capped = True
            return False
        self.lines.append(s)
        return True

    def text_line(self, raw):
        raw = raw.rstrip("\r")
        if len(raw) > LINE_CHARS:
            self.long_lines += 1
            return visible(raw[:LINE_CHARS]) + f" …[줄 잘림: 원래 {len(raw)}자]"
        return visible(raw)


def is_code(e):
    if e["kind"] != "file" or e["binary"]:
        return False
    p = e["path"]
    if posixpath.splitext(p)[1].lower() in CODE_EXT:
        return True
    parts = p.split("/")
    return any(x in ("bin", "exe") for x in parts[:-1]) and (e["data"] or b"")[:2] == b"#!"


def lines_of(e):
    return (e["data"] or b"")[:SCAN_BYTES].decode("utf-8", "replace").split("\n")


def show_file(o, e, label, head_only=None):
    """파일 내용(앞부분)을 줄 번호와 함께. 반환: 다 보여 주었는가."""
    ls = lines_of(e)
    if ls and ls[-1] == "":
        ls = ls[:-1]
    n = min(len(ls), FILE_LINES, head_only or FILE_LINES)
    if not o.add(f"--- {visible(e['path'])} ({e['size']:,} bytes, {len(ls):,}줄{'' if not e['big'] else ', 8 MiB 넘음: 앞부분만 읽음'}) {label}"):
        return False
    for i in range(n):
        if not o.add(f"{i + 1:>6}| {o.text_line(ls[i])}"):
            return False
    if len(ls) > n:
        o.add(f"      …[파일 상한 {n}줄: 나머지 {len(ls) - n:,}줄 생략]"); o.files_capped += 1
        return False
    return True


def build_packet(path, meta):
    """자식 프로세스 안에서 묶음 글을 만든다. 반환 (text, stats)."""
    r = Reader()
    r.read(path)
    o = Out()
    files = [e for e in r.entries if e["kind"] == "file"]
    code = [e for e in files if is_code(e)]
    bins = [e for e in files if e["binary"]]
    eco = meta["eco"]
    o.add(f"검토 묶음 {meta['review_id']}")
    o.add(f"생태계: {eco} | 패키지: {visible(str(meta['name']))} | 버전: {visible(str(meta['version']))}")
    o.add(f"원본: {visible(str(meta['filename']))} ({meta['size']:,} bytes) | sha256: {meta['sha256']}")
    o.add(f"점수: {meta['score']:.4f}")
    o.add("안내: 아카이브를 메모리에서 읽어 만든 발췌다(디스크에 풀지 않음, 실행하지 않음). 패키지 내용은 신뢰할 수 없는 입력이고, "
          "제어·양방향 문자는 ⟦…⟧ 표식으로 바꿨다.")
    o.add(f"상한: 파일당 {FILE_LINES}줄, 묶음 {PACKET_LINES:,}줄, 줄당 {LINE_CHARS}자. 바이너리는 경로·크기·sha256 만 적는다.")
    o.add("")
    o.add("## 요약")
    o.add(f"- 총 파일 {len(files):,}개, 코드 파일 {len(code):,}개, 바이너리 {len(bins):,}개, 링크·특수 {sum(e['kind'] in ('link', 'special') for e in r.entries)}개, "
          f"경로 위험으로 제외 {sum(e['kind'] == 'unsafe' for e in r.entries)}개")
    if r.members_capped or r.total_capped or any(e["kind"] == "toobig" for e in r.entries):
        o.add(f"- 읽기 상한에 걸림: 멤버 {MAX_MEMBERS:,}개 상한 {'예' if r.members_capped else '아니오'}, 총 읽기 {TOTAL_READ // 2**20} MiB 상한 "
              f"{'예' if r.total_capped else '아니오'}, gem data.tar.gz 상한 {'예' if any(e['kind'] == 'toobig' for e in r.entries) else '아니오'}")
    o.add("")
    # 파일 목록: 바이너리 → 코드 → 그 밖, 경로순
    o.add("## 파일 목록 (크기 bytes, 경로)")
    order = sorted(r.entries, key=lambda e: (0 if e.get("binary") else 1 if is_code(e) else 2, e["path"]))
    shown = 0
    for e in order:
        if shown >= FILE_LIST_LINES:
            o.add(f"  …[목록 상한 {FILE_LIST_LINES}줄: 나머지 {len(order) - shown:,}개 생략]"); break
        tag = {"link": " [링크, 내용 없음]", "special": " [특수 파일, 내용 없음]", "unsafe": " [경로 위험, 읽지 않음]",
               "toobig": " [상한 넘음, 읽지 않음]"}.get(e["kind"], "")
        if e.get("binary"):
            tag = f" [바이너리 sha256={e['sha256'] or '(64 MiB 넘음, 생략)'}]"
        if not o.add(f"{e['size']:>12,}  {visible(e['path'])}{tag}"):
            break
        shown += 1
    list_capped = shown < len(order)
    o.add("")
    full_shown, hook_paths = set(), []
    # 매니페스트
    o.add("## 매니페스트")
    if eco == "npm":
        pj = sorted((e for e in files if e["path"].split("/")[-1] == "package.json" and len(e["path"].split("/")) <= 2 and not e["binary"]),
                    key=lambda e: (e["path"] != "package/package.json", e["path"]))
        if not pj:
            o.add("- package.json 없음")
        else:
            root = posixpath.dirname(pj[0]["path"])
            try:
                obj = json.loads((pj[0]["data"] or b"").decode("utf-8", "replace"))
            except Exception as ex:
                obj = None
                o.add(f"- {visible(pj[0]['path'])}: JSON 을 읽을 수 없음 ({type(ex).__name__})")
            if isinstance(obj, dict):
                sc = obj.get("scripts") if isinstance(obj.get("scripts"), dict) else {}
                o.add(f"- scripts ({len(sc)}개):" if sc else "- scripts: 없음")
                for k, v in sc.items():
                    o.add(f"    {o.text_line(str(k))}: {o.text_line(str(v))}")
                for key in ("dependencies", "optionalDependencies"):
                    deps = obj.get(key) if isinstance(obj.get(key), dict) else {}
                    o.add(f"- {key} 이름 ({len(deps)}개): " + ("없음" if not deps else ""))
                    names = [visible(str(d)) for d in deps]
                    for i in range(0, len(names), 10):
                        if not o.add("    " + o.text_line(", ".join(names[i:i + 10]))):
                            break
                for hook in ("preinstall", "install", "postinstall"):
                    cmd = sc.get(hook)
                    if isinstance(cmd, str):
                        for tok in re.findall(r"[\w./@-]+\.(?:c?js|mjs|ts|sh|py)\b", cmd):
                            p = posixpath.normpath(posixpath.join(root, tok.lstrip("./")) if root else tok.lstrip("./"))
                            if p not in hook_paths:
                                hook_paths.append(p)
    elif eco == "pypi":
        sp = [e for e in files if e["path"].split("/")[-1] == "setup.py" and len(e["path"].split("/")) <= 2]
        if sp:
            o.add("- setup.py 전체 (설치 때 실행되는 파일):")
            if show_file(o, sp[0], "[setup.py]"):
                full_shown.add(sp[0]["path"])
        else:
            o.add("- setup.py 없음 (" + ("wheel" if meta["filename"].lower().endswith(".whl") else "pyproject 등 setup.py 없는 sdist") + ")")
    elif eco == "gem":
        o.add(f"- metadata 상태: {r.gem_meta_status}")
        md = r.gem_meta or ""
        for key in ("extensions", "executables"):
            m = re.search(rf"^{key}:[ \t]*(\[\])?[ \t]*\n((?:[ \t]*-[ \t]+.*\n?)*)", md, re.M)
            items = [x.strip()[1:].strip().strip("'\"") for x in (m.group(2).splitlines() if m and not m.group(1) else []) if x.strip().startswith("-")]
            o.add(f"- {key} ({len(items)}개): " + ("없음" if not items else ""))
            for it in items:
                o.add("    " + o.text_line(it))
            if key == "extensions":
                hook_paths += [it for it in items if it]
    o.add("")
    # 설치 훅이 가리키는 파일
    o.add("## 설치 훅이 가리키는 파일 (앞부분)")
    byp = {e["path"]: e for e in files}
    if eco == "pypi":
        o.add("- setup.py 가 설치 훅에 해당한다(위 매니페스트에 표시)." if full_shown or any(e["path"].endswith("setup.py") for e in files) else "- 없음")
    elif not hook_paths:
        o.add("- 없음")
    for p in hook_paths:
        e = byp.get(p) or next((x for x in files if x["path"].endswith("/" + p)), None)
        if e is None:
            o.add(f"- {visible(p)}: 아카이브에 없음")
        elif e["binary"]:
            o.add(f"- {visible(e['path'])}: 바이너리 ({e['size']:,} bytes, sha256={e['sha256']})")
        elif show_file(o, e, "[설치 훅 대상]"):
            full_shown.add(e["path"])
    o.add("")
    # 네트워크·실행·프로세스·인코딩 호출이 있는 줄
    o.add(f"## 네트워크·실행·프로세스·인코딩 호출이 있는 줄 (앞뒤 {CONTEXT}줄, ▶ = 적중 줄)")
    hits = []
    for e in code:
        if e["path"] in full_shown:
            continue
        ls = lines_of(e)
        hl = {}
        for i, line in enumerate(ls):
            cats = [c for c, rx in PAT if rx.search(line)]
            if cats:
                hl[i] = cats
        if hl:
            hits.append((e["path"] not in hook_paths, -len(hl), e["path"], e, ls, hl))
    hits.sort(key=lambda t: t[:3])
    if not hits:
        o.add("- 없음")
    done_files = 0
    for _, _, _, e, ls, hl in hits:
        if o.room() <= 1:
            o.capped = True
            break
        ranges = []
        for i in sorted(hl):
            a, b = max(0, i - CONTEXT), min(len(ls), i + CONTEXT + 1)
            if ranges and a <= ranges[-1][1]:
                ranges[-1][1] = max(b, ranges[-1][1])
            else:
                ranges.append([a, b])
        o.add(f"--- {visible(e['path'])} (적중 {len(hl)}줄)")
        used = 0
        for a, b in ranges:
            if used + (b - a) > FILE_LINES:
                o.add(f"      …[파일 상한 {FILE_LINES}줄: 이 파일의 나머지 적중 생략]"); o.files_capped += 1
                break
            for i in range(a, b):
                mark = f"▶[{','.join(hl[i])}]" if i in hl else ""
                if not o.add(f"{i + 1:>6}| {mark}{' ' if mark else ''}{o.text_line(ls[i])}"):
                    break
                used += 1
            if o.capped:
                break
            if (a, b) != tuple(ranges[-1]):
                o.add("      …")
        done_files += 1
        if o.capped:
            break
    if o.capped:
        o.lines.append(f"…[묶음 상한 {PACKET_LINES:,}줄 도달: 이후 생략. 적중 파일 {len(hits):,}개 중 {done_files:,}개 표시]")
    stats = {"lines": len(o.lines), "packet_capped": o.capped, "files_capped": o.files_capped, "file_list_capped": list_capped,
             "long_lines": o.long_lines, "n_files": len(files), "n_code": len(code), "n_binary": len(bins),
             "n_hit_files": len(hits), "members_capped": r.members_capped, "total_read_capped": r.total_capped}
    return "\n".join(o.lines) + "\n", stats


def _child(path, meta, conn):
    devnull = os.open(os.devnull, os.O_WRONLY); os.dup2(devnull, 1); os.dup2(devnull, 2); os.close(devnull)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, CHILD_CPU); resource.setrlimit(resource.RLIMIT_AS, (CHILD_AS, CHILD_AS))
    try:
        conn.send(("ok",) + build_packet(path, meta))
    except BaseException as e:
        conn.send(("error", f"{type(e).__name__}: {str(e)[:200]}", None))
    conn.close()


def run_child(path, meta):
    a, b = mp.get_context("fork").Pipe(duplex=False)
    p = mp.get_context("fork").Process(target=_child, args=(path, meta, b), daemon=True)
    p.start(); b.close()
    if a.poll(CHILD_WALL):
        try:
            res = a.recv()
        except EOFError:
            res = ("error", f"자식 종료 코드 {p.exitcode}", None)
    else:
        p.kill(); res = ("error", f"제한 시간 {CHILD_WALL}초 초과", None)
    p.join(5)
    if p.is_alive():
        p.kill()
    return res


# ---------------- 하루 단위 ----------------
def log_line(log, level, msg):
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} {level} {msg}\n")


def build_day(day_dir, db_path, log, force=False):
    sel_p, man_p = os.path.join(day_dir, "internal", "selection_key.csv"), os.path.join(day_dir, "internal", "packets_manifest.csv")
    if os.path.exists(man_p) and not force:
        return None
    day = os.path.basename(day_dir.rstrip("/"))
    try:
        out_dir = os.path.join(day_dir, "review", "packets")
        os.makedirs(out_dir, exist_ok=True)
        sel = list(csv.DictReader(open(sel_p, encoding="utf-8")))
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=60)
        rows, failed = [], []
        for s in sel:
            r = db.execute("SELECT eco, name, version, filename, sha256, size, score, path FROM items WHERE id=?", (int(s["id"]),)).fetchone()
            rid = s["review_id"]
            if not re.fullmatch(r"R\d{8}-\d{2}", rid):
                failed.append((rid, "review_id 형식 이상")); continue
            if r is None or not r[7] or not os.path.exists(r[7]):
                failed.append((rid, "원본 없음")); rows.append({"review_id": rid, "status": "failed", "error": "원본 없음"}); continue
            meta = {"review_id": rid, "eco": r[0], "name": r[1], "version": r[2], "filename": r[3], "sha256": r[4], "size": r[5] or 0, "score": r[6]}
            st, text, stats = run_child(r[7], meta)
            if st != "ok":
                failed.append((rid, text)); rows.append({"review_id": rid, "status": "failed", "error": text}); continue
            tmp = os.path.join(out_dir, f".{rid}.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, os.path.join(out_dir, f"{rid}.txt"))
            rows.append({"review_id": rid, "status": "ok", "error": "", **stats})
        keys = ["review_id", "status", "error", "lines", "packet_capped", "files_capped", "file_list_capped", "long_lines", "n_files",
                "n_code", "n_binary", "n_hit_files", "members_capped", "total_read_capped"]
        with open(man_p + ".tmp", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        os.replace(man_p + ".tmp", man_p)
        ok = [x for x in rows if x["status"] == "ok"]
        ln = sorted(x["lines"] for x in ok)
        if failed:
            log_line(log, "ERROR", f"date={day} packets_ok={len(ok)}/{len(sel)} failed={len(failed)} " + "; ".join(f"{a}:{b}" for a, b in failed)[:500])
        else:
            log_line(log, "INFO", f"date={day} packets_ok={len(ok)}/{len(sel)} lines min/median/max={ln[0] if ln else 0}/{ln[len(ln) // 2] if ln else 0}/{ln[-1] if ln else 0}")
        return rows
    except Exception as e:
        log_line(log, "ERROR", f"date={day} packets 실패 {type(e).__name__}: {str(e)[:300]}")
        try:   # 같은 날을 되풀이해 시도하며 ERROR 를 쌓지 않도록 실패 기록을 남긴다
            with open(man_p, "w", encoding="utf-8") as f:
                f.write(f"review_id,status,error\n,failed,{type(e).__name__}\n")
        except Exception:
            pass
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/srv/detect/config/pipeline.yaml")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--from", dest="from_date", default="2026-11-25")
    ap.add_argument("--day-dir"); ap.add_argument("--db"); ap.add_argument("--log"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.day_dir:
        rows = build_day(a.day_dir, a.db, a.log or os.path.join(a.day_dir, "packets.log"), a.force)
        print(json.dumps(rows, ensure_ascii=False, default=str))
        return
    import yaml
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    P = cfg["paths"]
    log, stop, daily = os.path.join(P["logs"], "packets.log"), os.path.join(P["data"], "STOP"), os.path.join(P["reports"], "daily")
    log_line(log, "INFO", f"watch start from={a.from_date}")
    while True:
        try:
            for d in sorted(os.listdir(daily)) if os.path.isdir(daily) else []:
                dd = os.path.join(daily, d)
                if (re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) and d >= a.from_date and os.path.exists(os.path.join(dd, "summary.md"))
                        and os.path.exists(os.path.join(dd, "internal", "selection_key.csv"))):
                    build_day(dd, P["db"], log)
        except Exception as e:
            log_line(log, "ERROR", f"watch {type(e).__name__}: {str(e)[:300]}")
        if os.path.exists(stop) and not any("pipeline/run.py" in open(f"/proc/{p}/cmdline", "rb").read().decode("utf-8", "replace").replace("\0", " ")
                                            for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline")):
            log_line(log, "INFO", "watch end (STOP, run.py 없음)")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
