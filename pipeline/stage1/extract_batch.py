"""정적 피처 일괄 추출 (venv_feat에서 실행, 고정 추출기 2409814).
1단계 검증과 같은 진입점: src.features.base.extract_features(path, ecosystem, groups=("static",)).
패키지마다 fork한 자식 프로세스에서 돌리고 제한 시간을 넘기면 강제 종료한다(설치·실행 없음, 아카이브 멤버는 메모리에서 읽음).
사용: extract_batch.py <extractor_dir> <tasks.jsonl> <out.jsonl> <workers> <timeout_s>"""
import json, multiprocessing as mp, os, resource, sys, tarfile, time, warnings, zlib

# 자식 프로세스 상한 (2026-11-24 승인, 제안 1). 추출기 코드는 고치지 않고 자식에만 건다.
CHILD_AS_BYTES = 2 * 1024 ** 3          # 주소 공간 2 GiB (넘으면 MemoryError → 추출 실패로 기록)
CHILD_CPU_SOFT, CHILD_CPU_HARD = 150, 170  # CPU 초 (soft 넘으면 SIGXCPU = exit -24, hard 넘으면 SIGKILL = -9)

ext_dir, tasks_path, out_path, workers, timeout = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
sys.path.insert(0, ext_dir)
warnings.filterwarnings("ignore")
from src.features.base import extract_features
from src.features import static_features as sf
for warm in ("_javascript_parser", "_ruby_parser", "_yara_rules"):   # 부모에서 한 번 만들어 자식이 물려받게 함
    if hasattr(sf, warm):
        getattr(sf, warm)()


def _limit_child():
    devnull = os.open(os.devnull, os.O_WRONLY)       # 파일 쓰기 0 바이트 상한 때문에 stdout/stderr 를 /dev/null 로 돌린다
    os.dup2(devnull, 1); os.dup2(devnull, 2); os.close(devnull)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (CHILD_CPU_SOFT, CHILD_CPU_HARD))
    resource.setrlimit(resource.RLIMIT_AS, (CHILD_AS_BYTES, CHILD_AS_BYTES))


GEM_META_MAX_GZ = 8 * 1024 * 1024        # metadata.gz 압축 크기 상한
GEM_META_MAX_OUT = 16 * 1024 * 1024      # 풀린 metadata 상한 (넘으면 too_large = 압축 폭탄 의심)


def gem_meta_status(path):
    """gem metadata 상태 (2026-11-24 승인 [A]-3, 표시 전용 — 추출기 코드·피처 값은 그대로). 메모리에서만, 상한을 두고 읽는다.
    ok / absent(metadata.gz 없음) / too_large(압축 8 MiB 또는 풀면 16 MiB 초과) / corrupt(풀 수 없음) / error:<예외>
    ok 가 아니면 추출기는 metadata 없이(설치 훅 판정 불가 상태로) 채점한다."""
    try:
        with tarfile.open(path, mode="r:*") as outer:
            for m in outer:
                if m.isfile() and m.name.lstrip("./") == "metadata.gz":
                    if m.size > GEM_META_MAX_GZ:
                        return "too_large"
                    f = outer.extractfile(m)
                    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    try:
                        d.decompress(f.read(GEM_META_MAX_GZ) if f is not None else b"", GEM_META_MAX_OUT)
                    except zlib.error:
                        return "corrupt"
                    if d.unconsumed_tail:
                        return "too_large"
                    return "ok" if d.eof else "corrupt"
        return "absent"
    except Exception as e:
        return f"error:{type(e).__name__}"


def child(task, conn):
    _limit_child()
    warnings.filterwarnings("ignore")
    gm = gem_meta_status(task["path"]) if task["ecosystem"] == "gem" else None
    t0 = time.time()
    try:
        r = extract_features(task["path"], task["ecosystem"], groups=("static",))
        conn.send({"id": task["id"], "ok": "error" not in r, "result": r, "seconds": time.time() - t0, "gem_meta": gm})
    except Exception as e:
        conn.send({"id": task["id"], "ok": False, "result": {"error": f"{type(e).__name__}: {e}"}, "seconds": time.time() - t0, "gem_meta": gm})
    conn.close()


def main():
    ctx = mp.get_context("fork")
    tasks = [json.loads(l) for l in open(tasks_path, encoding="utf-8")]
    pending, active = list(tasks), {}
    with open(out_path, "w", encoding="utf-8") as out:
        while pending or active:
            while pending and len(active) < workers:
                t = pending.pop(0)
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=child, args=(t, b), daemon=True)
                p.start(); b.close()
                active[t["id"]] = (p, a, time.time())
            for tid, (p, a, t0) in list(active.items()):
                if a.poll():
                    try:
                        msg = a.recv()
                    except EOFError:
                        msg = {"id": tid, "ok": False, "result": {"error": f"worker exited code {p.exitcode}"}, "seconds": time.time() - t0}
                    p.join(5)
                elif not p.is_alive():
                    msg = {"id": tid, "ok": False, "result": {"error": f"worker exited code {p.exitcode}"}, "seconds": time.time() - t0}
                elif time.time() - t0 > timeout:
                    p.kill(); p.join(5)
                    msg = {"id": tid, "ok": False, "result": {"error": f"timeout>{timeout}s"}, "seconds": time.time() - t0}
                else:
                    continue
                a.close(); del active[tid]
                out.write(json.dumps(msg, default=str) + "\n"); out.flush()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
