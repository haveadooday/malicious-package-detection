#!/usr/bin/env python3
"""재현 검증 2 (가) 실행기: 내려받기 결과(download.jsonl)의 ok 항목을 하나씩 자식 프로세스로 토큰화한다.
자식 제한은 본 가동 추출기(extract_batch.py)와 같다: 주소 공간 2 GiB, CPU 150/170 초, 파일 쓰기 0, 코어 0.
결과는 stdout 파이프로만 받는다(파일 쓰기 0 이어도 파이프는 쓸 수 있다). 자식은 압축을 메모리에서 읽는다(묶음 코드).
사용: python -I -B tok_run.py DOWNLOAD_JSONL OUT_JSONL BUNDLE_DIR VOCAB_JSON PYTHON [WORKERS]
"""
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

AS_BYTES = 2 * 1024 ** 3
CPU_SOFT, CPU_HARD = 150, 170
WALL = 200
MAX_OUT = 4 * 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))


def limits():
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SOFT, CPU_HARD))
    resource.setrlimit(resource.RLIMIT_AS, (AS_BYTES, AS_BYTES))


def run_one(job, bundle, vocab, py):
    t = time.time()
    res = {"key": job["key"], "sha256": job["sha256"], "eco": job["eco"]}
    try:
        p = subprocess.run([py, "-I", "-B", os.path.join(HERE, "tok_child.py"), bundle, vocab, "2048",
                            job["sha256"], job["eco"], job["path"]],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           preexec_fn=limits, timeout=WALL, cwd="/", env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
        out = p.stdout[-MAX_OUT:].decode("utf-8", "replace")
        line = [x for x in out.splitlines() if x.startswith("RESULT\t")]
        if p.returncode == 0 and line:
            r = json.loads(line[-1].split("\t", 1)[1])
            res.update(run="ok", status=r["status"], error=r.get("error"), seq_len=r["seq_len"], n_unk=r["n_unk"],
                       has_tokens=r["has_tokens"], extractor_version=r["extractor_version"], input_ids=r["input_ids"])
        else:
            res.update(run="child_failed", rc=p.returncode, stderr_tail=p.stderr[-600:].decode("utf-8", "replace"))
    except subprocess.TimeoutExpired:
        res.update(run="timeout")
    res["t_s"] = round(time.time() - t, 3)
    return res


def main():
    dl, outp, bundle, vocab, py = sys.argv[1:6]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    jobs = [j for j in map(json.loads, open(dl, encoding="utf-8")) if j["status"] == "ok"]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda j: run_one(j, bundle, vocab, py), jobs))
    with open(outp, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    cnt = {}
    for r in results:
        cnt[r["run"]] = cnt.get(r["run"], 0) + 1
    print(json.dumps({"jobs": len(jobs), **cnt}), flush=True)


if __name__ == "__main__":
    main()
