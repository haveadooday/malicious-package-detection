#!/usr/bin/env python3
"""6단계 특징 단계 (venv_feat). 수집 패키지를 설치·실행·import 하지 않는다. 압축은 메모리에서 읽는다.
  - 정적 특징 30개: 본 가동과 같은 pipeline/extract_batch.py (자식 프로세스 상한 그대로)
  - 동적 특징 49개: 추출기 src.features.dynamic_features.extract_dynamic (코드 그대로). 결과 파일 이름은 실행기 safe_name
  - 토큰열: 묶음 tokenize_to_ids._init/_work 를 tok_child.py 로 (주소 공간 2 GiB, CPU 150/170 초, 파일 쓰기 0, 코어 0)
입력 JSONL 한 줄: {"id","eco","name","version","sha256","path","dyn_dir"}   (name 은 레지스트리 실제 이름)
출력 JSONL 한 줄: {"id", "static_ok", "static_error", "static", "gem_meta", "dyn", "tok": {...}}
사용: python -I -B s6_feat.py CONFIG IN.jsonl OUT.jsonl WORKDIR
"""
import json
import os
import re
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
AS_BYTES, CPU_SOFT, CPU_HARD, WALL, MAX_OUT = 2 * 1024 ** 3, 150, 170, 200, 4 * 1024 * 1024


def safe_name(eco, name):                     # ops/dynamic_runner.py 와 같음
    n = name.replace("/", "@") if eco == "npm" else name
    return re.sub(r"[^A-Za-z0-9@._+-]", "_", n)


def _limits():
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SOFT, CPU_HARD))
    resource.setrlimit(resource.RLIMIT_AS, (AS_BYTES, AS_BYTES))


def tokenize(job, tk):
    t = time.time()
    res = {}
    try:
        p = subprocess.run([tk["python"], "-I", "-B", os.path.join(HERE, "tok_child.py"), tk["bundle"], tk["vocab"],
                            str(tk["length"]), job["sha256"], job["eco"], job["path"]],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=_limits,
                           timeout=WALL, cwd="/", env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
        line = [x for x in p.stdout[-MAX_OUT:].decode("utf-8", "replace").splitlines() if x.startswith("RESULT\t")]
        if p.returncode == 0 and line:
            r = json.loads(line[-1].split("\t", 1)[1])
            res = {"run": "ok", "status": r["status"], "error": r.get("error"), "has_tokens": bool(r["has_tokens"]),
                   "seq_len": r["seq_len"], "n_unk": r["n_unk"], "input_ids": r["input_ids"], "extractor_version": r["extractor_version"]}
        else:
            res = {"run": "child_failed", "rc": p.returncode, "stderr_tail": p.stderr[-400:].decode("utf-8", "replace")}
    except subprocess.TimeoutExpired:
        res = {"run": "timeout"}
    res["t_s"] = round(time.time() - t, 3)
    return res


def main():
    cfg_p, inp, outp, work = sys.argv[1:5]
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    jobs = [json.loads(x) for x in open(inp, encoding="utf-8") if x.strip()]
    os.makedirs(work, exist_ok=True)

    # 정적 특징: 본 가동 extract_batch.py 그대로
    se = cfg["static_extractor"]
    tp, op = os.path.join(work, "static_tasks.jsonl"), os.path.join(work, "static_out.jsonl")
    with open(tp, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps({"id": j["id"], "path": j["path"], "ecosystem": j["eco"]}) + "\n")
    t0 = time.time()
    subprocess.run([se["python"], "-I", "-B", se["batch"], se["extractor"], tp, op, str(se["workers"]), str(se["timeout_s"])],
                   check=True, timeout=se["timeout_s"] * len(jobs) + 600, start_new_session=True)
    st = {r["id"]: r for r in map(json.loads, open(op, encoding="utf-8"))}
    print(f"static {len(st)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    # 동적 특징: 추출기 extract_dynamic 그대로
    sys.path.insert(0, se["extractor"])
    from src.features.dynamic_features import extract_dynamic

    # 토큰열: 상한을 건 자식 프로세스
    tk = cfg["tokenizer"]
    t0 = time.time()
    with ThreadPoolExecutor(int(tk["workers"])) as ex:
        toks = dict(zip([j["id"] for j in jobs], ex.map(lambda j: tokenize(j, tk), jobs)))
    print(f"tokens {sum(1 for v in toks.values() if v['run'] == 'ok')}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    with open(outp, "w", encoding="utf-8") as f:
        for j in jobs:
            s = st.get(j["id"], {})
            # 결과 폴더가 없거나 결과 파일이 없으면 추출기가 dyn_is_missing=True·결측값을 돌려준다(학습 때와 같은 표현)
            dyn = extract_dynamic(j["eco"], safe_name(j["eco"], j["name"]), j["version"], j.get("dyn_dir"), j["sha256"])
            rec = {"id": j["id"], "eco": j["eco"], "name": j["name"], "version": j["version"], "sha256": j["sha256"],
                   "static_ok": bool(s.get("ok")), "static_error": (s.get("result") or {}).get("error") if not s.get("ok") else None,
                   "static": {k: v for k, v in (s.get("result") or {}).items() if k.startswith("static_")},
                   "static_seconds": s.get("seconds"), "gem_meta": s.get("gem_meta"), "dyn": dyn, "tok": toks[j["id"]]}
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
