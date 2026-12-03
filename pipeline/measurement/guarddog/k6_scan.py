"""K6 스캔 (2026-12-03). 네트워크 없는 컨테이너 안에서 /opt/gd/bin/python -I 로 돈다.
  k6_scan.py <shard> <nshards>
targets.csv(/k6/targets.csv) 의 cpath 를 읽어 sha256 을 맞춰 본 뒤 guarddog <eco> scan <파일> --output-format json 을 부른다(GuardDog 자체 커널 샌드박스 켬).
결과: /out/results_<shard>.jsonl 에 한 줄씩(키·걸린 시간·규칙 이름과 맞은 수·위험 점수·오류). 코드 조각·패키지 이름은 남기지 않는다.
이미 결과가 있는 키는 건너뛴다(다시 시작 가능). 수집 패키지를 설치·실행하지 않는다 — 정적 검사만."""
import csv, hashlib, json, os, subprocess, sys, time

shard, nshards = int(sys.argv[1]), int(sys.argv[2])
ECO = {"npm": "npm", "pypi": "pypi", "gem": "rubygems"}
TIMEOUT = 300
out = f"/out/results_{shard}.jsonl"
done = set()
if os.path.exists(out):
    for line in open(out, encoding="utf-8"):
        try:
            done.add(json.loads(line)["key"])
        except Exception:
            pass
rows = [r for i, r in enumerate(csv.DictReader(open("/k6/targets.csv", newline="", encoding="utf-8"))) if i % nshards == shard]
f = open(out, "a", encoding="utf-8")
for r in rows:
    if r["key"] in done:
        continue
    rec = {"key": r["key"], "eco": r["eco"], "ts": time.time()}
    if not r["cpath"]:
        rec["state"] = "no_original"
    else:
        h = hashlib.sha256()
        try:
            with open(r["cpath"], "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
        except OSError as e:
            rec["state"] = "read_error"; rec["error"] = type(e).__name__
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            continue
        if r["sha256"] and h.hexdigest() != r["sha256"]:
            rec["state"] = "sha_mismatch"
        else:
            t0 = time.time()
            try:
                p = subprocess.run(["/opt/gd/bin/guarddog", ECO[r["eco"]], "scan", r["cpath"], "--output-format", "json"],
                                   capture_output=True, text=True, timeout=TIMEOUT, env={**os.environ, "HOME": "/tmp"})
                rec["sec"] = round(time.time() - t0, 3)
                rec["rc"] = p.returncode
                try:
                    d = json.loads(p.stdout)
                    res = d.get("results") or {}
                    rec["state"] = "ok"
                    rec["hits"] = {k: (len(v) if isinstance(v, (list, dict)) else 1) for k, v in res.items() if v}
                    rec["issues"] = d.get("issues")
                    rec["risk_score"] = d.get("risk_score")
                    rk = d.get("risks")
                    rec["risks"] = ([x.get("name") or x.get("id") or str(x)[:60] for x in rk] if isinstance(rk, list) else
                                    (list(rk)[:50] if isinstance(rk, dict) else rk))
                    rec["errors"] = list((d.get("errors") or {}).keys())[:20]
                except Exception:
                    rec["state"] = "parse_error"
                    rec["stderr"] = [l for l in (p.stderr or "").splitlines() if "Network error" not in l and "Failed to download" not in l][-3:]
            except subprocess.TimeoutExpired:
                rec["sec"] = round(time.time() - t0, 3)
                rec["state"] = "timeout"
    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
print(f"shard {shard} 끝", flush=True)
