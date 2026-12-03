#!/usr/bin/env python3
"""6단계 조정기 (2026-11-25 조립 준비). 대기열에 연결하지 않는다 — 작업 파일만 받는다.
순서: ① s6_feat (venv_feat: 정적·동적·토큰) → ② s6_full (venv_detect: CatBoost Full) → ③ s6_cnn (venv_cnn: 회귀 검사 →
CNN → 결합 → 결합 기준). 어느 단계든 실패하면 멈춘다(회귀 검사 실패 = 종료 코드 3, 특징 열 불일치 = 3).
작업 한 줄: {"id","eco","name"(레지스트리 이름),"version","sha256","path","dyn_dir"}
사용: python -I -B stage6.py CONFIG JOBS_JSONL OUT_DIR
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(step, cmd, log):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"## {step} rc={p.returncode} {time.time() - t:.1f}s\n{p.stdout}\n{p.stderr[-4000:]}\n")
    print(f"{step}: rc={p.returncode} {time.time() - t:.1f}s | {p.stdout.strip()[-300:]}", flush=True)
    if p.returncode != 0:
        sys.exit(f"STOP {step} 실패 (rc={p.returncode}), {log} 참고")


def main():
    cfg_p, jobs_p, out = sys.argv[1:4]
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "stage6.log")
    feat, full, final, rep = (os.path.join(out, n) for n in ("feat.jsonl", "full.jsonl", "final.jsonl", "cnn_report.json"))
    run("s6_feat", [cfg["static_extractor"]["python"], "-I", "-B", os.path.join(HERE, "s6_feat.py"), cfg_p, jobs_p, feat,
                    os.path.join(out, "work")], log)
    run("s6_full", [cfg["full_model"]["python"], "-I", "-B", os.path.join(HERE, "s6_full.py"), cfg_p, feat, full], log)
    run("s6_cnn", [cfg["cnn"]["python"], "-I", "-B", os.path.join(HERE, "s6_cnn.py"), cfg_p, feat, full, final, rep], log)
    print("done", final, flush=True)


if __name__ == "__main__":
    main()
