#!/usr/bin/env python3
"""[승인 13] 6단계를 대기열에 연결하고 판정에 쓴다 (2026-11-25; 처음의 승인 11 '기록만' 은 취소됨).
동적 분석이 끝난 대기열 건마다 2차 채점(stage6.py)을 돌려 data/stage6.sqlite 의 stage2 표에 남기고 판정한다.
판정 (ANNEX_F §5 결합 기준만, 새 기준 없음):  결합 ≥ 0.1% 기준 → "최우선",  결합 ≥ 0.2% 기준 → "제보 후보",  아니면 "해당 없음".
채점 불가(토큰화 실패·범주 결측 등)와 동적 결과 없음은 판정을 내지 않고 verdict 에 '판정 없음(…)' 으로 따로 표시한다.
최우선·제보 후보의 원본은 data/candidates/<item_id>/ 에 복사해 판정이 끝날 때까지 둔다(본 가동의 3일 보관 정리와 무관하게).
검토 사이트에 올리는 일은 /srv/review/draft/s2_publish.py 가 한다(이 프로세스는 검토 DB 에 쓰지 않는다).
상태 (2026-11-25 사용자 결정):
  scored         2차 채점함 (Full·CNN·결합 점수, 결합 기준 4개별 통과 여부)
  cat_missing    채점 불가(범주 결측)    — static_parse_method 결측, 채점하지 않음
  tok_failed     채점 불가(토큰화 실패)  — 결합 점수 없음, 1입력으로 돌리지 않음, Full 점수는 참고값으로 기록
  static_failed  채점 불가(정적 특징 추출 실패)
  no_original    채점 불가(원본 없음 또는 sha256 불일치)
  dyn_missing=1  동적 결과 없음 — dyn_is_missing=1 로 채점하고 따로 표시
무작위 유입 표본(source=random_sample)의 원본은 2차 채점을 남긴 뒤 지운다(data/random_sample 아래만).
stage6.py 가 실패하면(회귀 검사 실패·열 불일치 등) ERROR 를 남기고 data/STAGE6_STOP 을 만든 뒤 더 채점하지 않는다.
사용: s6_watch.py --watch [--config /srv/detect/config/pipeline.yaml]     (<ACCOUNT> 계정, venv_detect)
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import time
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
S6 = "/srv/detect/stage6"
S6_CFG = os.path.join(S6, "stage6_config.json")
BATCH = 100
SCHEMA = """
CREATE TABLE IF NOT EXISTS stage2 (
  qid INTEGER PRIMARY KEY, item_id INTEGER, eco TEXT, name TEXT, version TEXT, sha256 TEXT, source TEXT,
  dyn_run_status TEXT, dyn_ended_at REAL, scored_at REAL NOT NULL, kst_day TEXT, status TEXT NOT NULL, dyn_missing INTEGER,
  tok_run TEXT, tok_status TEXT, combiner TEXT, p_full REAL, raw_full REAL, s_cnn5 REAL, logits TEXT, combined REAL,
  pass_fpr5 INTEGER, pass_fpr1 INTEGER, pass_fpr02 INTEGER, pass_fpr01 INTEGER, detail TEXT, run_dir TEXT);
CREATE INDEX IF NOT EXISTS stage2_day ON stage2(kst_day, source);
"""
MIGRATE = [("verdict", "TEXT"), ("candidate_path", "TEXT")]
NOT_RUN = ("missing_original", "sha_mismatch")          # 동적 분석이 돌지 않은 건
NO_VERDICT = {"cat_missing": "판정 없음(범주 결측)", "tok_failed": "판정 없음(토큰화 실패)", "static_failed": "판정 없음(정적 특징 추출 실패)",
              "no_original": "판정 없음(원본 없음)", "error": "판정 없음(오류)"}


def verdict_of(status, dyn_missing, combined, th):
    """ANNEX_F §5 결합 기준만 쓴다. th = stage6_config.json 의 thresholds_combined."""
    if status != "scored":
        return NO_VERDICT.get(status, f"판정 없음({status})")
    if dyn_missing:
        return "판정 없음(동적 결과 없음)"
    if combined is None:
        return "판정 없음(결합 점수 없음)"
    if combined >= th["fpr_0.1pct"]:
        return "최우선"
    if combined >= th["fpr_0.2pct"]:
        return "제보 후보"
    return "해당 없음"


def keep_candidate(P, item_id, path):
    """후보 원본을 data/candidates/<item_id>/ 로 복사한다(판정이 끝날 때까지 보관). 반환: 복사본 경로."""
    d = os.path.join(P["data"], "candidates", str(item_id))
    os.makedirs(d, mode=0o750, exist_ok=True)
    dst = os.path.join(d, os.path.basename(path))
    if not os.path.exists(dst):
        shutil.copy2(path, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    return dst


def log_line(path, level, msg):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} {level} {msg}\n")


def sha_ok(path, want):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == want


def status_of(featrow, fin):
    if featrow is None or not featrow.get("static_ok"):
        return "static_failed"
    e = fin.get("error") or ""
    if e.startswith("full:") and "categorical_missing" in e:
        return "cat_missing"
    if e.startswith("tok_failed"):
        return "tok_failed"
    return "error" if e else "scored"


def insert(s, row):
    cols = list(row)
    s.execute(f"INSERT OR REPLACE INTO stage2({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", [row[c] for c in cols])


def cycle(P, s, log, results_dir, py):
    th = json.load(open(S6_CFG, encoding="utf-8"))["thresholds_combined"]
    qp = os.path.join(P["data"], "dynamic_queue.sqlite")
    if not os.path.exists(qp):
        return 0
    q = sqlite3.connect(f"file:{qp}?mode=ro", uri=True, timeout=60)
    st = sqlite3.connect(f"file:{P['db']}?mode=ro", uri=True, timeout=60)
    cols = {r[1] for r in q.execute("PRAGMA table_info(queue)")}
    if "run_ended_at" not in cols:
        return 0
    pk = "pkg_path" if "pkg_path" in cols else "NULL"
    done = {r[0] for r in s.execute("SELECT qid FROM stage2")}
    rows = [r for r in q.execute(f"SELECT qid, item_id, eco, name, version, sha256, source, run_status, run_ended_at, {pk} "
                                 "FROM queue WHERE status IN ('done','no_result') AND run_ended_at IS NOT NULL ORDER BY run_ended_at, qid")
            if r[0] not in done][:BATCH]
    if not rows:
        return 0
    now = time.time()
    day = datetime.fromtimestamp(now, KST).date().isoformat()
    jobs, meta = [], {}
    for qid, iid, eco, name, ver, sha, src, rs, ended, pkg in rows:
        base = {"qid": qid, "item_id": iid, "eco": eco, "name": name, "version": ver, "sha256": sha, "source": src,
                "dyn_run_status": rs, "dyn_ended_at": ended, "scored_at": now, "kst_day": day}
        path = pkg
        if not path:
            r = st.execute("SELECT path FROM items WHERE id=?", (iid,)).fetchone()
            path = r[0] if r else None
        if rs in NOT_RUN or not path or not os.path.isfile(path) or not sha_ok(path, sha):
            insert(s, {**base, "status": "no_original", "verdict": NO_VERDICT["no_original"], "detail": f"dyn_run_status={rs}"})
            meta[qid] = (base, None)
            continue
        jobs.append({"id": str(qid), "eco": eco, "name": name, "version": ver, "sha256": sha, "path": path,
                     "dyn_dir": results_dir if rs == "ok" else None})
        meta[qid] = (base, path)
    s.commit()
    if jobs:
        rd = os.path.join(P["data"], "stage6_runs", datetime.now(KST).strftime("%Y%m%d-%H%M%S"))
        os.makedirs(rd, exist_ok=True)
        jp = os.path.join(rd, "jobs.jsonl")
        with open(jp, "w", encoding="utf-8") as f:
            for j in jobs:
                f.write(json.dumps(j) + "\n")
        r = subprocess.run([py, "-I", "-B", os.path.join(S6, "stage6.py"), S6_CFG, jp, rd], capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            open(os.path.join(P["data"], "STAGE6_STOP"), "a").write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} stage6.py rc={r.returncode} {rd}\n")
            log_line(log, "ERROR", f"stage6.py 실패 rc={r.returncode}, 멈춤 (data/STAGE6_STOP). {(r.stdout + r.stderr)[-400:]}")
            return -1
        feat = {x["id"]: x for x in map(json.loads, open(os.path.join(rd, "feat.jsonl"), encoding="utf-8"))}
        for o in map(json.loads, open(os.path.join(rd, "final.jsonl"), encoding="utf-8")):
            qid = int(o["id"])
            base, _ = meta[qid]
            fr = feat.get(o["id"])
            stt = status_of(fr, o)
            al = o.get("alerts") or {}
            dm = (fr or {}).get("dyn") or {}
            dmiss = int(bool(dm.get("dyn_is_missing"))) if fr else None
            vd = verdict_of(stt, dmiss, o.get("combined"), th)
            cpath = None
            if vd in ("최우선", "제보 후보"):
                try:
                    cpath = keep_candidate(P, base["item_id"], meta[qid][1])
                except Exception as e:
                    log_line(log, "ERROR", f"후보 원본 복사 실패 qid={qid}: {type(e).__name__}")
            insert(s, {**base, "status": stt, "dyn_missing": dmiss, "verdict": vd, "candidate_path": cpath,
                       "tok_run": o.get("tok_run"), "tok_status": o.get("tok_status"), "combiner": o.get("combiner"),
                       "p_full": o.get("p_full"), "raw_full": o.get("raw_full"), "s_cnn5": o.get("s_cnn5"),
                       "logits": json.dumps(o["logits"]) if o.get("logits") else None, "combined": o.get("combined"),
                       "pass_fpr5": int(al["fpr_5pct"]) if al else None, "pass_fpr1": int(al["fpr_1pct"]) if al else None,
                       "pass_fpr02": int(al["fpr_0.2pct"]) if al else None, "pass_fpr01": int(al["fpr_0.1pct"]) if al else None,
                       "detail": o.get("error") or (fr or {}).get("static_error"), "run_dir": rd})
        s.commit()
        for x in ("feat.jsonl",):                                  # 토큰열이 든 큰 파일은 지운다(결과는 DB 와 final.jsonl 에 있음)
            try:
                os.remove(os.path.join(rd, x))
            except FileNotFoundError:
                pass
        shutil.rmtree(os.path.join(rd, "work"), ignore_errors=True)
    # 무작위 유입 표본 원본은 2차 채점을 남긴 뒤 지운다
    rs_root = os.path.realpath(os.path.join(P["data"], "random_sample")) + os.sep
    for qid, (base, path) in meta.items():
        if base["source"] == "random_sample" and path and os.path.realpath(path).startswith(rs_root) and os.path.exists(path):
            os.remove(path)
            log_line(log, "INFO", f"random_sample 원본 지움 qid={qid}")
    log_line(log, "INFO", f"stage2 기록 {len(rows)}건 (채점 시도 {len(jobs)})")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/srv/detect/config/pipeline.yaml")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    P = cfg["paths"]
    results_dir = cfg["dynamic"]["results_dir"]
    py = cfg["model"]["python"]                                  # venv_detect (stage6.py 는 표준 라이브러리만 씀)
    log = os.path.join(P["logs"], "stage6.log")
    s = sqlite3.connect(os.path.join(P["data"], "stage6.sqlite"), timeout=60)
    s.executescript(SCHEMA)
    have = {r[1] for r in s.execute("PRAGMA table_info(stage2)")}
    for c, t in MIGRATE:
        if c not in have:
            s.execute(f"ALTER TABLE stage2 ADD COLUMN {c} {t}")
    s.commit()
    # 판정 칸이 생기기 전에 기록된 행: 판정을 채우고 후보 원본을 복사한다
    th = json.load(open(S6_CFG, encoding="utf-8"))["thresholds_combined"]
    st = sqlite3.connect(f"file:{P['db']}?mode=ro", uri=True, timeout=60)
    for qid, iid, stt, dm, comb, sha in s.execute("SELECT qid, item_id, status, dyn_missing, combined, sha256 FROM stage2 WHERE verdict IS NULL").fetchall():
        vd, cpath = verdict_of(stt, dm, comb, th), None
        if vd in ("최우선", "제보 후보"):
            r = st.execute("SELECT path FROM items WHERE id=?", (iid,)).fetchone()
            if r and r[0] and os.path.isfile(r[0]) and sha_ok(r[0], sha):
                cpath = keep_candidate(P, iid, r[0])
            else:
                log_line(log, "ERROR", f"후보 원본 없음 qid={qid}")
        s.execute("UPDATE stage2 SET verdict=?, candidate_path=? WHERE qid=?", (vd, cpath, qid))
    s.commit()
    stop = os.path.join(P["data"], "STAGE6_STOP")
    log_line(log, "INFO", "watch start" if a.watch else "once")
    warned = False
    while True:
        if os.path.exists(stop):
            if not warned:
                log_line(log, "ERROR", "data/STAGE6_STOP 이 있어 채점하지 않는다")
                warned = True
        else:
            try:
                n = cycle(P, s, log, results_dir, py)
            except Exception as e:
                log_line(log, "ERROR", f"{type(e).__name__}: {str(e)[:300]}")
                n = 0
            if a.once:
                return
            if n and n > 0:
                continue                                         # 밀린 건이 더 있으면 바로 다음 묶음
        if a.once:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
