"""K6 대상 목록 (2026-12-03). 읽기 전용으로 검토 DB·1차 DB 를 읽어 targets.csv 를 만든다.
대상 1 site: 사이트에 올라간 2차 판정 건 전부(alerts.s2_label 있음). 원본은 2차 보관본(candidates) → 없으면 1차 보관본(downloads, retained=1).
대상 2 sample: 보관 중인 1차 경보 무작위 500건(data/k6_sample, 2026-11-29 시드 20261129).
컨테이너 안 경로: candidates → /c, downloads → /d, k6_sample → /s (모두 읽기 전용)."""
import csv, json, os, sqlite3, sys

OUT = "/srv/detect/k6/targets.csv"
MOUNTS = (("/srv/detect/data/candidates/", "/c/"), ("/srv/detect/data/downloads/", "/d/"), ("/srv/detect/data/k6_sample/", "/s/"))


def cpath(p):
    rp = os.path.realpath(p)
    for h, c in MOUNTS:
        if rp.startswith(h):
            return c + rp[len(h):]
    raise ValueError(f"보관 폴더 밖 경로: {p}")


rv = sqlite3.connect("file:/srv/review/data/review.sqlite?mode=ro", uri=True, timeout=60)
st = sqlite3.connect("file:/srv/detect/data/state.sqlite?mode=ro", uri=True, timeout=60)
lean = {}
for aid, cj in rv.execute("SELECT alert_id, content_json FROM drafts WHERE id IN (SELECT max(id) FROM drafts WHERE author LIKE 'model:%' GROUP BY alert_id)"):
    try:
        lean[aid] = json.loads(cj).get("lean")
    except Exception:
        pass
rows, missing = [], 0
for a in rv.execute("SELECT id, source_item_id, eco, kept_path, sha256, s2_label, s2_tier, status, final_verdict, final_by, eval_rank "
                    "FROM alerts WHERE s2_label IS NOT NULL ORDER BY id"):
    aid, iid, eco, kp, sha, lab, tier, stt, fv, fb, ev = a
    src = kp if kp and os.path.exists(kp) else None
    if not src:
        r = st.execute("SELECT path, retained FROM items WHERE id=?", (iid,)).fetchone()
        if r and r[1] == 1 and r[0] and os.path.exists(r[0]):
            src = r[0]
    rows.append({"key": f"site-{aid}", "set": "site", "eco": eco, "item_id": iid, "alert_id": aid, "sha256": sha,
                 "host_path": src or "", "cpath": cpath(src) if src else "", "s2_label": lab, "s2_tier": tier or "", "status": stt,
                 "final_verdict": fv or "", "final_by": fb or "", "eval": 1 if ev is not None else 0, "lean": lean.get(aid) or ""})
    missing += src is None
sample_alert = {r[0]: r[1:] for r in rv.execute("SELECT source_item_id, id, s2_label, final_verdict, final_by FROM alerts")}
dq = sqlite3.connect("file:/srv/detect/data/dynamic_queue.sqlite?mode=ro", uri=True, timeout=60)
dyn = {r[0]: r[1] for r in dq.execute("SELECT item_id, status FROM queue")}
s6 = sqlite3.connect("file:/srv/detect/data/stage6.sqlite?mode=ro", uri=True, timeout=60)
s6s = {r[0]: r[1] for r in s6.execute("SELECT item_id, status FROM stage2")}
with open("/srv/detect/data/k6_sample/manifest.csv", newline="", encoding="utf-8") as f:
    for m in csv.DictReader(f):
        iid = int(m["item_id"]); p = os.path.join("/srv/detect/data/k6_sample", m["file"])
        al = sample_alert.get(iid)
        rows.append({"key": f"sample-{iid}", "set": "sample", "eco": m["eco"], "item_id": iid, "alert_id": al[0] if al else "", "sha256": m["sha256"],
                     "host_path": p if os.path.exists(p) else "", "cpath": cpath(p) if os.path.exists(p) else "",
                     "s2_label": (al[1] or "") if al else "", "s2_tier": "", "status": f"동적:{dyn.get(iid, '안 감')}/2차채점:{s6s.get(iid, '없음')}", "final_verdict": (al[2] or "") if al else "",
                     "final_by": (al[3] or "") if al else "", "eval": 0, "lean": lean.get(al[0], "") if al else ""})
with open(OUT + ".tmp", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
os.replace(OUT + ".tmp", OUT)
print(f"대상 {len(rows)}건 (사이트 {sum(r['set'] == 'site' for r in rows)}, 표본 {sum(r['set'] == 'sample' for r in rows)}), 원본 없음 {missing + sum(1 for r in rows if r['set'] == 'sample' and not r['cpath'])}건")
