#!/bin/bash
# 결정 2 적용 확인 (2026-11-27): 11-28 12:00 KST 에 그 사이 '유입 급증으로 대기' 가 자동으로 시작·끝났는지 정리한다. root, screen hold_check.
OUT=/srv/detect/reports/paper/hold_check_20261128.md
t=$(date -d "2026-11-28 12:00" +%s); while [ "$(date +%s)" -lt "$t" ]; do sleep 60; done
{
  echo "# 유입 급증 대기 규칙(결정 2) 적용 확인 — 2026-11-27 15:46 ~ $(date '+%F %H:%M') KST"; echo
  echo "## 로그의 대기 시작·끝"; echo; grep -E "유입 급증으로 대기 (시작|끝)|실행기 끝 — 유입 급증" /srv/detect/logs/dynamic_runner.log | awk '$1" "$2 >= "2026-11-27 15:46"' | sed 's/^/- /'; echo
  echo "## dyn_hold.jsonl"; echo; [ -f /srv/detect/data/dyn_hold.jsonl ] && sed 's/^/    /' /srv/detect/data/dyn_hold.jsonl || echo "(없음 — 대기한 적 없음)"; echo
  echo "## 지금 상태"; echo
  echo "- DYN_HOLD(대기 중): $([ -e /srv/detect/data/DYN_HOLD ] && echo 있음 || echo 없음)"
  echo "- DYN_STOP(멈춤 기록): $([ -e /srv/detect/data/DYN_STOP ] && cat /srv/detect/data/DYN_STOP || echo 없음)"
  echo "- 실행기: $(ps -eo args | grep -c '^/opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/dynamic_runner.py --watch') 개"
  echo "- 15:46 뒤 watch end/멈춤 줄:"; grep -E "watch end|ERROR 멈춤" /srv/detect/logs/dynamic_runner.log | awk '$1" "$2 >= "2026-11-27 15:46:31"' | sed 's/^/    /'
  echo; echo "## 시간별 npm 수집·1차 지연 (11-28 00~12시)"; echo
  /opt/detect/venv_detect/bin/python -I -B - <<'PY'
import sqlite3
from datetime import datetime, timezone, timedelta
K = timezone(timedelta(hours=9)); st = sqlite3.connect("file:/srv/detect/data/state.sqlite?mode=ro", uri=True)
for h in range(0, 12):
    a = datetime(2026, 11, 28, h, tzinfo=K).timestamp(); b = a + 3600
    n = st.execute("SELECT count(*) FROM items WHERE eco='npm' AND discovered_at>=? AND discovered_at<?", (a, b)).fetchone()[0]
    v = sorted(r[0] for r in st.execute("SELECT t_total FROM items WHERE eco='npm' AND discovered_at>=? AND discovered_at<? AND status='done'", (a, b)))
    print(f"- {h:02d}시: 수집 {n:,}건, 1차 지연 중앙값 {v[len(v)//2] if v else 0:.0f}초, p95 {v[int(len(v)*.95)] if v else 0:.0f}초")
PY
} > $OUT 2>&1
echo done
