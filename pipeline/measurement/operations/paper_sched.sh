#!/bin/bash
# 논문 집계 예약 (2026-11-26 사용자 지시 K1·K2). root, screen paper_sched. systemd·cron 등록 없음.
# 11-28 00:40 KST: 3일치(11-25~11-27) 중간 → /srv/detect/reports/paper/interim_3d
# 12-02 00:40 KST: 7일치(11-25~12-01) 최종 → /srv/detect/reports/paper/final_7d
# 실패하면 logs/paper_sched.log 에 남기고 10분 뒤 한 번 더.
PY="/opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/paper/paper_stats.py"
LOG=/srv/detect/logs/paper_sched.log
run_at() {  # $1 시각, $2 시작일, $3 끝일, $4 출력
  local t=$(date -d "$1" +%s)
  while [ "$(date +%s)" -lt "$t" ]; do sleep 60; done
  for try in 1 2; do
    if $PY --start "$2" --end "$3" --out "$4" >> "$LOG" 2>&1; then echo "$(date '+%F %T') 완료 $4" >> "$LOG"; return; fi
    echo "$(date '+%F %T') 실패 $4 (시도 $try)" >> "$LOG"; sleep 600
  done
}
echo "$(date '+%F %T') 예약 시작" >> "$LOG"
run_at "2026-11-28 00:40" 2026-11-25 2026-11-27 /srv/detect/reports/paper/interim_3d
run_at "2026-12-02 00:40" 2026-11-25 2026-12-01 /srv/detect/reports/paper/final_7d
echo "$(date '+%F %T') 예약 끝" >> "$LOG"
