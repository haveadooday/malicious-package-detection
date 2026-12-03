#!/bin/bash
# K6 실행 (2026-12-03). root, screen k6_guarddog. 컨테이너 2개를 나란히 돌리고 끝나면 보고서를 만든다. systemd·cron 없음.
cd /srv/detect/k6 || exit 1
LOG=/srv/detect/k6/k6_run.log
echo "$(date '+%F %T') 시작 (대상 $(($(wc -l < targets.csv) - 1))건, 컨테이너 2개)" >> $LOG
/srv/detect/k6/k6_docker.sh 0 2 /srv/detect/k6/out >> $LOG 2>&1 &
/srv/detect/k6/k6_docker.sh 1 2 /srv/detect/k6/out >> $LOG 2>&1 &
wait
echo "$(date '+%F %T') 검사 끝 → 보고서" >> $LOG
/opt/detect/venv_detect/bin/python -I -B /srv/detect/k6/k6_report.py >> $LOG 2>&1
echo "$(date '+%F %T') 끝" >> $LOG
