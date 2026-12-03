#!/bin/bash
# 1차 보관 원본 2일 보관 (2026-12-02 사용자 결정 1). root, screen detect_retention. 1시간마다 retention_2d.py 를 <ACCOUNT> 사용자로 부른다.
# run.py 를 다시 시작하지 않으려고 따로 돈다(run.py 는 보관 기한을 시작할 때만 읽음). systemd·cron 등록 없음.
cd /srv/detect || exit 1
while true; do
  sleep 3600
  runuser -u <ACCOUNT> -- /opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/retention_2d.py > /dev/null 2>> /srv/detect/logs/retention_2d.err \
    || echo "$(date '+%F %T') ERROR retention_2d 실패 (retention_2d.err)" >> /srv/detect/logs/retention_2d.log
done
