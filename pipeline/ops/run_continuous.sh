#!/bin/bash
# 상시 가동 감시 루프. 처음 한 번은 새로 시작, 비정상 종료 시 60초 뒤 --resume 으로 다시 시작한다.
# 멈추기: touch /srv/detect/data/STOP 후 kill -TERM <run.py pid>  (대기열은 다음 --resume 때 이어받는다)
cd /srv/detect
CFG=/srv/detect/config/pipeline.yaml
PY=/opt/detect/venv_detect/bin/python
OUT=/srv/detect/logs/continuous_stdout.log
rm -f /srv/detect/data/STOP
FLAG=""
[ "$1" = "--resume" ] && FLAG="--resume"
while true; do
  echo "$(date '+%F %T') start $FLAG" >> "$OUT"
  $PY -I -B pipeline/run.py --config "$CFG" --minutes 0 --drain-minutes 10 $FLAG >> "$OUT" 2>&1
  rc=$?
  echo "$(date '+%F %T') exit rc=$rc" >> "$OUT"
  [ -f /srv/detect/data/STOP ] && break
  NOW=$(date +%s); EXITS="$EXITS $NOW"; RECENT=0      # [E] 1시간 안에 비정상 종료 3번이면 멈추고 다시 시작하지 않는다
  for t in $EXITS; do [ $((NOW - t)) -lt 3600 ] && RECENT=$((RECENT + 1)); done
  if [ $RECENT -ge 3 ]; then
    echo "$(date '+%F %T') STOP reason=restart_limit exits_1h=$RECENT" >> /srv/detect/logs/health.log
    touch /srv/detect/data/STOP; break
  fi
  FLAG="--resume"
  sleep 60
done
