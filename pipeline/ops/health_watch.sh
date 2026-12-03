#!/bin/bash
# 1시간마다 상태 스냅샷(logs/health.csv). first24h 요약이 생기면 끝난다.
H=/srv/detect/logs/health.csv
[ -f $H ] || echo "ts,queued,downloaded,done,failed,disk_avail_gb,downloads_gb,mem_avail_mb,load1,run_alive" > $H
while [ ! -f /srv/detect/reports/daily/first24h/summary.md ]; do
  S=$(/opt/detect/venv_detect/bin/python -I -c "
import sqlite3; db=sqlite3.connect('file:/srv/detect/data/state.sqlite?mode=ro',uri=True,timeout=60)
s=db.execute(\"select min(started) from runs where mode='continuous'\").fetchone()[0]
c=dict(db.execute('select status,count(*) from items where discovered_at>=? group by 1',(s,)).fetchall())
print(','.join(str(c.get(k,0)) for k in ('queued','downloaded','done','failed')))")
  A=$(df -BG --output=avail /srv/detect/data | tail -1 | tr -dc 0-9); D=$(du -sBG /srv/detect/data/downloads | cut -f1 | tr -dc 0-9)
  M=$(free -m | awk '/Mem:/{print $7}'); L=$(cut -d' ' -f1 /proc/loadavg); R=$(pgrep -f "[p]ipeline/run.py" >/dev/null && echo 1 || echo 0)
  echo "$(date '+%F %T'),$S,$A,$D,$M,$L,$R" >> $H
  sleep 3600
done
echo FIRST24H_READY
