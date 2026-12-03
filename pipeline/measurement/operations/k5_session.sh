#!/bin/bash
# K5 한 차례 측정 (2026-11-26). root, screen. systemd·cron 등록 없음.
# 사용: k5_session.sh "시작 시각" "작업자 수들(예: 1 또는 2 4)"
# 본 가동이 정상으로 돌고 있을 때만 시작한다. 본 가동 멈춤은 최대 2시간(넘으면 남은 측정은 하지 않음). 끝나면 본 가동을 다시 띄운다(DYN_STOP 이 있으면 안 띄움).
START="$1"; WS="$2"
B=/srv/detect/data/bench; LOG=$B/k5_sessions.log; CFG=/srv/detect/config/pipeline.yaml; VD=/var/lib/docker/volumes
say() { echo "$(date '+%F %T') $*" >> $LOG; }
t=$(date -d "$START" +%s); while [ "$(date +%s)" -lt "$t" ]; do sleep 30; done
say "차례 시작 workers=[$WS]"
[ -e /srv/detect/data/DYN_STOP ] && { say "DYN_STOP 있음 → 하지 않음"; exit 1; }
grep -q "^  run_allowed: true" $CFG || { say "run_allowed 가 true 아님 → 하지 않음"; exit 1; }
pgrep -f "dynamic_runner.py --watch" >/dev/null || { say "본 가동 실행기가 안 돌고 있음 → 하지 않음"; exit 1; }
pgrep -f "dynamic_runner.py --jobs-file" >/dev/null && { say "다른 jobs-file 실행 중 → 하지 않음"; exit 1; }
setallow() { python3.12 -c "
import sys; p='$CFG'; f=open(p,'r+',encoding='utf-8'); s=f.read()
a,b=('  run_allowed: true             #','  run_allowed: false            #') if sys.argv[1]=='false' else ('  run_allowed: false            #','  run_allowed: true             #')
assert s.count(a)==1; s=s.replace(a,b); f.seek(0); f.write(s); f.truncate()" "$1"; }
P0=$(date +%s)
touch $B/MAIN_PAUSED; setallow false; say "본 가동 멈춤 요청 (run_allowed false)"
for i in $(seq 1 120); do pgrep -f "dynamic_runner.py --watch" >/dev/null || break; sleep 5; done
pgrep -f "dynamic_runner.py --watch" >/dev/null && { setallow true; rm -f $B/MAIN_PAUSED; say "본 가동이 10분 안에 멈추지 않음 → 되돌리고 그만"; exit 1; }
say "본 가동 멈춤 확인"; setallow true
# 작업자별 저장소 볼륨 (없으면 본 볼륨에서 복사 — 샌드박스가 하나도 안 돌 때만)
MAXW=$(echo $WS | tr ' ' '\n' | sort -n | tail -1)
for k in $(seq 2 $MAXW); do
  V=pkgsbx-containers-bench$k
  if ! docker volume inspect $V >/dev/null 2>&1; then
    [ -n "$(docker ps -aq --filter name=pkgsbx-)" ] && { say "샌드박스가 돌고 있어 볼륨 복사 안 함 → 그만"; break; }
    docker volume create $V >/dev/null && cp -a --preserve=all $VD/pkgsbx-containers/_data/. $VD/$V/_data/ && say "볼륨 $V 만듦 ($(du -sh $VD/$V/_data | cut -f1))"
    cmp -s $VD/pkgsbx-containers/_data/storage/overlay-images/images.json $VD/$V/_data/storage/overlay-images/images.json || say "볼륨 $V images.json 다름!"
    [ "$(find $VD/pkgsbx-containers/_data | wc -l)" = "$(find $VD/$V/_data | wc -l)" ] || say "볼륨 $V 파일 수 다름!"
  fi
done
for w in $WS; do
  el=$(( $(date +%s) - P0 ))
  [ $el -gt 6600 ] && { say "본 가동 멈춤 ${el}초 — 2시간 상한에 가까워 workers=$w 는 하지 않음"; continue; }
  O=$B/w$w; mkdir -p $O
  say "측정 workers=$w 시작"
  REM=$(( 6900 - ( $(date +%s) - P0 ) ))
  /opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/paper/bench_workers.py --workers $w --jobs $B/jobs.jsonl --out $O --max-seconds $REM > $O/stdout.txt 2>&1
  say "측정 workers=$w 끝 rc=$? $(tail -c 400 $O/stdout.txt | tr '\n' ' ')"
  [ -e /srv/detect/data/DYN_STOP ] && { say "DYN_STOP 생김 → 남은 측정 그만, 본 가동 다시 안 띄움(사용자 확인 필요)"; exit 1; }
done
# 상한을 CPU 2·4 GiB 로 되돌린 것을 확인한 뒤에만 본 대기열을 다시 연다
CK=$(/srv/detect/ops/sandbox_cgroup.sh check 2>&1)
if ! echo "$CK" | grep -q "LIBPOD_CG OK"; then
  say "상한 확인 실패: $CK → 다시 적용"; CK=$(/srv/detect/ops/sandbox_cgroup.sh apply 2>&1)
  echo "$CK" | grep -q "LIBPOD_CG OK" || { say "상한을 되돌리지 못함: $CK → 본 가동 다시 안 띄움(사용자 확인 필요)"; exit 1; }
fi
say "상한 되돌림 확인: $CK"
grep -q "^  run_allowed: true" $CFG || setallow true
screen -dmS detect_dynrun /opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/dynamic_runner.py --watch
sleep 5; pgrep -f "dynamic_runner.py --watch" >/dev/null && rm -f $B/MAIN_PAUSED && say "본 가동 다시 띄움 (멈춤 $(( $(date +%s) - P0 ))초)" || say "본 가동 다시 띄우기 실패!"
/opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/paper/k5_report.py >> $LOG 2>&1
