#!/bin/bash
# K3 추가(P/Q/R/S): K3 자동 보고가 끝나고 이름 원래 값 파일이 올라오면 계산한다 (2026-11-26). 패키지는 실행하지 않는다.
SRC=/root/benign_test_unseen_200_names.parquet; DST=/srv/detect/inputs/repro/benign_test_unseen_200_names.parquet
WANT=786e6fa8031868469d7ccb1935bd796116ddbd04740d27f2ffb730c2ac8c1693; SIZE=19468
LOG=/srv/detect/data/repro3/k3_names.log
until grep -q "보고 rc=" /srv/detect/data/repro3/k3_after.log 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') K3 자동 보고 끝, 이름 파일 기다림" >> $LOG
until [ -f "$SRC" ] && [ "$(stat -c %s "$SRC")" = "$SIZE" ]; do sleep 60; done
GOT=$(sha256sum "$SRC" | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { echo "$(date '+%F %T') sha256 다름 ($GOT) → 계산 안 함" >> $LOG; exit 1; }
install -m 444 -o root -g root "$SRC" "$DST"
echo "$(date '+%F %T') 입력 확인·복사 (sha256 일치, $SIZE 바이트)" >> $LOG
cd /tmp && /opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/paper/k3_names_pqrs.py /srv/detect/data/repro3 "$DST" /srv/detect/reports/paper/k3 >> $LOG 2>&1
echo "$(date '+%F %T') P/Q/R/S rc=$?" >> $LOG
