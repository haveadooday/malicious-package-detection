#!/bin/bash
# K3: 동적 실행이 끝나면 대조·6단계 (나)·(가)·보고를 차례로 (2026-11-26). 패키지를 실행하지 않는 계산만.
set -u
R3=/srv/detect/data/repro3; LOG=$R3/k3_after.log
while screen -ls | grep -q detect_repro3; do sleep 30; done
echo "$(date '+%F %T') 시작" >> $LOG
chown -R <ACCOUNT>:<ACCOUNT> $R3/dyn/results 2>>$LOG; chmod -R u+rwX,g+rX $R3/dyn/results 2>>$LOG
# 6단계 작업 파일
/opt/detect/venv_detect/bin/python -I -B - <<'PY' >> $LOG 2>&1
import json
with open("/srv/detect/data/repro3/s6_jobs.jsonl", "w") as f:
    for l in open("/srv/detect/data/repro3/jobs.jsonl"):
        j = json.loads(l); j["dyn_dir"] = "/srv/detect/data/repro3/dyn/results"; f.write(json.dumps(j) + "\n")
print("s6 jobs ok")
PY
chown <ACCOUNT>:<ACCOUNT> $R3/s6_jobs.jsonl
mkdir -p $R3/dyncmp $R3/s6B $R3/s6A; chown <ACCOUNT>:<ACCOUNT> $R3/dyncmp $R3/s6B $R3/s6A
cd /tmp
runuser -u <ACCOUNT> -- /opt/detect/venv_feat/bin/python -I -B /srv/detect/ops/repro/dyn_compare.py /srv/detect/extractor/feature-2409814 \
  $R3/unseen_200.csv $R3/download_in.jsonl $R3/download_out.jsonl $R3/dyn/run.jsonl $R3/dyn/results $R3/dyncmp > $R3/dyncmp/stdout.txt 2>&1
echo "$(date '+%F %T') dyn_compare rc=$?" >> $LOG
runuser -u <ACCOUNT> -- /opt/detect/venv_detect/bin/python -I -B /srv/detect/stage6/stage6.py /srv/detect/stage6/stage6_config.json $R3/s6_jobs.jsonl $R3/s6B > $R3/s6B/stdout.txt 2>&1
echo "$(date '+%F %T') stage6 (나) rc=$?" >> $LOG
runuser -u <ACCOUNT> -- /opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/paper/k3_make_featA.py $R3 >> $LOG 2>&1
runuser -u <ACCOUNT> -- /opt/detect/venv_detect/bin/python -I -B /srv/detect/stage6/s6_full.py /srv/detect/stage6/stage6_config.json $R3/s6A/feat.jsonl $R3/s6A/full.jsonl > $R3/s6A/full_stdout.txt 2>&1
echo "$(date '+%F %T') s6_full (가) rc=$?" >> $LOG
runuser -u <ACCOUNT> -- /opt/detect/venv_cnn/bin/python -I -B /srv/detect/stage6/s6_cnn.py /srv/detect/stage6/stage6_config.json $R3/s6A/feat.jsonl $R3/s6A/full.jsonl $R3/s6A/final.jsonl $R3/s6A/cnn_report.json > $R3/s6A/cnn_stdout.txt 2>&1
echo "$(date '+%F %T') s6_cnn (가) rc=$?" >> $LOG
mkdir -p /srv/detect/reports/paper/k3
/opt/detect/venv_detect/bin/python -I -B /srv/detect/ops/paper/k3_report.py $R3 /srv/detect/reports/paper/k3 >> $LOG 2>&1
echo "$(date '+%F %T') 보고 rc=$?" >> $LOG
