#!/bin/bash
# K6 컨테이너 하나 (2026-12-03): $1 shard, $2 nshards, $3 결과 폴더. 네트워크 없음·읽기 전용·CPU 1·메모리 3 GiB.
exec docker run --rm --name "k6gd-$1" --network none --read-only --tmpfs /tmp:rw,size=2g,mode=1777 -e HOME=/tmp \
  --user "$(id -u <ACCOUNT>):$(id -g <ACCOUNT>)" --cpus 1 --memory 3g --memory-swap 3g --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges \
  -v /srv/detect/k6:/k6:ro -v "$3":/out \
  -v /srv/detect/data/candidates:/c:ro -v /srv/detect/data/downloads:/d:ro -v /srv/detect/data/k6_sample:/s:ro \
  --entrypoint /opt/gd/bin/python k6-guarddog:3.2.0 -I -B /k6/k6_scan.py "$1" "$2"
