#!/bin/bash
# 샌드박스(gVisor) 자원 상한 (2026-11-25 승인 8).
# 분석 컨테이너 안의 podman 은 --cgroupns=host 에서 샌드박스 cgroup 을 호스트 /sys/fs/cgroup/libpod_parent/libpod-<id> 에 만든다.
# 그래서 바깥 docker 의 --cpus/--memory/--pids-limit 이 샌드박스에 걸리지 않는다(2026-11-25 시범에서 확인).
# 부모 libpod_parent 에 상한을 걸면 그 아래 모든 샌드박스·conmon 이 함께 묶인다. workers 1 이면 작업 하나의 상한이다.
#   메모리 4 GiB (docker --memory 4g 와 같음), swap 0, CPU 2개 (cpu.max 200000/100000), 프로세스(호스트 태스크) 4096
# 사용: sandbox_cgroup.sh apply | check | rollback     (root)
# 재부팅하면 사라진다(메모리에만 있음). 실행기는 매 작업 전에 check 로 확인하고, 없으면 실행하지 않는다.
# systemd·방화벽은 건드리지 않는다.
set -euo pipefail
CG=/sys/fs/cgroup/libpod_parent
MEM=4294967296
SWAP=0
CPU="200000 100000"
PIDS=4096

controllers_ok() {
  for c in cpu memory pids; do
    grep -qw "$c" /sys/fs/cgroup/cgroup.subtree_control || { echo "루트 cgroup 에 $c 컨트롤러가 켜져 있지 않다"; return 1; }
  done
}

case "${1:-}" in
  apply)
    controllers_ok
    [ -d "$CG" ] || mkdir "$CG"
    echo "$MEM" > "$CG/memory.max"
    echo "$SWAP" > "$CG/memory.swap.max"
    echo "$CPU" > "$CG/cpu.max"
    echo "$PIDS" > "$CG/pids.max"
    "$0" check
    ;;
  check)
    [ -d "$CG" ] || { echo "LIBPOD_CG MISSING"; exit 1; }
    got="$(cat "$CG/memory.max") $(cat "$CG/memory.swap.max") $(cat "$CG/cpu.max") $(cat "$CG/pids.max")"
    want="$MEM $SWAP $CPU $PIDS"
    if [ "$got" = "$want" ]; then echo "LIBPOD_CG OK ($got)"; exit 0; fi
    echo "LIBPOD_CG MISSING_OR_CHANGED got=[$got] want=[$want]"; exit 1
    ;;
  rollback)
    if [ -d "$CG" ]; then
      echo max > "$CG/memory.max"; echo max > "$CG/memory.swap.max"; echo "max 100000" > "$CG/cpu.max"; echo max > "$CG/pids.max"
    fi
    echo "rollback done"
    ;;
  *) echo "usage: $0 apply|check|rollback"; exit 2 ;;
esac
