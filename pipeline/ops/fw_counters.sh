#!/bin/bash
# 컨테이너 차단 규칙(PKGSBX-*)의 규칙별 패킷·바이트 계수를 출력한다 (읽기만). 사용: fw_counters.sh
for c in PKGSBX-IN PKGSBX-OUT PKGSBX-DROP; do iptables -L $c -v -x -n --line-numbers | tail -n +3 | awk -v c=$c '{print c"\t"$1"\t"$2"\t"$3"\t"$0}'; done
iptables -L INPUT -v -x -n --line-numbers | awk '$4=="PKGSBX-IN"{print "INPUT\t"$1"\t"$2"\t"$3"\t"$0}'
iptables -L DOCKER-USER -v -x -n --line-numbers | awk '$4=="PKGSBX-OUT"{print "DOCKER-USER\t"$1"\t"$2"\t"$3"\t"$0}'
