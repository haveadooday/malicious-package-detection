#!/bin/bash
# 컨테이너 바깥 통신 차단 규칙 (2026-11-25 승인 1). 컨테이너(docker0)에서 나오는 통신에만 건다.
# 서버로 들어오는 다른 통신(ens3 의 SSH·검토 사이트 등)에는 영향이 없다: 모든 규칙이 -i docker0 조건 아래에 있다.
#   PKGSBX-IN  : 컨테이너 → 이 서버 자신(모든 주소·포트)의 새 연결 차단            (INPUT  -i docker0)
#   PKGSBX-OUT : 컨테이너 → 169.254/16, 사설 대역, 이 서버 공인 IP, 메일 포트 차단   (DOCKER-USER -i docker0)
# 사용: sandbox_fw.sh apply | rollback | check     (root)
# 재부팅하면 사라진다(메모리에만 있음). 실행기는 매 실행 전에 check 로 확인하고, 없으면 실행하지 않는다.
set -euo pipefail
IN=PKGSBX-IN; OUT=PKGSBX-OUT; LOGDROP=PKGSBX-DROP; BR=docker0
BLOCK_NETS="169.254.0.0/16 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 <IP>/32"
MAIL_PORTS="25,465,587,2525"

expected() {   # check 가 대조하는 규칙 전문 (iptables -S 형식)
cat <<EOF
-N $LOGDROP
-A $LOGDROP -m limit --limit 6/min --limit-burst 10 -j LOG --log-prefix "PKGSBX-DROP "
-A $LOGDROP -j DROP
-N $IN
-A $IN -m conntrack --ctstate RELATED,ESTABLISHED -j RETURN
-A $IN -j $LOGDROP
-N $OUT
$(for n in $BLOCK_NETS; do echo "-A $OUT -d $n -j $LOGDROP"; done)
-A $OUT -p tcp -m multiport --dports $MAIL_PORTS -j $LOGDROP
-A INPUT -i $BR -j $IN
-A DOCKER-USER -i $BR -j $OUT
EOF
}

current() {
  { iptables -S $LOGDROP; iptables -S $IN; iptables -S $OUT; iptables -S INPUT | grep -- "-j $IN\$" || true; iptables -S DOCKER-USER | grep -- "-j $OUT\$" || true; } 2>/dev/null
}

case "${1:-}" in
  apply)
    iptables -S DOCKER-USER >/dev/null   # Docker 가 만든 체인이 있어야 한다
    iptables -N $LOGDROP 2>/dev/null || iptables -F $LOGDROP
    iptables -A $LOGDROP -m limit --limit 6/min --limit-burst 10 -j LOG --log-prefix "PKGSBX-DROP "
    iptables -A $LOGDROP -j DROP
    iptables -N $IN 2>/dev/null || iptables -F $IN
    iptables -A $IN -m conntrack --ctstate RELATED,ESTABLISHED -j RETURN
    iptables -A $IN -j $LOGDROP
    iptables -N $OUT 2>/dev/null || iptables -F $OUT
    for n in $BLOCK_NETS; do iptables -A $OUT -d "$n" -j $LOGDROP; done
    iptables -A $OUT -p tcp -m multiport --dports $MAIL_PORTS -j $LOGDROP
    iptables -C INPUT -i $BR -j $IN 2>/dev/null || iptables -I INPUT 1 -i $BR -j $IN
    iptables -C DOCKER-USER -i $BR -j $OUT 2>/dev/null || iptables -I DOCKER-USER 1 -i $BR -j $OUT
    "$0" check
    ;;
  rollback)
    iptables -D INPUT -i $BR -j $IN 2>/dev/null || true
    iptables -D DOCKER-USER -i $BR -j $OUT 2>/dev/null || true
    for c in $IN $OUT $LOGDROP; do iptables -F $c 2>/dev/null || true; iptables -X $c 2>/dev/null || true; done
    echo "rollback done"; iptables -S | grep -c PKGSBX | sed 's/^/remaining PKGSBX rules: /'
    ;;
  check)
    if diff <(expected | sort) <(current | sort) >/dev/null; then echo "PKGSBX OK"; exit 0; fi
    echo "PKGSBX MISSING_OR_CHANGED"; diff <(expected | sort) <(current | sort) || true; exit 1
    ;;
  *) echo "usage: $0 apply|rollback|check"; exit 2 ;;
esac
