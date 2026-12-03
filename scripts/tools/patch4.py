#!/usr/bin/env python3
"""heredoc 가 망가뜨린 줄바꿈 리터럴을 복구한다."""
import io

p = "table3_table2_v2.py"
s = io.open(p, encoding="utf-8").read()
n0 = len(s)

BS_N = chr(92) + "n"          # 소스에 들어갈 두 글자: 백슬래시 + n
broken = 'default=float) + "' + chr(10) + '")'
fixed = 'default=float) + "' + BS_N + '")'
cnt = s.count(broken)
s = s.replace(broken, fixed)
print("복구한 지점: %d" % cnt)

# 같은 모양의 다른 피해가 없는지 전수 확인
import re
bad = [(i + 1, ln) for i, ln in enumerate(s.split(chr(10)))
       if ln.count('"') % 2 == 1 and not ln.lstrip().startswith("#")
       and '"""' not in ln]
if bad:
    print("홀수 개 따옴표 줄 (확인 필요):")
    for i, ln in bad[:10]:
        print("  %d: %s" % (i, ln[:100]))

io.open(p, "w", encoding="utf-8", newline="\n").write(s)
import ast
ast.parse(s)
print("구문 OK  %d -> %d 바이트" % (n0, len(s)))
