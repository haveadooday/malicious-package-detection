"""K6 보고 (2026-12-03): targets.csv + out/results_*.jsonl → reports/paper/k6/report.md. 패키지 이름·코드는 넣지 않는다(건수·비율·시간만).
탐지 정의 두 가지를 같이 적는다:
  A = GuardDog 위험 등급(risk_score.label)이 no_risks_detected 가 아님 (GuardDog 자체 판단)
  B = threat-* 규칙이 하나라도 맞음 (capability-* 는 '할 수 있음' 표시라 세지 않음)"""
import collections, csv, glob, json, os, statistics, time

K = "/srv/detect/k6"; import sys; RD = sys.argv[1] if len(sys.argv) > 1 else K + '/out'
OUT = sys.argv[2] if len(sys.argv) > 2 else "/srv/detect/reports/paper/k6"
os.makedirs(OUT, exist_ok=True)
T = {r["key"]: r for r in csv.DictReader(open(f"{K}/targets.csv", newline="", encoding="utf-8"))}
R = {}
for p in sorted(glob.glob(f"{RD}/results_*.jsonl")):
    for line in open(p, encoding="utf-8"):
        try:
            d = json.loads(line); R[d["key"]] = d
        except Exception:
            pass
L = []
w = L.append


def label(d):
    rs = d.get("risk_score") or {}
    return rs.get("label") if isinstance(rs, dict) else None


def det_a(d):
    return label(d) not in (None, "no_risks_detected")


def det_b(d):
    return any(k.startswith("threat-") for k in (d.get("hits") or {}))


def pct(a, b):
    return f"{a / b * 100:.1f}%" if b else "-"


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else None


def table(head, rows):
    w("| " + " | ".join(head) + " |"); w("|" + "---|" * len(head))
    for r in rows:
        w("| " + " | ".join(str(x) for x in r) + " |")
    w("")


meta = json.load(open(f"{K}/run_meta.json", encoding="utf-8")) if os.path.exists(f"{K}/run_meta.json") else {}
w(f"# K6 GuardDog — 실시간 표본 정적 검사 ({time.strftime('%Y-%m-%d %H:%M')} KST 생성)")
w("")
w("## 설치·실행 조건")
for k, v in meta.items():
    w(f"- {k}: {v}")
w("- 수집 패키지는 설치·실행하지 않음. GuardDog 정적 검사만, `--network none` 컨테이너 안, 압축은 컨테이너의 메모리 tmpfs(/tmp)에서만 풂. 파일마다 sha256 대조 뒤 검사")
w("- 탐지 정의 A = GuardDog 위험 등급이 `no_risks_detected` 가 아님 / B = `threat-*` 규칙 1개 이상(`capability-*` 는 세지 않음)")
w("")
done = {k: v for k, v in R.items() if k in T}
w(f"## 1. 대상과 처리 상태 (결과 {len(done)} / 대상 {len(T)})")
st = collections.Counter((T[k]["set"], d.get("state")) for k, d in done.items())
sets = ["site", "sample"]
states = sorted({s for _, s in st})
table(["대상"] + states + ["합"], [[s] + [st.get((s, x), 0) for x in states] + [sum(st.get((s, x), 0) for x in states)] for s in sets])
w("- site = 사이트에 올라간 2차 판정 건 전부, sample = 보관 중인 1차 경보 무작위 500건(2026-11-29 시드 20261129). no_original = 보관 규칙으로 원본을 이미 지운 건")
w("")
ok = {k: d for k, d in done.items() if d.get("state") == "ok"}
w("## 2. 생태계별 탐지 건수와 비율 (분모 = 검사 완료)")
rows = []
for s in sets:
    for eco in ("npm", "pypi", "gem", "전체"):
        ks = [k for k in ok if T[k]["set"] == s and (eco == "전체" or T[k]["eco"] == eco)]
        if not ks:
            continue
        a = sum(det_a(ok[k]) for k in ks); b = sum(det_b(ok[k]) for k in ks)
        rows.append([s, eco, len(ks), a, pct(a, len(ks)), b, pct(b, len(ks))])
table(["대상", "생태계", "검사", "A 탐지", "A 비율", "B 탐지", "B 비율"], rows)
w("### GuardDog 위험 등급 분포")
labs = sorted({label(d) or "-" for d in ok.values()})
table(["대상"] + labs, [[s] + [sum(1 for k, d in ok.items() if T[k]["set"] == s and (label(d) or "-") == x) for x in labs] for s in sets])
w("## 3. 건당 시간 (GuardDog 호출, 초)")
rows = []
for s in sets:
    for eco in ("npm", "pypi", "gem", "전체"):
        v = [ok[k]["sec"] for k in ok if T[k]["set"] == s and (eco == "전체" or T[k]["eco"] == eco) and "sec" in ok[k]]
        if v:
            rows.append([s, eco, len(v), f"{statistics.mean(v):.2f}", f"{q(v, .5):.2f}", f"{q(v, .9):.2f}", f"{q(v, .99):.2f}", f"{max(v):.2f}"])
table(["대상", "생태계", "건수", "평균", "p50", "p90", "p99", "최대"], rows)
to = [d for d in done.values() if d.get("state") == "timeout"]
w(f"- 시간 초과(300초): {len(to)}건")
w("")


def human(r):
    if r["final_by"] == "ai":
        return "AI 정상(사람 확인 없음)"
    return r["final_verdict"] or "판정 전"


w("## 4. 일치표 (건수만)")
w("- 판정 제외판(2026-12-03 사용자 지시): 사람 판정·AI 초안 결론과의 일치표는 미측정. 아래는 우리 파이프라인의 모델·규칙 결과(2차 판정 표시 = 결합 점수 0.1%/0.2% 구간, 초안 순서 단, 1차 표본의 단계)와만 맞춘다.")
w("")
for name, f in (("A", det_a), ("B", det_b)):
    w(f"### 4.{1 if name == 'A' else 3} 탐지 {name} — 사이트 2차 판정 건")
    for title, key in (("우리 2차 판정 표시", lambda r: r["s2_label"]), ("초안 순서 단", lambda r: r["s2_tier"] or "-")):
        c = collections.Counter((key(T[k]), f(d)) for k, d in ok.items() if T[k]["set"] == "site")
        cats = sorted({x for x, _ in c})
        table([title, "GuardDog 탐지", "GuardDog 안 함", "합"], [[x, c.get((x, True), 0), c.get((x, False), 0), c.get((x, True), 0) + c.get((x, False), 0)] for x in cats])
    w(f"### 4.{2 if name == 'A' else 4} 탐지 {name} — 1차 경보 표본 500건 × 우리 단계")
    def stage(r):
        if r["s2_label"]:
            return f"사이트에 올라감({r['s2_label']})"
        return r["status"]
    c = collections.Counter((stage(T[k]), f(d)) for k, d in ok.items() if T[k]["set"] == "sample")
    cats = sorted({x for x, _ in c})
    table(["우리 단계", "GuardDog 탐지", "GuardDog 안 함", "합"], [[x, c.get((x, True), 0), c.get((x, False), 0), c.get((x, True), 0) + c.get((x, False), 0)] for x in cats])
    c = None   # 판정 제외판: 표본 중 사이트 건의 사람 판정 표는 미측정
    if c:
        cats = sorted({x for x, _ in c})
        table(["표본 중 사이트 건의 사람 판정", "GuardDog 탐지", "GuardDog 안 함", "합"], [[x, c.get((x, True), 0), c.get((x, False), 0), c.get((x, True), 0) + c.get((x, False), 0)] for x in cats])
w("## 5. 자주 맞은 규칙 (검사 완료 건 중 그 규칙이 1번 이상 맞은 건수)")
rc = collections.Counter()
for d in ok.values():
    rc.update(d.get("hits") or {})
rc = collections.Counter({k: sum(1 for d in ok.values() if k in (d.get("hits") or {})) for k in rc})
table(["규칙", "건수", "비율"], [[k, v, pct(v, len(ok))] for k, v in rc.most_common(20)])
open(f"{OUT}/report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print(f"{OUT}/report.md ({len(done)}/{len(T)})")
