"""일일 요약과 검토 대상 선정 (venv_detect). 운영 규칙은 docs/OPERATING_RULES.md.
사용:
  daily.py --config C --date 2026-11-17                  KST 하루(수집 시각 기준) 요약 + 검토 대상 20건 선정
  daily.py --config C --start T0 --end T1 --label first24h   임의 구간 요약(선정 없음)
산출 (reports/daily/<날짜|label>/):
  summary.md, summary.json, tier_counts.csv, possibly_unpublished.csv
  review/review_form.csv          검토자용. 무작위 표본 표시 없음, 행 순서는 생태계·이름순
  internal/selection_key.csv      선정 근거(우선/무작위, 우선 등급, 순위, 규칙 판·앞/뒷순위·걸린 조건·행동 신호 수). 검토자에게 주지 않는다
선정 규칙 판: 1 = 기존(설치 훅·처음 등록·점수), 2 = 행동 신호·내용·묶음 기준 앞순위 (2026-11-25자부터, docs/OPERATING_RULES.md 2.1)
  internal/tier12_all.csv         그날 1·2순위 전체(이름 중복 포함)"""
import argparse, json, os, re, sqlite3, subprocess
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd, yaml

KST = timezone(timedelta(hours=9))
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--date")
ap.add_argument("--start", type=float)
ap.add_argument("--end", type=float)
ap.add_argument("--label")
ap.add_argument("--include-trial", action="store_true", help="시험 세트용: 시험 가동 항목도 넣는다(운영 선정에는 쓰지 않음)")
ap.add_argument("--rule", choices=["auto", "1", "2"], default="auto", help="선정 규칙 판. auto = 설정 review.rule_version·rule_v2_from 과 날짜로 정한다")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
th = yaml.safe_load(open(cfg["thresholds_file"], encoding="utf-8"))
R = cfg["review"]
if a.date:
    d0 = datetime.fromisoformat(a.date).replace(tzinfo=KST)
    t0, t1, label = d0.timestamp(), (d0 + timedelta(days=1)).timestamp(), a.date
    seed_label = a.date
else:
    t0, t1, label = a.start, a.end, a.label
if a.date and a.include_trial:
    label = f"testset_{a.date}"
out = os.path.join(cfg["paths"]["reports"], "daily", label)
for sub in ("", "review", "internal"):
    os.makedirs(os.path.join(out, sub), exist_ok=True)
db = sqlite3.connect(f"file:{cfg['paths']['db']}?mode=ro", uri=True, timeout=60)
ops = db.execute("SELECT min(started) FROM runs WHERE mode='continuous'").fetchone()[0]
if a.date and ops and not a.include_trial:          # 시험 가동(run 1) 항목은 일일 요약·선정에 넣지 않는다
    t0 = max(t0, ops)
if a.include_trial and ops:   # 시험 세트: 시험 가동 항목만(상시 가동 시작 전)
    t1 = min(t1, ops)
GM = "gem_meta" if "gem_meta" in {r[1] for r in db.execute("PRAGMA table_info(items)")} else "NULL AS gem_meta"   # [A]-3 이전 DB 대비
it = pd.read_sql("SELECT id, eco, name, version, filename, published_at, discovered_at, first_name, status, fail_reason, sha256, "
                 f"size, t_total, t_extract, score, tier, global_alerts, retained, possibly_unpublished, path, {GM}, "
                 "json_extract(features, '$.static_install_hook') AS install_hook, "
                 "json_extract(features, '$.static_network_api_count') AS net_count, json_extract(features, '$.static_exec_eval_count') AS exec_count, "
                 "json_extract(features, '$.static_subprocess_count') AS subproc_count, json_extract(features, '$.static_code_file_count') AS code_files, "
                 "json_extract(features, '$.static_file_count') AS n_files FROM items "
                 "WHERE discovered_at >= ? AND discovered_at < ?", db, params=(t0, t1))
fl = pd.read_sql("SELECT * FROM feed_log WHERE ts >= ? AND ts < ?", db, params=(t0, t1))
ts = lambda t: datetime.fromtimestamp(t, KST).strftime("%Y-%m-%d %H:%M")
ECOS = ("npm", "pypi", "gem")
hours = (min(t1, max(it.discovered_at.max() if len(it) else t0, t0)) - t0) / 3600 if len(it) else 0

# ---- 건수 ----
rows = []
for e in ECOS:
    s, f = it[it.eco == e], fl[fl.eco == e]
    k = f.groupby("kind").n.sum()
    rows.append({"생태계": e, "유입 파일": len(s), "채점 완료": int((s.status == "done").sum()), "실패": int((s.status == "failed").sum()),
                 "중복": int((s.status == "duplicate").sum()), "미처리": int(s.status.isin(["queued", "downloaded"]).sum()),
                 "1순위": int((s.tier == 1).sum()), "2순위": int((s.tier == 2).sum()),
                 "1순위 이름 수": int(s[s.tier == 1].name.nunique()),
                 "크기 상한 건너뜀(파일)": int(s.fail_reason.fillna("").str.startswith("size_cap").sum()),
                 "크기 상한 건너뜀(packument)": int(f[(f.kind == "packument_error") & f.detail.fillna("").str.contains("SizeCap")].n.sum()),
                 "등록 직후 삭제 가능": int(pd.to_numeric(s.possibly_unpublished, errors="coerce").fillna(0).sum()) + int(k.get("possibly_unpublished", 0)),
                 "피드 누락 의심": int(k.get("feed_gap_possible", 0)), "조회 오류": int(k.get("poll_error", 0)),
                 "gem metadata 없음": int((s.gem_meta.notna() & (s.gem_meta != "ok")).sum())})
cnt = pd.DataFrame(rows)
cnt.loc[len(cnt)] = ["전체"] + [cnt[c].sum() for c in cnt.columns[1:]]
cnt.to_csv(os.path.join(out, "tier_counts.csv"), index=False)
d = it[it.status == "done"]
ga = pd.DataFrame([json.loads(x) for x in d.global_alerts], index=d.index) if len(d) else pd.DataFrame()
gtab = (ga.groupby(d.eco).sum().astype(int).reindex(list(ECOS), fill_value=0) if len(d) else pd.DataFrame())
fails = it[it.status == "failed"].assign(r=lambda x: x.fail_reason.fillna("").str.split(":").str[0]).groupby(["eco", "r"]).size()

# ---- 등록 직후 삭제 가능 목록 ----
pu = pd.concat([
    it[it.possibly_unpublished == 1].assign(stage="tarball/파일 404 (재시도 2회 뒤)", when=lambda x: x.discovered_at)[["eco", "name", "version", "stage", "when"]],
    fl[fl.kind == "possibly_unpublished"].assign(name=lambda x: x.detail, version=None, when=lambda x: x.ts,
        stage=lambda x: np.where(x.eco == "npm", "packument 404 (재시도 2회 뒤) 또는 unpublished", "PyPI JSON 404"))[["eco", "name", "version", "stage", "when"]]])
pu["when"] = pu["when"].map(ts)
pu.to_csv(os.path.join(out, "possibly_unpublished.csv"), index=False)

# ---- 검토 대상 선정 ----
# ---- 선정 규칙 판 2 (2026-11-24 승인 [F], 2026-11-25자부터. docs/OPERATING_RULES.md 2.1) ----
_OS = r"(win32|windows|win|darwin|macos|mac|osx|linux|freebsd|openbsd|netbsd|android|sunos|aix|ios)"
_CPU = r"(x64|x86_64|x86-64|amd64|arm64|aarch64|arm|armv6|armv7|armv7l|armhf|ia32|x86|i386|i686|riscv64|ppc64|ppc64le|s390x|loong64|mips64el|universal|wasm32)"
_ABI = r"([-_.](gnu|musl|msvc|gnueabihf|musleabihf|eabi|gnux32|android))?"
PLAT_RE = re.compile(rf"(^|[-_.]){_OS}([-_.]{_CPU})+{_ABI}$|(^|[-_.]){_CPU}[-_.]{_OS}{_ABI}$", re.I)   # 플랫폼별 바이너리 패키지 이름


def rule_version(date):
    if a.rule != "auto":
        return int(a.rule)
    if int(R.get("rule_version", 1)) >= 2 and date and date >= str(R.get("rule_v2_from", "9999-12-31")):
        return 2
    return 1


def group_key(eco, name):
    """같은 범위(@scope)·접두어 묶음 열쇠. npm 범위 이름은 @scope, 그 밖은 이름의 첫 토큰(3자 이상)."""
    if name.startswith("@") and "/" in name:
        return f"{eco}:{name.split('/')[0]}"
    t = re.split(r"[-_.]", name)[0]
    return f"{eco}:pfx:{t.lower()}" if len(t) >= 3 else None


def order_v2(u):
    """판 2: 앞순위(a·b·c 모두 만족)를 행동 신호 수(3→1) → 처음 등록 → 점수 순으로 먼저, 나머지는 판 1 순서(pclass → 점수)로 뒤에.
    a 설치 훅·네트워크·실행 중 하나 이상 / b 내용 없는 패키지 아님(코드0·파일≤5, 0.0.0-*, 플랫폼 바이너리; 설치 훅이 있으면 예외)
    / c 같은 묶음에서는 a·b 를 만족한 것 중 최고 점수 1건."""
    u = u.copy()
    num = lambda c: pd.to_numeric(u[c], errors="coerce").fillna(0)
    u["s_hook"] = u.install_hook
    u["s_net"] = num("net_count") > 0
    u["s_exec"] = (num("exec_count") > 0) | (num("subproc_count") > 0)
    u["signals"] = u.s_hook.astype(int) + u.s_net.astype(int) + u.s_exec.astype(int)
    base = u.name.map(lambda n: n.split("/", 1)[1] if n.startswith("@") and "/" in n else n)
    u["stub_empty"] = (num("code_files") == 0) & (num("n_files") <= 5)
    u["stub_v000"] = u.version.astype(str).str.startswith("0.0.0-")
    u["stub_plat"] = base.map(lambda b: bool(PLAT_RE.search(b)))
    u["cond_a"] = u.signals >= 1
    u["cond_b"] = ~(u.stub_empty | u.stub_v000 | u.stub_plat) | u.s_hook
    u["gkey"] = [group_key(e, n) for e, n in zip(u.eco, u.name)]
    ab = u[u.cond_a & u.cond_b].sort_values(["score", "id"], ascending=[False, True])
    u["cond_c"] = u.id.isin(set(ab[ab.gkey.isna() | ~ab.duplicated("gkey")].id))
    u["front"] = u.cond_a & u.cond_b & u.cond_c

    def why(r):
        stubs = [x for x, f in (("코드0·파일≤5", r.stub_empty), ("0.0.0-*", r.stub_v000), ("플랫폼", r.stub_plat)) if f]
        if r.front:
            return "a,b" + (f"(설치훅 예외: {'·'.join(stubs)})" if stubs else "") + ",c 충족"
        out = []
        if not r.cond_a:
            out.append("a 불충족(행동 신호 없음)")
        if not r.cond_b:
            out.append(f"b 불충족({'·'.join(stubs)})")
        if r.cond_a and r.cond_b and not r.cond_c:
            out.append("c 불충족(묶음 최고점 아님)")
        return "; ".join(out)
    u["conditions"] = [why(r) for r in u.itertuples()]
    f = u[u.front].sort_values(["signals", "first_name", "score", "id"], ascending=[False, False, False, True])
    b = u[~u.front].sort_values(["pclass", "score", "id"], ascending=[True, False, True])
    return pd.concat([f, b])


sel_txt = []
if a.date:
    t1df = d[d.tier == 1].copy()
    t1df["install_hook"] = t1df.install_hook.fillna(0).astype(float) > 0
    t1df["first_name"] = t1df.first_name.astype(bool)
    # 같은 (생태계, 이름)은 하루 한 건: 점수가 가장 높은 버전 (동점이면 먼저 수집된 것)
    uniq = t1df.sort_values(["score", "discovered_at"], ascending=[False, True]).drop_duplicates(["eco", "name"])
    uniq["pclass"] = np.select([uniq.install_hook & uniq.first_name, uniq.install_hook, uniq.first_name], [0, 1, 2], 3)
    RULE = rule_version(a.date)
    if RULE == 2:
        uniq = order_v2(uniq)              # 앞순위 먼저, 앞순위가 모자라면 뒷순위(판 1 순서)로 채운다
    else:
        uniq = uniq.sort_values(["pclass", "score", "id"], ascending=[True, False, True])
    quota = R["priority_quota"]
    picked, slot_note = [], {}
    for e in ECOS:
        take = uniq[uniq.eco == e].head(quota[e])
        picked += list(take.id)
        slot_note[e] = f"{len(take)}/{quota[e]}"
    spare = R["priority_total"] - len(picked)
    overflow = uniq[~uniq.id.isin(picked)].head(spare)            # 빈 자리는 다른 생태계의 다음 순위로 채운다
    picked += list(overflow.id)
    pool = uniq[~uniq.id.isin(picked)].sort_values("id")         # 무작위: 그날 1순위 전체(이름당 한 건)에서 나머지
    seed = int(seed_label.replace("-", ""))
    rng = np.random.default_rng(seed)
    k = min(R["random_total"], len(pool))
    rnd = list(pool.id.values[rng.choice(len(pool), size=k, replace=False)]) if k else []
    sel = uniq[uniq.id.isin(picked + rnd)].copy()
    sel["slot"] = np.where(sel.id.isin(rnd), "random", "priority")
    sel["priority_rank"] = sel.id.map({i: n + 1 for n, i in enumerate(picked)})
    sel["overflow"] = sel.id.isin(overflow.id)
    sel["rule_version"] = RULE
    sel["order_group"] = np.where(sel.id.isin(rnd), "무작위", np.where(sel.front, "앞순위", "뒷순위") if RULE == 2 else "판1우선")
    sel = sel.sort_values(["eco", "name", "version"]).reset_index(drop=True)   # 검토자 화면: 위치로 표본을 알 수 없게
    sel["review_id"] = [f"R{seed_label.replace('-', '')}-{n + 1:02d}" for n in range(len(sel))]
    url = {"npm": "https://www.npmjs.com/package/{n}/v/{v}", "pypi": "https://pypi.org/project/{n}/{v}/",
           "gem": "https://rubygems.org/gems/{n}/versions/{v}"}
    form = pd.DataFrame({"review_id": sel.review_id, "ecosystem": sel.eco, "package_name": sel.name, "version": sel.version,
                         "published_at": sel.published_at, "registry_page": [url[e].format(n=n, v=v) for e, n, v in zip(sel.eco, sel.name, sel.version)],
                         "sha256": sel.sha256, "kept_file": sel.path, "score": sel.score.round(4),
                         "install_hook": sel.install_hook, "first_registered_name": sel.first_name,
                         "verdict(악성/정상/판단불가)": "", "evidence": "", "reviewer": "", "reviewed_at": "", "reported_by_human(Y/N)": ""})
    form.to_csv(os.path.join(out, "review", "review_form.csv"), index=False, encoding="utf-8-sig")
    keycols = ["review_id", "id", "eco", "name", "version", "score", "slot", "pclass", "priority_rank", "overflow", "rule_version", "order_group"]
    if RULE == 2:                         # 건마다: 걸린 조건, 행동 신호 수 ([F]-5)
        keycols += ["signals", "s_hook", "s_net", "s_exec", "cond_a", "cond_b", "cond_c", "conditions"]
    sel[keycols].assign(seed=seed).to_csv(os.path.join(out, "internal", "selection_key.csv"), index=False)
    d[d.tier.isin([1, 2])][["id", "eco", "name", "version", "score", "tier", "first_name", "install_hook", "sha256", "path"]] \
        .to_csv(os.path.join(out, "internal", "tier12_all.csv"), index=False)
    pc = sel[sel.slot == "priority"].groupby("pclass").size().reindex([0, 1, 2, 3], fill_value=0)
    v2_txt = []
    if RULE == 2:
        fr = uniq[uniq.front]
        sg = fr.signals.value_counts()
        og = sel.order_group.value_counts()
        v2_txt = [f"- 판 2 앞순위 = (a) 설치 훅·네트워크·실행 중 하나 이상 AND (b) 내용 없는 패키지 아님(코드0·파일≤5, 0.0.0-*, 플랫폼 바이너리; "
                  "설치 훅이 있으면 예외) AND (c) 같은 범위·접두어 묶음에서 최고 점수 1건. 앞순위 정렬: 행동 신호 수 → 처음 등록 → 점수",
                  f"- 앞순위 {len(fr)}건 (" + ", ".join(f"{e} {int((fr.eco == e).sum())}" for e in ECOS) + f"), 행동 신호 3개 {int(sg.get(3, 0))}, "
                  f"2개 {int(sg.get(2, 0))}, 1개 {int(sg.get(1, 0))}. 앞순위가 모자라면 뒷순위(판 1 순서)로 채운다",
                  f"- 선정 구성: 앞순위 {int(og.get('앞순위', 0))}, 뒷순위 {int(og.get('뒷순위', 0))}, 무작위 {int(og.get('무작위', 0))}"]
    sel_txt = ["## 검토 대상 선정", "",
               f"규칙 판 {RULE} (docs/OPERATING_RULES.md 2절{', 2.1' if RULE == 2 else ''}):",
               f"- 같은 (생태계, 이름)은 하루 한 건, 점수가 가장 높은 버전. 1순위 {len(t1df)}건 → 이름 기준 {len(uniq)}건",
               f"- 우선 {R['priority_total']}건: (설치 훅 AND 처음 등록된 이름) → 설치 훅 → 처음 등록된 이름 → 점수순. "
               f"배정 npm {quota['npm']} / pypi {quota['pypi']} / gem {quota['gem']}, 빈 자리는 다른 생태계로",
               f"- 무작위 {R['random_total']}건: 나머지 1순위(이름당 한 건) {len(pool)}건에서 균등 무작위, 시드 {seed}"] + v2_txt + [
               "", f"결과: 우선 {len(picked)}건 (배정 채움 " + ", ".join(f"{e} {v}" for e, v in slot_note.items()) +
               f", 넘겨받은 자리 {len(overflow)}건: " + ", ".join(f"{e} {n}" for e, n in overflow.eco.value_counts().items()) + ")",
               f"우선 등급별: 훅+처음 {pc[0]}, 훅 {pc[1]}, 처음 {pc[2]}, 점수순 {pc[3]} / 무작위 {len(rnd)}건", ""]

# ---- 검토 사이트 로그인 (review.sqlite 읽기 전용) ----
login_txt = []
RDB = cfg.get("review_db", "/srv/review/data/review.sqlite")
if os.path.exists(RDB):
    try:
        rv = sqlite3.connect(f"file:{RDB}?mode=ro", uri=True, timeout=30)
        q1 = lambda sql: rv.execute(sql, (t0, t1)).fetchone()[0]
        fail = q1("SELECT count(*) FROM login_attempts WHERE ok=0 AND ts>=? AND ts<?")
        fail_ip = q1("SELECT count(DISTINCT ip) FROM login_attempts WHERE ok=0 AND ts>=? AND ts<?")
        okn = q1("SELECT count(*) FROM login_attempts WHERE ok=1 AND ts>=? AND ts<?")
        locks = q1("SELECT count(*) FROM ip_blocks WHERE reason='lock' AND ts>=? AND ts<?")
        bans = q1("SELECT count(*) FROM ip_blocks WHERE reason='ban' AND ts>=? AND ts<?")
        reqs = q1("SELECT count(*) FROM access_log WHERE ts>=? AND ts<?")
        r404 = q1("SELECT count(*) FROM access_log WHERE status=404 AND member IS NULL AND ts>=? AND ts<?")
        top = rv.execute("SELECT ip, count(*) n FROM login_attempts WHERE ok=0 AND ts>=? AND ts<? GROUP BY ip ORDER BY n DESC LIMIT 5", (t0, t1)).fetchall()
        login_txt = ["## 검토 사이트 접속", "",
                     f"- 로그인 실패 {fail}건 (IP {fail_ip}개), 성공 {okn}건, IP 잠금 {locks}회, 24시간 차단 {bans}회",
                     f"- 전체 요청 {reqs}건, 로그인 전 404 {r404}건",
                     "- 실패 상위 IP: " + (", ".join(f"{ip} {n}건" for ip, n in top) if top else "없음"), ""]
    except Exception as e:
        login_txt = ["## 검토 사이트 접속", "", f"- 읽기 실패: {type(e).__name__}", ""]

# ---- TLS 인증서 (cert-check.timer 가 매시간 남긴 상태) ----
cert_txt = []
try:
    cs = json.load(open(os.path.join(cfg["paths"]["data"], "cert_status.json")))
    age_h = (datetime.now().timestamp() - cs["checked_at"]) / 3600
    warn = cs["level"] != "OK" or age_h > 2
    cert_txt = ["## TLS 인증서", "",
                (f"- **경고**: " if warn else "- ") + f"남은 시간 {cs['hours_left']}시간 (경고 기준 {cs['warn_hours']}시간), "
                f"발급자 {cs.get('served', {}).get('issuer', '-')}, 마지막 점검 {age_h:.1f}시간 전"
                + (" — 점검이 2시간 넘게 멈춤" if age_h > 2 else "") + (" — 파일과 서비스 중인 인증서가 다름" if cs.get("mismatch") else ""), ""]
    if warn:
        with open(os.path.join(cfg["paths"]["logs"], "health.log"), "a") as hf:
            hf.write(f"{datetime.now(KST):%Y-%m-%d %H:%M:%S} DAILY CERT WARN hours_left={cs['hours_left']} check_age_h={age_h:.1f}\n")
except Exception as e:
    cert_txt = ["## TLS 인증서", "", f"- **경고**: 상태 파일을 읽지 못함 ({type(e).__name__})", ""]

# ---- gem metadata 상태 ([A]-3, 표시 전용) ----
gmc = it[it.eco == "gem"].gem_meta.fillna("(미기록)").value_counts()
gm_txt = ["## gem metadata 상태 (표시 전용, 추출기 코드·피처 값은 그대로)", "",
          "- " + (", ".join(f"{k} {v}건" for k, v in gmc.items()) if len(gmc) else "(gem 없음)"),
          "- ok 가 아닌 것은 추출기가 metadata 없이 채점한 것이다(설치 훅 판정 불가, too_large 는 압축 폭탄 의심)", ""]

# ---- 동적 분석·2차 판정·검토 사이트 (2026-11-25 승인 10 수정·13·14, [보고]). 건수만 적는다 — 패키지 이름·점수는 적지 않는다 ----
S2_LABEL = {"cat_missing": "채점 불가(범주 결측)", "tok_failed": "채점 불가(토큰화 실패)", "static_failed": "채점 불가(정적 특징 추출 실패)",
            "no_original": "채점 불가(원본 없음)", "error": "채점 불가(기타 오류)"}
s2_txt = ["## 동적 분석", ""]
try:
    qdb = os.path.join(cfg["paths"]["data"], "dynamic_queue.sqlite")
    qc = sqlite3.connect(f"file:{qdb}?mode=ro", uri=True, timeout=60)
    dq_runs = pd.read_sql("SELECT eco, run_status, run_stats FROM queue WHERE run_ended_at >= ? AND run_ended_at < ? AND run_status IS NOT NULL",
                          qc, params=(t0, t1))
    ran = dq_runs[~dq_runs.run_status.isin(["missing_original", "sha_mismatch", "expired_48h"])]
    secs = pd.Series([json.loads(x).get("seconds") for x in ran.run_stats.dropna()], dtype=float)
    n_queued = qc.execute("SELECT count(*) FROM queue WHERE status='queued'").fetchone()[0]
    s2_txt += [f"- 동적 분석 {len(ran)}건 — " + ", ".join(f"{e} {int((ran.eco == e).sum())}" for e in ECOS),
               "- 결과: " + (", ".join(f"{k} {v}" for k, v in ran.run_status.value_counts().items()) if len(ran) else "없음")
               + f" / 원본 없음·sha 불일치 {int(dq_runs.run_status.isin(['missing_original', 'sha_mismatch']).sum())}",
               (f"- 건당 시간(초): 중앙값 {secs.median():.1f}, p95 {secs.quantile(.95):.1f}, 최대 {secs.max():.1f}" if len(secs) else "- 건당 시간: 없음"),
               f"- 대기열 길이(지금) {n_queued}건, "
               f"48시간 넘어 버린 건 {int((dq_runs.run_status == 'expired_48h').sum())}건",
               ("- **멈춤 기록 있음 (data/DYN_STOP)**: " + open(os.path.join(cfg["paths"]["data"], "DYN_STOP"), encoding="utf-8").read().strip().splitlines()[-1]
                if os.path.exists(os.path.join(cfg["paths"]["data"], "DYN_STOP")) else "- 멈춤 기록 없음")]
    # 2026-11-29 결정 3: 샌드박스 저장소에 남은 컨테이너 기록을 지운 건수·용량, 유입 급증 대기
    scp = os.path.join(cfg["paths"]["data"], "store_cleanup.jsonl")
    sc = [json.loads(l) for l in open(scp, encoding="utf-8")] if os.path.exists(scp) else []
    sc = [x for x in sc if t0 <= x["ts"] < t1]
    s2_txt.append(f"- 샌드박스 저장소에 남은 컨테이너 기록 지움: {sum(x.get('records', 0) for x in sc)}개, {sum(x.get('bytes', 0) for x in sc) / 2**30:.2f} GiB"
                  + (f" (지우지 못함 {sum(1 for x in sc if x.get('error'))}건)" if any(x.get("error") for x in sc) else ""))
    hdp = os.path.join(cfg["paths"]["data"], "dyn_hold.jsonl")
    hd = [json.loads(l) for l in open(hdp, encoding="utf-8")] if os.path.exists(hdp) else []
    hd = [x for x in hd if x["start"] < t1 and x["end"] > t0]
    s2_txt += [f"- 유입 급증으로 대기: {len(hd)}번, 합 {sum(min(x['end'], t1) - max(x['start'], t0) for x in hd) / 60:.0f}분"
               + (f", 최대 지연 {max(x['med_max'] for x in hd) / 60:.0f}분" if hd else ""), ""]
except Exception as e:
    s2_txt += [f"- **경고**: 동적 분석 기록을 읽지 못함 ({type(e).__name__}: {str(e)[:120]})", ""]
s2_txt += ["## 2차 판정 (ANNEX 결합 기준: 최우선 ≥ 0.1% 기준, 제보 후보 ≥ 0.2% 기준)", ""]
try:
    s2p = os.path.join(cfg["paths"]["data"], "stage6.sqlite")
    if not os.path.exists(s2p):
        s2_txt += ["- 기록 없음", ""]
    else:
        z = pd.read_sql("SELECT eco, status, dyn_missing, verdict, pass_fpr5, pass_fpr1, pass_fpr02, pass_fpr01 FROM stage2 "
                        "WHERE scored_at >= ? AND scored_at < ?", sqlite3.connect(f"file:{s2p}?mode=ro", uri=True, timeout=60), params=(t0, t1))
        sc = z[(z.status == "scored") & (z.dyn_missing == 0)]
        s2_txt += [f"- 2차 채점 {int((z.status == 'scored').sum())}건 (기록 {len(z)}건)", ""]
        if len(sc):
            g = sc.groupby("eco")[["pass_fpr5", "pass_fpr1", "pass_fpr02", "pass_fpr01"]].sum().astype(int)
            g.insert(0, "판정 대상", sc.groupby("eco").size())
            g = g.rename(columns={"pass_fpr5": "결합≥5%", "pass_fpr1": "결합≥1%", "pass_fpr02": "결합≥0.2%(제보 후보 이상)", "pass_fpr01": "결합≥0.1%(최우선)"})
            s2_txt += ["결합 기준별 통과 건수 (생태계별, 동적 결과 있는 채점분):", "", g.reset_index().rename(columns={"eco": "생태계"}).to_markdown(index=False), ""]
            s2_txt += ["- 판정: " + ", ".join(f"{k} {v}" for k, v in sc.verdict.value_counts().items()), ""]
        un = z[z.status != "scored"]
        s2_txt += (["채점 불가 (종류별·생태계별, 판정 없음):", "", un.assign(종류=un.status.map(S2_LABEL).fillna(un.status)).groupby(["종류", "eco"]).size()
                    .unstack(fill_value=0).reset_index().to_markdown(index=False), ""] if len(un) else ["- 채점 불가 0건", ""])
        dm = z[(z.status == "scored") & (z.dyn_missing == 1)]
        s2_txt += [f"- 동적 결과 없음 (판정 없음, dyn_is_missing=1 로 채점만) {len(dm)}건 — " + ", ".join(f"{e} {int((dm.eco == e).sum())}" for e in ECOS), ""]
except Exception as e:
    s2_txt += [f"- **경고**: 2차 판정 기록을 읽지 못함 ({type(e).__name__}: {str(e)[:120]})", ""]
s2_txt += ["## 검토 사이트 (2차 판정 목록·일일 선정)", ""]
try:
    ss = json.load(open(os.path.join(cfg["paths"]["data"], "s2_site_stats.json"), encoding="utf-8"))
    dd = ss["by_day"].get(label, {}) if a.date else {}
    age_h = (datetime.now().timestamp() - ss["updated"]) / 3600
    s2_txt += [f"- 사이트에 올린 건 {dd.get('uploaded', 0)}건 — " + ", ".join(f"{k} {v}" for k, v in (dd.get('uploaded_by_label') or {}).items())
               + " / " + ", ".join(f"{k} {v}" for k, v in (dd.get('uploaded_by_eco') or {}).items()),
               f"- 초안 생성 {dd.get('drafts_created', 0)}건, 초안 대기(지금) {ss['drafts_pending']}건 (대기 목록 없음 — 0.2% 기준 이상은 모두 올림)",
               "- 사람 판정 현황(지금, 2차 목록): " + ", ".join(f"{k} {v}" for k, v in ss["human_s2"].items()),
               "- 사람 판정 현황(지금, 일일 선정 목록): " + ", ".join(f"{k} {v}" for k, v in ss["human_daily"].items()),
               (f"- **경고**: 사이트 집계가 {age_h:.1f}시간 전 것" if age_h > 1 else ""), ""]
except Exception as e:
    s2_txt += [f"- **경고**: 사이트 집계를 읽지 못함 ({type(e).__name__})", ""]
try:
    rs = pd.read_csv(os.path.join(cfg["paths"]["logs"], "resources.csv"))
    rs["t"] = pd.to_datetime(rs.ts).dt.tz_localize(KST).astype("int64") / 1e9
    rs = rs[(rs.t >= t0) & (rs.t < t1)]
    if len(rs):
        s2_txt += [f"- 자원: CPU 사용률 중앙값 {rs.cpu_busy_pct.median():.0f}% · 최대 {rs.cpu_busy_pct.max():.0f}%, load1 최대 {rs.load1.max():.2f}, "
                   f"사용 가능 메모리 최저 {rs.mem_avail_mb.min() / 1024:.1f} GiB, 디스크 여유 최저 {rs.disk_avail_gib.min():.0f} GiB", ""]
except Exception as e:
    s2_txt += [f"- 자원 기록을 읽지 못함 ({type(e).__name__})", ""]

# ---- 요약 ----
dq = d.t_total.quantile([.5, .9, .99, 1]).round(1).tolist() if len(d) else []
kept = it[it.retained == 1]
du = subprocess.run(["du", "-sb", cfg["paths"]["downloads"]], capture_output=True, text=True).stdout.split()
free = subprocess.run(["df", "-B1", "--output=avail", cfg["paths"]["data"]], capture_output=True, text=True).stdout.split()[-1]
L = [f"# 일일 요약 {label}", "", f"- 구간(수집 시각, KST): {ts(t0)} ~ {ts(t1)}", f"- 생성: {datetime.now(KST):%Y-%m-%d %H:%M:%S}", "",
     "## 생태계별 건수", "", cnt.to_markdown(index=False), "",
     "## 전체 임계값 4개별 경보 (fpr0.05는 2단 동적 분석 문턱 후보)", "",
     (gtab.reset_index().rename(columns={"eco": "생태계"}).to_markdown(index=False) if len(gtab) else "(없음)"), "",
     "## 실패 사유", "", (fails.rename("건수").reset_index().to_markdown(index=False) if len(fails) else "(없음)"), "",
     f"## 처리 시간 (발견→채점, 초): p50/p90/p99/max = {dq}", "",
     "## 보존", "",
     f"- 원본 보관(1·2순위) {len(kept)}건 {kept['size'].sum() / 1e6:.1f} MB, 채점 직후 삭제 {int((it.retained == 0).sum())}건",
     f"- 내려받기 폴더 전체 {int(du[0]) / 1e9:.2f} GB, 디스크 여유 {int(free) / 1e9:.1f} GB", "",
     f"## 등록 직후 삭제 가능 표시: {len(pu)}건 (possibly_unpublished.csv)", ""] + gm_txt + s2_txt + login_txt + cert_txt + sel_txt
open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(L))
json.dump({"label": label, "t0": t0, "t1": t1, "counts": cnt.to_dict("records"),
           "global_alerts": gtab.to_dict() if len(gtab) else {}, "t_total_q": dq}, open(os.path.join(out, "summary.json"), "w"),
          ensure_ascii=False, indent=1, default=int)
print("\n".join(L))
