#!/usr/bin/env python3
"""논문용 운영 집계 K1·K2 (2026-11-26 사용자 지시). 읽기만 한다 — DB 는 모두 읽기 전용(mode=ro)으로 연다.
보고에는 패키지 이름·코드를 넣지 않는다. 건수·비율·시간만.

사용 (root, 검토 DB 를 읽어야 해서):
  /opt/detect/venv_detect/bin/python -I -B paper_stats.py --start 2026-11-25 --end 2026-12-01 --out /srv/detect/reports/paper/final
  (--end 는 그날 24:00 KST 까지 포함)

기준 시각: 유입·1차 경보·깔때기는 '수집(발견) 시각'이 기간 안인 패키지 묶음(코호트)으로 센다.
지연(K2)은 그 단계를 기간 안에 끝낸 건으로 센다. 판정 기준·모델·추출기는 쓰지 않는다(이미 저장된 값만 읽는다).
"""
import argparse
import bisect
import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

KST = timezone(timedelta(hours=9))
D = "/srv/detect"
REVIEW_DB = "/srv/review/data/review.sqlite"
ECOS = ["npm", "pypi", "gem"]
ECO_TXT = {"npm": "npm", "pypi": "PyPI", "gem": "RubyGems", "all": "전체"}
WD = ["월", "화", "수", "목", "금", "토", "일"]
FPR02, FPR01 = 0.9440399075379472, 0.97550976407018519
# 코드 호스팅 릴리스 호스트 (정상 판정 유형 분류용, K1.4). 정확한 호스트 이름만.
RELEASE_HOSTS = {"github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com", "codeload.github.com",
                 "gitlab.com", "bitbucket.org", "downloads.sourceforge.net", "sourceforge.net"}
NOT_RUN = ("missing_original", "sha_mismatch", "expired_48h")


def ro(p):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=60)


def q(v, ps=(0.5, 0.95, 0.99)):
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))], dtype=float)
    if not len(v):
        return {f"p{int(p * 100)}": None for p in ps} | {"n": 0, "mean": None, "max": None}
    out = {f"p{int(p * 100)}": float(np.quantile(v, p)) for p in ps}
    out.update({"n": int(len(v)), "mean": float(v.mean()), "max": float(v.max())})
    return out


def pct(a, b, nd=1):
    return f"{100 * a / b:.{nd}f}%" if b else "-"


def md_table(df, floatfmt=".2f"):
    """정수 열은 정수로, 실수 열은 floatfmt 로 (pandas 가 섞인 열을 실수로 바꾸는 것을 막는다)."""
    if not len(df):
        return "(없음)"
    from tabulate import tabulate
    nd = int(floatfmt.strip(".f") or 0)
    cols = list(df.columns)
    out = []
    for r in df.itertuples(index=False):
        row = []
        for v in r:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                row.append("-")
            elif isinstance(v, (bool, np.bool_)):
                row.append(str(v))
            elif isinstance(v, (int, np.integer)) or (isinstance(v, (float, np.floating)) and float(v).is_integer() and abs(v) >= 1000):
                row.append(f"{int(v):,}")
            elif isinstance(v, (float, np.floating)):
                row.append(f"{v:,.{nd}f}")
            else:
                row.append(str(v))
        out.append(row)
    num = [all(c.replace(",", "").replace(".", "").replace("-", "").replace("%", "").isdigit() for c in col if c != "-") for col in zip(*out)]
    return tabulate(out, headers=cols, tablefmt="pipe", colalign=["right" if n else "left" for n in num], disable_numparse=True)


def fsec(s):
    if s is None:
        return "-"
    if s < 90:
        return f"{s:.1f}초"
    if s < 5400:
        return f"{s / 60:.1f}분"
    return f"{s / 3600:.2f}시간"


# ---- 11-24 보고 [D] 와 같은 정의 (종류·특징) ----
OS = r"(win32|windows|win|darwin|macos|mac|osx|linux|freebsd|openbsd|netbsd|android|sunos|aix|ios)"
CPU = r"(x64|x86_64|x86-64|amd64|arm64|aarch64|arm|armv6|armv7|armv7l|armhf|ia32|x86|i386|i686|riscv64|ppc64|ppc64le|s390x|loong64|mips64el|universal|wasm32)"
ABI = r"([-_.](gnu|musl|msvc|gnueabihf|musleabihf|eabi|gnux32|android))?"
PLAT = re.compile(rf"(^|[-_.]){OS}([-_.]{CPU})+{ABI}$|(^|[-_.]){CPU}[-_.]{OS}{ABI}$", re.I)


def gkey(eco, n):
    if n.startswith("@") and "/" in n:
        return f"{eco}:{n.split('/')[0]}"
    t = re.split(r"[-_.]", n)[0]
    return f"{eco}:pfx:{t.lower()}" if len(t) >= 3 else None


FL = [("f_hook", "설치 훅"), ("f_net", "네트워크 호출"), ("f_exec", "코드 실행·프로세스"), ("f_bin", "바이너리 포함"), ("f_code0", "코드 파일 0개"),
      ("f_le5", "파일 5개 이하"), ("f_near", "이름이 인기 패키지와 가까움")]
CATS = ["플랫폼 바이너리", "버전 0.0.0-*", "같은 범위·접두어 묶음", "그 밖의 것"]


def composition(it):
    F = it.features.map(json.loads)
    g = lambda k: F.map(lambda d: d.get(k))
    num = lambda k: pd.to_numeric(g(k), errors="coerce").fillna(0)
    base = it.name.map(lambda n: n.split("/", 1)[1] if n.startswith("@") and "/" in n else n)
    it = it.assign(plat=base.map(lambda b: bool(PLAT.search(b))), v000=it.version.str.startswith("0.0.0-"))
    it["gk"] = [gkey(e, n) for e, n in zip(it.eco, it.name)]
    gc = Counter(k for k in it.gk if k)
    it["grouped"] = it.gk.map(lambda k: bool(k) and gc[k] >= 2)
    it["cat"] = [("플랫폼 바이너리" if p else "버전 0.0.0-*" if v else "같은 범위·접두어 묶음" if gr else "그 밖의 것")
                 for p, v, gr in zip(it.plat, it.v000, it.grouped)]
    it["f_hook"] = g("static_install_hook").map(lambda v: bool(v) and v not in (0, False))
    it["f_net"] = num("static_network_api_count") > 0
    it["f_exec"] = (num("static_exec_eval_count") > 0) | (num("static_subprocess_count") > 0)
    it["f_bin"] = g("static_has_binary").map(lambda v: bool(v))
    it["f_code0"] = num("static_code_file_count") == 0
    it["f_le5"] = num("static_file_count") <= 5
    lev, nlev, kb = num("name_min_levenshtein"), num("name_norm_levenshtein"), g("name_keyboard_typo").map(bool)
    it["f_near"] = ((lev <= 2) & (nlev <= 0.25)) | kb
    return it, gc


SURGE_OLD = "유입 급증(옛 규칙: 멈춤 기록을 남기고 사람이 다시 켤 때까지 멈춤)"
PAUSE_LABEL = {"2026-11-25": "단계적 시작(시험 가동·승인 대기)", "2026-11-26 00:0": "결함: 대기열이 잠깐 비자 실행기가 끝남(고침)",
               "2026-11-26 20:2": "K3 재현 실험(정상 표본 192건)", "2026-11-27 01:": "K5 측정(작업자 1)", "2026-11-27 04:": "K5 측정(작업자 2·4)",
               "2026-11-27 07:2": SURGE_OLD,
               "2026-11-27 15:4": "결정 2(유입 급증 대기 규칙) 적용으로 실행기 다시 띄움",
               "2026-11-28 06:2": "디스크 여유 부족(시간 초과 뒤 남은 컨테이너 기록)",
               "2026-11-29 09:1": "결정 1~4 적용 뒤 다시 켬"}


def runner_down(qstart, until):
    """본 가동 실행기(--watch)가 돌지 않던 구간 [(시작, 끝, 사유)]. dynamic_runner.log 의 watch start/end 로 만든다.
    대기열이 생긴 뒤 첫 상시 실행 전까지도 멈춘 구간으로 본다(11-25 의 20건 단위 시험 실행은 돈 것으로 보지 않는다)."""
    ev = []
    for line in open(f"{D}/logs/dynamic_runner.log", encoding="utf-8", errors="replace"):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) INFO watch (start|end)(.*)", line)
        if m:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).timestamp()
            cont = "limit=None" in m.group(3) or m.group(2) == "end"
            ev.append((ts, m.group(2), cont, m.group(3)))
    out, down_since = [], qstart
    for ts, kind, cont, rest in ev:
        if kind == "start" and "limit=None" in rest:
            if down_since is not None and ts > down_since:
                out.append((down_since, ts))
            down_since = None
        elif kind == "end" and down_since is None:
            down_since = ts
    if down_since is not None and down_since < until:      # 2026-12-03: 기간 끝 뒤에 멈춘 것은 넣지 않는다(전에는 길이가 음수인 줄이 생겼다)
        out.append((down_since, until))
    lab = []
    for s_, e_ in out:
        k = datetime.fromtimestamp(s_, KST).strftime("%Y-%m-%d %H:%M")
        lab.append((s_, e_, next((v for p_, v in PAUSE_LABEL.items() if k.startswith(p_)), "멈춤")))
    return lab


def surge_holds(until):
    """'유입 급증으로 대기' 구간 [(시작, 끝, 최대 지연, 메모)] — 2026-11-27 결정 2 뒤의 대기(로그의 '유입 급증으로 대기 시작/끝')"""
    out, cur = [], None
    for line in open(f"{D}/logs/dynamic_runner.log", encoding="utf-8", errors="replace"):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) INFO 유입 급증으로 대기 (시작|끝)(.*)", line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).timestamp()
        if m.group(2) == "시작" and cur is None:
            mm = re.search(r"중앙값 (\d+)초", m.group(3)); cur = (ts, float(mm.group(1)) if mm else None)
        elif m.group(2) == "끝" and cur is not None:
            mm = re.search(r"최대 지연 (\d+)초", m.group(3))
            out.append((cur[0], ts, float(mm.group(1)) if mm else cur[1], "자동으로 다시 받음"))
            cur = None
    if cur is not None:
        out.append((cur[0], until, cur[1], "아직 대기 중"))
    return out


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (c - m) / d, (c + m) / d


def code_host_binary(result_file, install_hook):
    """s2_report.py 와 같은 어림: 설치 훅이 있고 설치 단계에서 코드 호스팅 주소에 접속(원래 샌드박스 결과에서, 거르기 전)."""
    import sys as _s
    if "/srv/review/draft" not in _s.path:
        _s.path.insert(0, "/srv/review/draft")
    import s2_report
    return s2_report.code_host_binary(result_file, install_hook)


def final_extras(R, a, t0, t1, gen, it, qq, s2, al, cons, s2map, st, rv, DOWN, SURGE):
    import sys as _s
    _s.path.insert(0, "/srv/review/draft")
    import behavior
    feats = {}

    def hook(item_id):
        if item_id not in feats:
            r = st.execute("SELECT features, first_name FROM items WHERE id=?", (int(item_id),)).fetchone()
            f_ = json.loads(r[0]) if r and r[0] else {}
            feats[item_id] = (bool(f_.get("static_install_hook")), bool(r[1]) if r else False)
        return feats[item_id]
    rfile = dict(zip(qq.qid, qq.result_file))
    # ---- 1. 평가 표본 ----
    R.append("\n## 최종 1. 평가 표본(2차 경보 무작위 100건)의 판정 결과\n")
    ev = rv.execute("SELECT id, eco, s2_qid, eval_rank FROM alerts WHERE eval_rank IS NOT NULL ORDER BY eval_rank").fetchall()
    if not ev:
        R.append("표본을 아직 뽑지 않았다.")
    else:
        sj = "/srv/detect/reports/paper/eval_sample/sample.json"
        meta = json.load(open(sj, encoding="utf-8")) if os.path.exists(sj) else {}
        R.append(f"시드 {meta.get('seed')}, 뽑은 시각 {meta.get('drawn_at')}, 모집단 {meta.get('population', {}).get('alerts')}건(묶음 {meta.get('population', {}).get('groups')}개). "
                 "판정은 검토자별 최신 판정이 모두 같을 때 확정, 근거 20자 미만으로만 뒷받침된 판정은 집계에서 뺀다. 판단불가(불명)는 따로 센다. AI 정상 처리는 사람 판정이 아니므로 넣지 않는다.\n")
        rows_ = []
        for lab, sub in (("표본 전체 (0.2% 통과)", ev), ("그중 0.1% 통과", [r for r in ev if bool(s2map.pass_fpr01.get(r[2], 0))])):
            c_ = Counter()
            for r in sub:
                v = cons.get(r[0])
                if not v:
                    c_["미판정: 판정 전"] += 1; continue
                if v[0] == "의견 다름":
                    c_["미판정: 의견 다름"] += 1; continue
                sup = v[1][v[1].verdict == v[0]]
                if len(sup) and all(len((x or "").strip()) < 20 for x in sup.reason):
                    c_["미판정: 근거 20자 미만"] += 1; continue
                c_[{"불명": "판단불가"}.get(v[0], v[0])] += 1
            m_, b_ = c_["악성"], c_["정상"]
            lo, hi = wilson(m_, m_ + b_)
            rows_.append({"집합": lab, "n": len(sub), "악성": m_, "정상": b_, "판단불가": c_["판단불가"],
                          "미판정(판정 전/의견 다름/근거 미달)": f"{c_['미판정: 판정 전']}/{c_['미판정: 의견 다름']}/{c_['미판정: 근거 20자 미만']}",
                          "정밀도": pct(m_, m_ + b_, 1), "95% 신뢰구간(Wilson)": f"{100 * lo:.1f}% ~ {100 * hi:.1f}%" if lo is not None else "-"})
        R.append(md_table(pd.DataFrame(rows_)))
        ben = [r for r in ev if (cons.get(r[0]) or (None,))[0] == "정상"]
        nrel = 0
        for r in ben:
            itm = s2map.item_id.get(r[2])
            hk = hook(itm)[0] if itm == itm and itm is not None else False
            nrel += bool(code_host_binary(rfile.get(r[2]), hk))
        R.append(f"\n표본의 정상 판정 유형: 설치 때 코드 호스팅 릴리스에서 받음 {nrel}건, 그 밖 {len(ben) - nrel}건 (정상 {len(ben)}건). "
                 "'코드 호스팅 릴리스에서 받음' = 설치 훅이 있고 설치 단계에서 github.com·objects/release-assets.githubusercontent.com·codeload.github.com 등 코드 호스팅 주소에 접속(원래 샌드박스 결과 기준, s2_report 와 같은 어림).")
    # ---- 2. 1차 채점 실패 사유 ----
    R.append("\n## 최종 2. 1차 채점 실패의 사유별·생태계별 건수\n")
    fl = pd.read_sql("SELECT eco, fail_reason FROM items WHERE status='failed' AND discovered_at >= ? AND discovered_at < ?", st, params=(t0, t1))

    def fcat(r):
        r = r or ""
        if r.startswith("size_cap"):
            return "크기 상한 초과(50 MiB)" if "content-length" in r or "reported size" in r else "크기 상한 초과(그 밖)"
        if r.startswith("http_"):
            return "내려받기 실패(HTTP 오류)"
        if r.startswith("url_not_allowed"):
            return "허용 안 된 주소"
        if r.startswith("extract"):
            return "특징 추출 실패"
        if r.startswith("name_features"):
            return "이름 특징 실패"
        if "sha" in r or "digest" in r:
            return "해시 불일치"
        return "그 밖"
    fl["cat"] = fl.fail_reason.map(fcat)
    tb = fl.pivot_table(index="cat", columns="eco", values="fail_reason", aggfunc="count", fill_value=0)
    for e in ECOS:
        if e not in tb.columns:
            tb[e] = 0
    tb = tb[ECOS].rename(columns=ECO_TXT); tb["전체"] = tb.sum(axis=1)
    R.append(md_table(tb.reset_index().rename(columns={"cat": "사유"})))
    R.append(f"합계 {len(fl):,}건 / 유입 {len(it):,}건 ({pct(len(fl), len(it), 2)}). 크기 상한은 압축 파일 50 MiB (content-length 또는 레지스트리가 알린 크기로 판단, 받지 않음).")
    # ---- 3. 단 a~d × 코드 호스팅 릴리스 ----
    R.append("\n## 최종 3. 2차 채점 건: 초안 순서 단 × '코드 호스팅 릴리스에서 받음'\n")
    common = set(json.load(open("/srv/review/data/s2/common_hosting.json", encoding="utf-8"))["domains"])
    base = json.load(open("/srv/review/data/s2/behavior_baseline.json", encoding="utf-8"))
    sc = s2[(s2.scored_at >= t0) & (s2.scored_at < t1) & s2.combined.notna() & (s2.dyn_missing.fillna(0) == 0)]
    trow = []
    nm_ = dict(st.execute("SELECT id, name FROM items WHERE id IN (%s)" % ",".join(str(int(x)) for x in sc.item_id.dropna().unique())).fetchall()) if len(sc) else {}
    ver_ = dict(st.execute("SELECT id, version FROM items WHERE id IN (%s)" % ",".join(str(int(x)) for x in sc.item_id.dropna().unique())).fetchall()) if len(sc) else {}
    for r in sc.itertuples():
        rf_ = rfile.get(r.qid)
        hk, fn = hook(r.item_id)
        why = False
        if rf_ and os.path.exists(rf_):
            try:
                beh = behavior.summarize(rf_, r.eco, nm_.get(int(r.item_id), ""), ver_.get(int(r.item_id), ""), base)
            except Exception:
                beh = None
            for ph, x in (beh or {}).get("phases", {}).items():
                if not x.get("status"):
                    continue
                if any(d not in common for d in x.get("domains") or []) or \
                   any(ad.get("metadata") or not (ad.get("hostnames") or []) or not all(h in common for h in ad.get("hostnames") or []) for ad in x.get("addresses") or []) or \
                   any("읽기" in (f.get("ops") or []) and not f.get("note") for f in x.get("sensitive_files") or []):
                    why = True
        tier = ("a" if fn else "b") if why else ("c" if r.verdict == "최우선" else "d" if r.verdict == "제보 후보" else "그 밖(0.2% 못 넘음)")
        trow.append({"tier": tier, "behav": why, "rel": bool(code_host_binary(rf_, hk)), "p02": bool(r.pass_fpr02), "p01": bool(r.pass_fpr01)})
    T_ = pd.DataFrame(trow)
    if len(T_):
        rows_ = []
        T_["grp"] = T_.tier.map(lambda x: x if x in ("a", "b") else "행동 없음(c·d·그 밖)")
        for g_ in ("a", "b", "행동 없음(c·d·그 밖)"):
            for rl in (True, False):
                sub = T_[(T_.grp == g_) & (T_.rel == rl)]
                if len(sub):
                    rows_.append({"단": g_, "코드 호스팅 릴리스에서 받음": "예" if rl else "아니오", "2차 채점": len(sub),
                                  "0.2% 넘음": f"{int(sub.p02.sum())} ({pct(int(sub.p02.sum()), len(sub), 1)})", "0.1% 넘음": f"{int(sub.p01.sum())} ({pct(int(sub.p01.sum()), len(sub), 1)})"})
        R.append(md_table(pd.DataFrame(rows_)))
        cd = T_[T_.p02].tier.value_counts().to_dict()
        R.append(f"0.2% 를 넘은 건의 단(사이트 정의): a {cd.get('a', 0)}, b {cd.get('b', 0)}, c {cd.get('c', 0)}, d {cd.get('d', 0)}. "
                 "a = 처음 등록된 이름 + 흔한 호스팅 13곳 밖 접속·메타데이터 주소·민감 경로 읽기, b = 그 행동이 있으나 처음 등록된 이름 아님, c·d = 그 행동이 없는 최우선·제보 후보. "
                 "0.2% 를 못 넘은 건에는 c·d 가 정의되지 않아 '행동 없음' 으로 묶었다. 행동 판단은 사이트와 같은 행동 요약(정상 패키지에서 흔한 것은 거른 것)으로 기간 안 채점 건 전부를 다시 계산했다.")
    # ---- 4. 시간 초과 ----
    R.append("\n## 최종 4. 시간 초과(330초) 비율 — 본 가동과 정상 패키지 재실행\n")
    qr4 = qq[(qq.run_ended_at >= t0) & (qq.run_ended_at < t1) & qq.run_started_at.notna() & ~qq.run_status.isin(NOT_RUN)]
    rows_ = []
    for e in ECOS + ["all"]:
        s_ = qr4 if e == "all" else qr4[qr4.eco == e]
        rows_.append({"생태계": ECO_TXT[e], "본 가동 실행": len(s_), "시간 초과": int((s_.run_status == "timeout").sum()), "비율": pct(int((s_.run_status == "timeout").sum()), len(s_), 2)})
    R.append(md_table(pd.DataFrame(rows_)))
    k3 = [json.loads(l) for l in open("/srv/detect/data/repro3/dyn/run.jsonl", encoding="utf-8")] if os.path.exists("/srv/detect/data/repro3/dyn/run.jsonl") else []
    k3to = Counter(r["eco"] for r in k3 if r["status"] == "timeout")
    R.append(f"정상 패키지 재실행: 11-25 재현 검증 1 198건 중 0건(0.0%), K3(처음 보는 정상) 192건 중 {sum(k3to.values())}건({pct(sum(k3to.values()), len(k3), 1)}; "
             + ", ".join(f"{ECO_TXT[e]} {k3to[e]}" for e in ECOS if k3to[e]) + "). 본 가동의 시간 초과는 모두 1차 경보(정적 점수 상위)라 정상 표본보다 무거운 설치가 많다.")
    # ---- 5. 날짜별 깔때기·하루 대기열 ----
    R.append("\n## 최종 5. 날짜별 깔때기와 하루 대기열 건수\n")
    front = qq[qq.in_coh & (qq.source == "front")]
    dmap = dict(zip(it.id, it.day))
    s2c = s2[s2.qid.isin(front.qid)].copy()
    s2c["day"] = s2c.item_id.map(dmap)
    frontd = front.assign(day=front.item_id.map(dmap))
    alc = al[al.s2_qid.isin(s2c.qid)].copy()
    alc["day"] = alc.s2_qid.map(dict(zip(s2c.qid, s2c.day)))
    rows_ = []
    days_ = sorted(it.day.unique())
    for d_ in days_:
        I = it[it.day == d_]; F = frontd[frontd.day == d_]; S = s2c[(s2c.day == d_) & s2c.combined.notna() & (s2c.dyn_missing.fillna(0) == 0)]; A = alc[alc.day == d_]
        hv = [cons.get(x, (None,))[0] for x in A.id]
        rows_.append({"날짜(발견)": d_, "유입": len(I), "채점 완료": int(I.done.sum()), "1차 경보": int(I.t1.sum()), "경보율(채점 대비)": pct(int(I.t1.sum()), int(I.done.sum()), 2),
                      "동적 대기열": len(F), "동적 분석 완료": int((F.run_status == "ok").sum()),
                      "2차 채점": len(S), "0.2% 통과": int(S.pass_fpr02.sum()), "0.1% 통과": int(S.pass_fpr01.sum()), "사이트 등록": len(A),
                      "사람 판정(악성/정상/불명)": f"{hv.count('악성')}/{hv.count('정상')}/{hv.count('불명')}", "아직 대기": int(F.status.isin(["queued", "running"]).sum())})
    R.append(md_table(pd.DataFrame(rows_)))
    qlog = f"{D}/logs/dynamic_queue.log"
    qev = []
    if os.path.exists(qlog):
        for line in open(qlog, encoding="utf-8", errors="replace"):
            m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\S* (?:INFO )?watch (start|end)", line)
            if m:
                qev.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).timestamp(), m.group(2)))
    qstart = qq.enqueued_at.min()
    up, cur_ = [], None
    for ts, k_ in qev:
        if k_ == "start" and cur_ is None:
            cur_ = ts
        elif k_ == "end" and cur_ is not None:
            up.append((cur_, ts)); cur_ = None
    if cur_ is not None:
        up.append((cur_, min(gen, t1)))
    if not up:
        up = [(qstart, min(gen, t1))]
    rows_ = []
    for d_ in days_:
        ds = datetime.strptime(d_, "%Y-%m-%d").replace(tzinfo=KST).timestamp(); de = min(ds + 86400, min(gen, t1))
        open_h = sum(max(0.0, min(e_, de) - max(s_, ds)) for s_, e_ in up) / 3600
        down_h = (sum(max(0.0, min(e_, de) - max(s_, ds)) for s_, e_, _ in DOWN) + sum(max(0.0, min(e_, de) - max(s_, ds)) for s_, e_, _, _ in SURGE)) / 3600
        enq = int(((qq.source == "front") & (qq.enqueued_at >= ds) & (qq.enqueued_at < de)).sum())
        run_h = max(0.0, open_h - down_h)
        rows_.append({"날짜": d_, "대기열 열린 시간": f"{open_h:.1f}", "그날 들어온 건": enq, "24시간 환산(열린 시간 기준)": round(enq * 24 / open_h) if open_h else "-",
                      "실행기가 받은 시간": f"{run_h:.1f}", "그날 분석한 건": int(((qq.run_ended_at >= ds) & (qq.run_ended_at < de)).sum())})
    R.append("\n하루 대기열 건수 (대기열에 들어온 시각 기준, 앞순위 규칙)\n")
    R.append(md_table(pd.DataFrame(rows_)))
    R.append("'대기열 열린 시간' = 대기열 감시(dynamic_queue.py --watch)가 돈 시간(로그의 watch start/end, 없으면 첫 대기열 시각부터 끝까지), "
             "'실행기가 받은 시간' = 그중 실행기가 멈추거나(결함·실험) 유입 급증으로 대기하지 않은 시간.")
    # ---- 6. 사람이 제보한 건 ----
    R.append("\n## 최종 6. 사람이 제보한 건 (이름은 넣지 않음)\n")
    sent = rv.execute("SELECT a.eco, l.sent_at, l.created_at, l.channel, a.registry_status, a.registry_detail, a.registry_checked_at, a.status FROM report_log l "
                      "JOIN alerts a ON a.id=l.alert_id WHERE l.kind='sent' ORDER BY l.id").fetchall()
    rows_ = [{"생태계": ECO_TXT.get(x[0], x[0]), "제보일": (x[1] or "")[:16] or datetime.fromtimestamp(x[2], KST).strftime("%Y-%m-%d %H:%M"),
              "기록한 때": datetime.fromtimestamp(x[2], KST).strftime("%m-%d %H:%M"), "창구": (x[3] or "")[:30],
              "레지스트리": x[4] or "확인 전", "확인 시각": datetime.fromtimestamp(x[6], KST).strftime("%m-%d %H:%M") if x[6] else "-", "지금 상태": x[7]} for x in sent]
    R.append(md_table(pd.DataFrame(rows_)) if rows_ else "(없음)")
    R.append(f"제보 {len(rows_)}건. 레지스트리 확인은 사이트의 자동 확인(제보 준비·내려감 30분마다, 그 밖 6시간마다) 결과다. 제보함·회신 건도 6시간마다 다시 본다(2026-11-29부터).")
    qd_ = ro(f"{D}/data/dynamic_queue.sqlite")
    # ---- 7. 1차 단계 단계별 처리 시간·처리량·자원 ----
    R.append("\n## 최종 7. 1차 단계: 건당 처리 시간(단계별)·시간당 처리량·자원\n")
    dn = it[it.done]
    rows_ = []
    for e in ECOS + ["all"]:
        s_ = dn if e == "all" else dn[dn.eco == e]
        r_ = {"생태계": ECO_TXT[e], "건수": len(s_)}
        for col, lab in (("t_download", "내려받기"), ("t_extract", "특징 추출"), ("t_name_score", "채점(이름 특징+모델)")):
            v = s_[col].dropna()
            r_[f"{lab} p50/p95/p99(초)"] = f"{v.quantile(.5):.2f} / {v.quantile(.95):.2f} / {v.quantile(.99):.2f}" if len(v) else "-"
        rows_.append(r_)
    R.append(md_table(pd.DataFrame(rows_)))
    hh = (dn.done_at // 3600).astype(int)
    byh = hh.value_counts()
    mh = int(byh.idxmax()) if len(byh) else None
    R.append(f"\n시간당 1차 채점 끝 건수 최대: {int(byh.max()):,}건 ({datetime.fromtimestamp(mh * 3600, KST).strftime('%m-%d %H시')})" if mh is not None else "\n시간당 처리량: 자료 없음")
    for e in ECOS:
        be = (dn[dn.eco == e].done_at // 3600).astype(int).value_counts()
        if len(be):
            R.append(f"- {ECO_TXT[e]}: 최대 {int(be.max()):,}건/시간, 중앙 {int(be.median()):,}건/시간")
    try:
        rs = pd.read_csv(f"{D}/logs/resources.csv")
        rs["ts"] = pd.to_datetime(rs.ts).dt.tz_localize("Asia/Seoul")
        rs = rs[(rs.ts >= pd.Timestamp(t0, unit="s", tz="UTC")) & (rs.ts < pd.Timestamp(t1, unit="s", tz="UTC"))]
        memp = rs.mem_used_mb / rs.mem_total_mb * 100
        R.append(f"\nCPU 사용률(서버 전체, 8 vCPU) 평균 {rs.cpu_busy_pct.mean():.1f}%, 최대 {rs.cpu_busy_pct.max():.1f}% · 메모리 사용률 평균 {memp.mean():.1f}%, 최대 {memp.max():.1f}% "
                 f"(1분 간격 {len(rs):,}개 표본, 동적 분석 포함). 1차 단계만 따로 재지는 않았다 — 수집기 RSS 는 K2.6 표.")
    except Exception as ex:
        R.append(f"자원 기록 읽기 실패: {type(ex).__name__}")
    # ---- 8. 경보율: 3일 누적·7일 누적 ----
    R.append("\n## 최종 8. 1차 경보율 — 분모는 채점 완료 (3일 누적·기간 누적)\n")
    t3 = datetime(2026, 11, 28, tzinfo=KST).timestamp()
    rows_ = []
    for lab, sub in (("3일 누적 (11-25~11-27)", it[it.discovered_at < t3]), (f"기간 누적 ({a.start[5:]}~{a.end[5:]})", it)):
        for e in ECOS + ["all"]:
            s_ = sub if e == "all" else sub[sub.eco == e]
            rows_.append({"구간": lab if e == "npm" else "", "생태계": ECO_TXT[e], "유입": len(s_), "채점 완료": int(s_.done.sum()), "1차 경보": int(s_.t1.sum()),
                          "경보율(경보/채점 완료)": pct(int(s_.t1.sum()), int(s_.done.sum()), 2)})
    R.append(md_table(pd.DataFrame(rows_)))
    R.append("이 보고서의 모든 경보율은 채점 완료를 분모로 한다(유입 대비가 아님). 채점 실패는 최종 2 의 사유 표.")
    # ---- 9. 깔때기 단계마다 빠진 사유 ----
    R.append("\n## 최종 9. 깔때기 단계마다 빠진 건의 사유 (발견 시각 코호트)\n")
    dec = dict(qd_.execute("SELECT item_id, reason FROM decisions").fetchall())
    qall = qq[qq.in_coh]
    frontq = qall[qall.source == "front"]
    s2f = s2[s2.qid.isin(frontq.qid)]
    alf = al[al.s2_qid.isin(s2f.qid)]
    gone_st = ("내려감(제보 불필요)",)
    rows_ = []
    def add(step, why, f):
        r_ = {"단계": step, "빠진 사유": why}
        for e in ECOS + ["all"]:
            r_[ECO_TXT[e]] = f(e)
        rows_.append(r_)
    E = lambda df, e: df if e == "all" else df[df.eco == e]
    fl2 = fl
    for c_ in sorted(fl2.cat.unique()):
        add("유입 → 채점 완료", c_, lambda e, c_=c_: int((E(fl2, e).cat == c_).sum()))
    add("유입 → 채점 완료", "처리 중·대기", lambda e: int((~E(it, e).status.isin(["done", "failed"])).sum()))
    add("채점 완료 → 1차 경보", "1차 기준(생태계별 1순위) 아래", lambda e: int((E(it, e).done & ~E(it, e).t1).sum()))
    t1i = it[it.t1].copy()
    t1i["why"] = t1i.id.map(lambda i: dec.get(i))
    t1i = t1i[~t1i.id.isin(frontq.item_id)]
    def dcat(r):
        if r is None:
            return "판단 기록 없음(대기열 시작 전 발견 등)"
        if r.startswith("a 불충족"):
            return "a 행동 신호 없음(설치 훅·네트워크·실행 없음)"
        if r.startswith("b 불충족"):
            return "b 내용 없는 패키지(코드0·파일≤5·0.0.0-*·플랫폼)"
        if "같은 묶음" in r:
            return "c 그날 같은 범위·접두어 묶음이 이미 들어감"
        if "같은 이름" in r:
            return "c 그날 같은 이름이 이미 들어감"
        return "그 밖"
    t1i["cat"] = t1i.why.map(dcat)
    for c_ in sorted(t1i.cat.unique()):
        add("1차 경보 → 동적 대기열", c_, lambda e, c_=c_: int((E(t1i, e).cat == c_).sum()))
    RSN = {"timeout": "시간 초과(330초)", "parse_error": "결과 읽기 실패", "result_too_large": "결과가 너무 큼(64 MiB)", "crash": "실행 실패", "infra_error": "실행 환경 오류",
           "expired_48h": "48시간 지나 뺌", "missing_original": "원본 없음", "sha_mismatch": "해시 불일치"}
    fq_ = frontq.copy(); fq_["cat"] = [("대기·실행 중" if s_ in ("queued", "running") else RSN.get(r_, r_ or "그 밖")) for s_, r_ in zip(fq_.status, fq_.run_status)]
    for c_ in sorted(fq_[fq_.run_status != "ok"].cat.unique()):
        add("동적 대기열 → 동적 분석 완료", c_, lambda e, c_=c_: int(((E(fq_, e).cat == c_) & (E(fq_, e).run_status != "ok")).sum()))
    okq = set(frontq[frontq.run_status == "ok"].qid)
    s2ok = s2f[s2f.qid.isin(okq)]
    add("동적 분석 완료 → 2차 채점", "아직 2차 채점 전", lambda e: int(len(E(frontq[frontq.qid.isin(okq)], e)) - len(E(s2ok, e))))
    for stt in sorted(s2ok[s2ok.combined.isna()].status.dropna().unique()):
        add("동적 분석 완료 → 2차 채점", {"tok_failed": "토큰화 실패", "cat_missing": "범주 결측", "static_failed": "정적 추출 실패"}.get(stt, stt),
            lambda e, stt=stt: int(((E(s2ok, e).status == stt) & E(s2ok, e).combined.isna()).sum()))
    add("동적 분석 완료 → 2차 채점", "동적 결과 없음 표시(dyn_is_missing)", lambda e: int((E(s2ok, e).dyn_missing.fillna(0) == 1).sum()))
    scd = s2ok[s2ok.combined.notna() & (s2ok.dyn_missing.fillna(0) == 0)]
    add("2차 채점 → 0.2% 통과", "결합 점수 0.944 아래", lambda e: int((~E(scd, e).pass_fpr02.astype(bool)).sum()))
    add("0.2% 통과 → 0.1% 통과", "0.944 이상 0.9755 아래(제보 후보)", lambda e: int((E(scd, e).pass_fpr02.astype(bool) & ~E(scd, e).pass_fpr01.astype(bool)).sum()))
    add("0.2% 통과 → 사이트 등록", "같은 패키지가 두 번 채점됨(한 행)", lambda e: int(E(scd, e).pass_fpr02.astype(bool).sum()) - len(E(alf, e)))
    hvf = alf.assign(hv=alf.id.map(lambda x: cons.get(x, (None,))[0]))
    add("사이트 등록 → 사람 판정 확정", "판정 전", lambda e: int((E(hvf, e).hv.isna() & (E(hvf, e).status != "판정")).sum()))
    add("사이트 등록 → 사람 판정 확정", "AI 정상 처리(사람 판정 아님)", lambda e: int((E(hvf, e).hv.isna() & (E(hvf, e).status == "판정")).sum()))
    add("사이트 등록 → 사람 판정 확정", "의견 다름", lambda e: int((E(hvf, e).hv == "의견 다름").sum()))
    mal = hvf[hvf.hv == "악성"]
    add("사람 판정(악성) → 사람이 제보", "레지스트리에서 이미 내려감(제보 불필요)", lambda e: int(E(mal, e).status.isin(gone_st).sum()))
    add("사람 판정(악성) → 사람이 제보", "제보 준비(아직 안 보냄)", lambda e: int((E(mal, e).status == "제보 준비").sum()))
    R.append(md_table(pd.DataFrame(rows_)))
    R.append("'1차 경보 → 동적 대기열' 은 대기열 판단 기록(decisions)의 사유. 뒷순위 표본으로 들어간 건은 앞순위가 아니라서 여기서는 빠진 것으로 센다. 사람 판정의 정상·불명은 제보 대상이 아니라 사유에 넣지 않았다.")
    # ---- 10. 실행 시간: 깔때기 코호트 / 그 밖 ----
    R.append("\n## 최종 10. 샌드박스 실행 시간 — 깔때기 코호트에 든 건 / 그 밖\n")
    qr10 = qq[(qq.run_ended_at >= t0) & (qq.run_ended_at < t1) & qq.run_started_at.notna() & ~qq.run_status.isin(NOT_RUN)].copy()
    qr10["dur"] = qr10.run_ended_at - qr10.run_started_at
    qr10["grp"] = ["깔때기 코호트(기간 안 발견·앞순위)" if c and s_ == "front" else ("뒷순위 표본" if s_ == "back_sample" else "그 밖(기간 전 발견 등)")
                   for c, s_ in zip(qr10.in_coh, qr10.source)]
    rows_ = []
    for g_ in ("깔때기 코호트(기간 안 발견·앞순위)", "뒷순위 표본", "그 밖(기간 전 발견 등)"):
        for e in ECOS + ["all"]:
            s_ = qr10[qr10.grp == g_]
            s_ = s_ if e == "all" else s_[s_.eco == e]
            if not len(s_):
                continue
            ok_ = s_[s_.run_status == "ok"].dur
            first = not rows_ or rows_[-1].get("_g") != g_
            rows_.append({"_g": g_, "대상": g_ if first else "", "생태계": ECO_TXT[e], "실행": len(s_),
                          "완료": len(ok_), "p50(초)": ok_.quantile(.5) if len(ok_) else None, "p95": ok_.quantile(.95) if len(ok_) else None,
                          "p99": ok_.quantile(.99) if len(ok_) else None, "최대": ok_.max() if len(ok_) else None,
                          "시간 초과": int((s_.run_status == "timeout").sum()), "결과 읽기 실패": int((s_.run_status == "parse_error").sum())})
    R.append(md_table(pd.DataFrame(rows_).drop(columns=["_g"]), ".1f"))
    R.append("시간은 완료(ok) 건만. 뒷순위 표본은 11-25 에만 들어갔다(그 뒤 승인 12 취소). K2.1 은 둘을 합친 값이다.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="이날 24:00 KST 까지")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=KST).timestamp()
    t1 = (datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=KST) + timedelta(days=1)).timestamp()
    os.makedirs(a.out, exist_ok=True)
    gen = time.time()
    st, qd, s2d, rv = ro(f"{D}/data/state.sqlite"), ro(f"{D}/data/dynamic_queue.sqlite"), ro(f"{D}/data/stage6.sqlite"), ro(REVIEW_DB)
    days = [(datetime.fromtimestamp(t0, KST) + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(int(round((t1 - t0) / 86400)))]
    R = []   # 보고 줄
    J = {"period": [a.start, a.end], "generated": datetime.fromtimestamp(gen, KST).strftime("%Y-%m-%d %H:%M:%S"),
         "data_until": datetime.fromtimestamp(min(gen, t1), KST).strftime("%Y-%m-%d %H:%M")}
    R.append(f"# 운영 집계 K1·K2 — {a.start} 00:00 ~ {a.end} 24:00 KST")
    R.append(f"- 만든 시각 {J['generated']} KST, 자료는 {J['data_until']} 까지" + (" (기간이 아직 끝나지 않음)" if gen < t1 else ""))
    R.append("- 패키지 이름·코드는 넣지 않았다. 건수·비율·시간만. 판정 기준·모델·추출기는 쓰지 않고 저장된 값만 읽었다.")
    R.append("- 기준: 유입·1차 경보·깔때기는 수집(발견) 시각이 기간 안인 패키지. 지연은 그 단계를 기간 안에 끝낸 건.\n")

    # ================= K1.0 가동 시간 =================
    R.append("## K1.0 가동 시간 (생태계별, 수집·동적 분석)\n")
    now_ = min(gen, t1); span = now_ - t0
    # 수집: run.py 실행 기록(시작·끝)과 피드 조회 로그(성공 줄·오류 줄)
    import glob
    runs_up, polls = [], {e: [] for e in ECOS}
    perr = {e: 0 for e in ECOS}
    for lp in sorted(glob.glob(f"{D}/logs/run_*.log")):
        st_, en_ = None, None
        for line in open(lp, encoding="utf-8", errors="replace"):
            m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ (\w+) (\S+) (.*)", line)
            if not m:
                continue
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).timestamp()
            st_ = ts if st_ is None else st_
            en_ = ts
            mm = re.match(r"(npm|pypi|gem) poll(:| error)", m.group(4))
            if mm and t0 <= ts < t1:
                if mm.group(2) == ":":
                    polls[mm.group(1)].append(ts)
                else:
                    perr[mm.group(1)] += 1
        if st_ is not None:
            runs_up.append((max(st_, t0), min(en_ if en_ < now_ - 300 else now_, now_)))
    col_up = sum(max(0, b_ - a_) for a_, b_ in runs_up if b_ > a_)
    urows = []
    for e in ECOS:
        ts = sorted(polls[e])
        gaps = np.diff([t0] + ts + [now_]) if ts else np.array([span])
        long_ = float(gaps[gaps > 600].sum())                     # 성공한 조회 사이가 10분 넘게 빈 시간
        urows.append({"생태계": ECO_TXT[e], "수집기 가동(시간)": col_up / 3600, "수집 가동률(%)": 100 * col_up / span,
                      "피드 조회 성공": len(ts), "조회 오류": perr[e], "조회 간격 중앙값(초)": float(np.median(np.diff(ts))) if len(ts) > 1 else None,
                      "조회 간격 최대(분)": float(gaps.max()) / 60, "10분 넘게 빈 시간(분)": long_ / 60})
    qs0 = pd.read_sql("SELECT min(enqueued_at) FROM queue", qd).iloc[0, 0]
    DOWN0 = runner_down(qs0 if qs0 else t0, now_)
    def clip(a_, b_, lo, hi):
        return max(0.0, min(b_, hi) - max(a_, lo))
    dyn_launch = qs0 if qs0 and qs0 > t0 else t0
    down_all = sum(clip(a_, b_, t0, now_) for a_, b_, _ in DOWN0) + clip(t0, dyn_launch, t0, now_)
    down_since = sum(clip(a_, b_, dyn_launch, now_) for a_, b_, _ in DOWN0)
    for r_ in urows:
        r_["동적 분석 가동(시간)"] = (span - down_all) / 3600
        r_["동적 가동률(기간 전체 %)"] = 100 * (span - down_all) / span
        r_["동적 가동률(대기열 시작 뒤 %)"] = 100 * ((now_ - dyn_launch) - down_since) / max(1, now_ - dyn_launch)
    R.append(f"기간 {span / 3600:.1f}시간(자료가 있는 데까지). 수집기 = pipeline/run.py 상시 실행(생태계 세 피드를 한 프로세스가 돈다), 가동 = 실행 기록의 시작~마지막 줄. "
             "피드 조회는 성공할 때마다 한 줄, 실패하면 경고 한 줄이 남는다. 동적 분석 = 실행기(--watch) 하나가 세 생태계를 함께 처리하므로 생태계별 값이 같다. "
             f"동적 대기열은 {datetime.fromtimestamp(dyn_launch, KST).strftime('%m-%d %H:%M')} 에 생겼다.\n")
    R.append(md_table(pd.DataFrame(urows), ".1f"))
    R.append("npm 조회 간격이 긴 것은 새 버전이 몰릴 때 한 번의 조회가 packument 를 여러 개 받느라 길어진 것이다(오류 0). 동적 분석이 멈춘 구간은 K2.4 표.\n")

    # ================= K1.1 유입과 1차 경보 =================
    it = pd.read_sql("SELECT id, eco, status, tier, discovered_at, done_at, published_at, t_queue_wait, t_download, t_extract, t_name_score, t_total "
                     "FROM items WHERE discovered_at >= ? AND discovered_at < ?", st, params=(t0, t1))
    dt = pd.to_datetime(it.discovered_at, unit="s", utc=True).dt.tz_convert("Asia/Seoul")
    it["day"], it["hour"], it["wd"] = dt.dt.strftime("%Y-%m-%d"), dt.dt.hour, dt.dt.weekday
    it["done"], it["t1"] = it.status.eq("done"), it.status.eq("done") & it.tier.eq(1)
    R.append("## K1.1 유입과 1차 경보\n")
    R.append("1차 경보 = Static-N 채점의 1순위(생태계별 기준). 비율 = 1차 경보 / 채점 완료.\n")
    rows = []
    for d in days:
        r = {"날짜": d, "요일": WD[datetime.strptime(d, "%Y-%m-%d").weekday()]}
        for e in ECOS + ["all"]:
            s = it[(it.day == d) & ((it.eco == e) if e != "all" else True)]
            r[f"{ECO_TXT[e]} 유입"], r[f"{ECO_TXT[e]} 채점"], r[f"{ECO_TXT[e]} 경보"] = len(s), int(s.done.sum()), int(s.t1.sum())
            r[f"{ECO_TXT[e]} 비율"] = pct(int(s.t1.sum()), int(s.done.sum()), 2)
        rows.append(r)
    daily = pd.DataFrame(rows)
    daily.to_csv(os.path.join(a.out, "k1_daily.csv"), index=False)
    R.append(md_table(daily[["날짜", "요일"] + [c for e in ECOS + ["all"] for c in (f"{ECO_TXT[e]} 채점", f"{ECO_TXT[e]} 경보", f"{ECO_TXT[e]} 비율")]]))
    full_days = [d for d in days if (datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=KST) + timedelta(days=1)).timestamp() <= min(gen, t1)]
    srows = []
    for e in ECOS + ["all"]:
        dd = daily[daily["날짜"].isin(full_days)]
        sc, al = dd[f"{ECO_TXT[e]} 채점"], dd[f"{ECO_TXT[e]} 경보"]
        rt = (al / sc.replace(0, np.nan) * 100)
        srows.append({"생태계": ECO_TXT[e], "하루 채점 평균": sc.mean(), "최소": sc.min(), "최대": sc.max(),
                      "하루 경보 평균": al.mean(), "경보 최소": al.min(), "경보 최대": al.max(),
                      "경보 비율 평균(%)": rt.mean(), "비율 최소(%)": rt.min(), "비율 최대(%)": rt.max()})
    R.append(f"\n하루 단위 평균·최소·최대 (다 지난 날만: {len(full_days)}일)\n")
    R.append(md_table(pd.DataFrame(srows), ".1f"))
    # 요일별·시간대별 비율
    wdr = it[it.done].groupby("wd").agg(채점=("done", "sum"), 경보=("t1", "sum")).reset_index()
    wdr["요일"] = wdr.wd.map(lambda x: WD[x]); wdr["비율(%)"] = wdr["경보"] / wdr["채점"] * 100
    wdr["해당 날 수"] = wdr.wd.map(lambda x: sum(1 for d in days if datetime.strptime(d, "%Y-%m-%d").weekday() == x))
    R.append("\n요일별 경보 비율 (7일이면 요일마다 하루씩이다)\n")
    R.append(md_table(wdr[["요일", "해당 날 수", "채점", "경보", "비율(%)"]], ".2f"))
    hr = it[it.done].groupby(["hour"]).agg(채점=("done", "sum"), 경보=("t1", "sum")).reset_index()
    hr["비율(%)"] = hr["경보"] / hr["채점"] * 100
    hre = it[it.done].pivot_table(index="hour", columns="eco", values="t1", aggfunc="mean") * 100
    for e in ECOS:
        hr[f"{ECO_TXT[e]} 비율(%)"] = hr.hour.map(hre[e]) if e in hre else np.nan
    hr.rename(columns={"hour": "시(KST)"}).to_csv(os.path.join(a.out, "k1_hourly_ratio.csv"), index=False)
    R.append("\n시간대별(발견 시각, 0~23시) 경보 비율\n")
    R.append(md_table(hr.rename(columns={"hour": "시(KST)"}), ".2f"))
    # 수집이 비었던 시간
    hcount = it.groupby(it.discovered_at.floordiv(3600)).size()
    allh = range(int(t0 // 3600), int(min(gen, t1) // 3600))
    empty = [h for h in allh if hcount.get(h, 0) == 0]
    R.append(f"\n수집 공백: 발견 0건인 시간 {len(empty)}개" + (f" ({', '.join(datetime.fromtimestamp(h * 3600, KST).strftime('%m-%d %H시') for h in empty[:20])})" if empty else ""))
    fail = it[it.status == "failed"]
    R.append(f"\n채점 실패(1차): {len(fail)}건 / 유입 {len(it)}건 ({pct(len(fail), len(it), 2)}), 처리 중·대기 {int((~it.status.isin(['done', 'failed'])).sum())}건\n")

    # ================= K1.2 1차 경보 구성 =================
    t1i = pd.read_sql("SELECT id, eco, name, version, features FROM items WHERE status='done' AND tier=1 AND discovered_at >= ? AND discovered_at < ?",
                      st, params=(t0, t1))
    comp, gc = composition(t1i)
    R.append("## K1.2 1차 경보 구성 (11-24 보고 [D] 와 같은 정의, 기간 전체)\n")
    R.append("- 종류(겹침 없이, 우선순위 플랫폼 → 0.0.0 → 묶음 → 그 밖): 플랫폼 바이너리 = 이름 끝에 OS·CPU 접미, 묶음 = 같은 @범위 또는 같은 접두어(3자 이상)가 "
             "기간 안 1차 경보에 2건 이상.\n- 특징: 설치 훅, 네트워크 API 1개 이상, 실행·eval 또는 subprocess 1개 이상, 바이너리 포함, 코드 파일 0개, 파일 5개 이하, "
             "이름 근접(최소 편집거리 ≤2 이고 정규화 ≤0.25, 또는 키보드 오타).\n")
    crow, frow, combo_rows = [], [], []
    for e in ECOS + ["all"]:
        s = comp if e == "all" else comp[comp.eco == e]
        n = len(s)
        if not n:
            continue
        r = {"생태계": ECO_TXT[e], "1차 경보": n, "이름 수": s.name.nunique()}
        for c in CATS:
            r[c] = f"{int((s.cat == c).sum())} ({pct(int((s.cat == c).sum()), n)})"
        r["(겹침 허용) 플랫폼"], r["(겹침 허용) 0.0.0-*"], r["(겹침 허용) 묶음"] = int(s.plat.sum()), int(s.v000.sum()), int(s.grouped.sum())
        ks = {k for k in s.gk if k and gc[k] >= 2}
        r["묶음 수"], r["가장 큰 묶음"] = len(ks), max([gc[k] for k in ks] or [0])
        crow.append(r)
        f = {"생태계": ECO_TXT[e], "1차 경보": n}
        for c, lab in FL:
            f[lab] = f"{int(s[c].sum())} ({pct(int(s[c].sum()), n)})"
        frow.append(f)
        combo = Counter(tuple(lab for c, lab in FL if r_[c]) for r_ in s[[c for c, _ in FL]].to_dict("records"))
        for k, v in combo.most_common(10):
            combo_rows.append({"생태계": ECO_TXT[e], "조합": "·".join(k) if k else "(해당 없음)", "건수": v, "비율": pct(v, n)})
    R.append("종류별\n"); R.append(md_table(pd.DataFrame(crow)))
    R.append("\n특징별 (겹침 허용)\n"); R.append(md_table(pd.DataFrame(frow)))
    R.append("\n특징 조합 상위 10 (생태계별)\n"); R.append(md_table(pd.DataFrame(combo_rows)))
    pd.DataFrame(combo_rows).to_csv(os.path.join(a.out, "k1_combo_top10.csv"), index=False)
    R.append("")

    # ================= K1.3 깔때기 =================
    qq = pd.read_sql("SELECT qid, item_id, eco, source, status, enqueued_at, run_started_at, run_ended_at, run_status, run_stats, kst_day, group_key, result_file "
                     "FROM queue", qd)
    coh = set(it.id)
    qq["in_coh"] = qq.item_id.isin(coh)
    s2 = pd.read_sql("SELECT qid, item_id, eco, status, dyn_missing, combiner, p_full, s_cnn5, combined, pass_fpr5, pass_fpr1, pass_fpr02, pass_fpr01, "
                     "verdict, scored_at, dyn_ended_at FROM stage2", s2d)
    al = pd.read_sql("SELECT id, eco, s2_qid, s2_label, status, final_verdict, behavior_json, discovered_at FROM alerts WHERE s2_qid IS NOT NULL", rv)
    vv = pd.read_sql("SELECT v.id, v.alert_id, v.user_id, v.verdict, v.reason, v.created_at FROM verdicts v JOIN users u ON u.id=v.user_id WHERE u.active=1 ORDER BY v.id", rv)
    sent = set(x for (x,) in rv.execute("SELECT DISTINCT alert_id FROM report_log WHERE kind='sent'"))
    latest = vv.groupby(["alert_id", "user_id"]).tail(1)
    cons = {}
    for aid_, grp in latest.groupby("alert_id"):
        vs = set(grp.verdict)
        cons[aid_] = (next(iter(vs)) if len(vs) == 1 else "의견 다름", grp)
    front = qq[qq.in_coh & (qq.source == "front")]
    s2c = s2[s2.qid.isin(front.qid)]
    scored = s2c[s2c.combined.notna() & (s2c.dyn_missing.fillna(0) == 0)]     # 동적 결과가 있는 2차 채점(판정 대상)
    alc = al[al.s2_qid.isin(s2c.qid)]
    R.append("## K1.3 깔때기 (발견 시각 기준 코호트)\n")
    R.append("단계: 유입 → 채점 완료 → 1차 경보(비율은 채점 완료 대비 — 보고 전체에서 경보율의 분모는 채점 완료) → 동적 대기열(앞순위 규칙) → 동적 분석 완료(결과 있음) → 2차 채점(동적 결과로 결합 점수를 낸 것) → 결합 기준 0.2% 통과(≥0.94404) → "
             "0.1% 통과(≥0.97551) → 사이트 등록 → 사람 판정 확정 → 사람이 제보. 비율은 앞 단계 대비. 단, 사이트 등록은 0.2% 통과 대비(사이트에는 0.2% 통과 전부를 올린다; "
             "같은 패키지가 두 번 채점된 것은 한 줄), ㄴ악성·정상·판단불가는 사람 판정 확정 대비, 사람 판정 확정은 사이트 등록 대비.\n")
    frows = []
    for e in ECOS + ["all"]:
        m = (lambda df, col="eco": df if e == "all" else df[df[col] == e])
        I, F, S, A = m(it), m(front), m(scored), m(alc)
        dyn_ok = F[F.run_status == "ok"]
        hv = [cons.get(x, (None,))[0] for x in A.id]
        steps = [("유입", len(I)), ("채점 완료", int(I.done.sum())), ("1차 경보", int(I.t1.sum())), ("동적 대기열(앞순위)", len(F)), ("동적 분석 완료", len(dyn_ok)),
                 ("2차 채점", len(S)), ("0.2% 통과", int(S.pass_fpr02.sum())), ("0.1% 통과", int(S.pass_fpr01.sum())), ("사이트 등록", len(A)),
                 ("사람 판정 확정", sum(1 for x in hv if x in ("악성", "정상", "불명"))), ("ㄴ악성", hv.count("악성")), ("ㄴ정상", hv.count("정상")),
                 ("ㄴ판단불가(불명)", hv.count("불명")), ("사람이 제보", len(set(A.id) & sent))]
        prev = None
        for name, v in steps:
            base = steps[6][1] if name == "사이트 등록" else (steps[9][1] if name.startswith("ㄴ") else prev)
            frows.append({"생태계": ECO_TXT[e], "단계": name, "건수": v, "앞 단계 대비": pct(v, base, 2) if base is not None else ""})
            if not name.startswith("ㄴ"):
                prev = v
    fun = pd.DataFrame(frows)
    fun.to_csv(os.path.join(a.out, "k1_funnel.csv"), index=False)
    piv = fun.assign(v=fun["건수"].map(lambda x: f"{x:,}") + fun["앞 단계 대비"].map(lambda x: f" ({x})" if x else "")).pivot_table(index="단계", columns="생태계", values="v", aggfunc="first")
    order = list(dict.fromkeys(fun["단계"]))
    piv = piv.reindex(order)[[ECO_TXT[e] for e in ECOS + ["all"] if ECO_TXT[e] in piv.columns]].reset_index()
    R.append(md_table(piv))
    # 따로 적을 것
    Q = qq[qq.in_coh]
    other = {
        "동적 대기열(뒤 표본, 11-25 에만, 승인 12 취소 전)": int((Q.source == "back_sample").sum()),
        "48시간 지나 뺀 것": int((Q.run_status == "expired_48h").sum()),
        "원본 없음(missing_original)": int((Q.run_status == "missing_original").sum()),
        "해시 불일치(sha_mismatch)": int((Q.run_status == "sha_mismatch").sum()),
        "동적 실행 시간 초과(결과 없음)": int((Q.run_status == "timeout").sum()),
        "동적 결과 읽기 실패(parse_error)": int((Q.run_status == "parse_error").sum()),
        "동적 결과 너무 큼(result_too_large)": int((Q.run_status == "result_too_large").sum()),
        "아직 대기·실행 중": int(Q.status.isin(["queued", "running"]).sum()),
    }
    s2q = s2[s2.qid.isin(Q.qid)]
    other["2차: 동적 결과 없음(판정 없음)"] = int((s2q.verdict == "판정 없음(동적 결과 없음)").sum())
    for stt, cnt in s2q[s2q.combined.isna()].status.value_counts().items():
        other[f"2차: 채점 불가 — {stt}"] = int(cnt)
    other["1차 경보인데 동적 대기열에 안 들어감(앞순위 규칙 미충족·대기열 시작 전)"] = int(it.t1.sum()) - int(Q.item_id.nunique())
    R.append("\n따로 적는 것 (전체)\n")
    R.append(md_table(pd.DataFrame([{"항목": k, "건수": v} for k, v in other.items()])))
    qs = qq.enqueued_at.min()
    if qs and qs > t0:
        R.append(f"\n주의: 동적 대기열은 {datetime.fromtimestamp(qs, KST).strftime('%m-%d %H:%M')} 부터 시작했다. 그 전에 발견된 1차 경보는 대기열에 들어가지 않았다. "
                 "동적 실행기는 11-26 00:05~13:14 멈춰 있었다(결함, 고침).")

    # ================= K1.4 정밀도 =================
    R.append("\n## K1.4 사람 판정이 끝난 건의 정밀도\n")
    R.append("정밀도 = 악성 / (악성 + 정상). 사이트 등록 = 결합 기준 0.2% 통과. 판정은 검토자별 최신 판정이 모두 같을 때 확정(의견 다름은 제외). "
             "AI 정상 추정(사람 확인 전)은 사람 판정이 아니므로 넣지 않았다.\n")
    s2map = s2.set_index("qid")
    alx = al.copy()
    alx["p01"] = alx.s2_qid.map(lambda x: bool(s2map.pass_fpr01.get(x, 0)))
    alx["hv"] = alx.id.map(lambda x: cons.get(x, (None,))[0])

    def short_only(aid_):
        c = cons.get(aid_)
        if not c or c[0] not in ("악성", "정상"):
            return False
        sup = c[1][c[1].verdict == c[0]]
        return bool(len(sup)) and all(len((r or "").strip()) < 20 for r in sup.reason)
    alx["short"] = alx.id.map(short_only)
    prow = []
    for lab, sub in (("0.2% 통과 (사이트 등록 전체)", alx), ("0.1% 통과", alx[alx.p01])):
        for excl in (False, True):
            s = sub[sub.hv.isin(["악성", "정상"])]
            if excl:
                s = s[~s.short]
            m_, b_ = int((s.hv == "악성").sum()), int((s.hv == "정상").sum())
            prow.append({"기준": lab, "근거 20자 미만 판정": "뺌" if excl else "포함", "악성": m_, "정상": b_, "정밀도": pct(m_, m_ + b_, 1),
                         "판단불가": int((sub.hv == "불명").sum()), "의견 다름": int((sub.hv == "의견 다름").sum())})
    R.append(md_table(pd.DataFrame(prow)))
    R.append(f"\n근거 20자 미만으로만 뒷받침된 확정 판정: {int(alx.short.sum())}건 (전체 판정 기록 중 20자 미만 {int((vv.reason.fillna('').str.strip().str.len() < 20).sum())}건 / {len(vv)}건)")

    def rel(bj):
        try:
            ph = json.loads(bj).get("phases") or {}
        except Exception:
            return False
        return any(d in RELEASE_HOSTS for x in ph.values() for d in (x.get("domains") or []))
    ben = alx[alx.hv == "정상"]
    rf_ = dict(zip(qq.qid, qq.result_file))
    def _hk(qid):
        iid = s2map.item_id.get(qid)
        if iid is None or iid != iid:
            return False
        r = st.execute("SELECT features FROM items WHERE id=?", (int(iid),)).fetchone()
        return bool(json.loads(r[0]).get("static_install_hook")) if r and r[0] else False
    nrel = sum(1 for q_ in ben.s2_qid if code_host_binary(rf_.get(q_), _hk(q_)))
    R.append(f"\n정상 판정 유형 (동적 행동으로 기계 분류): 코드 호스팅 릴리스에서 받음 {nrel}건, 그 밖 {len(ben) - nrel}건 (정상 {len(ben)}건). "
             "'코드 호스팅 릴리스에서 받음' = 설치 훅이 있고 설치 단계에서 코드 호스팅 주소(github.com·objects/release-assets.githubusercontent.com·codeload.github.com 등)에 접속 — "
             "원래 샌드박스 결과 기준, 6시간 보고(s2_report)와 같은 어림(2026-11-29 바꿈: 전에는 걸러진 행동 요약에서 어느 단계든 접속으로 셌다).")
    nd = rv.execute("SELECT count(*) FROM alerts WHERE s2_qid IS NULL AND final_verdict IS NOT NULL").fetchone()[0]
    R.append(f"\n참고: 일일 선정(2차 목록 아님)에서 확정된 사람 판정 {nd}건은 위 표에 넣지 않았다.")
    R.append(f"참고: 지금 AI 정상 추정(사람 확인 전) {int((al.status == '정상 추정(AI)').sum())}건, 사람 판정 대기 {int(al.status.isin(['신규', '초안 완료', '검토 중']).sum())}건.\n")

    # ================= K1.5 점수 분포 =================
    R.append("## K1.5 2차 채점 점수 분포\n")
    sc = scored
    bins = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, FPR02, FPR01, .99, 1.0000001]
    labs = ["0.0–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "0.9–0.944", "0.944–0.9755 (제보 후보)",
            "0.9755–0.99 (최우선)", "0.99–1.0 (최우선)"]
    hb = pd.cut(sc.combined, bins=bins, labels=labs, right=False)
    hrows = []
    for lab_ in labs:
        r = {"결합 점수 구간": lab_}
        for e in ECOS + ["all"]:
            r[ECO_TXT[e]] = int(((hb == lab_) & ((sc.eco == e) if e != "all" else True)).sum())
        hrows.append(r)
    R.append(md_table(pd.DataFrame(hrows)))
    pd.DataFrame(hrows).to_csv(os.path.join(a.out, "k1_score_bins.csv"), index=False)
    pd.DataFrame({"bin_lo": np.arange(20) / 20, "count": np.histogram(sc.combined, bins=20, range=(0, 1))[0]}).to_csv(os.path.join(a.out, "k1_score_hist20.csv"), index=False)
    mrows = []
    for e in ECOS + ["all"]:
        s = sc if e == "all" else sc[sc.eco == e]
        mrows.append({"생태계": ECO_TXT[e], "2차 채점": len(s), "Full 중앙값": s.p_full.median(), "CNN 중앙값": s.s_cnn5.median(),
                      "결합 중앙값": s.combined.median(), "1입력 결합(토큰 없음)": int((s.combiner == "one_input").sum())})
    R.append("\n중앙값\n"); R.append(md_table(pd.DataFrame(mrows), ".4f"))

    # ================= K2.1 샌드박스 실행 시간 =================
    R.append("\n## K2.1 샌드박스 실행 시간 (기간 안에 끝난 실행)\n")
    qr = qq[(qq.run_ended_at >= t0) & (qq.run_ended_at < t1) & qq.run_started_at.notna() & ~qq.run_status.isin(NOT_RUN)].copy()
    qr["dur"] = qr.run_ended_at - qr.run_started_at
    krow = []
    for e in ECOS + ["all"]:
        s = qr if e == "all" else qr[qr.eco == e]
        k = q(s[s.run_status == "ok"].dur)
        krow.append({"생태계": ECO_TXT[e], "실행": len(s), "완료(ok)": int((s.run_status == "ok").sum()), "평균(초)": k["mean"], "p50": k["p50"], "p95": k["p95"],
                     "p99": k["p99"], "최대": k["max"], "시간 초과": int((s.run_status == "timeout").sum()), "실패(parse_error 등)": int(s.run_status.isin(["parse_error", "sandbox_error", "error"]).sum()),
                     "result_too_large": int((s.run_status == "result_too_large").sum())})
    R.append(md_table(pd.DataFrame(krow), ".1f"))
    R.append("시간은 완료(ok) 건만. 시간 초과 상한은 330초(실행기 설정).")
    # 2026-11-29 결정 3: 시간 초과 뒤 샌드박스 저장소에 남은 컨테이너 기록
    scp = f"{D}/data/store_cleanup.jsonl"
    sc = [json.loads(l) for l in open(scp, encoding="utf-8")] if os.path.exists(scp) else []
    to_all = qq[qq.run_status == "timeout"]
    R.append(f"\n시간 초과 (대기열 전체, 기간 무관): {len(to_all)}건 — " + ", ".join(f"{ECO_TXT[e]} {int((to_all.eco == e).sum())}" for e in ECOS))
    if sc:
        tsc = [x for x in sc if x.get("status") == "timeout" and x.get("records")]
        R.append(f"샌드박스 저장소에 남은 컨테이너 기록을 지운 것: {len(sc)}번, 기록 {sum(x.get('records', 0) for x in sc)}개, {sum(x.get('bytes', 0) for x in sc) / 2**30:.2f} GiB"
                 + (f"; 시간 초과 뒤 남은 기록 한 건 평균 {np.mean([x['bytes'] for x in tsc]) / 2**30:.2f} GiB (n={len(tsc)})" if tsc else "")
                 + ". 11-29 전에는 지울 때 용량을 재지 않았다 — 그때까지 남아 있던 것은 11-28 06:24 시간 초과 1건(8.8 GiB, 11-29 결정 1 로 지움)뿐이고, "
                   "저장소 크기가 그 전까지 3.6 GiB 로 유지돼 다른 시간 초과는 큰 기록을 남기지 않았거나 다음 실행 때 지워졌다(건별 용량은 미상).")
    oth = qr[~qr.run_status.isin(["ok", "timeout", "parse_error", "sandbox_error", "error", "result_too_large"])].run_status.value_counts().to_dict()
    if oth:
        R.append(f"그 밖의 상태: {oth}")

    # ================= K2.2 대기 시간 =================
    R.append("\n## K2.2 대기 시간 (대기열에 들어간 시각 → 실행 시작)\n")
    qw = qq[(qq.run_started_at >= t0) & (qq.run_started_at < t1) & (qq.source == "front")].copy()
    qw["wait"] = qw.run_started_at - qw.enqueued_at
    k = q(qw.wait)
    R.append("주의: 본 가동 실행기가 멈춘 구간(결함·실험)이 있어 그동안 대기가 쌓였다. 그 구간에 걸친 건을 뺀 값도 함께 적는다.")
    R.append(f"앞순위 {k['n']}건: p50 {fsec(k['p50'])}, p95 {fsec(k['p95'])}, p99 {fsec(k['p99'])}, 최대 {fsec(k['max'])}, 평균 {fsec(k['mean'])}")
    for e in ECOS:
        ke = q(qw[qw.eco == e].wait)
        if ke["n"]:
            R.append(f"- {ECO_TXT[e]} {ke['n']}건: p50 {fsec(ke['p50'])}, p95 {fsec(ke['p95'])}, p99 {fsec(ke['p99'])}, 최대 {fsec(ke['max'])}")
    DOWN = runner_down(qq.enqueued_at.min() if len(qq) else t0, min(gen, t1))
    SURGE = surge_holds(min(gen, t1))
    def overl(s_, e_):
        return any(s_ < de and e_ > ds for ds, de, _ in DOWN) or any(s_ < de and e_ > ds for ds, de, _, _ in SURGE)
    clean = qw[[not overl(s_, e_) for s_, e_ in zip(qw.enqueued_at, qw.run_started_at)]]
    kc = q(clean.wait)
    R.append(f"- 실행기가 멈춰 있던 구간·유입 급증 대기 구간(아래 K2.4 표) 동안 대기열에 있던 건을 뺀 {kc['n']}건: p50 {fsec(kc['p50'])}, p95 {fsec(kc['p95'])}, p99 {fsec(kc['p99'])}, 최대 {fsec(kc['max'])}")
    qw["h"] = pd.to_datetime(qw.enqueued_at, unit="s", utc=True).dt.tz_convert("Asia/Seoul").dt.hour
    hw = qw.groupby("h").wait.agg(["count", lambda v: np.quantile(v, .5), lambda v: np.quantile(v, .95)]).reset_index()
    hw.columns = ["들어간 시(KST)", "건수", "p50(분)", "p95(분)"]
    hw["p50(분)"] /= 60; hw["p95(분)"] /= 60
    R.append("\n시간대별(들어간 시각) 대기 p95\n"); R.append(md_table(hw, ".1f"))
    hw.to_csv(os.path.join(a.out, "k2_wait_by_hour.csv"), index=False)
    R.append("주의: 실행기가 멈춰 있던 구간에 들어간 건은 대기가 길다(아래 K2.4 표).")

    # ================= K2.3 끝에서 끝까지 =================
    R.append("\n## K2.3 끝에서 끝까지 (레지스트리 게시 시각 → 2차 판정 시각)\n")
    s2p = s2[(s2.scored_at >= t0) & (s2.scored_at < t1)].copy()
    pub = dict(st.execute("SELECT id, published_at FROM items WHERE id IN (%s)" % ",".join(str(int(x)) for x in s2p.item_id.dropna().unique()) if len(s2p) else "SELECT 1, 1 WHERE 0").fetchall())
    disc = dict(st.execute("SELECT id, discovered_at FROM items WHERE id IN (%s)" % ",".join(str(int(x)) for x in s2p.item_id.dropna().unique()) if len(s2p) else "SELECT 1, 1 WHERE 0").fetchall())

    def pts(v):
        try:
            return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
        except Exception:
            return None
    s2p["pub"] = s2p.item_id.map(lambda x: pts(pub.get(x)))
    s2p["disc"] = s2p.item_id.map(disc.get)
    e2e, d2e = (s2p.scored_at - s2p.pub), (s2p.scored_at - s2p.disc)
    neg = int((e2e < 0).sum())
    k, kd = q(e2e[e2e >= 0]), q(d2e)
    R.append(f"게시 → 2차 판정 {k['n']}건: p50 {fsec(k['p50'])}, p95 {fsec(k['p95'])}, p99 {fsec(k['p99'])}, 최대 {fsec(k['max'])}" + (f" (게시 시각이 판정보다 늦게 적힌 {neg}건 뺌)" if neg else ""))
    R.append(f"발견 → 2차 판정 {kd['n']}건: p50 {fsec(kd['p50'])}, p95 {fsec(kd['p95'])}, p99 {fsec(kd['p99'])}")
    gp = (s2p.disc - s2p.pub)
    kg = q(gp[gp >= 0])
    R.append(f"참고 게시 → 발견(피드 지연): p50 {fsec(kg['p50'])}, p95 {fsec(kg['p95'])}, p99 {fsec(kg['p99'])}")
    # 구간별 나눔
    s2p = s2p.merge(qq[["qid", "enqueued_at", "run_started_at", "run_ended_at"]], on="qid", how="left")
    parts = [("발견 → 대기열", s2p.enqueued_at - s2p.disc), ("대기열 → 실행 시작", s2p.run_started_at - s2p.enqueued_at),
             ("실행", s2p.run_ended_at - s2p.run_started_at), ("실행 끝 → 2차 판정", s2p.scored_at - s2p.run_ended_at)]
    prow = []
    for n_, v in parts:
        kk = q(v[v >= 0])
        prow.append({"구간": n_, "n": kk["n"], "p50": fsec(kk["p50"]), "p95": fsec(kk["p95"]), "p99": fsec(kk["p99"])})
    R.append("\n구간별\n"); R.append(md_table(pd.DataFrame(prow)))

    # ================= K2.4 가동률·대기열 길이 =================
    R.append("\n## K2.4 작업자 가동률과 대기열 최대 길이 (시간별)\n")
    runs = qq[qq.run_started_at.notna() & qq.run_ended_at.notna()][["run_started_at", "run_ended_at"]].values
    hours = range(int(t0 // 3600), int(min(gen, t1) // 3600) + 1)
    busy = defaultdict(float)
    for s_, e_ in runs:
        h = int(s_ // 3600)
        while h * 3600 < e_:
            busy[h] += max(0.0, min(e_, (h + 1) * 3600) - max(s_, h * 3600))
            h += 1
    # 대기열 길이: 들어감 +1, 실행 시작 또는 빠짐 -1
    ev = []
    for r in qq.itertuples():
        ev.append((r.enqueued_at, 1))
        out = r.run_started_at if r.run_started_at == r.run_started_at and r.run_started_at else (r.run_ended_at if r.run_ended_at == r.run_ended_at and r.run_ended_at else None)
        if out:
            ev.append((out, -1))
    ev.sort()
    cur, maxlen = 0, defaultdict(int)
    for ts, d_ in ev:
        cur += d_
        h = int(ts // 3600)
        maxlen[h] = max(maxlen[h], cur)
    # 사건이 없던 시간은 그 시간이 시작될 때의 길이를 쓴다
    urows, c2, j = [], 0, 0
    for h in hours:
        while j < len(ev) and ev[j][0] < h * 3600:
            c2 += ev[j][1]; j += 1
        start_len = c2
        urows.append({"시각(KST)": datetime.fromtimestamp(h * 3600, KST).strftime("%m-%d %H시"), "가동률(%)": min(100.0, busy[h] / 36),
                      "대기열 최대": max(start_len, maxlen.get(h, 0))})
    ut = pd.DataFrame(urows)
    ut.to_csv(os.path.join(a.out, "k2_hourly_util_queue.csv"), index=False)
    act = ut[ut["시각(KST)"] >= datetime.fromtimestamp(qq.enqueued_at.min(), KST).strftime("%m-%d %H시")] if len(qq) else ut
    R.append(f"작업자 1개. 가동률 = 그 시간 실행 시간 합 / 3600. 대기열이 생긴 뒤 {len(act)}시간: 가동률 평균 {act['가동률(%)'].mean():.1f}%, "
             f"p50 {act['가동률(%)'].median():.1f}%, 90% 넘은 시간 {int((act['가동률(%)'] >= 90).sum())}개, 0%인 시간 {int((act['가동률(%)'] == 0).sum())}개. "
             f"대기열 최대 길이: 가장 길 때 {int(act['대기열 최대'].max()) if len(act) else 0}건, 시간별 최대의 중앙값 {act['대기열 최대'].median() if len(act) else 0:.0f}건.")
    R.append("\n본 가동 실행기가 멈춰 있던 구간 — 결함·실험·운영 (dynamic_runner.log 의 watch start/end 로 계산; 유입 급증은 아래 표에 따로)\n")
    R.append(md_table(pd.DataFrame([{"시작(KST)": datetime.fromtimestamp(a_, KST).strftime("%m-%d %H:%M"), "끝(KST)": datetime.fromtimestamp(b_, KST).strftime("%m-%d %H:%M"),
                                     "길이": fsec(b_ - a_), "사유": c_} for a_, b_, c_ in DOWN if c_ != SURGE_OLD])))
    R.append("\n유입 급증으로 대기 — 본 가동 npm 지연이 5분을 넘어 새 작업을 받지 않은 구간(결함·실험과 섞지 않음)\n")
    sw = [(a_, b_, None, "옛 규칙: 멈춤 기록을 남기고 사람이 다시 켤 때까지 멈춤") for a_, b_, c_ in DOWN if c_ == SURGE_OLD] + \
         [h_ for h_ in SURGE if h_[1] > t0 and h_[0] < t1]
    R.append(md_table(pd.DataFrame([{"시작(KST)": datetime.fromtimestamp(a_, KST).strftime("%m-%d %H:%M"), "끝(KST)": datetime.fromtimestamp(b_, KST).strftime("%m-%d %H:%M"),
                                     "길이": fsec(b_ - a_), "시작·최대 지연": fsec(m_) if m_ else "-", "메모": n_} for a_, b_, m_, n_ in sorted(sw)])))
    live_h = [h for h in ut.index if not overl(h * 0 + int(datetime.strptime("2026-" + ut.loc[h, "시각(KST)"].replace("시", ""), "%Y-%m-%d %H").replace(tzinfo=KST).timestamp()),
                                                int(datetime.strptime("2026-" + ut.loc[h, "시각(KST)"].replace("시", ""), "%Y-%m-%d %H").replace(tzinfo=KST).timestamp()) + 3600)]
    ul = ut.loc[live_h]
    ul = ul[ul["시각(KST)"] >= (datetime.fromtimestamp(qq.enqueued_at.min(), KST).strftime("%m-%d %H시") if len(qq) else "")]
    R.append(f"\n실행기가 멈추지 않은 온전한 시간 {len(ul)}개만: 가동률 평균 {ul['가동률(%)'].mean():.1f}%, p50 {ul['가동률(%)'].median():.1f}%, "
             f"대기열 비어 쉰 시간(가동률 50% 미만) {int((ul['가동률(%)'] < 50).sum())}개")
    R.append("시간별 전체 값은 k2_hourly_util_queue.csv. 날짜별 요약:\n")
    act = act.assign(날짜=act["시각(KST)"].str[:5])
    R.append(md_table(act.groupby("날짜").agg(**{"시간 수": ("가동률(%)", "size"), "가동률 평균(%)": ("가동률(%)", "mean"),
                                                 "대기열 최대": ("대기열 최대", "max")}).reset_index(), ".1f"))

    # ================= K2.5 몰림 =================
    R.append("\n## K2.5 몰림: 같은 범위·접두어 패키지가 10분 안에 가장 많이 들어온 상위 5회 (수집 기준)\n")
    R.append("동적 대기열은 같은 범위·접두어를 하루 한 묶음으로 합쳐 넣으므로(대기열 규칙) 대기열 안에서는 10분 안 2건 이상 몰림이 없다. "
             "그래서 수집(발견) 시각으로 센다. 대기 시간은 그 묶음의 1차 단계 대기(발견 → 내려받기 시작)와, 동적 대기열에 들어간 건의 대기열 대기.\n")
    names = pd.read_sql("SELECT id, eco, name, tier, status, t_queue_wait, t_total, discovered_at FROM items WHERE discovered_at >= ? AND discovered_at < ?",
                        st, params=(t0, t1))
    names["gk"] = [gkey(e, n) for e, n in zip(names.eco, names.name)]
    qwait = dict(zip(qq.item_id, qq.run_started_at - qq.enqueued_at))
    wins = []
    for k_, grp in names[names.gk.notna()].groupby("gk", sort=False):
        if len(grp) < 10:
            continue
        ts = np.sort(grp.discovered_at.values)
        jj = np.searchsorted(ts, ts - 600, side="left")
        cnt = np.arange(len(ts)) - jj + 1
        order = np.argsort(-cnt)
        used = []
        for o in order[:200]:
            c_, s_, e_ = int(cnt[o]), ts[jj[o]], ts[o]
            if c_ < 10:
                break
            if all(e_ < u0 or s_ > u1 for u0, u1 in used):
                used.append((s_, e_))
                sub = grp[(grp.discovered_at >= s_) & (grp.discovered_at <= e_)]
                dq = [qwait[i] for i in sub.id if i in qwait and qwait[i] == qwait[i]]
                wins.append({"건수(10분 안)": c_, "생태계": ECO_TXT[sub.eco.iloc[0]], "종류": "같은 @범위" if ":pfx:" not in k_ else "같은 접두어",
                             "시작(KST)": datetime.fromtimestamp(s_, KST).strftime("%m-%d %H:%M"),
                             "1차 대기 p50(초)": sub.t_queue_wait.median(), "1차 대기 최대(초)": sub.t_queue_wait.max(),
                             "발견→채점 p50(초)": sub.t_total.median(), "1차 경보": int((sub.tier == 1).sum()),
                             "동적 대기열 들어감": sum(1 for i in sub.id if i in qwait),
                             "동적 대기 p50": fsec(float(np.median(dq))) if dq else "-",
                             "같은 시각 전체 1차 대기 p50(초)": names[(names.discovered_at >= s_ - 1800) & (names.discovered_at <= e_ + 1800)].t_queue_wait.median()})
            if len(used) >= 3:
                break
    W = pd.DataFrame(sorted(wins, key=lambda x: -x["건수(10분 안)"])[:5])
    R.append(md_table(W, ".1f"))
    R.append("범위·접두어 이름은 넣지 않았다. 마지막 열은 같은 시각 ±30분에 발견된 모든 패키지의 1차 대기 중앙값(비교용). 같은 묶음의 겹치지 않는 창은 최대 3개까지 본다.")

    # ================= K2.6 1차 단계 =================
    R.append("\n## K2.6 1차 단계 처리 시간과 자원\n")
    dn = it[it.done]
    rrow = []
    for e in ECOS + ["all"]:
        s = dn if e == "all" else dn[dn.eco == e]
        r = {"생태계": ECO_TXT[e], "건수": len(s)}
        for col, lab in (("t_queue_wait", "내려받기 전 대기"), ("t_download", "내려받기"), ("t_extract", "특징 추출"), ("t_name_score", "이름 특징+채점"), ("t_total", "발견→채점 전체")):
            kk = q(s[col])
            r[f"{lab} p50"], r[f"{lab} p95"] = kk["p50"], kk["p95"]
        rrow.append(r)
    R.append(md_table(pd.DataFrame(rrow), ".2f"))
    R.append("단위 초. '이름 특징+채점' 은 묶음(배치) 처리 시간을 건수로 나눈 값.")
    try:
        rs = pd.read_csv(f"{D}/logs/resources.csv")
        rs["ts"] = pd.to_datetime(rs.ts).dt.tz_localize("Asia/Seoul")
        rs = rs[(rs.ts >= pd.Timestamp(t0, unit="s", tz="UTC")) & (rs.ts < pd.Timestamp(t1, unit="s", tz="UTC"))]
        rrows = []
        for col, lab, f in (("cpu_busy_pct", "CPU 사용률(%)", 1), ("mem_used_mb", "메모리 사용(GiB)", 1 / 1024), ("load1", "load1", 1),
                            ("run_rss_mb", "수집기 RSS(MiB)", 1), ("extract_rss_mb", "추출 RSS 합(MiB)", 1)):
            v = rs[col].astype(float) * f
            rrows.append({"항목": lab, "p50": v.quantile(.5), "p90": v.quantile(.9), "p99": v.quantile(.99), "최대": v.max()})
        R.append(f"\n자원 (1분 간격 {len(rs)}개 표본, 동적 분석 포함 서버 전체; 8 vCPU, 메모리 {rs.mem_total_mb.iloc[-1] / 1024:.1f} GiB)\n")
        R.append(md_table(pd.DataFrame(rrows), ".1f"))
    except Exception as ex:
        R.append(f"자원 기록 읽기 실패: {type(ex).__name__}")

    # ================= K2.7 1차 단계 처리 한계 (2026-11-27 사용자 지시) =================
    R.append("\n## K2.7 1차 단계 처리 한계 (npm)\n")
    npm = it[(it.eco == "npm")].copy()
    npm["pub"] = npm.published_at.map(lambda v: pd.Timestamp(v).timestamp() if v else np.nan)
    npm["h"] = (npm.discovered_at // 3600).astype(int)
    hours_all = list(range(int(t0 // 3600), int(min(gen, t1) // 3600)))
    pubh = npm.pub.dropna().floordiv(3600).astype(int).value_counts()
    dn_ = npm[npm.status == "done"]
    doneh = (dn_.done_at // 3600).astype(int).value_counts()
    rows = []
    for h in hours_all:
        sub = dn_[dn_.h == h]
        rows.append({"시각(KST)": datetime.fromtimestamp(h * 3600, KST).strftime("%m-%d %H시"), "npm 게시": int(pubh.get(h, 0)),
                     "npm 수집(발견)": int((npm.h == h).sum()), "1차 채점 끝": int(doneh.get(h, 0)),
                     "1차 지연 중앙값(초)": float(sub.t_total.median()) if len(sub) else np.nan, "1차 지연 p95(초)": float(sub.t_total.quantile(.95)) if len(sub) else np.nan})
    HT = pd.DataFrame(rows)
    HT.to_csv(os.path.join(a.out, "k2_npm_hourly_capacity.csv"), index=False)
    R.append("시간별 표 전체는 k2_npm_hourly_capacity.csv (게시 = 레지스트리 게시 시각, 수집 = 피드에서 발견한 시각, 지연 = 그 시간에 발견된 건의 발견→1차 채점 끝). "
             "구간은 '그 시간에 발견된 건수'로 나눈다.\n")
    def state_of(h):
        a_, b_ = h * 3600, h * 3600 + 3600
        if any(a_ < de and b_ > ds for ds, de, _, _ in SURGE) or any(a_ < de and b_ > ds and c_ == SURGE_OLD for ds, de, c_ in DOWN):
            return "유입 급증 대기"
        if any(ds <= a_ + 1800 < de for ds, de, c_ in DOWN):
            return "실행기 멈춤(결함·실험)"
        return "실행기 돎"
    HT["실행기"] = [state_of(h) for h in hours_all]
    BK = [(0, 3000, "3,000 미만"), (3000, 4500, "3,000~4,500"), (4500, 6000, "4,500~6,000"), (6000, 10 ** 9, "6,000 초과")]
    brow = []
    for lo, hi, lab in BK:
        hs = [h for h, n in zip(hours_all, HT["npm 수집(발견)"]) if lo <= n < hi]
        items = dn_[dn_.h.isin(hs)]
        brow.append({"시간당 npm 수집": lab, "시간 수": len(hs), "지연 중앙값(초)": float(items.t_total.median()) if len(items) else np.nan,
                     "지연 p95(초)": float(items.t_total.quantile(.95)) if len(items) else np.nan,
                     "시간별 중앙값의 중앙(초)": float(HT[HT["npm 수집(발견)"].between(lo, hi - 1)]["1차 지연 중앙값(초)"].median()) if len(hs) else np.nan})
    R.append(md_table(pd.DataFrame(brow), ".0f"))
    # 하루 중 지연 5분 넘은 시간 (10분 칸, 그 칸에 1차 채점을 끝낸 건의 지연 중앙값)
    dn_ = dn_.assign(b=(dn_.done_at // 600).astype(int))
    bm = dn_.groupby("b").t_total.median()
    over = bm[bm > 300]
    days_ = {}
    for b_ in over.index:
        d_ = datetime.fromtimestamp(b_ * 600, KST).strftime("%m-%d")
        days_[d_] = days_.get(d_, 0) + 10
    R.append("\n하루 중 1차 지연이 5분을 넘은 시간 (10분 칸 중앙값 기준): " + (", ".join(f"{d_} {m_}분" for d_, m_ in sorted(days_.items())) or "없음"))
    eps, cur = [], None
    for b_ in sorted(bm.index):
        if bm[b_] > 300:
            cur = [b_, b_, bm[b_]] if cur is None or b_ != cur[1] + 1 else [cur[0], b_, max(cur[2], bm[b_])]
        elif cur is not None:
            eps.append(cur + [b_]); cur = None
    if cur is not None:
        eps.append(cur + [None])
    if eps:
        L_ = max(eps, key=lambda e: e[1] - e[0])
        sub = dn_[(dn_.b >= L_[0]) & (dn_.b <= L_[1])]
        R.append(f"가장 길게 밀린 때: {datetime.fromtimestamp(L_[0] * 600, KST).strftime('%m-%d %H:%M')} 부터 {(L_[1] - L_[0] + 1) * 10}분 동안 5분 초과, "
                 f"10분 칸 중앙값 최대 {fsec(L_[2])}, 그 사이 한 건 최대 지연 {fsec(float(sub.t_total.max()))}, "
                 + (f"풀린 시각 {datetime.fromtimestamp(L_[3] * 600, KST).strftime('%H:%M')} (5분 넘기 시작한 뒤 {(L_[3] - L_[0]) * 10}분)" if L_[3] else "아직 안 풀림")
                 + f". 5분 초과 구간은 모두 {len(eps)}번")
    gap = 0.34
    try:
        import yaml
        gap = float(yaml.safe_load(open(f"{D}/config/pipeline.yaml", encoding="utf-8"))["rate_limit_min_interval"]["registry.npmjs.org"])
    except Exception:
        pass
    cap_req = 3600 / gap
    R.append(f"\n요청 간격으로 계산한 npm 수집 한계: registry.npmjs.org 요청 간격 {gap}초 → 시간당 {cap_req:,.0f}회. 패키지 하나에 packument 1회 + 압축 파일 1회 = 2회로 보면 "
             f"시간당 약 {cap_req / 2:,.0f}건. 실제로 관측된 시간당 최대 1차 채점(npm) {int(HT['1차 채점 끝'].max()):,}건, 시간당 최대 수집 {int(HT['npm 수집(발견)'].max()):,}건."
             + (" 관측 최대가 계산값보다 커서, 패키지당 요청이 2회보다 적은 때가 있다(어떤 경우인지는 미확인 — 패키지당 실제 요청 수는 기록하지 않는다)." if int(HT['1차 채점 끝'].max()) > cap_req / 2 else ""))
    crow = []
    for st_ in ("실행기 돎", "실행기 멈춤(결함·실험)", "유입 급증 대기"):
        for lo, hi, lab in BK:
            hs = HT[(HT["실행기"] == st_) & HT["npm 수집(발견)"].between(lo, hi - 1)]
            if len(hs):
                crow.append({"실행기": st_, "시간당 npm 수집": lab, "시간 수": len(hs), "1차 대기(내려받기 전) 중앙값의 중앙(초)":
                             float(np.median([dn_[dn_.h == h].t_queue_wait.median() for h in [int(datetime.strptime("2026-" + x.replace("시", ""), "%Y-%m-%d %H").replace(tzinfo=KST).timestamp() // 3600) for x in hs["시각(KST)"]]])),
                             "1차 지연 중앙값의 중앙(초)": float(hs["1차 지연 중앙값(초)"].median())})
    R.append("\n실행기가 돌 때·멈췄을 때·유입 급증으로 대기할 때의 1차 지연 비교 (같은 수집량 구간끼리)\n")
    R.append(md_table(pd.DataFrame(crow), ".0f"))
    R.append("실행기 상태는 그 시간의 가운데 시각 기준. 같은 수집량에서 실행기 상태에 따른 차이가 작으면 1차 지연은 동적 분석이 아니라 수집량(요청 간격) 때문이다.")

    # ================= 최종 보고에 더할 것 (2026-11-29 사용자 지시) =================
    try:
        final_extras(R, a, t0, t1, gen, it, qq, s2, al, cons, s2map, st, rv, DOWN, SURGE)
    except Exception as ex:
        import traceback
        R.append(f"\n(최종 보고 추가 항목 계산 실패: {type(ex).__name__}: {str(ex)[:200]})\n")
        traceback.print_exc()

    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    json.dump(J, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print(os.path.join(a.out, "report.md"))


if __name__ == "__main__":
    main()
