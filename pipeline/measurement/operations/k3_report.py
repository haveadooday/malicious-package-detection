#!/usr/bin/env python3
"""K3 처음 보는 정상 표본 200건 동적 재현성 재실험 — 집계 (2026-11-26). 계산만 한다(패키지를 실행하지 않는다).
기준·모델·특징 정의는 바꾸지 않는다. 보고에는 패키지 이름·코드를 넣지 않는다.

입력 (모두 /srv/detect/data/repro3 아래):
  unseen_200.csv          파일의 원래 값 (benign_test_unseen_200.parquet 그대로)
  download_in.jsonl       행 순서 = CSV 행 순서 (key u000..)
  download_out.jsonl      내려받기 결과 (sha256 같은 것만 ok)
  dyn/run.jsonl           샌드박스 실행 기록
  dyncmp/                 dyn_compare.py 출력 (49개 동적 특징 대조, 11-25 재현 검증 1 과 같은 표)
  s6B/                    6단계 처음부터 끝까지 (동적 = 이번 실행 값)  feat.jsonl full.jsonl final.jsonl
  s6A/                    같은 정적·이름·토큰에 동적만 파일의 원래 값  full.jsonl final.jsonl
사용: /opt/detect/venv_detect/bin/python -I -B k3_report.py /srv/detect/data/repro3 OUT_DIR
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from tabulate import tabulate

sys.path.insert(0, "/srv/detect/stage6")
import s6_full  # noqa: E402

ECOS = ["npm", "pypi", "gem"]
ETXT = {"npm": "npm", "pypi": "PyPI", "gem": "RubyGems", "all": "전체"}
TH = [("fpr_5pct", "5%"), ("fpr_1pct", "1%"), ("fpr_0.2pct", "0.2%"), ("fpr_0.1pct", "0.1%")]


def csv_val(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "true" or s == "false":
            return s == "true"
        if s in ("", "nan", "none", "<na>"):
            return None
        try:
            return float(s)
        except ValueError:
            return v                                   # 범주형(static_parse_method) 문자열
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def num(v):
    v = csv_val(v) if not isinstance(v, (int, float)) or isinstance(v, bool) else v
    if v is None:
        return np.nan
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        return v
    return float(v)


def q(x):
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "min": float(x.min()), "p5": float(np.percentile(x, 5)), "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "p75": float(np.percentile(x, 75)), "p95": float(np.percentile(x, 95)), "max": float(x.max()), "mean": float(x.mean())}


def tbl(rows, headers):
    return tabulate(rows, headers=headers, tablefmt="pipe", disable_numparse=True)


def f4(v):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


def main():
    R3, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open("/srv/detect/stage6/stage6_config.json", encoding="utf-8"))
    tr = pd.read_csv(f"{R3}/unseen_200.csv", dtype={"version": str, "package_name": str})
    keys = [json.loads(x)["key"] for x in open(f"{R3}/download_in.jsonl", encoding="utf-8")]
    tr["key"] = keys
    tr = tr.set_index("key")
    dl = {r["key"]: r for r in map(json.loads, open(f"{R3}/download_out.jsonl", encoding="utf-8"))}
    runs = {r["id"]: r for r in map(json.loads, open(f"{R3}/dyn/run.jsonl", encoding="utf-8"))}
    featB = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/feat.jsonl", encoding="utf-8"))}
    finB = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/final.jsonl", encoding="utf-8"))}
    finA = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6A/final.jsonl", encoding="utf-8"))}
    dc = json.load(open(f"{R3}/dyncmp/repro1_report.json", encoding="utf-8"))
    L = ["# K3 처음 보는 정상 표본 200건 — 동적 재현성 재실험", "",
         "- 입력 benign_test_unseen_200.parquet (99,810 바이트, sha256 e6044b8920618f1ee404769916c033fb6c6df5c123a1712c5f1f1d5ac70fe9ef): test 의 정상 200건, 학습에 쓰이지 않은 표본",
         "- 정상 패키지만 실행. 본 대기열은 그동안 멈춤(작업자 1개, 차례 실행). 샌드박스·차단 규칙·cgroup 상한은 본 가동과 같음",
         "- 패키지 이름·코드는 넣지 않았다. 판정 기준·모델·추출기는 바꾸지 않았다.", ""]

    # ---- 1. 내려받기 ----
    L += ["## 1. 같은 버전을 받아 sha256 이 같은 것만 실행", ""]
    rows = []
    for e in ECOS + ["all"]:
        ks = [k for k in keys if e == "all" or tr.loc[k, "ecosystem"] == e]
        c = pd.Series([dl[k]["status"] for k in ks]).value_counts().to_dict()
        rows.append([ETXT[e], len(ks), c.get("ok", 0), c.get("sha_mismatch", 0), c.get("missing", 0), c.get("size_cap", 0),
                     sum(v for k_, v in c.items() if k_ not in ("ok", "sha_mismatch", "missing", "size_cap"))])
    L.append(tbl(rows, ["생태계", "표본", "받음(sha256 같음)", "sha256 다름", "레지스트리에 없음(404)", "크기 상한(50 MiB) 넘음", "그 밖"]))
    ran = [k for k in keys if k in runs]
    rs = pd.Series([runs[k]["status"] for k in ran]).value_counts().to_dict()
    sec = q([runs[k]["seconds"] for k in ran if runs[k]["status"] == "ok"])
    L += ["", f"실행 {len(ran)}건: " + ", ".join(f"{k} {v}" for k, v in rs.items()) +
          f". 실행 시간(ok) 중앙값 {sec.get('median', 0):.1f}초, p95 {sec.get('p95', 0):.1f}초, 최대 {sec.get('max', 0):.1f}초", ""]

    # ---- 2. 동적 특징 49개 ----
    L += ["## 2. 동적 특징 49개: 원래 값과 비교 (11-25 재현 검증 1 과 같은 표)", ""]
    dm = dc["dyn_is_missing"]
    L.append(f"- 실행한 {dc['ran']}건 중 원래 동적 결과 없음 {dm['train_missing']}건, 이번에 결과 없음 {dm['got_missing']}건, 있음/없음이 바뀐 것 {dm['changed']}건 "
             f"(원래 있음→이번 없음 {dm['train_present_got_missing']}, 원래 없음→이번 있음 {dm['train_missing_got_present']})")
    sb = dc["summary_both_present"]
    L.append(f"- 양쪽 다 결과가 있는 {dc['both_present_rows']}건 ({', '.join(f'{ETXT[e]} {v}' for e, v in dc['both_present_by_eco'].items())}): "
             f"49개 모두 같은 건 {sb['rows_all_49_exact']}건. 네트워크 부류 {sb['net_features']}개 중 차이 있는 특징 {sb['net_features_with_diff']}개, "
             f"그 밖 {sb['other_features']}개 중 {sb['other_features_with_diff']}개. 네트워크 부류에서 하나라도 다른 건 {sb['rows_with_any_net_diff']}건, 그 밖 부류에서 {sb['rows_with_any_other_diff']}건")
    L.append("- 네트워크 부류 = ext_domain_count, unique_ip_count, dns_count, nonstd_port, socket_count (시점에 따라 달라질 수 있는 것, 11-25 와 같은 구분)")
    fb = pd.read_csv(f"{R3}/dyncmp/features_both_present.csv")
    rows = [[r.feature, "네트워크" if r.group == "net" else "그 밖", r.n, r.exact, f"{100 * r.exact_rate:.1f}%", r.got_higher, r.got_lower,
             r.got_null_train_value, r.got_value_train_null, "-" if pd.isna(r.median_got_minus_train_when_both_differ) else f"{r.median_got_minus_train_when_both_differ:g}",
             f"{r.exact_npm}/{r.n_npm}", f"{r.exact_pypi}/{r.n_pypi}", f"{r.exact_gem}/{r.n_gem}"] for r in fb.itertuples()]
    L += ["", "양쪽 다 결과가 있는 건, 특징별:", "",
          tbl(rows, ["특징", "부류", "n", "같음", "같은 비율", "이번이 큼", "이번이 작음", "이번 없음·원래 있음", "이번 있음·원래 없음", "다를 때 차이 중앙값",
                     "npm 같음", "PyPI 같음", "Gem 같음"]), ""]
    fa = pd.read_csv(f"{R3}/dyncmp/features_all_ran.csv")
    L.append("실행한 전체(결과 없음 포함) 특징별 같은 비율은 dyncmp/features_all_ran.csv. 요약: 같은 비율 중앙값 "
             f"{100 * fa.exact_rate.median():.1f}%, 최저 {100 * fa.exact_rate.min():.1f}% ({fa.sort_values('exact_rate').feature.iloc[0]})\n")

    # ---- 3. 정적·이름 특징 ----
    L += ["## 3. 정적·이름 특징: 서버 추출기 값과 파일의 원래 값", ""]
    scols = [c for c in tr.columns if c.startswith("static_")]
    ids = [k for k in keys if k in featB and featB[k].get("static_ok")]
    srows, allsame = [], 0
    eq_by_row = {k: True for k in ids}
    for c in scols:
        same = close = srv_null = file_null = n = 0
        for k in ids:
            a, b = num(featB[k]["static"].get(c)), num(tr.loc[k, c])
            n += 1
            if isinstance(a, str) or isinstance(b, str):
                ok = str(a) == str(b)
                ok2 = ok
            else:
                ok = (np.isnan(a) and np.isnan(b)) or a == b
                ok2 = ok or (not np.isnan(a) and not np.isnan(b) and abs(a - b) <= 1e-6 * max(1.0, abs(b)))
            same += ok; close += ok2
            srv_null += (not isinstance(a, str) and np.isnan(a)) and not (not isinstance(b, str) and np.isnan(b))
            file_null += (not isinstance(b, str) and np.isnan(b)) and not (not isinstance(a, str) and np.isnan(a))
            if not ok2:
                eq_by_row[k] = False
        in_model = c in cfg_model_feats()
        srows.append([c, "예" if in_model else "아니오(모델 밖)", n, same, f"{100 * same / n:.1f}%" if n else "-", close, srv_null, file_null])
    L.append(f"서버 추출기(본 가동과 같은 extract_batch.py, 추출기 2409814)로 정적 특징을 뽑은 {len(ids)}건. 같음 = 값이 똑같음(둘 다 없음 포함), "
             "거의 같음 = 실수 차이 1e-6 이하까지 같음으로 본 것.\n")
    L.append(tbl(srows, ["특징", "모델 86개에 있음", "n", "같음", "같은 비율", "거의 같음", "서버만 없음", "파일만 없음"]))
    L.append(f"\n39개 정적 특징이 모두 (거의) 같은 건: {sum(eq_by_row.values())}/{len(ids)}")
    fail = [k for k in keys if k in featB and not featB[k].get("static_ok")]
    if fail:
        L.append(f"서버 추출 실패: {len(fail)}건")
    L.append("\n이름 특징 7개(name_*)는 입력 파일에 원래 값이 없어(열이 없음) 비교하지 못했다. 아래 점수 계산에는 서버의 이름 특징 묶음으로 계산한 값을 넣었다.\n")

    # ---- 4. Full 점수 대조 ----
    L += ["## 4. Full 점수 대조 — (가) 파일의 특징 그대로 (나) 동적만 이번 값", ""]
    model, feats, cat, groups = s6_full.load_full(cfg)
    rows4 = [featB[k] for k in ids]
    nf = s6_full.name_features(cfg["name_bundle"], [r["eco"] for r in rows4], [r["name"] for r in rows4], groups["name_"])

    def mk(dynsrc):
        out_rows = []
        for i, r in enumerate(rows4):
            k = r["id"]
            row = {f: csv_val(tr.loc[k, f]) for f in groups["static_"]}
            d = dynsrc(r)
            row.update({f: d[f] for f in groups["dyn_"]})
            row.update({f: nf.loc[i, f] for f in groups["name_"]})
            out_rows.append(row)
        return s6_full.build_matrix(feats, cat, out_rows)
    XA, eA = mk(lambda r: {f: csv_val(tr.loc[r["id"], f]) for f in groups["dyn_"]})
    XB, eB = mk(lambda r: r["dyn"])
    okm = np.array([not a and not b for a, b in zip(eA, eB)])
    pA, rA = s6_full.score(model, XA[okm].reset_index(drop=True))
    pB, rB = s6_full.score(model, XB[okm].reset_index(drop=True))
    eco = np.array([r["eco"] for r in rows4])[okm]
    dP, dR = pB - pA, rB - rA
    rows = []
    for e in ECOS + ["all"]:
        m = np.ones(len(eco), bool) if e == "all" else eco == e
        qp, qr = q(dP[m]), q(dR[m])
        rows.append([ETXT[e], int(m.sum()), f4(qp.get("min")), f4(qp.get("p5")), f4(qp.get("median")), f4(qp.get("p95")), f4(qp.get("max")),
                     int((dP[m] > 0).sum()), int((dP[m] < 0).sum()), int((dP[m] == 0).sum()), f4(qr.get("median")), f4(float(np.abs(dP[m]).max()) if m.any() else None)])
    L.append(f"(가) 정적 30개 = 파일 값, 동적 49개 = 파일 값, 이름 7개 = 서버 계산(파일에 없음). (나) 동적 49개만 이번 실행 값. 범주형 결측으로 빠진 건 {int((~okm).sum())}건.")
    L.append("(가)(나) 모두 같은 이름 특징을 썼다(서버의 이름 특징 묶음으로 계산한 값; 입력 파일에 이름 특징이 없어서).\n")
    L.append(tbl(rows, ["생태계", "n", "B−A 최소", "p5", "중앙값", "p95", "최대", "B>A", "B<A", "B=A", "로짓 B−A 중앙값", "|B−A| 최대"]))
    thf = {k: v for k, v in cfg["thresholds_full_reference"].items() if not k.startswith("_")}
    L.append("\nFull 참고 기준(단독 Full) 넘는 건수 (가)→(나): " + ", ".join(f"{k} {int((pA >= v).sum())}→{int((pB >= v).sum())}" for k, v in thf.items()))
    pd.DataFrame({"id": [r["id"] for r, o in zip(rows4, okm) if o], "eco": eco, "pA": pA, "pB": pB, "rawA": rA, "rawB": rB}).to_csv(
        os.path.join(out, "k3_full_ab.csv"), index=False)
    L.append("")

    # ---- 5. 6단계 처음부터 끝까지 ----
    L += ["## 5. 6단계 처음부터 끝까지: 결합 점수와 결합 기준 4개 (오탐 추정치)", ""]
    L.append("정적·이름 특징과 토큰은 서버 추출기·토큰화로, CNN 5폴드·결합기는 본 가동 그대로. (가) 동적 = 파일의 원래 값, (나) 동적 = 이번 실행 값. "
             "학습에 쓰이지 않은 정상 표본이므로 넘는 건수가 오탐 추정치다.")
    L.append("(가)(나) 모두 같은 이름 특징을 썼다(서버의 이름 특징 묶음으로 계산한 값). 정적 특징·토큰·CNN 점수도 (가)(나)가 같다(같은 실행의 값).\n")
    rows = []
    for e in ECOS + ["all"]:
        for lab, fin in (("(가) 원래 동적", finA), ("(나) 이번 동적", finB)):
            ks = [k for k in ids if (e == "all" or tr.loc[k, "ecosystem"] == e) and k in fin]
            comb = [fin[k] for k in ks if fin[k].get("combined") is not None]
            r = [ETXT[e], lab, len(ks), len(comb)]
            for key, _ in TH:
                c = sum(1 for x in comb if (x.get("alerts") or {}).get(key))
                r.append(f"{c} ({100 * c / len(comb):.1f}%)" if comb else "-")
            r.append(sum(1 for k in ks if fin[k].get("combined") is None))
            rows.append(r)
    L.append(tbl(rows, ["생태계", "동적", "채점 대상", "결합 점수 있음", "5% 넘음", "1% 넘음", "0.2% 넘음", "0.1% 넘음", "결합 점수 없음"]))
    cA = np.array([finA[k]["combined"] if k in finA and finA[k].get("combined") is not None else np.nan for k in ids])
    cB = np.array([finB[k]["combined"] if k in finB and finB[k].get("combined") is not None else np.nan for k in ids])
    both = ~np.isnan(cA) & ~np.isnan(cB)
    d = cB[both] - cA[both]
    qd = q(d)
    L.append(f"\n결합 점수 (나)−(가): 중앙값 {f4(qd.get('median'))}, p5 {f4(qd.get('p5'))}, p95 {f4(qd.get('p95'))}, 최소 {f4(qd.get('min'))}, 최대 {f4(qd.get('max'))} (n={qd['n']})")
    flips = {}
    for key, lab in TH:
        a_ = np.array([bool((finA.get(k) or {}).get("alerts", {}).get(key)) for k in ids])
        b_ = np.array([bool((finB.get(k) or {}).get("alerts", {}).get(key)) for k in ids])
        flips[lab] = (int((~a_ & b_).sum()), int((a_ & ~b_).sum()))
    L.append("기준별로 (가)에서는 안 넘고 (나)에서만 넘은 / (가)에서만 넘은 건: " + ", ".join(f"{k} {v[0]} / {v[1]}" for k, v in flips.items()))
    cnn = json.load(open(f"{R3}/s6B/cnn_report.json", encoding="utf-8"))
    L.append(f"CNN 회귀 검사(매 실행 처음): {json.dumps(cnn.get('regression', cnn), ensure_ascii=False)[:300]}")
    L.append("")

    # ---- 6. 원래 동적 결과가 없던 14건 ----
    L += ["## 6. 원래 동적 결과가 없던 건이 이번에는 결과가 나왔는가", ""]
    miss = [k for k in keys if str(tr.loc[k, "dyn_is_missing"]).lower() == "true"]
    rows = []
    for k in miss:
        st = dl[k]["status"]
        if st != "ok":
            rows.append([ETXT[tr.loc[k, "ecosystem"]], f"실행 안 함 (내려받기 {st})", "-", "-"])
            continue
        r = runs.get(k, {})
        got = featB.get(k, {}).get("dyn", {})
        ph = "/".join(p for p in ("inst", "imp", "exec") if got.get(f"dyn_{p}_present")) or "없음"
        rows.append([ETXT[tr.loc[k, "ecosystem"]], r.get("status", "-"), "있음" if got.get("dyn_is_missing") is False else "없음", ph])
    L.append(f"원래 dyn_is_missing 인 {len(miss)}건 (이름은 넣지 않음):\n")
    L.append(tbl(rows, ["생태계", "이번 실행 상태", "이번 동적 결과", "완료된 단계(inst/imp/exec)"]))
    got_n = sum(1 for r in rows if r[2] == "있음")
    L.append(f"\n이번에 결과가 나온 것: {got_n}/{len(miss)}")
    open(os.path.join(out, "k3_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(os.path.join(out, "k3_report.md"))


_MF = None


def cfg_model_feats():
    global _MF
    if _MF is None:
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(); m.load_model("/srv/detect/inputs/stage6/model/a_default_86_full.cbm")
        _MF = set(m.feature_names_)
    return _MF


if __name__ == "__main__":
    main()
