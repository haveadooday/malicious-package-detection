#!/usr/bin/env python3
"""K3 보강 1·2·3 (2026-11-27 사용자 지시). 계산과 읽기만 — 패키지를 실행하지 않는다. 기준·모델·특징은 바꾸지 않는다.
보강 1: (가)(나) 결합 기준 통과 건수를 생태계별로.
보강 2: 같은 표본의 오프라인 결합 점수(tok_cnn_ref_200.parquet ref_s_blend5)와 대조.
보강 3: 논문용 요약 — 11-25 재현 검증 1(198건)과 같은 항목은 나란히.
사용: /opt/detect/venv_detect/bin/python -I -B k3_supplement.py OUT.md [NAMES.parquet]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from tabulate import tabulate

sys.path.insert(0, "/srv/detect/ops/paper")
from k3_report import csv_val, num  # noqa: E402

R3 = "/srv/detect/data/repro3"
R1 = "/srv/detect/reports/repro/2026-11-25_repro1"
ECOS = ["npm", "pypi", "gem"]
ET = {"npm": "npm", "pypi": "PyPI", "gem": "RubyGems", "all": "전체"}
TH = [("fpr_5pct", "5%"), ("fpr_1pct", "1%"), ("fpr_0.2pct", "0.2%"), ("fpr_0.1pct", "0.1%")]
BEH = ["shell_exec", "sensitive_access", "etc_passwd_access", "nonstd_port"]
NOTREP = ["unique_ip_count", "socket_count", "file_read_count", "file_write_count", "file_delete_count", "write_outside_count", "stdout_len"]
NAME7 = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max", "name_keyboard_typo", "name_contains_popular", "name_length", "name_digit_hyphen_ratio"]


def T(rows, h):
    return tabulate(rows, headers=h, tablefmt="pipe", disable_numparse=True)


def qd(x):
    x = np.asarray([v for v in x if v == v], float)
    return {"n": len(x), "median": float(np.median(x)), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "max": float(x.max()), "min": float(x.min()), "absmax": float(np.abs(x).max()), "up": int((x > 0).sum()), "down": int((x < 0).sum()),
            "zero": int((x == 0).sum())} if len(x) else {"n": 0}


def f(v, nd=4):
    return "-" if v is None or v != v else f"{v:+.{nd}f}"


def main():
    out = sys.argv[1]
    names_p = sys.argv[2] if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else None
    cfg = json.load(open("/srv/detect/stage6/stage6_config.json", encoding="utf-8"))
    thc = {k: v for k, v in cfg["thresholds_combined"].items() if not k.startswith("_")}
    tr = pd.read_csv(f"{R3}/unseen_200.csv", dtype={"version": str, "package_name": str})
    keys = [json.loads(x)["key"] for x in open(f"{R3}/download_in.jsonl", encoding="utf-8")]
    tr["key"] = keys
    tr = tr.set_index("key")
    dl = {r["key"]: r for r in map(json.loads, open(f"{R3}/download_out.jsonl", encoding="utf-8"))}
    runs = {r["id"]: r for r in map(json.loads, open(f"{R3}/dyn/run.jsonl", encoding="utf-8"))}
    featB = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/feat.jsonl", encoding="utf-8"))}
    finA = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6A/final.jsonl", encoding="utf-8"))}
    finB = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/final.jsonl", encoding="utf-8"))}
    ref = pd.read_parquet("/srv/detect/inputs/repro/tok_cnn_ref_200.parquet", columns=["sha256", "ecosystem", "status", "has_tokens", "ref_s_cnn5", "ref_s_blend5"]).set_index("sha256")
    ids = [k for k in keys if k in finA and k in featB and featB[k].get("static_ok")]
    eco = {k: tr.loc[k, "ecosystem"] for k in keys}
    L = ["# K3 보강 1·2·3 (논문용)", "", "- 계산과 읽기만. 패키지 이름·코드는 넣지 않았다. 판정 기준·모델·추출기는 그대로.",
         "- (가) = 6단계 처음부터 끝까지, 동적만 파일의 원래 값 / (나) = 같은데 동적이 이번 실행 값 (정적·이름·토큰·CNN 은 (가)(나) 같음: 서버 추출기·서버 이름 묶음·서버 토큰화)", ""]

    # ---------- 보강 1 ----------
    L += ["## 보강 1. 결합 기준 통과 건수 — 생태계별", ""]
    rows = []
    for lab, fin in (("(가) 원래 동적", finA), ("(나) 이번 동적", finB)):
        for e in ECOS + ["all"]:
            ks = [k for k in ids if e == "all" or eco[k] == e]
            r = [lab, ET[e], len(ks)]
            for key, _ in TH:
                c = sum(1 for k in ks if (fin[k].get("alerts") or {}).get(key))
                r.append(f"{c} ({100 * c / len(ks):.1f}%)")
            rows.append(r)
    L.append(T(rows, ["동적", "생태계", "실행·채점 건수", "5% 기준", "1% 기준", "0.2% 기준", "0.1% 기준"]))
    L.append("\n괄호는 그 생태계 실행 건수 대비 비율. 이 표본은 학습에 쓰이지 않은 정상 패키지이므로 넘는 건수가 오탐 추정치다.\n")

    # ---------- 보강 2 ----------
    L += ["## 보강 2. 오프라인 결합 점수(ref_s_blend5)와 대조", ""]
    L.append("ref_s_blend5 = 같은 패키지의 오프라인 결합 점수(tok_cnn_ref_200.parquet, 교차검증 CNN 평균). 같은 200건 중 K3 에서 받아 실행한 192건만 비교.\n")
    rows = []
    for e in ECOS + ["all"]:
        ks = [k for k in ids if e == "all" or eco[k] == e]
        rb = [ref.loc[tr.loc[k, "sha256"], "ref_s_blend5"] for k in ks]
        r = [ET[e], len(ks)]
        for key, _ in TH:
            r.append(str(int(sum(1 for v in rb if v == v and v >= thc[key]))))
        r.append(str(sum(1 for v in rb if v != v)))
        rows.append(r)
    L.append(T(rows, ["생태계", "n", "5% 기준", "1% 기준", "0.2% 기준", "0.1% 기준", "ref 없음"]))
    d = {k: finA[k]["combined"] - ref.loc[tr.loc[k, "sha256"], "ref_s_blend5"] for k in ids if finA[k].get("combined") is not None}
    rows = []
    for e in ECOS + ["all"]:
        x = qd([v for k, v in d.items() if e == "all" or eco[k] == e])
        if x["n"]:
            rows.append([ET[e], x["n"], f(x["median"]), f(x["p5"]), f(x["p95"]), f(x["min"]), f(x["max"]), f(x["absmax"])])
    L += ["", "(가) 결합 점수 − ref_s_blend5:", "", T(rows, ["생태계", "n", "중앙값", "p5", "p95", "최소", "최대", "|최대|"]), ""]
    # 차이 0.05 넘는 건의 입력 차이
    import importlib
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(); m.load_model("/srv/detect/inputs/stage6/model/a_default_86_full.cbm")
    static30 = [x for x in m.feature_names_ if x.startswith("static_")]
    orig_names = None
    if names_p:
        nm = pd.read_parquet(names_p).drop_duplicates("sha256").set_index("sha256")
        orig_names = nm
    sys.path.insert(0, "/srv/detect/stage6")
    import s6_full
    model, feats, cat, groups = s6_full.load_full(cfg)
    big = [k for k, v in d.items() if abs(v) > 0.05]
    nf = s6_full.name_features(cfg["name_bundle"], [featB[k]["eco"] for k in big], [featB[k]["name"] for k in big], groups["name_"]) if big else None
    cnt = {"정적": 0, "이름": 0, "CNN": 0, "그 밖": 0}
    det = []
    for i, k in enumerate(big):
        sh = tr.loc[k, "sha256"]
        st_diff = [c for c in static30 if not _same(num(featB[k]["static"].get(c)), num(tr.loc[k, c]))]
        cnn_d = abs((finA[k].get("s_cnn5") if finA[k].get("s_cnn5") is not None else np.nan) - ref.loc[sh, "ref_s_cnn5"])
        cnn_diff = (cnn_d > 0.002) if cnn_d == cnn_d else (finA[k].get("s_cnn5") is None) != (ref.loc[sh, "ref_s_cnn5"] != ref.loc[sh, "ref_s_cnn5"])
        nm_diff = None
        if orig_names is not None and sh in orig_names.index:
            nm_diff = [c for c in NAME7 if not _same(num(nf.loc[i, c]), num(csv_val(orig_names.loc[sh, f"orig__{c}"])))]
        tags = []
        if st_diff:
            tags.append("정적")
        if nm_diff:
            tags.append("이름")
        if cnn_diff:
            tags.append("CNN")
        for t_ in tags:
            cnt[t_] += 1
        if not tags:
            cnt["그 밖"] += 1
        det.append([ET[eco[k]], f(d[k]), ", ".join(tags) or ("그 밖" if nm_diff is not None else "그 밖(이름 미확인)"), len(st_diff),
                    "-" if nm_diff is None else len(nm_diff), f"{cnn_d:.4f}" if cnn_d == cnn_d else "토큰 유무 다름"])
    L.append(f"차이가 0.05 를 넘는 건: {len(big)}건. 어느 입력이 달랐는지(한 건에 여러 개 가능): 정적 {cnt['정적']}건, 이름 {cnt['이름']}건"
             + ("" if orig_names is not None else "(이름 원래 값 파일이 아직 없어 판단 못 함 — 올라오면 다시 낸다)") +
             f", CNN {cnt['CNN']}건, 그 밖 {cnt['그 밖']}건")
    L.append("정적 = 서버 추출 값과 파일 값이 다른 모델 정적 특징이 있음, 이름 = 서버 묶음 값과 원래 값이 다름, CNN = 이번 s_cnn5 와 ref_s_cnn5 차이 > 0.002 (회귀 허용치와 같음).\n")
    if det:
        L.append(T(sorted(det, key=lambda r: -abs(float(r[1]))), ["생태계", "차이", "다른 입력", "다른 정적 특징 수", "다른 이름 특징 수", "|CNN 차이|"]))
    rows = []
    for key, lab in TH:
        a_ = [k for k in ids if (finA[k].get("alerts") or {}).get(key)]
        b_ = [k for k in ids if ref.loc[tr.loc[k, "sha256"], "ref_s_blend5"] >= thc[key]]
        rows.append([lab, len(a_), len(b_), len(set(a_) - set(b_)), len(set(b_) - set(a_))])
    L += ["", T(rows, ["기준", "(가) 넘음", "ref 넘음", "(가)만 넘음", "ref만 넘음"]), ""]

    # ---------- 보강 3 ----------
    L += ["## 보강 3. 논문용 요약", ""]
    k3 = json.load(open(f"{R3}/dyncmp/repro1_report.json", encoding="utf-8")); r1 = json.load(open(f"{R1}/repro1_report.json", encoding="utf-8"))
    fb3 = pd.read_csv(f"{R3}/dyncmp/features_both_present.csv").set_index("feature"); fb1 = pd.read_csv(f"{R1}/features_both_present.csv").set_index("feature")
    s3, s1 = k3["summary_both_present"], r1["summary_both_present"]
    m3, m1 = k3["dyn_is_missing"], r1["dyn_is_missing"]
    L += ["### 1. 전체", "", T([
        ["표본(실행한 건)", f"{r1['ran']} (11-25, 학습 dev 정상)", f"{k3['ran']} (처음 보는 test 정상)"],
        ["양쪽 다 동적 결과 있음", r1["both_present_rows"], k3["both_present_rows"]],
        ["49개 전부 같음", f"{s1['rows_all_49_exact']} / {r1['both_present_rows']}", f"{s3['rows_all_49_exact']} / {k3['both_present_rows']}"],
        ["dyn_is_missing 같음", f"{r1['ran'] - m1['changed']} / {r1['ran']}", f"{k3['ran'] - m3['changed']} / {k3['ran']} (원래 없음→이번 있음 {m3['train_missing_got_present']})"],
        ["네트워크 부류에서 하나라도 다름", s1["rows_with_any_net_diff"], s3["rows_with_any_net_diff"]],
        ["그 밖 부류에서 하나라도 다름", s1["rows_with_any_other_diff"], s3["rows_with_any_other_diff"]],
    ], ["항목", "11-25 재현 검증 1", "K3 (11-26)"]), ""]
    rows = []
    for ph in ("inst", "imp", "exec"):
        for b in BEH:
            fn = f"dyn_{ph}_{b}"
            rows.append([fn, f"{int(fb1.loc[fn, 'exact'])} / {int(fb1.loc[fn, 'n'])}", f"{int(fb3.loc[fn, 'exact'])} / {int(fb3.loc[fn, 'n'])}"])
    L += ["### 2. 행동 유무 특징 일치 (양쪽 다 결과 있는 건)", "", T(rows, ["특징", "11-25 같음", "K3 같음"]), ""]
    rows = []
    for b in NOTREP:
        fn = f"dyn_inst_{b}"
        r_ = [fn]
        for fbx in (fb1, fb3):
            x = fbx.loc[fn]
            r_ += [int(x["different"]), f"{int(x['got_higher'])} / {int(x['got_lower'])}",
                   "-" if pd.isna(x["median_got_minus_train_when_both_differ"]) else f"{x['median_got_minus_train_when_both_differ']:+g}"]
        rows.append(r_)
    L += ["### 3. 설치 단계 개수 특징 7개 (재실행에서 재현되지 않은 것)", "",
          T(rows, ["특징", "11-25 다름", "11-25 이번이 큼/작음", "11-25 차이 중앙값", "K3 다름", "K3 이번이 큼/작음", "K3 차이 중앙값"]),
          "", "차이 중앙값 = 두 값이 다 있고 다를 때 (이번 − 원래)의 중앙값. n = 11-25 198건, K3 181건.", ""]
    rows = []
    for fn in fb3.index:
        if fn.startswith(("dyn_imp_", "dyn_exec_")) and (int(fb3.loc[fn, "different"]) >= 10 or int(fb1.loc[fn, "different"]) >= 10):
            rows.append([fn, int(fb1.loc[fn, "different"]), int(fb3.loc[fn, "different"]),
                         f"{int(fb3.loc[fn, 'got_higher'])} / {int(fb3.loc[fn, 'got_lower'])}"])
    L += ["### 4. import·실행 단계에서 불일치 10건 이상인 특징 (둘 중 하나라도)", "",
          T(rows, ["특징", "11-25 다름 (/198)", f"K3 다름 (/{k3['both_present_rows']})", "K3 이번이 큼/작음"]) if rows else "(없음)", ""]
    # 정적 특징
    scols = [c for c in tr.columns if c.startswith("static_")]
    rows, nz = [], 0
    for c in scols:
        n_ = sum(1 for k in ids if not _same(num(featB[k]["static"].get(c)), num(tr.loc[k, c]), tol=1e-6))
        rows.append([c, "예" if c in static30 else "아니오", n_]); nz += bool(n_)
    L += ["### 5. 정적 특징: 서버 추출 값과 파일 값이 다른 건수 (K3 192건, 실수는 1e-6 이내면 같음으로)", "",
          T([r for r in rows if r[2]] or [["(모두 0건)", "", 0]], ["특징", "모델 86개에 있음", "다른 건수"]),
          f"\n39개 중 다른 것이 있는 특징 {nz}개, 나머지 {len(scols) - nz}개는 0건. 11-25 재현 검증 1 은 정적 특징을 비교하지 않았다(입력 파일에 동적 열만 있었음).", ""]
    # Full 로짓 (나)−(가)
    ab3 = pd.read_csv("/srv/detect/reports/paper/k3/k3_full_ab.csv")
    ab1 = pd.read_csv(f"{R1}/ab/ab_scores.csv")
    fa = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6A/full.jsonl", encoding="utf-8"))}
    fbb = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/full.jsonl", encoding="utf-8"))}
    srv = pd.DataFrame([{"eco": eco[k], "d": fbb[k]["raw_full"] - fa[k]["raw_full"]} for k in ids if fa.get(k, {}).get("raw_full") is not None and fbb.get(k, {}).get("raw_full") is not None])
    rows = []
    for lab, df_, col in (("11-25 (정적 = 서버, 이름 = 서버)", ab1.assign(d=ab1.rawB - ab1.rawA), "d"), ("K3 (정적 = 파일, 이름 = 서버)", ab3.assign(d=ab3.rawB - ab3.rawA), "d"),
                          ("K3 (정적 = 서버, 이름 = 서버)", srv, "d")):
        for e in ECOS + ["all"]:
            x = qd(df_[df_.eco == e][col] if e != "all" else df_[col])
            if x["n"]:
                rows.append([lab if e == "npm" else "", ET[e], x["n"], f(x["median"]), f(x["p5"]), f(x["p95"]), f(x["max"]), f(x["min"]), f"{x['up']} / {x['down']} / {x['zero']}"])
    L += ["### 6. Full 로짓의 (나)−(가) 분포 (동적만 바뀜)", "", T(rows, ["실험", "생태계", "n", "중앙값", "p5", "p95", "최대", "최소", "오름 / 내림 / 같음"]),
          "", "11-25 의 (가)(나) 는 '학습 때 동적 값' / '재실행 동적 값'(승인 9 의 A/B). K3 는 정적 출처를 둘 다 냈다.", ""]
    # 시간 초과·못 받은 건
    to = [eco[k] for k, r in runs.items() if r["status"] == "timeout"]
    nd = [(eco[k], dl[k]["status"], (dl[k].get("detail") or "")[:40]) for k in keys if dl[k]["status"] != "ok"]
    L += ["### 7. 시간 초과·내려받지 못한 건", "", T([
        ["시간 초과 (330초)", "0", ", ".join(f"{ET[e]} {to.count(e)}" for e in ECOS if to.count(e)) or "0"],
        ["내려받지 못함", "npm 1 (HTTP 404), RubyGems 1 (HTTP 404)",
         ", ".join(f"{ET[e]} {sum(1 for x in nd if x[0] == e and x[1] == s)} ({'HTTP 404' if s == 'missing' else '50 MiB 넘음' if s == 'size_cap' else s})"
                   for e in ECOS for s in sorted({x[1] for x in nd}) if sum(1 for x in nd if x[0] == e and x[1] == s))],
    ], ["항목", "11-25 (200건)", "K3 (200건)"]), ""]
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(out)


def _same(a, b, tol=1e-9):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if np.isnan(a) and np.isnan(b):
        return True
    if np.isnan(a) or np.isnan(b):
        return False
    return abs(a - b) <= tol * max(1.0, abs(b))


if __name__ == "__main__":
    main()
