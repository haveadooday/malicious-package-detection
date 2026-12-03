#!/usr/bin/env python3
"""K3 추가: 이름 특징 불일치의 영향 (2026-11-26 사용자 지시). 계산만 — 패키지를 다시 실행하지 않는다. 기준·모델·특징은 바꾸지 않는다.
K3 의 192건(받아서 실행한 것)에 대해 Full (a_default_86) 점수와 결합 점수를 네 가지로 낸다. 정적 특징은 모두 파일의 원래 값.
  P: 동적 원래 값 + 이름 원래 값 (학습 조건, 기준)    Q: 동적 원래 값 + 이름 묶음 값 (이름만 바뀜)
  R: 동적 이번 값 + 이름 원래 값 (동적만 바뀜)        S: 동적 이번 값 + 이름 묶음 값 (지금 서버)
CNN 점수·결합 방식(2입력/1입력)은 K3 6단계 (나) 실행(s6B/final.jsonl)의 것을 그대로 쓴다(CNN 은 이름·동적 특징을 쓰지 않는다).
결합은 stage6_config.json 의 표준화 값·계수와 ensemble_analysis.logit_predict (6단계와 같은 함수).
사용: /opt/detect/venv_detect/bin/python -I -B k3_names_pqrs.py /srv/detect/data/repro3 NAMES.parquet OUT_DIR
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from tabulate import tabulate

sys.path.insert(0, "/srv/detect/stage6")
sys.path.insert(0, "/srv/detect/ops/paper")
import s6_full  # noqa: E402
from k3_report import csv_val  # noqa: E402

ECOS = ["npm", "pypi", "gem"]
ETXT = {"npm": "npm", "pypi": "PyPI", "gem": "RubyGems", "all": "전체"}
NAME7 = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max", "name_keyboard_typo", "name_contains_popular",
         "name_length", "name_digit_hyphen_ratio"]


def q(x):
    x = np.asarray([v for v in x if v == v], float)
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "median": float(np.median(x)), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "min": float(x.min()), "max": float(x.max()), "absmax": float(np.abs(x).max())}


def f4(v):
    return "-" if v is None or v != v else f"{v:+.4f}" if abs(v) < 100 else f"{v:+.1f}"


def main():
    R3, names_p, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open("/srv/detect/stage6/stage6_config.json", encoding="utf-8"))
    sys.path.insert(0, cfg["cnn"]["code"])
    from ensemble_analysis import logit_predict
    tr = pd.read_csv(f"{R3}/unseen_200.csv", dtype={"version": str, "package_name": str})
    keys = [json.loads(x)["key"] for x in open(f"{R3}/download_in.jsonl", encoding="utf-8")]
    tr["key"] = keys
    tr = tr.set_index("key")
    nm = pd.read_parquet(names_p)
    ocols = [f"orig__{c}" for c in NAME7]
    miss = [c for c in ocols if c not in nm.columns]
    if miss:
        sys.exit(f"이름 원래 값 열이 없다: {miss}")
    nm = nm.drop_duplicates("sha256").set_index("sha256")
    featB = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/feat.jsonl", encoding="utf-8"))}
    finB = {r["id"]: r for r in map(json.loads, open(f"{R3}/s6B/final.jsonl", encoding="utf-8"))}
    ids = [k for k in keys if k in featB and featB[k].get("static_ok")]
    no_name = [k for k in ids if tr.loc[k, "sha256"] not in nm.index]
    ids = [k for k in ids if k not in no_name]
    model, feats, cat, groups = s6_full.load_full(cfg)
    rows = [featB[k] for k in ids]
    bundle = s6_full.name_features(cfg["name_bundle"], [r["eco"] for r in rows], [r["name"] for r in rows], groups["name_"])
    orig = {k: {c: csv_val(nm.loc[tr.loc[k, "sha256"], f"orig__{c}"]) for c in NAME7} for k in ids}

    def mk(dyn_src, name_src):
        out_rows = []
        for i, r in enumerate(rows):
            k = r["id"]
            row = {f: csv_val(tr.loc[k, f]) for f in groups["static_"]}
            d = {f: csv_val(tr.loc[k, f]) for f in groups["dyn_"]} if dyn_src == "orig" else r["dyn"]
            row.update({f: d[f] for f in groups["dyn_"]})
            row.update({f: (orig[k][f] if name_src == "orig" else bundle.loc[i, f]) for f in groups["name_"]})
            out_rows.append(row)
        X, errs = s6_full.build_matrix(feats, cat, out_rows)
        return X, errs
    t2, t1 = cfg["combiner"]["two_input"], cfg["combiner"]["one_input"]

    def combine(p, k):
        fb = finB.get(k) or {}
        if fb.get("combiner") == "two_input" and fb.get("s_cnn5") is not None:
            z = [[(p - t2["catboost_mean"]) / max(1e-12, t2["catboost_std"]), (fb["s_cnn5"] - t2["cnn_mean"]) / max(1e-12, t2["cnn_std"])]]
            return float(logit_predict(np.array(z), np.array(t2["w"]))[0])
        if fb.get("combiner") == "one_input":
            z = [[(p - t1["catboost_mean"]) / max(1e-12, t1["catboost_std"])]]
            return float(logit_predict(np.array(z), np.array(t1["w"]))[0])
        return np.nan
    res = {}
    bad = set()
    for lab, ds, ns in (("P", "orig", "orig"), ("Q", "orig", "bundle"), ("R", "run", "orig"), ("S", "run", "bundle")):
        X, errs = mk(ds, ns)
        bad |= {ids[i] for i, e in enumerate(errs) if e}
        res[lab] = X
    keep = [i for i, k in enumerate(ids) if k not in bad]
    eco = np.array([rows[i]["eco"] for i in keep])
    sc = {}
    for lab, X in res.items():
        p, raw = s6_full.score(model, X.iloc[keep].reset_index(drop=True))
        comb = np.array([combine(float(pp), ids[i]) for pp, i in zip(p, keep)])
        sc[lab] = {"p": p, "raw": raw, "comb": comb}
    # 대조: 서버 6단계 (나) 와 S 의 차이(정적이 파일 값 vs 서버 추출기 값이라는 점만 다름)
    L = ["# K3 추가 — 이름 특징 불일치의 영향 (P/Q/R/S)", "",
         f"- 입력 {os.path.basename(names_p)}: 원래 이름 특징(orig__name_* 7개, Full 이 학습 때 본 값). orig__name_in_reference 는 쓰지 않음",
         f"- 대상: K3 에서 받아 실행하고 서버 정적 추출이 된 {len(ids) + len(no_name)}건 중 이름 원래 값이 있는 {len(ids)}건"
         + (f", 범주형 결측으로 빠진 {len(bad)}건" if bad else "") + f" → {len(keep)}건 ({', '.join(f'{ETXT[e]} {int((eco == e).sum())}' for e in ECOS)})",
         "- 정적 특징 30개 = 파일의 원래 값(네 경우 모두 같음). 동적 49개 = 원래 값(P·Q) 또는 이번 실행 값(R·S). 이름 7개 = 원래 값(P·R) 또는 서버 이름 묶음 값(Q·S)",
         "- CNN 점수와 2입력/1입력 결합 선택은 K3 6단계 (나) 실행의 것 그대로(네 경우 모두 같음). 결합 계수·표준화 값은 stage6_config.json(ANNEX_F) 그대로",
         "- 패키지 이름·코드는 넣지 않았다.", ""]
    L += ["## 1. P 대비 차이 분포", ""]
    for metric, mname in (("raw", "Full 로짓"), ("comb", "결합 점수")):
        rows_t = []
        for lab in ("Q", "R", "S"):
            d = sc[lab][metric] - sc["P"][metric]
            for e in ECOS + ["all"]:
                m = np.ones(len(eco), bool) if e == "all" else eco == e
                k_ = q(d[m])
                if not k_["n"]:
                    continue
                rows_t.append([f"{lab}−P", ETXT[e], k_["n"], f4(k_["median"]), f4(k_["p5"]), f4(k_["p95"]), f4(k_["min"]), f4(k_["max"]), f4(k_["absmax"])])
        L += [f"### {mname}", "", tabulate(rows_t, headers=["차이", "생태계", "n", "중앙값", "p5", "p95", "최소", "최대", "|최대|"], tablefmt="pipe", disable_numparse=True), ""]
    L += ["## 2. 결합 기준 4개를 넘는 건수 (오탐 추정, 이 표본은 모두 정상)", ""]
    TH = [(k, v) for k, v in cfg["thresholds_combined"].items() if not k.startswith("_")]
    rows_t = []
    for lab, desc in (("P", "동적 원래 + 이름 원래 (학습 조건)"), ("Q", "동적 원래 + 이름 묶음"), ("R", "동적 이번 + 이름 원래"), ("S", "동적 이번 + 이름 묶음 (지금 서버)")):
        for e in ECOS + ["all"]:
            m = np.ones(len(eco), bool) if e == "all" else eco == e
            c = sc[lab]["comb"][m]
            n = int((~np.isnan(c)).sum())
            rows_t.append([lab, desc if e == "all" else "", ETXT[e], n] + [f"{int((c >= v).sum())} ({100 * (c >= v).sum() / n:.1f}%)" if n else "-" for _, v in TH])
    L.append(tabulate(rows_t, headers=["경우", "내용", "생태계", "결합 점수 있음"] + [k.replace("fpr_", "").replace("pct", "%") + " 넘음" for k, _ in TH],
                      tablefmt="pipe", disable_numparse=True))
    thf = [(k, v) for k, v in cfg["thresholds_full_reference"].items() if not k.startswith("_")]
    L += ["", "Full 단독 참고 기준(ANNEX_G) 넘는 건수: " + "; ".join(
        f"{lab} " + ", ".join(f"{k.replace('fpr_', '').replace('pct', '%')} {int((sc[lab]['p'] >= v).sum())}" for k, v in thf) for lab in "PQRS"), ""]
    # 기준별로 P 에서 안 넘고 다른 경우에서 넘은 건
    L.append("결합 기준별로 P 에서는 안 넘고 Q/R/S 에서 넘은 건 / P 에서 넘고 Q/R/S 에서 안 넘은 건:")
    for k, v in TH:
        a = sc["P"]["comb"] >= v
        L.append(f"- {k.replace('fpr_', '').replace('pct', '%')}: " + ", ".join(
            f"{lab} +{int((~a & (sc[lab]['comb'] >= v)).sum())}/−{int((a & ~(sc[lab]['comb'] >= v)).sum())}" for lab in "QRS"))
    # 3. 이름 특징 7개별 다른 건수
    L += ["", "## 3. 이름 특징 7개: 원래 값과 묶음 값이 다른 건수", ""]
    rows_t = []
    for c in NAME7:
        o = np.array([np.nan if orig[ids[i]][c] is None else float(orig[ids[i]][c]) for i in keep])
        b = np.array([float(bundle.loc[i, c]) for i in keep])
        diff = ~((np.isnan(o) & np.isnan(b)) | (np.abs(o - b) <= 1e-9))
        r = [c, len(keep), int(diff.sum()), f"{100 * diff.mean():.1f}%"]
        for e in ECOS:
            m = eco == e
            r.append(f"{int(diff[m].sum())}/{int(m.sum())}")
        both = diff & ~np.isnan(o) & ~np.isnan(b)
        r.append(f"{float(np.median(b[both] - o[both])):+.4g}" if both.any() else "-")
        r.append(int((np.isnan(o) & ~np.isnan(b)).sum()))
        rows_t.append(r)
    L.append(tabulate(rows_t, headers=["특징", "n", "다름", "비율", "npm", "PyPI", "Gem", "다를 때 (묶음−원래) 중앙값", "원래 없음·묶음 있음"], tablefmt="pipe", disable_numparse=True))
    anyd = sum(1 for i in keep if any(not ((orig[ids[i]][c] is None) or abs(float(orig[ids[i]][c]) - float(bundle.loc[i, c])) <= 1e-9) for c in NAME7))
    L += ["", f"7개 중 하나라도 다른 건: {anyd}/{len(keep)}", ""]
    # 서버 실제 (나) 와 S 대조
    sv = np.array([finB[ids[i]].get("combined") if finB.get(ids[i]) and finB[ids[i]].get("combined") is not None else np.nan for i in keep], float)
    dd = q(sc["S"]["comb"] - sv)
    L.append(f"참고: S(정적 = 파일 값)와 K3 6단계 (나)(정적 = 서버 추출기 값)의 결합 점수 차이 중앙값 {f4(dd.get('median'))}, |최대| {f4(dd.get('absmax'))} (n={dd['n']}) — 정적 특징 출처만 다르다")
    pd.DataFrame({"id": [ids[i] for i in keep], "eco": eco, **{f"{lab}_{m}": sc[lab][m] for lab in "PQRS" for m in ("p", "raw", "comb")}}).to_csv(
        os.path.join(out, "k3_names_pqrs.csv"), index=False)
    open(os.path.join(out, "k3_names_pqrs.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(os.path.join(out, "k3_names_pqrs.md"))


if __name__ == "__main__":
    main()
