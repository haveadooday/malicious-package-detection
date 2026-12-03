#!/usr/bin/env python3
"""[승인 9] 점수 단위 대조 (2026-11-25). 계산만 한다 — 패키지를 실행하지 않는다. 기준·모델·특징은 바꾸지 않는다.
정적·이름 특징은 6단계 s6_feat 출력(서버 추출기, 본 가동과 같은 경로)을 쓰고, 동적 특징만 둘로 바꿔 Full (a) 점수를 낸다.
  A: 동적 = benign_repro_200.csv 의 학습 때 값      B: 동적 = 이번 재현 실행 값 (extract_dynamic)
행렬은 s6_full.build_matrix (모델 feature_names_ 의 이름·순서, 열이 없으면 멈춤) 로 만든다.
사용: python -I -B score_ab.py CONFIG FEAT_JSONL TRAIN_CSV JOBS_IN OUT_DIR
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/srv/detect/stage6")
import s6_full  # noqa: E402

NOT_REPRO = ["dyn_inst_unique_ip_count", "dyn_inst_socket_count", "dyn_inst_file_read_count", "dyn_inst_file_write_count",
             "dyn_inst_file_delete_count", "dyn_inst_write_outside_count", "dyn_inst_stdout_len"]


def csv_val(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        return True if s == "true" else False if s == "false" else (None if s in ("", "nan", "none") else float(s))
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def q(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "min": float(x.min()), "p5": float(np.percentile(x, 5)), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(x.max()), "mean": float(x.mean())}


def main():
    cfg_p, feat_p, csv_p, jobs_in, out = sys.argv[1:6]
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    feats_rows = [json.loads(x) for x in open(feat_p, encoding="utf-8") if x.strip()]
    tr = pd.read_csv(csv_p, dtype={"version": str, "package_name": str})
    dcols = [c for c in tr.columns if c.startswith("dyn_")]
    keys = [json.loads(x)["key"] for x in open(jobs_in, encoding="utf-8")]
    train_dyn = {k: {c: csv_val(tr.iloc[i][c]) for c in dcols} for i, k in enumerate(keys)}

    model, feats, cat, groups = s6_full.load_full(cfg)
    if sorted(dcols) != sorted(groups["dyn_"]):
        raise SystemExit("학습 CSV 의 동적 열이 모델의 동적 열과 다르다")
    rows = [r for r in feats_rows if r["static_ok"]]
    nf = s6_full.name_features(cfg["name_bundle"], [r["eco"] for r in rows], [r["name"] for r in rows], groups["name_"])

    def mk(dynsrc):
        out_rows = []
        for k, r in enumerate(rows):
            d = dynsrc(r)
            row = {f: r["static"][f] for f in groups["static_"] if f in r["static"]}
            row.update({f: d[f] for f in groups["dyn_"] if f in d})
            row.update({f: nf.loc[k, f] for f in groups["name_"]})
            out_rows.append(row)
        return s6_full.build_matrix(feats, cat, out_rows)

    XA, eA = mk(lambda r: train_dyn[r["id"]])
    XB, eB = mk(lambda r: r["dyn"])
    if any(eA) or any(eB):
        raise SystemExit(f"행 오류: A {sum(map(bool, eA))} B {sum(map(bool, eB))}")
    pA, rA = s6_full.score(model, XA)
    pB, rB = s6_full.score(model, XB)
    eco = np.array([r["eco"] for r in rows])
    dP, dR = pB - pA, rB - rA

    def side(d):
        return {"B>A": int((d > 0).sum()), "B<A": int((d < 0).sum()), "B=A": int((d == 0).sum())}

    rep = {"rows": len(rows), "static_failed": len(feats_rows) - len(rows),
           "diff_logit": {"all": {**q(dR), **side(dR)}, **{e: {**q(dR[eco == e]), **side(dR[eco == e])} for e in ("npm", "pypi", "gem")}},
           "diff_prob": {"all": {**q(dP), **side(dP)}, **{e: {**q(dP[eco == e]), **side(dP[eco == e])} for e in ("npm", "pypi", "gem")}},
           "abs_diff_prob_max": float(np.abs(dP).max()), "abs_diff_logit_max": float(np.abs(dR).max()),
           "A_prob": q(pA), "B_prob": q(pB), "A_logit": q(rA), "B_logit": q(rB),
           "A_prob_by_eco": {e: q(pA[eco == e]) for e in ("npm", "pypi", "gem")},
           "B_prob_by_eco": {e: q(pB[eco == e]) for e in ("npm", "pypi", "gem")}}
    th = {k: v for k, v in cfg["thresholds_full_reference"].items() if not k.startswith("_")}
    rep["full_reference_threshold_counts"] = {k: {"A": int((pA >= v).sum()), "B": int((pB >= v).sum())} for k, v in th.items()}

    top = np.argsort(-np.abs(dP), kind="stable")[:10]
    tl = []
    for i in top:
        a, b = XA.iloc[i], XB.iloc[i]
        diff = []
        for f in groups["dyn_"]:
            va, vb = a[f], b[f]
            if not ((pd.isna(va) and pd.isna(vb)) or va == vb):
                diff.append({"feature": f, "A": None if pd.isna(va) else float(va), "B": None if pd.isna(vb) else float(vb)})
        tl.append({"rank": len(tl) + 1, "eco": str(eco[i]), "pA": float(pA[i]), "pB": float(pB[i]), "d_prob": float(dP[i]),
                   "d_logit": float(dR[i]), "dyn_diffs": diff})
    rep["top10_by_abs_d_prob"] = tl

    imp = model.get_feature_importance()          # 모델 기본(PredictionValuesChange), 데이터 없이 모델에서 계산
    order = np.argsort(-imp, kind="stable")
    rank = {feats[j]: r + 1 for r, j in enumerate(order)}
    rep["importance_type"] = "PredictionValuesChange (CatBoost get_feature_importance 기본값)"
    rep["importance_not_reproduced"] = [{"feature": f, "rank": rank[f], "of": len(feats), "importance": float(imp[feats.index(f)])}
                                        for f in NOT_REPRO]
    rep["importance_top15"] = [{"rank": r + 1, "feature": feats[j], "importance": float(imp[j])} for r, j in enumerate(order[:15])]
    rep["importance_sum_not_reproduced_pct"] = float(sum(imp[feats.index(f)] for f in NOT_REPRO) / imp.sum() * 100)

    os.makedirs(out, exist_ok=True)
    pd.DataFrame({"id": [r["id"] for r in rows], "eco": eco, "pA": pA, "pB": pB, "rawA": rA, "rawB": rB}).to_csv(
        os.path.join(out, "ab_scores.csv"), index=False)
    with open(os.path.join(out, "ab_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
