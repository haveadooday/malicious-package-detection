#!/usr/bin/env python3
"""6단계 CatBoost Full (a) 단계 (venv_detect). 기준과 모델은 바꾸지 않는다. 특징을 보정하거나 빼지 않는다.
- 모델 파일 sha256 대조 뒤 불러온다. 행렬 열은 모델에 저장된 feature_names_ 의 이름·순서 그대로 만든다.
- 모델이 요구하는 열이 입력에 없으면(키 없음) 멈춘다(종료 코드 3). 값이 None/NaN 이면 결측(NaN) — 모델 nan_mode 에 맡긴다.
- 범주형(static_parse_method)은 str. 결측이면 모델 파일에 표기가 없어 정하지 않고 그 행을 채점하지 않는다.
- 이름 특징은 본 가동과 같은 묶음(compute_name_features), npm 범위 이름은 '@scope@name' 표기로 계산(본 가동 Scorer 와 같음).
입력 JSONL: s6_feat.py 출력 (또는 같은 꼴: id, eco, name, static{}, dyn{})
출력 JSONL: {"id", "full_ok", "full_error", "p_full", "raw_full"}
사용: python -I -B s6_full.py CONFIG IN.jsonl OUT.jsonl
"""
import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd


class FeatureMismatch(Exception):
    pass


def load_full(cfg):
    from catboost import CatBoostClassifier
    fm = cfg["full_model"]
    h = hashlib.sha256(open(fm["path"], "rb").read()).hexdigest()
    if h != fm["sha256"]:
        raise SystemExit(f"Full 모델 sha256 불일치: {h}")
    m = CatBoostClassifier()
    m.load_model(fm["path"])
    feats = list(m.feature_names_)
    cat = [feats[i] for i in m.get_cat_feature_indices()]
    if len(feats) != fm["n_features"] or cat != fm["categorical"]:
        raise FeatureMismatch(f"모델 특징 수·범주형이 설정과 다름: {len(feats)} {cat}")
    groups = {p: [f for f in feats if f.startswith(p)] for p in ("static_", "name_", "dyn_")}
    if sum(len(v) for v in groups.values()) != len(feats) or [len(groups[p]) for p in ("static_", "name_", "dyn_")] != [30, 7, 49]:
        raise FeatureMismatch(f"모델 특징 묶음이 30/7/49 가 아님: {[len(v) for v in groups.values()]}")
    return m, feats, set(cat), groups


def name_features(bundle, ecos, names, want):
    sys.path.insert(0, bundle)
    import compute_name_features as cnf
    fname = [n.replace("/", "@") if e == "npm" else n for e, n in zip(ecos, names)]   # 본 가동 Scorer.feature_name 과 같음
    df = cnf.extract_features(pd.DataFrame({"ecosystem": ecos, "package_name": fname}), bundle)
    missing = [c for c in want if c not in df.columns]
    if missing:
        raise FeatureMismatch(f"이름 특징 묶음에 모델 열이 없음: {missing}")
    return df[want].reset_index(drop=True)


def _num(v):
    if v is None:
        return np.nan
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    f = float(v)
    return np.nan if math.isnan(f) else f


def build_matrix(feats, cat, rows):
    """rows: [{f: value}] (86개 키가 모두 있어야 한다). 반환: (DataFrame[feats], [행별 오류 또는 None])"""
    errs = [None] * len(rows)
    cols = {}
    for f in feats:
        vals = []
        for k, r in enumerate(rows):
            if f not in r:
                raise FeatureMismatch(f"입력에 모델 열이 없음: {f}")
            v = r[f]
            if f in cat:
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    errs[k] = f"categorical_missing:{f}"
                    vals.append("")
                else:
                    vals.append(str(v))
            else:
                vals.append(_num(v))
        cols[f] = vals if f in cat else np.array(vals, dtype=np.float32)
    return pd.DataFrame(cols)[feats], errs


def score(model, X):
    p = model.predict_proba(X)[:, 1]
    raw = model.predict(X, prediction_type="RawFormulaVal")
    return np.asarray(p, float), np.asarray(raw, float)


def main():
    cfg_p, inp, outp = sys.argv[1:4]
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    try:
        model, feats, cat, groups = load_full(cfg)
        recs = [json.loads(x) for x in open(inp, encoding="utf-8") if x.strip()]
        out = []
        good = [r for r in recs if r.get("static_ok") and r.get("dyn") is not None]
        nf = name_features(cfg["name_bundle"], [r["eco"] for r in good], [r["name"] for r in good], groups["name_"]) if good else None
        rows = []
        for k, r in enumerate(good):
            row = {f: r["static"][f] for f in groups["static_"] if f in r["static"]}
            row.update({f: r["dyn"][f] for f in groups["dyn_"] if f in r["dyn"]})
            row.update({f: nf.loc[k, f] for f in groups["name_"]})
            rows.append(row)
        if rows:
            X, errs = build_matrix(feats, cat, rows)
            ok_idx = [k for k, e in enumerate(errs) if e is None]
            p = raw = None
            if ok_idx:
                p, raw = score(model, X.iloc[ok_idx])
            pm = {k: (float(p[i]), float(raw[i])) for i, k in enumerate(ok_idx)}
            for k, r in enumerate(good):
                if k in pm:
                    out.append({"id": r["id"], "full_ok": True, "full_error": None, "p_full": pm[k][0], "raw_full": pm[k][1]})
                else:
                    out.append({"id": r["id"], "full_ok": False, "full_error": errs[k], "p_full": None, "raw_full": None})
        good_ids = {r["id"] for r in good}
        for r in recs:
            if r["id"] not in good_ids:
                why = "static_failed" if not r.get("static_ok") else "no_dynamic_input"
                out.append({"id": r["id"], "full_ok": False, "full_error": why, "p_full": None, "raw_full": None})
    except FeatureMismatch as e:
        print(f"STOP 특징 불일치: {e}", flush=True)
        sys.exit(3)
    order = {r["id"]: i for i, r in enumerate(recs)}
    out.sort(key=lambda o: order[o["id"]])
    with open(outp, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"full scored {sum(o['full_ok'] for o in out)}/{len(out)}", flush=True)


if __name__ == "__main__":
    main()
