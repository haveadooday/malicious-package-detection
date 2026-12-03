#!/usr/bin/env python3
"""크기 신호 통제: (a) 86피처 + seq_len + oov_ratio = 88피처 CatBoost 재학습.
**dev 전용 — test 를 읽지 않는다.**

목적: 결합 C 의 이득 중 **크기 신호(토큰 길이·사전밖 비율)로 설명되는 몫**을 본다.
기본값, 시드 42, 113,251행(토큰 입력 있는 행), 같은 5겹.

추가 두 피처
  seq_len   : 토큰 시퀀스 길이 (2~2048)
  oov_ratio : n_unk / seq_len  (행별 사전밖 토큰 비율)
  ※ 대조 실험(2변수 로지스틱)이 쓴 것과 같은 정의다. n_unk 원값도 함께 넣지 않는다 —
     길이와 비율 두 신호만 통제하는 것이 목적이기 때문이다.

  $ python size_control.py --out size_control
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_catboost as T

SEED = 42
CAT_COL = "static_parse_method"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--seqlen", default="seqlen_nunk.parquet")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--out", default="size_control")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("입력")
    for q in (a.features, a.freeze, a.seqlen):
        print(f"  {sha(q)}  {q}")

    fz = json.load(open(a.freeze, encoding="utf-8"))
    A = fz["models"]["a_default_86"]["features"]
    dev = pd.read_parquet(a.features)
    if "split" in dev.columns and set(dev["split"].unique()) != {"dev"}:
        sys.exit("dev 전용 파일이 아니다")
    feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    feat, cats = T.apply_drop(feat, cats, a.drop_cols)
    if list(feat) != A:
        sys.exit(f"피처셋이 동결 목록과 다르다: {len(feat)} vs {len(A)}")
    print(f"기준 피처 {len(A)}개 확인 "
          f"({fz['models']['a_default_86']['feature_sha256'][:16]}…)")

    sl = pd.read_parquet(a.seqlen)
    if set(sl.columns) != {"sha256", "seq_len", "n_unk"}:
        sys.exit(f"seqlen 파일 컬럼이 셋이 아니다: {list(sl.columns)}")
    sl["oov_ratio"] = (sl["n_unk"].to_numpy(np.float64)
                       / np.maximum(1.0, sl["seq_len"].to_numpy(np.float64)))
    d = dev.merge(sl[["sha256", "seq_len", "oov_ratio"]], on="sha256",
                  how="inner")
    if len(d) != len(sl):
        sys.exit(f"조인 {len(d)} != {len(sl)}")
    print(f"113,251행 한정: {len(d):,} (악성 {int((d.label == 1).sum()):,} / "
          f"정상 {int((d.label == 0).sum()):,})")

    EXTRA = ["seq_len", "oov_ratio"]
    B = A + EXTRA
    print(f"88피처 = 86 + {EXTRA}")
    y = d["label"].to_numpy().astype(int)
    fold = d["fold"].to_numpy()
    cf = [CAT_COL] if CAT_COL in B else None

    def oof(feats, tag):
        from catboost import CatBoostClassifier
        o = np.full(len(y), np.nan)
        X = d[feats].copy()
        X[CAT_COL] = X[CAT_COL].astype("string").fillna(T.NA_CAT).astype(str)
        for c in feats:
            if c != CAT_COL:
                X[c] = T.to_f32(X[c])
        rp = None
        for f in sorted(np.unique(fold)):
            te = fold == f
            t0 = time.time()
            m = CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1,
                                   allow_writing_files=False)
            m.fit(X.loc[~te, feats], y[~te], cat_features=cf)
            o[te] = m.predict_proba(X.loc[te, feats])[:, 1]
            if rp is None:
                ap = m.get_all_params()
                rp = {k: ap.get(k) for k in
                      ("learning_rate", "depth", "iterations", "l2_leaf_reg",
                       "border_count", "bootstrap_type", "subsample",
                       "grow_policy", "random_seed")}
                rp["train_rows"] = int((~te).sum())
            print(f"  {tag} fold {f}: {time.time() - t0:.0f}s", flush=True)
        if np.isnan(o).any():
            sys.exit(f"{tag}: OOF 결측")
        return o, rp

    print("\n[86피처 재학습 — 113,251행 한정 기준선]")
    o86, rp86 = oof(A, "86")
    print("\n[88피처 = 86 + 크기 신호 2개]")
    o88, rp88 = oof(B, "88")

    for nm, o in (("cat86_subset", o86), ("cat88_size", o88)):
        pd.DataFrame({"sha256": d["sha256"], "fold": fold,
                      "y_true": y.astype(np.int8), "score": o}).to_parquet(
            os.path.join(a.out, f"dev_oof_{nm}.parquet"), index=False)
    meta = {"seed": SEED, "rows": int(len(d)),
            "base_features": A, "extra_features": EXTRA,
            "n_features_base": len(A), "n_features_full": len(B),
            "cat_features": cf,
            "oov_ratio_def": "n_unk / max(1, seq_len)  (행별 비율)",
            "resolved_params_86": rp86, "resolved_params_88": rp88,
            "inputs": {q: sha(q) for q in (a.features, a.freeze, a.seqlen)},
            "dev_only": True,
            "note": ("결합 C 의 이득 중 크기 신호로 설명되는 몫을 보기 위한 통제 모델. "
                     "86피처 기준선도 같은 113,251행에서 다시 학습해 행 집합을 맞췄다.")}
    with open(os.path.join(a.out, "size_control.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n산출물: {a.out}/dev_oof_cat86_subset.parquet, "
          f"dev_oof_cat88_size.parquet, size_control.json")
    print(f"  해석된 learning_rate 86={rp86['learning_rate']} "
          f"88={rp88['learning_rate']} (학습 행 수 동일이므로 같아야 한다)")
    print("test 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
