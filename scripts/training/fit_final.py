#!/usr/bin/env python3
"""튜닝된 catboost를 재학습해 **모델 파일로 저장**한다.

tune_catboost.py는 OOF 예측만 남기고 적합된 모델을 버렸다 (save_model 호출 누락).
하이퍼파라미터·피처셋·seed·fold가 모두 남아 있으므로 재학습으로 복원한다.

  python fit_final.py --features dev_features.parquet \
      --drop-cols name_in_reference,dist_format --seed 42 \
      --params tuning_report/best_params.csv \
      --ref-oof tuning_report/oof_tuned/catboost_tuned.parquet \
      --out tuning_report/models

산출물:
  fold0.cbm ~ fold4.cbm  fold별 모델 (OOF 재현·fold 앙상블 추론용)
  full.cbm               dev 전체 학습 모델 (배포용. fold 모델과 다른 물건이다)
  model_meta.json        피처 순서·범주형 목록·파라미터·seed·버전·파일 sha256
  oof_refit.parquet      재학습 OOF + 기존 OOF와의 행 단위 차이 보고

model_meta.json의 피처 **순서**가 중요하다. 추론 때 컬럼 순서가 어긋나면
예외 없이 조용히 틀린 점수가 나온다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_catboost as T          # 피처 조립/지표는 한 구현만 쓴다


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_params(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    row = pd.read_csv(path).iloc[0].to_dict()
    out = {}
    for k, v in row.items():
        if isinstance(v, float) and float(v).is_integer() and k in (
                "depth", "iterations", "border_count"):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def main():
    p = argparse.ArgumentParser(description="튜닝된 catboost 재학습 + 모델 저장")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--params", default="tuning_report/best_params.csv")
    p.add_argument("--ref-oof", default="tuning_report/oof_tuned/catboost_tuned.parquet")
    p.add_argument("--out", default="tuning_report/models")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--no-folds", dest="do_folds", action="store_false")
    p.add_argument("--no-full", dest="do_full", action="store_false")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from catboost import CatBoostClassifier
    import catboost

    params = load_params(a.params)
    print(f"파라미터 ({a.params}): {json.dumps(params, ensure_ascii=False)}")

    if a.features and os.path.exists(a.features):
        dev = pd.read_parquet(a.features)
        feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    else:
        dev, feat, cats = T.build_features(a.data_dir)
    feat, cats = T.apply_drop(feat, cats, a.drop_cols)
    T.check_featset(feat, cats)
    if len(dev) != T.DEV_ROWS:
        sys.exit(f"dev 행수 {len(dev)}, 기대값 {T.DEV_ROWS}")
    y = dev["label"].to_numpy()
    fold = dev["fold"].to_numpy()
    print(f"dev {len(dev):,}행 / 악성 {int((y == 1).sum()):,} / 피처 {len(feat)}개")

    meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "catboost": catboost.__version__,
            "params": params, "seed": a.seed,
            "features_in_order": feat, "n_features": len(feat),
            "cat_features": cats, "dropped": a.drop_cols,
            "dev_rows": int(len(dev)), "n_pos": int((y == 1).sum()),
            "models": {}}

    oof = np.full(len(dev), np.nan)
    if a.do_folds:
        print("\n[1] fold 모델 5개 학습/저장")
        for f in sorted(np.unique(fold)):
            t0 = time.time()
            te = fold == f
            mdl = CatBoostClassifier(**params, random_seed=a.seed, verbose=0,
                                     thread_count=-1, allow_writing_files=False)
            mdl.fit(dev.loc[~te, feat], y[~te], cat_features=cats)
            oof[te] = mdl.predict_proba(dev.loc[te, feat])[:, 1]
            fp = os.path.join(a.out, f"fold{int(f)}.cbm")
            mdl.save_model(fp)
            meta["models"][f"fold{int(f)}.cbm"] = {
                "sha256": sha256_file(fp), "bytes": os.path.getsize(fp),
                "train_rows": int((~te).sum()), "tree_count": mdl.tree_count_}
            print(f"  fold {f}: {time.time() - t0:.0f}s -> {fp} "
                  f"({os.path.getsize(fp) / 1e6:.1f}MB, trees {mdl.tree_count_})",
                  flush=True)

        m = T.metrics(y, oof, a.fpr)
        print(f"재학습 OOF 지표: {m}")
        meta["refit_oof_metrics"] = m
        pd.DataFrame({"sha256": dev["sha256"], "fold": fold, "y_true": y.astype(np.int8),
                      "score": oof, "y_pred_proba": oof}).to_parquet(
            os.path.join(a.out, "oof_refit.parquet"), index=False)

        if a.ref_oof and os.path.exists(a.ref_oof):
            ref = pd.read_parquet(a.ref_oof)
            j = dev[["sha256"]].merge(ref, on="sha256", how="left")
            r = j["y_pred_proba"].to_numpy(float)
            d = np.abs(oof - r)
            rm = T.metrics(y, r, a.fpr)
            print("\n기존 OOF와 비교 (같은 seed/파라미터이므로 거의 같아야 한다)")
            print(f"  Pearson        {np.corrcoef(oof, r)[0, 1]:.6f}")
            print(f"  최대 |차이|     {d.max():.6f}")
            print(f"  평균 |차이|     {d.mean():.6f}")
            for k in m:
                print(f"  {k:16} 기존 {rm[k]:.6f} / 재학습 {m[k]:.6f} "
                      f"(차이 {m[k] - rm[k]:+.6f})")
            meta["vs_ref_oof"] = {"max_adiff": float(d.max()),
                                  "mean_adiff": float(d.mean()),
                                  "pearson": float(np.corrcoef(oof, r)[0, 1]),
                                  "ref_metrics": rm}
            if d.max() > 0.05:
                print("경고: 최대 차이가 0.05를 넘는다 — 파라미터/피처셋/seed를 확인할 것")

    if a.do_full:
        print("\n[2] dev 전체 학습 모델 (배포용)")
        t0 = time.time()
        full = CatBoostClassifier(**params, random_seed=a.seed, verbose=0,
                                  thread_count=-1, allow_writing_files=False)
        full.fit(dev[feat], y, cat_features=cats)
        fp = os.path.join(a.out, "full.cbm")
        full.save_model(fp)
        meta["models"]["full.cbm"] = {
            "sha256": sha256_file(fp), "bytes": os.path.getsize(fp),
            "train_rows": int(len(dev)), "tree_count": full.tree_count_,
            "note": "dev 전체 학습. OOF 평가에 쓰면 자기 데이터를 예측하는 셈이다"}
        print(f"  {time.time() - t0:.0f}s -> {fp} "
              f"({os.path.getsize(fp) / 1e6:.1f}MB, trees {full.tree_count_})")
        # 적재 검증: 저장한 파일을 다시 읽어 같은 점수가 나오는지
        chk = CatBoostClassifier()
        chk.load_model(fp)
        s1 = full.predict_proba(dev[feat].head(1000))[:, 1]
        s2 = chk.predict_proba(dev[feat].head(1000))[:, 1]
        assert np.allclose(s1, s2), "저장/적재 후 점수가 달라졌다"
        print("  적재 검증 OK (저장본과 메모리 모델의 점수 일치)")
        imp = pd.DataFrame({"feature": feat,
                            "importance": full.get_feature_importance()}
                           ).sort_values("importance", ascending=False)
        imp.to_csv(os.path.join(a.out, "feature_importance.csv"), index=False)
        print("  상위 10 피처:")
        print(imp.head(10).to_string(index=False))

    with open(os.path.join(a.out, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n산출물: {os.path.abspath(a.out)}")
    for k, v in meta["models"].items():
        print(f"  {k:12} {v['bytes'] / 1e6:6.1f}MB  sha256 {v['sha256'][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
