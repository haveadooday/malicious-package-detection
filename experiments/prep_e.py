#!/usr/bin/env python3
"""(e) 튜닝본 dev 산출물 + dev OOF 생태계별 FPR/Recall.

**dev 전용 — test 행을 읽지 않는다.**
FREEZE.md(e422aee6…) 와 test_eval/freeze_inputs.json 은 **읽기만** 한다.
(e) 는 test_eval/freeze_inputs_e.json 에 따로 쓴다 (원본 해시 보존).

하는 일
  1. (a)와 동일한 86개 피처로 (e) dev OOF — 튜닝 v2 최적 설정, seed 42,
     v2와 같은 조건(cap 6000 / patience 100 / inner_frac 0.15, 성분 단위 내부검증)
  2. 튜닝 v2 가 저장한 OOF 와 대조 (재현성 확인)
  3. 임계값 4개 — FREEZE.md 와 같은 규칙
  4. dev 전체 학습 모델: 117,241행 전부 + iterations = OOF 폴드 평균 트리수
     (조기 종료 없음. (a)와 같은 "dev 전체" 조건을 맞추기 위함)
  5. dev OOF 생태계별 실제 FPR·Recall — 모델 (a)·(b)·(e), 동결 임계값에서
     => 생태계별 임계값을 dev 근거로 만들 수 있는지 판정용

실행
  $ python prep_e.py --out test_eval
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import freeze_prep as FP
import tune_catboost as T
import tune_catboost_v2 as V

# 튜닝 v2 trial 135 최적 설정 (tuning_v2/best_params.json). 손으로 바꾸지 않는다.
E_PARAMS = {
    "depth": 12,
    "learning_rate": 0.017093005279387917,
    "l2_leaf_reg": 1.0514672394628661,
    "border_count": 245,
    "random_strength": 3.8990706708442326,
    "grow_policy": "Depthwise",
    "rsm": 0.5227586705023857,
    "min_data_in_leaf": 32,
    "bootstrap_type": "MVS",
    "subsample": 0.5091591347892633,
    "boosting_type": "Plain",
}
E_NAME = "e_tuned_86"
ECO_MODELS = ["a_default_86", "b_static_name_37", E_NAME]


def params_hash(d):
    """설정의 정체성. 키 정렬 + 구분자 고정 JSON 의 sha256."""
    b = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(b).hexdigest()


def eco_table(y, s, eco, thrs, tag):
    """동결 임계값에서 생태계별 실제 FPR·Recall. 임계값을 새로 정하지 않는다."""
    rows = []
    for scope, m in [("전체", np.ones(len(y), bool))] + \
                    [(e, np.asarray(eco) == e) for e in sorted(pd.unique(eco))]:
        yy, ss = y[m], s[m]
        n_pos, n_neg = int((yy == 1).sum()), int((yy == 0).sum())
        for k, t in thrs.items():
            al = ss >= t
            tp = int((al & (yy == 1)).sum())
            fp = int((al & (yy == 0)).sum())
            rows.append({"model": tag, "scope": scope, "limit": k,
                         "threshold": t, "rows": int(m.sum()),
                         "pos": n_pos, "neg": n_neg, "tp": tp, "fp": fp,
                         "recall": tp / n_pos if n_pos else float("nan"),
                         "fpr_actual": fp / n_neg if n_neg else float("nan")})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--out", default="test_eval")
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--ref-oof", default="tuning_v2/oof_tuned_v2",
                   help="튜닝 v2 가 저장한 OOF (대조용, 없으면 건너뜀)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cap", type=int, default=6000)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--inner-frac", type=float, default=0.15)
    p.add_argument("--skip-e", action="store_true",
                   help="(e) 학습을 건너뛰고 생태계별 표만 낸다")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mdir = os.path.join(a.out, "models")
    os.makedirs(mdir, exist_ok=True)

    # 원본 고정 파일은 읽기만 한다 — 해시를 먼저 확인해 둔다
    fz = json.load(open(a.freeze, encoding="utf-8"))
    print(f"고정 입력 {a.freeze} sha256 {FP.sha256_file(a.freeze)}")

    dev = pd.read_parquet(a.features)
    if "split" in dev.columns and set(dev["split"].unique()) != {"dev"}:
        sys.exit(f"dev 전용 파일이 아니다: split={set(dev['split'].unique())}")
    if len(dev) != T.DEV_ROWS:
        sys.exit(f"dev 행수 {len(dev)}, 기대 {T.DEV_ROWS}")
    feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    feat, cats = T.apply_drop(feat, cats, a.drop_cols)
    T.check_featset(feat, cats)
    A = list(feat)
    if len(A) != 86 or cats != ["static_parse_method"]:
        sys.exit(f"(a) 피처셋이 기대와 다르다: {len(A)}개, cats={cats}")
    if FP.feat_hash(A) != fz["models"]["a_default_86"]["feature_sha256"]:
        sys.exit("(a) 피처 목록 해시가 고정 입력과 다르다 — 입력 파일 확인")
    y = dev["label"].to_numpy()
    comp = pd.factorize(dev["component_id"])[0]
    print(f"dev {len(dev):,}행 / 악성 {int((y == 1).sum()):,} / "
          f"성분 {len(np.unique(comp)):,} / (e) 피처 {len(A)}개 ((a)와 동일)",
          flush=True)
    print(f"(e) 설정 sha256 {params_hash(E_PARAMS)}")

    info = None
    if not a.skip_e:
        ep = os.path.join(a.out, f"dev_oof_{E_NAME}.parquet")
        t0 = time.time()
        oof, trees = V.oof_es(dev, A, cats, E_PARAMS, comp, a.seed, a.cap,
                              a.patience, a.inner_frac, tag="(e) ")
        print(f"(e) OOF {time.time() - t0:.0f}s / 트리수 {trees} "
              f"평균 {np.mean(trees):.1f}", flush=True)
        if np.isnan(oof).any():
            sys.exit("(e) OOF 에 결측이 있다")

        # 튜닝 v2 결과와 대조 — 채택 판정의 근거와 같은 모델인지 확인
        ref = None
        for cand in (os.path.join(a.ref_oof, f"seed{a.seed}.parquet"),
                     os.path.join(a.ref_oof, "oof_seed42.parquet"),
                     os.path.join(a.ref_oof, "best_seed42.parquet")):
            if os.path.exists(cand):
                ref = cand
                break
        if ref is None and os.path.isdir(a.ref_oof):
            c = sorted(f for f in os.listdir(a.ref_oof) if f.endswith(".parquet"))
            print(f"  대조 후보: {c}")
            if c:
                ref = os.path.join(a.ref_oof, c[0])
        if ref:
            rf = pd.read_parquet(ref)
            sc = next((c for c in ("score", "y_pred_proba", "oof")
                       if c in rf.columns), None)
            if sc and "sha256" in rf.columns:
                j = pd.DataFrame({"sha256": dev["sha256"], "new": oof}).merge(
                    rf[["sha256", sc]], on="sha256", how="inner")
                dd = np.abs(j["new"].to_numpy() - j[sc].to_numpy())
                print(f"  대조 {os.path.basename(ref)}: {len(j):,}행 "
                      f"최대|차이|={dd.max():.3e} 평균={dd.mean():.3e} "
                      f"Pearson={np.corrcoef(j['new'], j[sc])[0, 1]:.8f}",
                      flush=True)
            else:
                print(f"  대조 건너뜀: {ref} 컬럼 {list(rf.columns)}")
        else:
            print(f"  대조 건너뜀: {a.ref_oof} 없음")

        auc, ap, _ = FP.all_metrics(y, oof, 0.05)
        print(f"(e) dev OOF  AUC={auc:.6f}  AP={ap:.6f}", flush=True)

        thr = {}
        for lim in FP.FPRS:
            t = FP.lowest_threshold_at_fpr(y, oof, lim)
            v = FP.verify_threshold(y, oof, t, lim)
            thr[f"fpr{lim:g}"] = {"threshold": t, "rule": "score >= threshold",
                                  "dev_recall": v["recall"], "dev_tp": v["tp"],
                                  "dev_fp": v["fp"], "dev_fpr_actual": v["fpr"]}
            print(f"  FPR<={lim * 100:g}%: thr={t:.10f} recall={v['recall']:.6f} "
                  f"tp={v['tp']:,} fp={v['fp']:,} 실제FPR={v['fpr'] * 100:.4f}%")

        # dev 전체 학습: 117,241행 전부. 조기 종료가 없으므로 트리수를 고정한다.
        n_it = int(round(float(np.mean(trees))))
        mp = os.path.join(mdir, f"{E_NAME}_full.cbm")
        from catboost import CatBoostClassifier
        mdl = CatBoostClassifier(**E_PARAMS, iterations=n_it,
                                 random_seed=a.seed, verbose=0,
                                 thread_count=-1, allow_writing_files=False)
        t0 = time.time()
        mdl.fit(dev[A], y, cat_features=cats)
        mdl.save_model(mp)
        print(f"(e) dev 전체 학습 {len(dev):,}행 / iterations={n_it} "
              f"(OOF 폴드 평균) / trees={mdl.tree_count_} / "
              f"{time.time() - t0:.0f}s", flush=True)
        rp = {k: mdl.get_all_params().get(k) for k in
              ("learning_rate", "depth", "iterations", "l2_leaf_reg",
               "border_count", "bootstrap_type", "subsample", "grow_policy",
               "rsm", "min_data_in_leaf", "random_strength", "boosting_type",
               "loss_function", "random_seed")}

        info = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "(e) 전용 부속 고정 입력. test_eval/freeze_inputs.json 은 "
                    "건드리지 않았다 (FREEZE.md 는 수정 금지).",
            "freeze_parent": {"file": os.path.basename(a.freeze),
                              "sha256": FP.sha256_file(a.freeze)},
            "dev_rows": int(len(dev)), "dev_pos": int((y == 1).sum()),
            "dev_neg": int((y == 0).sum()), "seed": a.seed,
            "na_cat": T.NA_CAT, "numeric_dtype": "float32",
            "threshold_rule": fz["threshold_rule"],
            "role": "(e) 는 튜닝 효과 확인용이다. 주 보고 모델은 (a) 로 유지하며 "
                    "이 구분은 test 결과와 무관하다. (e) 채택은 dev 규칙"
                    "(쌍대 부트스트랩 + 시드 변동)만으로 확정됐다.",
            "models": {E_NAME: {
                "features": A, "n_features": len(A),
                "feature_sha256": FP.feat_hash(A),
                "feature_matrix_sha256": FP.matrix_hash(dev, A, cats),
                "cat_features": cats,
                "params": E_PARAMS, "params_sha256": params_hash(E_PARAMS),
                "params_source": "tuning_v2/best_params.json (trial 135/148)",
                "oof_procedure": {
                    "early_stopping": True, "cap": a.cap,
                    "od_wait": a.patience, "eval_metric": "PRAUC",
                    "inner_frac": a.inner_frac,
                    "inner_split": "component_id 단위",
                    "fold_trees": trees, "fold_trees_mean": float(np.mean(trees))},
                "full_dev_procedure": {
                    "rows": int(len(dev)), "early_stopping": False,
                    "iterations": n_it,
                    "why": "(a)와 같은 dev 전체 조건을 맞추기 위해 조기 종료 없이 "
                           "OOF 폴드 평균 트리수로 고정했다"},
                "dev_oof_auc": auc, "dev_oof_ap": ap, "thresholds": thr,
                "resolved_params_full_dev": rp,
                "full_model_file": os.path.basename(mp),
                "full_model_sha256": FP.sha256_file(mp),
                "full_model_bytes": os.path.getsize(mp)}}}
        pd.DataFrame({"sha256": dev["sha256"], "fold": dev["fold"],
                      "y_true": y.astype(np.int8), "score": oof}).to_parquet(
            ep, index=False)
        fj = os.path.join(a.out, "freeze_inputs_e.json")
        with open(fj, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        print(f"\nfreeze_inputs_e.json sha256 {FP.sha256_file(fj)}")
        print(f"(e) 모델 파일 sha256 {FP.sha256_file(mp)}")

        # 5모델 예행연습용 합본. 원본 freeze_inputs.json 은 그대로 둔다.
        # test 평가는 이 파일을 쓰지 않는다 — (e) 는 freeze_inputs_e.json 으로만 돈다
        # (1차 산출물 test_result/ 를 건드리지 않기 위함).
        all5 = json.loads(json.dumps(fz))
        all5["note"] = ("예행연습 전용 합본. (a)~(d) 는 freeze_inputs.json"
                        f"({info['freeze_parent']['sha256']}) 에서, (e) 는 "
                        "freeze_inputs_e.json 에서 그대로 옮겼다. "
                        "test 평가에는 쓰지 않는다.")
        all5["models"][E_NAME] = info["models"][E_NAME]
        aj = os.path.join(a.out, "freeze_inputs_all5.json")
        with open(aj, "w", encoding="utf-8") as f:
            json.dump(all5, f, ensure_ascii=False, indent=2)
        print(f"freeze_inputs_all5.json sha256 {FP.sha256_file(aj)} "
              f"(예행연습 전용, 모델 {len(all5['models'])}개)")

    # ---------------- dev OOF 생태계별 FPR·Recall ----------------
    print("\n=== dev OOF 생태계별 (동결 임계값. 새로 정하지 않는다) ===",
          flush=True)
    import eval_test as E
    dv = E.assemble("dev", a.data_dir, a.folds)
    got = set(map(str, pd.unique(dv["split"]))) if "split" in dv.columns else {"dev"}
    if got != {"dev"}:
        sys.exit(f"조립 입력에 dev 외 split 이 있다: {sorted(got)}")
    eco_map = dict(zip(dv["sha256"], dv["ecosystem"]))
    print(f"조립 {len(dv):,}행 / 생태계 {sorted(set(eco_map.values()))}")

    rows = []
    for nm in ECO_MODELS:
        op = os.path.join(a.out, f"dev_oof_{nm}.parquet")
        if not os.path.exists(op):
            print(f"  {nm}: {op} 없음 — 건너뜀")
            continue
        oo = pd.read_parquet(op)
        eco = oo["sha256"].map(eco_map)
        if eco.isna().any():
            sys.exit(f"{nm}: 생태계를 못 찾은 행 {int(eco.isna().sum())}개")
        src = info if (nm == E_NAME and info) else fz
        thrs = {k: v["threshold"]
                for k, v in src["models"][nm]["thresholds"].items()}
        rows += eco_table(oo["y_true"].to_numpy(), oo["score"].to_numpy(),
                          eco.to_numpy(), thrs, nm)
        print(f"  {nm}: {len(oo):,}행 집계")

    if not rows:
        print("집계할 OOF 가 없다")
        return 0
    df = pd.DataFrame(rows)
    cp = os.path.join(a.out, "dev_eco_fpr.csv")
    df.to_csv(cp, index=False)
    for nm in df["model"].unique():
        print(f"\n[{nm}] dev OOF")
        print(f"{'구분':8}{'상한':10}{'행수':>9}{'정상':>8}{'악성':>8}"
              f"{'Recall':>9}{'실제FPR':>10}{'FP':>7}")
        for _, r in df[df["model"] == nm].iterrows():
            print(f"{r['scope']:8}{r['limit']:10}{r['rows']:>9,}{r['neg']:>8,}"
                  f"{r['pos']:>8,}{r['recall']:>9.4f}"
                  f"{r['fpr_actual'] * 100:>9.3f}%{r['fp']:>7,}")
    print(f"\n{cp} ({FP.sha256_file(cp)[:16]}…)")
    print("test 행은 읽지 않았다 (입력에 dev만 들어 있다)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
