#!/usr/bin/env python3
"""catboost 튜닝 2차. 목표를 pAUC@FPR<=5%로 바꾸고 1차에서 막혀 있던 축을 푼다.

  python tune_catboost_v2.py --features dev_features.parquet \
      --drop-cols name_in_reference,dist_format --seed 42 \
      --trials 150 --out tuning_v2

1차와 달라지는 점:
  * 목표: AP -> **pAUC@FPR<=5%** (정규화). AP는 분포 전체 순위를 보지만 결정은
    꼬리 한 구간에서 난다. Recall@5%를 직접 쓰면 단일 임계점이라 잡음(CI 반폭
    0.002)을 쫓는다. pAUC는 결정 구간만 적분해 꼬리 집중 + 낮은 분산을 얻는다.
  * `iterations`를 탐색 축에서 제거. **성분 단위 내부 검증분 + early stopping**으로
    각 설정이 스스로 트리 수를 정한다. 축이 줄어 예산이 다른 축으로 간다.
  * 부트스트랩 축 해제: 1차는 bagging_temperature를 항상 명시해 전 trial이
    Bayesian으로 강제됐고 CatBoost 기본인 MVS+subsample을 한 번도 안 봤다.
  * grow_policy(SymmetricTree/Depthwise/Lossguide) + max_leaves/min_data_in_leaf,
    rsm(열 샘플링) 추가. depth 상한 10 -> 12 (1차 최적이 9로 상한에 붙었다).
  * MedianPruner: fold별 중간값 보고로 나쁜 설정을 1~2 fold에서 끊는다.
  * 최종 설정을 seed 3개로 학습해 평균.
  * **쌍대 component 부트스트랩 CI**를 처음부터 계산한다 (1차에 빠진 부분).
  * 모델을 저장한다 (1차는 save_model을 호출하지 않아 모델이 남지 않았다).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune_catboost as T
from ensemble_analysis import ComponentBootstrap, all_metrics, ci, roc_points

FPR = 0.05
# 공간 탐침(probe_space)이 채운다. CatBoost가 조합을 거부하면 그 축을 빼고 돈다.
ALLOWED = {"grow_policy": ["SymmetricTree", "Depthwise", "Lossguide"],
           "bootstrap_type": ["MVS", "Bayesian", "Bernoulli"],
           "rsm_policies": ["SymmetricTree", "Depthwise", "Lossguide"]}


# ------------------------------------------------------------------ 목표 함수

def pauc(y, s, fpr_max=FPR):
    """FPR<=fpr_max 구간의 부분 AUC를 구간폭으로 정규화한 값.

    완벽한 분류기 -> 1.0, 무작위 -> fpr_max/2 (0.05면 0.025).
    경계에서 선형보간해 구간을 정확히 [0, fpr_max]로 맞춘다.
    """
    tp, fp, _ = roc_points(y, s)
    if tp.size == 0:
        return np.nan
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return np.nan
    tpr = np.concatenate(([0.0], tp / P))
    fpr = np.concatenate(([0.0], fp / N))
    i = int(np.searchsorted(fpr, fpr_max, side="right"))
    x = np.concatenate((fpr[:i], [fpr_max]))
    yv = np.concatenate((tpr[:i], [float(np.interp(fpr_max, fpr, tpr))]))
    area = float(np.sum(np.diff(x) * (yv[1:] + yv[:-1]) / 2.0))
    return area / fpr_max


def all4(y, s, fpr=FPR):
    auc, ap, r5 = all_metrics(y, s, fpr)
    return {"pauc": pauc(y, s, fpr), "auc": auc, "ap": ap,
            f"recall_fpr{fpr:g}": r5}


# ------------------------------------------------------------------ 탐색 공간

def suggest(trial):
    """조건부 축을 포함한 공간. 1차에서 막혀 있던 부트스트랩/grow_policy를 푼다."""
    p = {
        "depth": trial.suggest_int("depth", 4, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "border_count": trial.suggest_int("border_count", 32, 254),
        "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        "boosting_type": "Plain",           # grow_policy != Symmetric 조합에 필요
    }
    gp = trial.suggest_categorical("grow_policy", ALLOWED["grow_policy"])
    p["grow_policy"] = gp
    if gp in ALLOWED["rsm_policies"]:       # 탐침에서 통과한 정책에만 rsm을 준다
        p["rsm"] = trial.suggest_float("rsm", 0.5, 1.0)
    if gp == "Lossguide":
        p["max_leaves"] = trial.suggest_int("max_leaves", 16, 128, log=True)
        p["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 1, 50, log=True)
        p.pop("depth")                      # Lossguide는 max_leaves로 제어한다
    elif gp == "Depthwise":
        p["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf", 1, 50, log=True)

    bt = trial.suggest_categorical("bootstrap_type", ALLOWED["bootstrap_type"])
    p["bootstrap_type"] = bt
    if bt == "Bayesian":
        p["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 3.0)
    else:
        p["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
    return p


def probe_space(dev, feat, cats, seed=0, rows=2000, iters=20):
    """grow_policy x bootstrap_type 9조합과 rsm 지원 여부를 실제 학습으로 확인한다.

    CatBoost는 조합에 따라 파라미터를 거부한다(예: rsm이 일부 grow_policy에서
    미지원). 추측하면 trial이 조용히 프루닝돼 축을 통째로 잃는다. 수 초짜리
    학습으로 사실을 확인하고 ALLOWED를 좁힌다.
    """
    from catboost import CatBoostClassifier
    sub = dev.sample(n=min(rows, len(dev)), random_state=seed)
    y = sub["label"].to_numpy()
    ok_gp, ok_bt, rsm_ok = [], [], []
    print("공간 탐침 (조합별 20 iteration 학습)")
    for gp in ("SymmetricTree", "Depthwise", "Lossguide"):
        for bt in ("MVS", "Bayesian", "Bernoulli"):
            for rsm in (0.8, None):
                prm = {"grow_policy": gp, "bootstrap_type": bt,
                       "boosting_type": "Plain", "iterations": iters}
                if gp == "Lossguide":
                    prm["max_leaves"] = 31
                else:
                    prm["depth"] = 6
                if bt == "Bayesian":
                    prm["bagging_temperature"] = 1.0
                else:
                    prm["subsample"] = 0.8
                if rsm is not None:
                    prm["rsm"] = rsm
                try:
                    CatBoostClassifier(**prm, random_seed=seed, verbose=0,
                                       thread_count=-1, allow_writing_files=False
                                       ).fit(sub[feat], y, cat_features=cats)
                    tag = f"rsm={rsm}" if rsm is not None else "rsm 없이"
                    print(f"  OK     {gp:14}{bt:10}{tag}")
                    if gp not in ok_gp:
                        ok_gp.append(gp)
                    if bt not in ok_bt:
                        ok_bt.append(bt)
                    if rsm is not None and gp not in rsm_ok:
                        rsm_ok.append(gp)
                    break
                except Exception as e:
                    msg = str(e).split("\n")[0][:90]
                    tag = f"rsm={rsm}" if rsm is not None else "rsm 없이"
                    print(f"  거부   {gp:14}{bt:10}{tag}: {msg}")
    if not ok_gp or not ok_bt:
        sys.exit("탐침에서 쓸 수 있는 조합을 못 찾았다")
    ALLOWED["grow_policy"] = ok_gp
    ALLOWED["bootstrap_type"] = ok_bt
    ALLOWED["rsm_policies"] = rsm_ok
    print(f"=> grow_policy {ok_gp}")
    print(f"=> bootstrap_type {ok_bt}")
    print(f"=> rsm 사용 가능 정책 {rsm_ok if rsm_ok else '(없음 — rsm 축 제외)'}",
          flush=True)
    return dict(ALLOWED)


# ------------------------------------------------------------------ 학습

def fold_fit(dev, feat, cats, params, tr_fit, inner, te, seed, cap, patience,
             save_to=None):
    """내부 검증분으로 조기 종료하고 평가 폴드를 예측한다. 반환 (점수, 트리수)."""
    from catboost import CatBoostClassifier
    y = dev["label"].to_numpy()
    mdl = CatBoostClassifier(**params, iterations=cap, random_seed=seed, verbose=0,
                             thread_count=-1, allow_writing_files=False,
                             od_type="Iter", od_wait=patience,
                             eval_metric="PRAUC", use_best_model=True)
    mdl.fit(dev.iloc[tr_fit][feat], y[tr_fit], cat_features=cats,
            eval_set=(dev.iloc[inner][feat], y[inner]))
    if save_to:
        mdl.save_model(save_to)
    return mdl.predict_proba(dev.iloc[te][feat])[:, 1], int(mdl.tree_count_)


def oof_es(dev, feat, cats, params, comp, seed, cap, patience, inner_frac,
           tag="", trial=None, models_dir=None):
    """조기 종료 OOF. trial이 있으면 fold마다 중간값을 보고해 프루닝을 받는다."""
    import optuna
    y = dev["label"].to_numpy()
    fold = dev["fold"].to_numpy()
    oof = np.full(len(dev), np.nan)
    trees = []
    for k in sorted(np.unique(fold)):
        t0 = time.time()
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        tr_fit, inner, nci, ncf = inner_split(comp, tr, seed + int(k), inner_frac)
        ca = np.asarray(comp)
        s_te = set(np.unique(ca[te]).tolist())
        if (s_te & set(np.unique(ca[tr_fit]).tolist())) or \
           (s_te & set(np.unique(ca[inner]).tolist())):
            sys.exit(f"fold {k}: 평가 폴드와 성분 겹침 — fold 구성 확인")
        sv = os.path.join(models_dir, f"fold{int(k)}_seed{seed}.cbm") if models_dir else None
        oof[te], nt = fold_fit(dev, feat, cats, params, tr_fit, inner, te,
                               seed, cap, patience, sv)
        trees.append(nt)
        done = ~np.isnan(oof)
        part = pauc(y[done], oof[done])
        print(f"  {tag}fold {k}: {time.time() - t0:.0f}s trees={nt} "
              f"누적 pAUC={part:.6f} (학습 {len(tr_fit):,}/{ncf:,}성분, "
              f"내부검증 {len(inner):,}/{nci:,}성분, 겹침 0)", flush=True)
        if trial is not None:
            trial.report(part, step=int(k))
            if trial.should_prune():
                print(f"  {tag}pruned at fold {k}", flush=True)
                raise optuna.TrialPruned()
    return oof, trees


def inner_split(comp, tr, seed, frac):
    """성분 단위 내부 검증 분할. 같은 성분이 양쪽에 들어가면 조기 종료가 누수된다."""
    c = np.asarray(comp)
    ctr = c[tr]
    sizes = {}
    for v in ctr:
        sizes[v] = sizes.get(v, 0) + 1
    order = np.random.default_rng(seed).permutation(np.array(list(sizes)))
    target, tot, pick = frac * len(tr), 0, set()
    for u in order:
        pick.add(u)
        tot += sizes[u]
        if tot >= target:
            break
    m = np.array([v in pick for v in ctr], dtype=bool)
    inner, fit = tr[m], tr[~m]
    sf, si = set(np.unique(c[fit]).tolist()), set(np.unique(c[inner]).tolist())
    assert not (sf & si), f"학습/내부검증 성분 겹침 {len(sf & si)}"
    assert inner.size and fit.size
    return fit, inner, len(si), len(sf)


# ------------------------------------------------------------------ main

def main(argv=None):
    p = argparse.ArgumentParser(description="catboost 튜닝 2차 (pAUC@5% 목표)")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--out", default="tuning_v2")
    p.add_argument("--trials", type=int, default=150)
    p.add_argument("--timeout", type=float, default=20 * 3600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cap", type=int, default=6000, help="iterations 상한 (조기종료가 결정)")
    p.add_argument("--patience", type=int, default=100, help="od_wait")
    p.add_argument("--inner-frac", type=float, default=0.15)
    p.add_argument("--avg-seeds", default="42,43,44")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--ref-v1", default="tuning_report/oof_tuned/catboost_tuned.parquet")
    p.add_argument("--ref-base", default="tuning_report/oof_baseline.npy")
    p.add_argument("--fpr", type=float, default=FPR)
    p.add_argument("--no-probe", dest="probe", action="store_false",
                   help="공간 탐침 생략 (권장하지 않음)")
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    os.makedirs(a.out, exist_ok=True)
    models = os.path.join(a.out, "models")
    os.makedirs(models, exist_ok=True)

    # ---- 피처 ----
    dev = pd.read_parquet(a.features)
    feat, cats = T.classify(dev, [c for c in dev.columns if c not in T.ID_COLS])
    feat, cats = T.apply_drop(feat, cats, a.drop_cols)
    T.check_featset(feat, cats)
    if len(dev) != T.DEV_ROWS:
        sys.exit(f"dev 행수 {len(dev)}, 기대 {T.DEV_ROWS}")
    y = dev["label"].to_numpy()
    # 성분 식별자는 동치관계만 필요하다. component_code(정수)든
    # component_id(JSON 문자열)든 받아서 쓴다.
    if "component_code" in dev.columns:
        comp = dev["component_code"].to_numpy()
    elif "component_id" in dev.columns:
        comp = pd.factorize(dev["component_id"])[0]
        print("component_id를 정수화해 성분 단위로 쓴다")
    else:
        sys.exit("component_code/component_id가 없다 — 성분 단위 내부 검증 불가")
    print(f"dev {len(dev):,}행 / 악성 {int((y == 1).sum()):,} / 피처 {len(feat)}개 / "
          f"성분 {len(np.unique(comp)):,}", flush=True)

    import catboost
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(f"catboost {catboost.__version__} / optuna {optuna.__version__}")

    if a.probe:
        print()
        al = probe_space(dev, feat, cats, a.seed)
        with open(os.path.join(a.out, "allowed_space.json"), "w",
                  encoding="utf-8") as f:
            json.dump(al, f, ensure_ascii=False, indent=2)
        if a.probe_only:
            print("probe-only 종료")
            return 0

    trial_csv = os.path.join(a.out, "trials.csv")

    def objective(trial):
        prm = suggest(trial)
        t0 = time.time()
        try:
            oof, trees = oof_es(dev, feat, cats, prm, comp, a.seed, a.cap,
                                a.patience, a.inner_frac,
                                tag=f"t{trial.number} ", trial=trial)
        except optuna.TrialPruned:
            raise
        except Exception as e:                 # 잘못된 파라미터 조합은 버리고 계속
            print(f"  t{trial.number} 실패: {type(e).__name__}: {e}", flush=True)
            raise optuna.TrialPruned()
        m = all4(y, oof, a.fpr)
        for k, v in m.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("trees", trees)
        row = {"trial": trial.number, **m, "secs": time.time() - t0,
               "trees_mean": float(np.mean(trees)), **prm}
        pd.DataFrame([row]).to_csv(trial_csv, mode="a", index=False,
                                   header=not os.path.exists(trial_csv))
        print(f"t{trial.number}: pAUC={m['pauc']:.6f} "
              f"recall={m[f'recall_fpr{a.fpr:g}']:.6f} ap={m['ap']:.6f} "
              f"trees~{np.mean(trees):.0f} ({time.time() - t0:.0f}s)", flush=True)
        return m["pauc"]

    study = optuna.create_study(
        direction="maximize", study_name="catboost_pauc5",
        storage=f"sqlite:///{os.path.join(a.out, 'study.db')}", load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
        sampler=optuna.samplers.TPESampler(seed=a.seed, multivariate=True))
    print(f"\n[1] Optuna {a.trials} trials / 목표 pAUC@FPR<={a.fpr:g}", flush=True)
    study.optimize(objective, n_trials=a.trials, timeout=a.timeout, gc_after_trial=True)

    comp_done = [t for t in study.trials if t.value is not None]
    print(f"\n완료 {len(comp_done)} / 프루닝 "
          f"{sum(1 for t in study.trials if t.state.name == 'PRUNED')}")
    best = study.best_params
    print(f"[2] 최적: {json.dumps(best, ensure_ascii=False)}")

    # suggest()와 같은 규칙으로 실제 파라미터를 복원
    prm = {k: v for k, v in best.items()}
    prm["boosting_type"] = "Plain"
    if prm.get("grow_policy") == "Lossguide":
        prm.pop("depth", None)
    with open(os.path.join(a.out, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(prm, f, ensure_ascii=False, indent=2)

    # ---- seed 평균 ----
    seeds = [int(s) for s in a.avg_seeds.split(",") if s.strip()]
    print(f"\n[3] 최종 설정 seed {seeds} 학습 + 평균", flush=True)
    per = {}
    for sd in seeds:
        oof, trees = oof_es(dev, feat, cats, prm, comp, sd, a.cap, a.patience,
                            a.inner_frac, tag=f"seed{sd} ", models_dir=models)
        per[sd] = oof
        print(f"  seed {sd}: {all4(y, oof, a.fpr)}", flush=True)
    avg = np.mean(list(per.values()), axis=0)

    out_oof = os.path.join(a.out, "oof_tuned_v2")
    os.makedirs(out_oof, exist_ok=True)
    pd.DataFrame({"sha256": dev["sha256"], "fold": dev["fold"],
                  "y_true": y.astype(np.int8), "score": avg,
                  "y_pred_proba": avg}).to_parquet(
        os.path.join(out_oof, "catboost_v2.parquet"), index=False)

    # ---- 비교 + 쌍대 부트스트랩 CI ----
    cands = {"v2 seed평균": avg}
    for sd in seeds:
        cands[f"v2 seed{sd}"] = per[sd]
    if os.path.exists(a.ref_v1):
        r = dev[["sha256"]].merge(pd.read_parquet(a.ref_v1), on="sha256", how="left")
        cands["v1 튜닝본"] = r["y_pred_proba"].to_numpy(float)
    if os.path.exists(a.ref_base):
        cands["기본값 baseline"] = np.load(a.ref_base)

    print(f"\n[4] 쌍대 component 부트스트랩 {a.n_boot}회", flush=True)
    keys = list(cands)
    acc = {k: [] for k in keys}
    if a.n_boot > 0:
        boot = ComponentBootstrap(comp, a.seed)
        for i, idx in enumerate(boot.rowsets(a.n_boot), 1):
            yy = y[idx]
            for k in keys:
                m = all4(yy, cands[k][idx], a.fpr)
                acc[k].append([m["pauc"], m["auc"], m["ap"],
                               m[f"recall_fpr{a.fpr:g}"]])
            if i % 100 == 0:
                print(f"  bootstrap {i}/{a.n_boot}", file=sys.stderr)
    arr = {k: np.asarray(v, float) for k, v in acc.items() if v}

    names = ["pauc", "auc", "ap", f"recall_fpr{a.fpr:g}"]
    base_key = "기본값 baseline" if "기본값 baseline" in arr else keys[-1]
    rows = []
    for k in keys:
        m = all4(y, cands[k], a.fpr)
        row = {"config": k, **m}
        if k in arr:
            for j, nm in enumerate(names):
                row[f"{nm}_lo"], row[f"{nm}_hi"] = ci(arr[k][:, j])
                if base_key in arr:
                    d = arr[k][:, j] - arr[base_key][:, j]
                    row[f"d_{nm}"] = m[nm] - all4(y, cands[base_key], a.fpr)[nm]
                    row[f"d_{nm}_lo"], row[f"d_{nm}_hi"] = ci(d)
        rows.append(row)
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(os.path.join(a.out, "comparison_v2.csv"), index=False)
    show = ["config"] + names + [f"d_{n}" for n in names] + \
           [f"d_recall_fpr{a.fpr:g}_lo", f"d_recall_fpr{a.fpr:g}_hi"]
    print()
    print(cmp_[[c for c in show if c in cmp_.columns]].to_string(index=False))

    hist = study.trials_dataframe()
    hist.to_csv(os.path.join(a.out, "optuna_trials_full.csv"), index=False)
    cv = pd.DataFrame({"trial": [t.number for t in study.trials],
                       "state": [t.state.name for t in study.trials],
                       "pauc": [t.value for t in study.trials]})
    cv["best_so_far"] = cv["pauc"].cummax()
    cv.to_csv(os.path.join(a.out, "convergence.csv"), index=False)
    print(f"\n산출물: {os.path.abspath(a.out)}")
    print(f"비교 기준: {base_key} / 쌍대 CI 포함")
    return 0


# ------------------------------------------------------------------ selftest

def selftest():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 2, n)

    # 완벽 분리 -> 1.0, 무작위 -> fpr_max/2
    assert abs(pauc(y, y.astype(float) + rng.random(n) * 1e-9) - 1.0) < 1e-6
    rp = np.mean([pauc(y, rng.random(n)) for _ in range(20)])
    assert abs(rp - FPR / 2) < 0.01, rp
    # 더 좋은 순위 -> 더 큰 pAUC (단조성)
    sig = y + rng.normal(0, 1, n)
    weak = y + rng.normal(0, 3, n)
    assert pauc(y, sig) > pauc(y, weak) > pauc(y, rng.random(n))
    # 구간 밖은 영향 없음: FPR>5% 영역만 흔들어도 값이 그대로
    s = sig.copy()
    lo = s < np.quantile(s, 0.5)
    s2 = s.copy(); s2[lo] = s2[lo] - 100          # 하위 절반을 더 낮춤
    assert abs(pauc(y, s) - pauc(y, s2)) < 1e-9
    # 전 구간 지표와의 관계: pAUC는 꼬리만 본다
    a1, _, r1 = all_metrics(y, sig, FPR)
    assert 0 < pauc(y, sig) <= 1 and 0 < r1 <= 1 and 0 < a1 <= 1

    # 성분 분할: 겹침 0, 결정성
    cc = np.repeat(np.arange(n // 4), 4)[:n]
    tr = np.arange(n)
    f1, i1, nci, ncf = inner_split(cc, tr, 7, 0.15)
    assert set(cc[f1]).isdisjoint(set(cc[i1]))
    assert 0.08 <= len(i1) / len(tr) <= 0.3, len(i1) / len(tr)
    f2, i2, _, _ = inner_split(cc, tr, 7, 0.15)
    assert np.array_equal(i1, i2)
    assert nci == len(set(cc[i1])) and ncf == len(set(cc[f1]))

    # 공간: 조건부 축이 규칙대로 나오는지 (optuna 없이 가짜 trial)
    class FakeTrial:
        def __init__(self, gp, bt):
            self.gp, self.bt = gp, bt
        def suggest_int(self, n_, a_, b_, log=False):
            return a_
        def suggest_float(self, n_, a_, b_, log=False):
            return a_
        def suggest_categorical(self, n_, c):
            return self.gp if n_ == "grow_policy" else self.bt
    for gp in ("SymmetricTree", "Depthwise", "Lossguide"):
        for bt in ("MVS", "Bayesian", "Bernoulli"):
            p = suggest(FakeTrial(gp, bt))
            assert p["grow_policy"] == gp and p["bootstrap_type"] == bt
            assert ("depth" in p) == (gp != "Lossguide"), (gp, p)
            assert ("max_leaves" in p) == (gp == "Lossguide")
            assert ("min_data_in_leaf" in p) == (gp in ("Depthwise", "Lossguide"))
            assert ("bagging_temperature" in p) == (bt == "Bayesian")
            assert ("subsample" in p) == (bt != "Bayesian")
            assert p["boosting_type"] == "Plain" and 0.5 <= p["rsm"] <= 1.0
    # 허용 목록을 좁히면 공간도 좁아진다 (탐침 결과가 반영되는지)
    ALLOWED["grow_policy"] = ["SymmetricTree"]
    ALLOWED["bootstrap_type"] = ["MVS"]
    ALLOWED["rsm_policies"] = []
    p2 = suggest(FakeTrial("SymmetricTree", "MVS"))
    assert p2["grow_policy"] == "SymmetricTree" and p2["bootstrap_type"] == "MVS"
    assert "rsm" not in p2, p2          # rsm 미지원이면 축에서 빠진다
    assert "subsample" in p2 and "bagging_temperature" not in p2
    ALLOWED["grow_policy"] = ["SymmetricTree", "Depthwise", "Lossguide"]
    ALLOWED["bootstrap_type"] = ["MVS", "Bayesian", "Bernoulli"]
    ALLOWED["rsm_policies"] = ["SymmetricTree", "Depthwise", "Lossguide"]
    print("selftest OK (pAUC / 성분 분할 / 탐색 공간 / 허용목록 반영)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
