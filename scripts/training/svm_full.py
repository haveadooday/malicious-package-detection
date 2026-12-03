#!/usr/bin/env python3
"""SVM RBF **전량** 학습 (근사 없음). **dev 전용 — test 를 읽지 않는다.**

sklearn SVC(kernel='rbf', 기본 C=1.0·gamma='scale', probability=False),
점수 = decision_function. 86개 특징, release_v2 같은 5겹, 시드 42.
전처리: 학습 폴드 중위수 대치 + 표준화 + 범주형 one-hot (전부 학습 폴드에서만 적합).

libsvm 은 **단일 스레드**다. cache_size 를 노드 가용 메모리에 맞춰 크게 잡는 것이
유일한 실질적 가속 수단이다.

폴드별로 체크포인트를 남기고 재개한다 — 24시간 상한에 걸려도 끝난 폴드는 보존된다.

  $ python svm_full.py --out svm_full
"""
import argparse
import hashlib
import json
import os
import re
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


def avail_mb():
    """MemAvailable(kB) 에서 cache_size(MB) 를 정한다. 60% 사용, 2GB~200GB."""
    try:
        t = open("/proc/meminfo").read()
        kb = int(re.search(r"MemAvailable:\s+(\d+)", t).group(1))
        mb = int(kb / 1024 * 0.60)
        return max(2048, min(mb, 200000))
    except Exception:
        return 4096


def prep(df, feats, tr, te):
    """학습 폴드에서만 적합: 중위수 대치 -> 표준화 -> 범주형 one-hot."""
    note = []
    M = np.empty((len(df), len(feats)), dtype=np.float64)
    cat_i = None
    for i, c in enumerate(feats):
        if c == CAT_COL:
            cat_i = i
            v = df[c].astype("string").fillna(T.NA_CAT).astype(str)
            cats = pd.Index(sorted(v.iloc[tr].unique()))
            M[:, i] = cats.get_indexer(v)
            note.append(f"범주형 {c}: 학습 폴드 {len(cats)}개 범주, 미지=-1")
        else:
            M[:, i] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
    med = np.nanmedian(M[tr], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    M = np.where(np.isnan(M), med, M)
    note.append("수치 결측 -> 학습 폴드 중위수 (전량결측 열은 0)")
    mu, sd = M[tr].mean(axis=0), M[tr].std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Ms = (M - mu) / sd
    note.append("학습 폴드 평균·표준편차로 표준화")
    if cat_i is not None:
        codes = M[:, cat_i].astype(int)
        uniq = np.unique(codes[tr])
        oh = np.zeros((len(M), len(uniq)))
        for k, u in enumerate(uniq):
            oh[:, k] = (codes == u).astype(float)
        keep = [j for j in range(len(feats)) if j != cat_i]
        Ms = np.column_stack([Ms[:, keep], oh])
        note.append(f"범주형을 one-hot {len(uniq)}열로 확장 -> 총 {Ms.shape[1]}열")
    return np.ascontiguousarray(Ms[tr]), np.ascontiguousarray(Ms[te]), note


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--drop-cols", default=",".join(T.DROP_COLS))
    p.add_argument("--out", default="svm_full")
    p.add_argument("--cache-mb", type=int, default=0, help="0이면 자동")
    p.add_argument("--folds-only", default="", help="쉼표로 일부 폴드만")
    a = p.parse_args()
    ck = os.path.join(a.out, "ckpt")
    os.makedirs(ck, exist_ok=True)

    print("입력")
    for q in (a.features, a.freeze):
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
    print(f"피처 {len(A)}개 확인 "
          f"({fz['models']['a_default_86']['feature_sha256'][:16]}…)")
    y = dev["label"].to_numpy().astype(int)
    fold = dev["fold"].to_numpy()
    print(f"dev {len(dev):,}행 / 악성 {int((y == 1).sum()):,}")

    cache = a.cache_mb or avail_mb()
    print(f"cache_size = {cache:,} MB  (MemAvailable 의 60%, 2GB~200GB 제한)")
    print("주의: libsvm 은 단일 스레드다. 코어 수는 속도에 영향이 없다.")

    from sklearn.svm import SVC
    only = {int(x) for x in a.folds_only.split(",") if x.strip()}
    oof = np.full(len(y), np.nan)
    times, notes, done = {}, None, []
    for f in sorted(np.unique(fold)):
        f = int(f)
        cp = os.path.join(ck, f"fold{f}.npy")
        te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f)
        if os.path.exists(cp):
            oof[te] = np.load(cp)
            done.append(f)
            print(f"fold {f}: 체크포인트 사용 ({len(te):,}행)", flush=True)
            continue
        if only and f not in only:
            print(f"fold {f}: --folds-only 로 건너뜀", flush=True)
            continue
        Xtr, Xte, notes = prep(dev, A, tr, te)
        print(f"fold {f}: 학습 {Xtr.shape[0]:,}행 x {Xtr.shape[1]}열 / "
              f"평가 {Xte.shape[0]:,}행 — 시작", flush=True)
        t0 = time.time()
        m = SVC(kernel="rbf", probability=False, cache_size=cache,
                random_state=SEED)
        m.fit(Xtr, y[tr])
        tfit = time.time() - t0
        t1 = time.time()
        sc = m.decision_function(Xte)
        tpred = time.time() - t1
        np.save(cp, sc)
        oof[te] = sc
        done.append(f)
        times[f] = {"fit_sec": round(tfit, 1), "pred_sec": round(tpred, 1),
                    "n_sv": int(m.n_support_.sum()),
                    "sv_ratio_pct": round(m.n_support_.sum() / len(tr) * 100, 2)}
        print(f"fold {f}: 학습 {tfit / 60:.1f}분 / 예측 {tpred / 60:.1f}분 / "
              f"서포트벡터 {m.n_support_.sum():,} "
              f"({m.n_support_.sum() / len(tr) * 100:.1f}%)", flush=True)
        # 매 폴드마다 중간 산출물 갱신 (잘려도 보존)
        pd.DataFrame({"sha256": dev["sha256"], "fold": fold,
                      "y_true": y.astype(np.int8), "score": oof}).to_parquet(
            os.path.join(a.out, "dev_oof_svm_rbf_full.parquet"), index=False)
        with open(os.path.join(a.out, "status.json"), "w", encoding="utf-8") as fh:
            json.dump({"folds_done": sorted(done), "times": times,
                       "cache_mb": cache, "complete": len(done) == 5,
                       "seed": SEED, "n_features": len(A),
                       "preprocessing": notes,
                       "model": "sklearn SVC(kernel=rbf, C=1.0, gamma=scale, "
                                "probability=False), score=decision_function",
                       "dev_only": True},
                      fh, ensure_ascii=False, indent=2)

    nmiss = int(np.isnan(oof).sum())
    print(f"\n완료 폴드 {sorted(done)} / 미완 행 {nmiss:,}")
    if nmiss == 0:
        from ensemble_analysis import all_metrics
        m = all_metrics(y, oof, 0.05)
        print(f"전체 OOF: AUC {m[0]:.6f}  AP {m[1]:.6f}  R@5% {m[2]:.6f}")
        print("참고: 기존 95피처 svm_rbf OOF AUC 0.981162")
    else:
        print("미완 폴드가 있다 — 끝난 폴드까지 저장했다. 재실행하면 이어서 돈다.")
    print(f"산출물: {a.out}/dev_oof_svm_rbf_full.parquet, status.json, ckpt/*.npy")
    print("test 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
