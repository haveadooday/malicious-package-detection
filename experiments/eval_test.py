#!/usr/bin/env python3
"""2단계 test 평가 — FREEZE.md 고정 설정으로만 돈다.

  # 예행연습: dev 폴드 하나를 가짜 test로, 나머지 네 폴드로 학습해 전 과정 점검
  python eval_test.py --mode rehearse --fold 0 --out rehearsal_예행연습

  # 실제 test 평가 (최초 1회)
  python eval_test.py --mode test --out test_eval/results

고정 설정은 freeze_inputs.json 에서만 읽는다. 피처 목록·순서·범주형·임계값·
모델 파일 해시를 문서에서 가져오고, 스크립트 안에서 다시 정하지 않는다.

test 모드는 고정된 .cbm 을 적재해 **예측만** 한다 (학습하지 않는다).
예행연습 모드는 평가 폴드를 제외한 네 폴드로 새로 학습한다 (test를 열지 않는다).

완료 표시 파일(DONE)이 있으면 실행을 거부한다 — 같은 평가를 두 번 돌리지 않는다.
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
import tune_catboost as T
from ensemble_analysis import ComponentBootstrap, ci, roc_points

NAME7 = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
         "name_keyboard_typo", "name_contains_popular", "name_length",
         "name_digit_hyphen_ratio"]
VER_OK = r"^[vV]?\d"
TEST_ROWS, TEST_BENIGN, TEST_MAL = 28994, 13889, 15105
PREVALENCE = 0.001          # 운영 가정 악성 비율
ORDER = ["a_default_86", "d_full_name_new_86", "c_static_name_old_37",
         "b_static_name_37"]
NAME_FILE = {"a_default_86": "name_features.parquet",
             "c_static_name_old_37": "name_features.parquet",
             "d_full_name_new_86": "name_features_self_excluded.parquet",
             "b_static_name_37": "name_features_self_excluded.parquet",
             "e_tuned_86": "name_features.parquet"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ 지표

def auc_ap(y, s):
    tp, fp, _ = roc_points(y, s)
    if tp.size == 0:
        return np.nan, np.nan
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return np.nan, np.nan
    tpr, fpr = tp / P, fp / N
    xf = np.concatenate(([0.0], fpr))
    yf = np.concatenate(([0.0], tpr))
    auc = float(np.sum(np.diff(xf) * (yf[1:] + yf[:-1]) / 2.0))
    ap = float(np.sum(np.diff(yf) * (tp / (tp + fp))))
    return auc, ap


def at_threshold(y, s, thr):
    """고정 임계값 평가. 규칙 score >= thr (동점 비분할)."""
    y = np.asarray(y)
    flag = np.asarray(s, float) >= thr
    P, N = int((y == 1).sum()), int((y == 0).sum())
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    rec = tp / P if P else np.nan
    fpr = fp / N if N else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    op = ((PREVALENCE * rec) / (PREVALENCE * rec + (1 - PREVALENCE) * fpr)
          if (rec == rec and fpr == fpr and (PREVALENCE * rec
              + (1 - PREVALENCE) * fpr) > 0) else np.nan)
    return {"threshold": float(thr), "recall": rec, "fpr_actual": fpr,
            "tp": tp, "fp": fp, "alerts": tp + fp, "precision": prec,
            f"precision_at_prevalence_{PREVALENCE:g}": op}


def own_fpr_point(y, s, lim=0.05):
    """평가 집합 **자체**에서 FPR<=lim 이 되는 지점 (고정 임계값과 구분해 보고)."""
    tp, fp, thr = roc_points(y, s)
    if tp.size == 0 or tp[-1] == 0 or fp[-1] == 0:
        return {"threshold": np.inf, "recall": 0.0, "tp": 0, "fp": 0,
                "fpr_actual": 0.0}
    ok = np.flatnonzero(fp / fp[-1] <= lim)
    if not ok.size:
        return {"threshold": np.inf, "recall": 0.0, "tp": 0, "fp": 0,
                "fpr_actual": 0.0}
    i = ok[-1]
    return {"threshold": float(thr[i]), "recall": float(tp[i] / tp[-1]),
            "tp": int(tp[i]), "fp": int(fp[i]),
            "fpr_actual": float(fp[i] / fp[-1])}


# ------------------------------------------------------------------ 조립

def assemble(split, data_dir, folds_path):
    """dev와 같은 조립 코드. 라벨 충돌은 fold_assignment 내부 조인으로 격리되고,
    원본 정수형 group_id 는 피처에서 제외된다 (조인에도 쓰지 않는다)."""
    cols = None
    b = pd.read_parquet(os.path.join(data_dir, "final_benign.parquet"))
    m = pd.read_parquet(os.path.join(data_dir, "final_malicious_all.parquet"))
    X = pd.concat([b, m], ignore_index=True)
    X = X.drop(columns=[c for c in ("group_id",) if c in X.columns])
    fa = pd.read_parquet(folds_path)
    keep = fa.loc[fa["split"] == split,
                  ["sha256", "group_id", "component_id", "split", "fold"]]
    X = keep.merge(X, on="sha256", how="inner")
    if X["sha256"].duplicated().any():
        sys.exit(f"{split}: sha256 중복 {int(X['sha256'].duplicated().sum())}건")
    return X


def add_names(X, name_file, data_dir):
    nf = pd.read_parquet(os.path.join(data_dir, name_file))
    nf = nf.drop_duplicates(subset="sha256")[["sha256"] + NAME7]
    out = X.drop(columns=[c for c in NAME7 if c in X.columns]).merge(
        nf, on="sha256", how="left")
    if len(out) != len(X):
        sys.exit(f"{name_file}: 조인 후 행수 {len(out)} != {len(X)}")
    if out[NAME7].isna().all(axis=1).any():
        sys.exit(f"{name_file}: 이름 피처가 없는 행 "
                 f"{int(out[NAME7].isna().all(axis=1).sum())}개")
    return out


def frame_for(X, feats, cats, name_file, data_dir):
    """고정된 피처 목록·순서로 프레임을 만든다. 목록을 다시 유도하지 않는다."""
    d = add_names(X, name_file, data_dir)
    miss = [c for c in feats if c not in d.columns]
    if miss:
        sys.exit(f"컬럼 없음 {miss[:5]} (총 {len(miss)}개)")
    out = d[["sha256", "label", "fold", "group_id", "component_id",
             "ecosystem", "version"]].copy()
    for c in feats:
        if c in cats:
            out[c] = d[c].astype("string").fillna(T.NA_CAT).astype(str)
        else:
            out[c] = T.to_f32(d[c])
    return out


# ------------------------------------------------------------------ 중복 묶음

def dedup_keep_mask(df):
    """(group_id, version) 묶음에서 sha256 오름차순 첫 행만 True.
    버전이 ^[vV]?\\d 에 맞지 않는 묶음은 합치지 않는다 (전부 True)."""
    v = df["version"].fillna("")
    ok = v.str.match(VER_OK).fillna(False)
    key = df["group_id"].astype(str) + "\x00" + v
    keep = pd.Series(True, index=df.index)
    sub = df.loc[ok].assign(_k=key[ok]).sort_values("sha256")
    first = sub.groupby("_k", sort=False).head(1).index
    keep.loc[ok] = False
    keep.loc[first] = True
    g = df.loc[ok].assign(_k=key[ok]).groupby("_k").size()
    return keep.to_numpy(), {"groups_total": int(len(g)),
                             "dup_groups": int((g >= 2).sum()),
                             "dup_rows": int(g[g >= 2].sum()),
                             "malformed_rows": int((~ok).sum()),
                             "kept": int(keep.sum()), "dropped": int((~keep).sum())}


# ------------------------------------------------------------------ 보고

def report_block(y, s, thrs, comp, eco, n_boot, seed, tag):
    auc, ap = auc_ap(y, s)
    out = {"tag": tag, "rows": int(len(y)), "pos": int((y == 1).sum()),
           "neg": int((y == 0).sum()), "auc": auc, "ap": ap,
           "fixed": {k: at_threshold(y, s, t) for k, t in thrs.items()},
           "own_fpr0.05": own_fpr_point(y, s, 0.05)}
    if n_boot > 0:
        boot = ComponentBootstrap(comp, seed)       # 시드 고정
        acc = []
        for r in boot.rowsets(n_boot):
            a_, p_ = auc_ap(y[r], s[r])
            row = [a_, p_]
            for k, t in thrs.items():
                m = at_threshold(y[r], s[r], t)
                row += [m["recall"], m["fpr_actual"]]
            acc.append(row)
        A = np.asarray(acc, float)
        names = ["auc", "ap"] + [f"{p}_{k}" for k in thrs
                                 for p in ("recall", "fpr")]
        out["ci"] = {n: list(ci(A[:, i])) for i, n in enumerate(names)}
        out["n_boot"] = n_boot
        out["boot_seed"] = seed
    out["by_ecosystem"] = {}
    for e in sorted(pd.unique(eco)):
        m = np.asarray(eco) == e
        if m.sum() < 2 or len(set(y[m])) < 2:
            continue
        a2, p2 = auc_ap(y[m], s[m])
        out["by_ecosystem"][str(e)] = {
            "rows": int(m.sum()), "pos": int((y[m] == 1).sum()),
            "auc": a2, "ap": p2,
            "fixed": {k: at_threshold(y[m], s[m], t) for k, t in thrs.items()},
            "own_fpr0.05": own_fpr_point(y[m], s[m], 0.05)}
    return out


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rehearse", "test"], required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--models-dir", default="test_eval/models")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pre = "예행연습_" if a.mode == "rehearse" else ""
    done = os.path.join(a.out, f"{pre}DONE")
    if os.path.exists(done) and not a.force:
        print(f"완료 표시 파일이 있다: {done}")
        print("같은 평가를 두 번 돌리지 않는다. 실행을 거부한다.")
        return 3

    with open(a.freeze, encoding="utf-8") as f:
        info = json.load(f)
    order = [n for n in ORDER if n in info["models"]] +             [n for n in info["models"] if n not in ORDER]
    miss = [n for n in order if n not in NAME_FILE]
    if miss:
        sys.exit(f"이름 피처 출처가 정해지지 않은 모델: {miss}")
    print(f"평가 대상 {len(order)}개: {order}")
    print(f"고정 입력 {a.freeze} sha256 {sha256_file(a.freeze)}")

    if a.mode == "test":
        X = assemble("test", a.data_dir, a.folds)
        print(f"test {len(X):,}행 / 악성 {int((X.label == 1).sum()):,} / "
              f"정상 {int((X.label == 0).sum()):,}")
        if (len(X) != TEST_ROWS or int((X.label == 1).sum()) != TEST_MAL
                or int((X.label == 0).sum()) != TEST_BENIGN):
            sys.exit(f"test 행수가 기대와 다르다 (기대 {TEST_ROWS}/"
                     f"{TEST_MAL}/{TEST_BENIGN})")
        dv = assemble("dev", a.data_dir, a.folds)
        ov_s = len(set(dv.sha256) & set(X.sha256))
        ov_c = len(set(dv.component_id) & set(X.component_id))
        print(f"dev-test 겹침: sha256 {ov_s} / component_id {ov_c}")
        if ov_s or ov_c:
            sys.exit("dev-test 겹침이 0이 아니다")
        target = X
    else:
        dv = assemble("dev", a.data_dir, a.folds)
        # 예행연습은 test 행을 읽지 않는다. 시작할 때 입력이 dev뿐인지 검사한다.
        got = set(map(str, pd.unique(dv["split"])))
        if got != {"dev"}:
            sys.exit(f"입력에 dev 외 split 이 있다: {sorted(got)}")
        fa_all = pd.read_parquet(a.folds, columns=["sha256", "split"])
        test_sha = set(fa_all.loc[fa_all["split"] != "dev", "sha256"])
        leaked = len(set(dv["sha256"]) & test_sha)
        print(f"입력 split 검사: {sorted(got)} / test sha256 포함 {leaked}건 "
              f"(fold_assignment 의 test {len(test_sha):,}행은 조립에서 제외됨)")
        if leaked:
            sys.exit("예행연습 입력에 test 행이 섞였다")
        if len(dv) != T.DEV_ROWS:
            sys.exit(f"dev 행수 {len(dv)}")
        target = dv[dv["fold"] == a.fold].reset_index(drop=True)
        trainset = dv[dv["fold"] != a.fold].reset_index(drop=True)
        print(f"예행연습: 가짜 test = dev fold {a.fold} ({len(target):,}행), "
              f"학습 {len(trainset):,}행")

    keep_mask, dstat = dedup_keep_mask(target)
    print(f"중복 묶음: 2행 이상 {dstat['dup_groups']:,}묶음 {dstat['dup_rows']:,}행 / "
          f"분리오류 제외 {dstat['malformed_rows']:,}행 -> "
          f"묶음당 1행 {dstat['kept']:,}단위 (제거 {dstat['dropped']:,})")

    results, preds = {}, {}
    for name in order:
        m = info["models"][name]
        feats, cats = m["features"], m["cat_features"]
        thrs = {k: v["threshold"] for k, v in m["thresholds"].items()}
        fr = frame_for(target, feats, cats, NAME_FILE[name], a.data_dir)
        y = fr["label"].to_numpy()
        t0 = time.time()
        if a.mode == "test":
            from catboost import CatBoostClassifier
            mp = os.path.join(a.models_dir, m["full_model_file"])
            got = sha256_file(mp)
            if got != m["full_model_sha256"]:
                sys.exit(f"{mp} sha256 불일치\n  기대 {m['full_model_sha256']}\n"
                         f"  실제 {got}")
            print(f"[{name}] 모델 적재 {m['full_model_file']} sha256 OK")
            mdl = CatBoostClassifier()
            mdl.load_model(mp)
            s = mdl.predict_proba(fr[feats])[:, 1]
        else:
            from catboost import CatBoostClassifier
            trf = frame_for(trainset, feats, cats, NAME_FILE[name], a.data_dir)
            mdl = CatBoostClassifier(random_seed=a.seed, verbose=0,
                                     thread_count=-1, allow_writing_files=False)
            mdl.fit(trf[feats], trf["label"].to_numpy(), cat_features=cats)
            s = mdl.predict_proba(fr[feats])[:, 1]
            print(f"[{name}] 예행 학습+예측 {time.time() - t0:.0f}s")
        preds[name] = s
        blocks = {"all_rows": report_block(y, s, thrs, fr["component_id"].to_numpy(),
                                           fr["ecosystem"].to_numpy(), a.n_boot,
                                           a.seed, "all_rows")}
        k = keep_mask
        blocks["dedup_one_per_group"] = report_block(
            y[k], s[k], thrs, fr["component_id"].to_numpy()[k],
            fr["ecosystem"].to_numpy()[k], a.n_boot, a.seed,
            "dedup_one_per_group")
        results[name] = {"dev_oof_auc": m["dev_oof_auc"],
                         "dev_oof_ap": m["dev_oof_ap"],
                         "dev_thresholds": m["thresholds"], **blocks}
        pd.DataFrame({"sha256": fr["sha256"], "y_true": y.astype(np.int8),
                      "score": s}).to_parquet(
            os.path.join(a.out, f"{pre}pred_{name}.parquet"), index=False)
        b = blocks["all_rows"]
        print(f"  AUC={b['auc']:.6f} AP={b['ap']:.6f} | "
              + " ".join(f"{kk}:rec={vv['recall']:.4f},fpr={vv['fpr_actual']*100:.3f}%"
                         for kk, vv in b["fixed"].items()), flush=True)

    # 예행연습 검증: 해당 폴드의 OOF 지표와 일치해야 한다
    checks = {}
    if a.mode == "rehearse":
        for name in order:
            op = os.path.join(os.path.dirname(a.freeze), f"dev_oof_{name}.parquet")
            if not os.path.exists(op):
                continue
            oo = pd.read_parquet(op)
            oo = oo[oo["fold"] == a.fold].set_index("sha256")["score"]
            fr_sha = pd.read_parquet(
                os.path.join(a.out, f"{pre}pred_{name}.parquet"))
            j = fr_sha.set_index("sha256").join(oo.rename("oof"), how="inner")
            d = np.abs(j["score"].to_numpy() - j["oof"].to_numpy())
            a1, p1 = auc_ap(j["y_true"].to_numpy(), j["score"].to_numpy())
            a2, p2 = auc_ap(j["y_true"].to_numpy(), j["oof"].to_numpy())
            checks[name] = {"rows": int(len(j)), "max_abs_diff": float(d.max()),
                            "mean_abs_diff": float(d.mean()),
                            "rehearse_auc": a1, "oof_auc": a2,
                            "rehearse_ap": p1, "oof_ap": p2,
                            "auc_diff": a1 - a2, "ap_diff": p1 - p2}
            print(f"[{name}] 예행 vs OOF(fold {a.fold}): 최대|차이|="
                  f"{d.max():.8f} AUC {a1:.6f} vs {a2:.6f} "
                  f"(차이 {a1-a2:+.8f})", flush=True)

    summary = {"mode": a.mode, "fold": a.fold if a.mode == "rehearse" else None,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "freeze_sha256": sha256_file(a.freeze),
               "n_boot": a.n_boot, "boot_seed": a.seed,
               "dedup": dstat, "models": results, "rehearse_checks": checks}
    sp = os.path.join(a.out, f"{pre}summary.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    rows = []
    for name in order:
        for blk in ("all_rows", "dedup_one_per_group"):
            b = results[name][blk]
            base = {"model": name, "block": blk, "rows": b["rows"],
                    "auc": b["auc"], "ap": b["ap"],
                    "dev_oof_auc": results[name]["dev_oof_auc"],
                    "dev_oof_ap": results[name]["dev_oof_ap"]}
            for kk, vv in b["fixed"].items():
                base[f"{kk}_recall"] = vv["recall"]
                base[f"{kk}_fpr"] = vv["fpr_actual"]
                base[f"{kk}_tp"] = vv["tp"]
                base[f"{kk}_fp"] = vv["fp"]
                base[f"{kk}_prec_prev0.001"] = vv[
                    f"precision_at_prevalence_{PREVALENCE:g}"]
            base["own_fpr0.05_recall"] = b["own_fpr0.05"]["recall"]
            base["own_fpr0.05_threshold"] = b["own_fpr0.05"]["threshold"]
            rows.append(base)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{pre}metrics.csv"), index=False)

    files = sorted(f for f in os.listdir(a.out) if not f.endswith("SHA256SUMS"))
    with open(os.path.join(a.out, f"{pre}SHA256SUMS"), "w", encoding="utf-8") as f:
        for fn in files:
            f.write(f"{sha256_file(os.path.join(a.out, fn))}  {fn}\n")
    with open(done, "w", encoding="utf-8") as f:
        f.write(f"{a.mode} {time.strftime('%Y-%m-%dT%H:%M:%S')} "
                f"freeze={sha256_file(a.freeze)}\n")
    print(f"\n산출물: {os.path.abspath(a.out)}")
    print(f"완료 표시: {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
