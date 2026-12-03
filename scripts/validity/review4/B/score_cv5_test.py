#!/usr/bin/env python3
"""[B] 교차검증 CNN 5개(980508 폴드 모델)의 로짓 평균으로 test 를 채점한다.

ANNEX_G §1 대로 한다. 학습하지 않는다 — 저장된 fold{k}_best.pt 를 적재해 추론만 한다.
모델 정의·조회표·추론 배치는 train_cnn1d.py 의 것을 import 해서 쓰고 복사하지 않는다.

폴드 k 의 조회표는 폴드 k 의 **학습 행**(dev cnn_use=True 중 fold != k)에서만 빈도를 세어
5회 미만 id 를 UNK 로 접는다(fold_vocab_lut). 그 조회표를 test 토큰열에 적용한다.
test 로 빈도를 세지 않는다.

먼저 각 폴드 모델로 그 폴드의 dev 평가 행을 다시 채점해 기존 OOF(cnn1d.parquet)와
일치하는지 확인한다. 일치하지 않으면 test 채점을 하지 않고 멈춘다.

출력은 [sha256, score] 와 통계 json 뿐이다. 라벨·이름·경로를 출력에 넣지 않는다.

  $ python score_cv5_test.py --out cv5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cnn1d import (UNK_ID, build_model, fold_vocab_lut,  # noqa: E402
                         load_vocab_json)


def build_X(df, col, seq_len):
    X = np.zeros((len(df), seq_len), dtype=np.int32)
    for i, ids in enumerate(df[col].to_numpy()):
        v = np.asarray(ids, dtype=np.int32)[:seq_len]
        X[i, :len(v)] = v
    return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev-tokens", default="../sequences_dev_L2048_slim.parquet")
    p.add_argument("--test-tokens", default="../annex_f/sequences_L2048_test_slim.parquet")
    p.add_argument("--meta", default="../cnn_meta_slim.parquet")
    p.add_argument("--labels", default="../labels.parquet")
    p.add_argument("--folds", default="../folds_slim.parquet")
    p.add_argument("--vocab-json", default="../vocabulary.json")
    p.add_argument("--ckpt-dir", default="../cnn_foldvocab_980508/ckpt")
    p.add_argument("--ref-oof", default="../cnn_foldvocab_980508/cnn1d.parquet")
    p.add_argument("--token-col", default="input_ids")
    p.add_argument("--out", default="cv5")
    # 980508 과 같게 두는 값
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--fold-vocab", type=int, default=5)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--n-filters", type=int, default=128)
    p.add_argument("--kernels", default="3,5,7")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--eval-batch", type=int, default=512)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--oof-tol", type=float, default=1e-3,
                   help="기존 OOF 와의 최대 허용 점수차. 넘으면 멈춘다")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="입력 검사와 행수만 출력하고 추론하지 않는다")
    a = p.parse_args()
    a.kernels = [int(x) for x in a.kernels.split(",") if x.strip()]
    if not (isinstance(a.kernels, list) and all(isinstance(k, int) for k in a.kernels)):
        sys.exit("kernels 가 int 리스트가 아니다: %r" % (a.kernels,))
    print("인자 확인 ok (kernels=%r, fold_vocab=%d, seq_len=%d)"
          % (a.kernels, a.fold_vocab, a.seq_len), flush=True)
    os.makedirs(a.out, exist_ok=True)

    vsize, _ = load_vocab_json(a.vocab_json)
    a.vocab_size = int(vsize)
    print("어휘 크기 %d (%s)" % (a.vocab_size, a.vocab_json), flush=True)

    # ---------- 개발 데이터 (학습 행 결정과 조회표용) ----------
    dev = pd.read_parquet(a.dev_tokens, columns=["sha256", a.token_col])
    meta = pd.read_parquet(a.meta)
    if "cnn_use" not in meta.columns:
        sys.exit("meta 에 cnn_use 가 없다")
    use = set(meta.loc[meta["cnn_use"].astype(bool), "sha256"])
    lab = pd.read_parquet(a.labels, columns=["sha256", "label"])
    fol = pd.read_parquet(a.folds)
    for c in ("sha256", "fold"):
        if c not in fol.columns:
            sys.exit("folds 에 %s 가 없다" % c)
    dev = (dev[dev.sha256.isin(use)]
           .merge(lab, on="sha256").merge(fol[["sha256", "fold"]], on="sha256")
           .reset_index(drop=True))
    print("개발 데이터 cnn_use=true %d행 (기대 113,251)" % len(dev), flush=True)
    if len(dev) != 113251:
        print("  주의: 기대와 다르다", flush=True)
    print("폴드별 행수 %s" % dev.fold.value_counts().sort_index().to_dict(), flush=True)

    # ---------- test ----------
    cols_all = list(pd.read_parquet(a.test_tokens).columns)
    extra = [c for c in cols_all if c not in ("sha256", a.token_col)]
    if extra:
        sys.exit("test 파일에 허용되지 않은 컬럼이 있다: %s" % extra)
    te_df = pd.read_parquet(a.test_tokens, columns=["sha256", a.token_col])
    print("test 채점 행 %d" % len(te_df), flush=True)

    Xd = build_X(dev, a.token_col, a.seq_len)
    Xt = build_X(te_df, a.token_col, a.seq_len)
    for nm, X in (("dev", Xd), ("test", Xt)):
        if X.max() >= a.vocab_size:
            sys.exit("%s 에 어휘 범위를 넘는 id: max %d" % (nm, X.max()))
    print("X dev %s  X test %s" % (Xd.shape, Xt.shape), flush=True)

    ref = pd.read_parquet(a.ref_oof, columns=["sha256", "fold", "y_true", "score"])
    print("기준 OOF %d행 (%s)" % (len(ref), a.ref_oof), flush=True)
    ref_map = dict(zip(ref.sha256, ref.score))

    if a.dry_run:
        print("--dry-run: 추론하지 않고 종료", flush=True)
        return

    import torch
    dev_name = "cpu" if a.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_name)
    print("장치 %s" % dev_name, flush=True)

    def infer(model, X):
        model.eval()
        out = np.empty(len(X), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(X), a.eval_batch):
                xb = torch.from_numpy(X[i:i + a.eval_batch].astype(np.int64)).to(device)
                out[i:i + len(xb)] = model(xb).float().cpu().numpy()
        return out

    Xd_l = np.empty_like(Xd)
    Xt_l = np.empty_like(Xt)
    fold_arr = dev.fold.to_numpy()
    logits = np.zeros((a.n_folds, len(te_df)), dtype=np.float64)
    rep = {"branch": "기존 가중치 사용 (재학습 없음)", "folds": {},
           "args": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                    for k, v in vars(a).items()}}
    oof_check = {"max_abs_diff": 0.0, "rows": 0}
    diffs = []

    for k in range(a.n_folds):
        tr = np.flatnonzero(fold_arr != k)
        te = np.flatnonzero(fold_arr == k)
        lut, n_rare, cnt = fold_vocab_lut(Xd, tr, a.vocab_size, a.fold_vocab)
        np.take(lut, Xd, out=Xd_l)
        np.take(lut, Xt, out=Xt_l)
        unk_dev = float((Xd_l == UNK_ID).mean()) * 100
        unk_te = float((Xt_l == UNK_ID).mean()) * 100
        print("  fold %d: 학습 %d행 / 평가 %d행 | 학습 폴드에 등장한 id %d개, "
              "%d회 미만이라 UNK 로 접은 id %d개 -> UNK 비율 dev %.3f%% / test %.3f%%"
              % (k, len(tr), len(te), int((cnt > 0).sum()), a.fold_vocab, n_rare,
                 unk_dev, unk_te), flush=True)

        ck = os.path.join(a.ckpt_dir, "fold%d_best.pt" % k)
        if not os.path.exists(ck):
            sys.exit("가중치가 없다: %s" % ck)
        st = torch.load(ck, map_location=device, weights_only=False)
        model = build_model(a.vocab_size, a.emb_dim, a.n_filters, a.kernels,
                            a.dropout).to(device)
        model.load_state_dict(st["model"])
        print("    가중치 %s (epoch %s, inner_ap %s)"
              % (os.path.basename(ck), st.get("epoch"), st.get("inner_ap")), flush=True)

        # (1) 기존 OOF 재현 검사 — 평가 폴드를 다시 채점한다
        got = infer(model, Xd_l[te])
        want = np.array([ref_map.get(s, np.nan) for s in dev.sha256.to_numpy()[te]])
        ok = np.isfinite(want)
        d = np.abs(got[ok] - want[ok])
        diffs.append(d)
        oof_check["rows"] += int(ok.sum())
        oof_check["max_abs_diff"] = max(oof_check["max_abs_diff"], float(d.max()))
        print("    기존 OOF 재현: %d행 비교, 최대 차이 %.3e, 평균 차이 %.3e"
              % (int(ok.sum()), d.max(), d.mean()), flush=True)

        # (2) test 채점
        logits[k] = infer(model, Xt_l)
        rep["folds"][k] = {
            "train_rows": int(len(tr)), "eval_rows": int(len(te)),
            "ids_seen_in_train": int((cnt > 0).sum()), "ids_folded_to_unk": int(n_rare),
            "unk_pct_dev": unk_dev, "unk_pct_test": unk_te,
            "ckpt": os.path.basename(ck), "ckpt_epoch": st.get("epoch"),
            "ckpt_inner_ap": st.get("inner_ap"),
            "oof_rows_compared": int(ok.sum()),
            "oof_max_abs_diff": float(d.max()), "oof_mean_abs_diff": float(d.mean()),
            "test_logit_mean": float(logits[k].mean()),
            "test_logit_std": float(logits[k].std(ddof=0)),
        }
        del model, st
        if dev_name == "cuda":
            torch.cuda.empty_cache()

    alld = np.concatenate(diffs)
    rep["oof_reproduction"] = {"rows": int(alld.size),
                               "max_abs_diff": float(alld.max()),
                               "mean_abs_diff": float(alld.mean()),
                               "tolerance": a.oof_tol,
                               "passed": bool(alld.max() <= a.oof_tol)}
    print("기존 OOF 재현 합계: %d행, 최대 차이 %.3e, 평균 %.3e (허용 %.0e) -> %s"
          % (alld.size, alld.max(), alld.mean(), a.oof_tol,
             "통과" if alld.max() <= a.oof_tol else "실패"), flush=True)
    if alld.max() > a.oof_tol:
        with open(os.path.join(a.out, "cv5_stats.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2, default=float)
        sys.exit("기존 OOF 를 재현하지 못했다 — test 채점을 하지 않고 멈춘다")

    # ---------- 다섯 로짓의 산술 평균 ----------
    score = logits.mean(axis=0)
    out = pd.DataFrame({"sha256": te_df.sha256.to_numpy(), "score": score})
    dest = os.path.join(a.out, "test_scores_cv5.parquet")
    out.to_parquet(dest, index=False)
    print("저장 %s (%d행, [sha256, score])" % (dest, len(out)), flush=True)

    # 폴드별 점수도 남긴다 (분산 진단용, 라벨 없음)
    fl = pd.DataFrame({"sha256": te_df.sha256.to_numpy()})
    for k in range(a.n_folds):
        fl["logit_fold%d" % k] = logits[k]
    fl.to_parquet(os.path.join(a.out, "test_logits_per_fold.parquet"), index=False)

    C = np.corrcoef(logits)
    rep["per_fold_corr"] = C.tolist()
    rep["test_score"] = {
        "n": int(len(out)), "mean": float(score.mean()),
        "std": float(score.std(ddof=0)),
        "quantiles": {str(q): float(np.percentile(score, q))
                      for q in (1, 5, 25, 50, 75, 95, 99)},
        "min": float(score.min()), "max": float(score.max()),
        "nan": int(np.isnan(score).sum()), "inf": int(np.isinf(score).sum())}
    rep["single_fold_logit_std_mean"] = float(np.mean([logits[k].std(ddof=0)
                                                       for k in range(a.n_folds)]))
    with open(os.path.join(a.out, "cv5_stats.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps({"test_score": rep["test_score"],
                      "oof_reproduction": rep["oof_reproduction"],
                      "single_fold_logit_std_mean": rep["single_fold_logit_std_mean"]},
                     ensure_ascii=False, indent=2), flush=True)
    print("폴드 간 로짓 상관:", flush=True)
    for k in range(a.n_folds):
        print("  " + " ".join("%.6f" % C[k, j] for j in range(a.n_folds)), flush=True)


if __name__ == "__main__":
    main()
