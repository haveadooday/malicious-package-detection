#!/usr/bin/env python3
"""최종 CNN: 개발 데이터 cnn_use 행 전체로 1회 학습하고 test 토큰열을 채점한다.

구조와 학습 루프는 train_cnn1d.py 의 것을 그대로 쓴다(import).
이 파일이 하는 일은 입력을 모아 torch_predict_fold(...)(tr, te, ...) 를 한 번 호출하고
결과를 [sha256, score] 로 저장하는 것뿐이다. 모델 정의·옵티마이저·조기 종료·추론 코드는
train_cnn1d.py 안에 있고 여기서 복사하지 않는다.

폴드를 쓰지 않는다. 어휘는 vocabulary.json 전역 어휘(50,000)를 쓰고, **폴드 실험(980508)과 같은
규칙으로 드문 id 를 UNK 로 접는다**: 개발 데이터 학습 행에서만 빈도를 세어 `--fold-vocab` 회
미만인 id 를 UNK 로 바꾸고, 그 조회표를 개발 데이터와 test 양쪽에 적용한다.
빈도 계산에 test 를 쓰지 않는다 (`train_cnn1d.fold_vocab_lut` 이 그렇게 동작한다).

test 쪽 입력은 [sha256, input_ids] 뿐이다. 라벨·이름·경로·출처를 쓰지 않는다.
test 라벨이 없으므로 y 의 test 구간은 0 으로 채우며, 학습·조기 종료에 쓰이지 않는다
(tr 에만 학습이 돌고 inner 검증도 tr 안에서 떼어낸다).

  $ python train_cnn_final.py --out cnn_final
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cnn1d import (SEQ_LEN, UNK_ID, fold_vocab_lut,  # noqa: E402
                         load_vocab_json, torch_predict_fold)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev-tokens", default="sequences_dev_L2048_slim.parquet")
    p.add_argument("--test-tokens", default="sequences_L2048_test_slim.parquet")
    p.add_argument("--meta", default="cnn_meta_slim.parquet")
    p.add_argument("--labels", default="labels.parquet")
    p.add_argument("--folds", default="folds_slim.parquet")
    p.add_argument("--vocab-json", default="vocabulary.json")
    p.add_argument("--token-col", default="input_ids")
    p.add_argument("--out", default="cnn_final")
    # 폴드 실험과 동일하게 두는 값
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--fold-vocab", type=int, default=5, metavar="MIN_FREQ",
                   help="개발 데이터 학습 행에서 MIN_FREQ 회 미만인 id 를 UNK 로 접는다. "
                        "0 이면 끈다. 폴드 실험(980508)과 같은 값인 5 가 기본값")
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--n-filters", type=int, default=128)
    p.add_argument("--kernels", default="3,5,7")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--inner-frac", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--test-only", action="store_true",
                   help="입력 검사와 행수만 출력하고 학습하지 않는다")
    a = p.parse_args()
    # train_cnn1d.py main() 이 build_model 호출 전에 하는 인자 가공을 그대로 옮긴다.
    # (train_cnn1d.py:674) 문자열 "3,5,7" 을 int 리스트로 바꾼다 — 안 하면 build_model 의
    # k // 2 에서 TypeError 가 난다.
    a.kernels = [int(x) for x in a.kernels.split(",") if x.strip()]
    a.vocab_size = None  # 아래에서 vocabulary.json 으로 정한다

    # run() 이 참조하는 인자가 전부 있고 타입이 맞는지 미리 확인한다 (GPU 잡에서 터지지 않게)
    need = ("batch_size", "dropout", "emb_dim", "epochs", "eval_batch", "fold_vocab",
            "fpr", "inner_frac", "kernels", "lr", "max_epochs", "n_filters",
            "patience", "resume", "seed", "weight_decay", "workers")
    miss = [n for n in need if not hasattr(a, n)]
    if miss:
        sys.exit("run() 에 필요한 인자 누락: %s" % miss)
    if not (isinstance(a.kernels, list) and all(isinstance(k, int) for k in a.kernels)):
        sys.exit("kernels 가 int 리스트가 아니다: %r" % (a.kernels,))
    print("인자 확인 ok (kernels=%r)" % (a.kernels,), flush=True)

    os.makedirs(a.out, exist_ok=True)
    vsize, _ = load_vocab_json(a.vocab_json)
    a.vocab_size = int(vsize)
    print("어휘 크기 %d (%s)" % (a.vocab_size, a.vocab_json), flush=True)

    # ---- 개발 데이터
    dev = pd.read_parquet(a.dev_tokens, columns=["sha256", a.token_col])
    meta = pd.read_parquet(a.meta)
    use_col = "cnn_use"
    if use_col not in meta.columns:
        sys.exit("meta 에 cnn_use 가 없다: %s" % list(meta.columns))
    use = set(meta.loc[meta[use_col].astype(bool), "sha256"])
    lab = pd.read_parquet(a.labels, columns=["sha256", "label"])
    fol = pd.read_parquet(a.folds)
    ccol = "component_code" if "component_code" in fol.columns else "component_id"
    fol = fol[["sha256", ccol]]

    dev = dev[dev.sha256.isin(use)].merge(lab, on="sha256").merge(fol, on="sha256")
    print("개발 데이터 학습 행 %d (cnn_use=true)" % len(dev), flush=True)
    if len(dev) != 113251:
        print("  주의: 기대 113,251 행과 다르다", flush=True)

    # ---- test
    te_df = pd.read_parquet(a.test_tokens, columns=["sha256", a.token_col])
    extra = [c for c in pd.read_parquet(a.test_tokens).columns
             if c not in ("sha256", a.token_col)]
    if extra:
        sys.exit("test 파일에 허용되지 않은 컬럼이 있다: %s" % extra)
    print("test 채점 행 %d" % len(te_df), flush=True)

    n_dev, n_te = len(dev), len(te_df)
    X = np.zeros((n_dev + n_te, a.seq_len), dtype=np.int32)
    for i, ids in enumerate(dev[a.token_col].to_numpy()):
        v = np.asarray(ids, dtype=np.int32)[:a.seq_len]
        X[i, :len(v)] = v
    for i, ids in enumerate(te_df[a.token_col].to_numpy()):
        v = np.asarray(ids, dtype=np.int32)[:a.seq_len]
        X[n_dev + i, :len(v)] = v
    if X.max() >= a.vocab_size:
        sys.exit("어휘 범위를 넘는 id 가 있다: max %d >= %d" % (X.max(), a.vocab_size))

    y = np.zeros(n_dev + n_te, dtype=np.float32)
    y[:n_dev] = dev["label"].to_numpy().astype(np.float32)

    # 성분: 개발 데이터는 실제 값, test 는 행마다 고유한 음수 표지.
    # 조기 종료는 tr(개발 데이터) 안에서만 성분 단위로 떼어내므로 test 표지는 쓰이지 않는다.
    # te-tr 성분 겹침 검사는 그래서 test 에 대해 정보를 주지 않는다 (ANNEX_F §12 에 적었다).
    comp = np.empty(n_dev + n_te, dtype=object)
    comp[:n_dev] = dev[ccol].astype(str).to_numpy()
    comp[n_dev:] = np.array(["__test_%d" % i for i in range(n_te)], dtype=object)

    tr = np.arange(n_dev)
    te = np.arange(n_dev, n_dev + n_te)
    pos = int(y[:n_dev].sum())
    print("학습 %d행 (악성 %d / 정상 %d), 채점 %d행"
          % (n_dev, pos, n_dev - pos, n_te), flush=True)
    print("성분 겹침 학습∩채점 %d (0 이어야 한다)"
          % len(set(comp[tr].tolist()) & set(comp[te].tolist())), flush=True)

    # 드문 id 처리: 폴드 실험과 같은 규칙. 빈도는 tr(개발 데이터 학습 행)에서만 센다.
    # 조회표는 X 전체(개발 데이터 + test)에 적용된다 — fold_vocab_lut / run 이 그렇게 동작한다.
    x_src = None
    vocab_stats = {"fold_vocab_min_freq": int(a.fold_vocab)}
    if a.fold_vocab > 0:
        x_src = X.copy()
        lut, n_rare, cnt = fold_vocab_lut(x_src, tr, a.vocab_size, a.fold_vocab)
        # 전체(개발 데이터+test) 토큰의 id 분포. fold_vocab_lut 과 같은 블록 누적 방식으로
        # 센다 — 한 번에 bincount 하면 intp 변환 임시 배열이 수 GB 생긴다.
        bc = np.zeros(a.vocab_size, dtype=np.int64)
        for i in range(0, len(x_src), 4096):
            blk = x_src[i:i + 4096]
            bc += np.bincount(blk.ravel(), minlength=a.vocab_size)[:a.vocab_size]
        unk_tokens = int(bc[lut == UNK_ID].sum())
        total_tokens = int(x_src.size)
        vocab_stats.update({
            "ids_seen_in_train": int((cnt > 0).sum()),
            "ids_folded_to_unk": int(n_rare),
            "unk_token_ratio_pct": round(100.0 * unk_tokens / total_tokens, 6),
            "unk_tokens": unk_tokens,
            "total_tokens": total_tokens,
        })
        print("드문 id 처리: 학습 행에 등장한 id %d개, %d회 미만이라 UNK 로 접은 id %d개 "
              "-> 전체 토큰 중 UNK %.3f%%"
              % (vocab_stats["ids_seen_in_train"], a.fold_vocab, n_rare,
                 vocab_stats["unk_token_ratio_pct"]), flush=True)
        print("  빈도 계산에 test 를 쓰지 않았다 (tr 만 셌다)", flush=True)
    else:
        print("드문 id 처리: 끔 (--fold-vocab 0)", flush=True)

    if a.test_only:
        print("--test-only: 학습하지 않고 종료", flush=True)
        return

    dev_name = "cpu"
    if not a.cpu:
        import torch
        dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    print("장치 %s" % dev_name, flush=True)

    run = torch_predict_fold(X, y, a, dev_name, x_src=x_src)
    ckpt = os.path.join(a.out, "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    scores = run(tr, te, 0, ckpt, None, comp)

    out = pd.DataFrame({"sha256": te_df["sha256"].to_numpy(),
                        "score": np.asarray(scores, dtype=np.float64)})
    dest = os.path.join(a.out, "test_scores.parquet")
    out.to_parquet(dest, index=False)
    print("저장 %s (%d행, [sha256, score])" % (dest, len(out)), flush=True)
    stats = {"n_train": n_dev, "n_test": n_te, "vocab_size": a.vocab_size,
             "score_mean": float(out.score.mean()), "score_std": float(out.score.std(ddof=0)),
             "quantiles": {str(q): float(np.percentile(out.score, q))
                           for q in (1, 5, 25, 50, 75, 95, 99)},
             "vocab": vocab_stats}
    with open(os.path.join(a.out, "test_score_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print("모델 가중치: %s/fold0_best.pt (조기 종료 복원본), fold0_last.pt" % ckpt, flush=True)


if __name__ == "__main__":
    main()
