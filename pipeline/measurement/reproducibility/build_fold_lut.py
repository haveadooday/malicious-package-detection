#!/usr/bin/env python3
"""[승인 6] 폴드별 조회표 5개를 한 번 만든다 (2026-11-25).

학습 행 합치기는 score_cv5_test.py main() 의 '개발 데이터' 부분을 그대로 옮겼다.
build_X 는 score_cv5_test.py, fold_vocab_lut·load_vocab_json 은 train_cnn1d.py 에서 불러 쓴다(복사·수정 없음).
조회표 말고 다른 것(점수·기준·통계)은 계산하지 않는다. 확인 두 가지:
  (1) 합친 행 수 == --expect-rows   (2) 폴드 0 의 UNK 로 접힌 id 수 == --expect-fold0
하나라도 다르면 아무것도 저장하지 않고 멈춘다(종료 코드 3).
"""
import argparse
import hashlib
import json
import os
import sys
import time


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True)
    p.add_argument("--dev-tokens", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--vocab-json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--token-col", default="input_ids")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--fold-vocab", type=int, default=5)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--expect-rows", type=int, default=113251)
    p.add_argument("--expect-fold0", type=int, default=1077)
    a = p.parse_args()

    sys.path.insert(0, a.code)
    import numpy as np
    import pandas as pd
    from score_cv5_test import build_X
    from train_cnn1d import fold_vocab_lut, load_vocab_json

    vsize, _ = load_vocab_json(a.vocab_json)
    vocab_size = int(vsize)

    # ---- score_cv5_test.py main() '개발 데이터' 부분과 같다 ----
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
    del meta, lab, fol, use
    rows = int(len(dev))
    print("합친 행 %d (기대 %d)" % (rows, a.expect_rows), flush=True)
    if rows != a.expect_rows:
        print("STOP: 행 수가 다르다. 조회표를 저장하지 않는다", flush=True)
        return 3

    Xd = build_X(dev, a.token_col, a.seq_len)
    if Xd.max() >= vocab_size:   # score_cv5_test.py 와 같은 입력 검사
        sys.exit("dev 에 어휘 범위를 넘는 id: max %d" % Xd.max())
    fold_arr = dev.fold.to_numpy()
    del dev

    luts, n_rare = [], []
    for k in range(a.n_folds):
        tr = np.flatnonzero(fold_arr != k)
        lut, nr, _cnt = fold_vocab_lut(Xd, tr, vocab_size, a.fold_vocab)
        luts.append(lut)
        n_rare.append(int(nr))
        print("fold %d: UNK 로 접힌 id %d개" % (k, nr), flush=True)
    del Xd

    if n_rare[0] != a.expect_fold0:
        print("STOP: 폴드 0 의 UNK 로 접힌 id 수 %d 가 기대 %d 와 다르다. 조회표를 저장하지 않는다"
              % (n_rare[0], a.expect_fold0), flush=True)
        return 3

    os.makedirs(a.out, exist_ok=True)
    files = {}
    for k, lut in enumerate(luts):
        dest = os.path.join(a.out, "fold%d_lut.npy" % k)
        if os.path.exists(dest):
            sys.exit("이미 있다(덮어쓰지 않음): %s" % dest)
        tmp = dest + ".tmp"
        with open(tmp, "wb") as f:
            np.save(f, lut.astype(np.int32), allow_pickle=False)
        os.chmod(tmp, 0o444)
        os.rename(tmp, dest)
        files["fold%d_lut.npy" % k] = sha(dest)
    man = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "rule": "score_cv5_test.py 학습 행 합치기 + train_cnn1d.fold_vocab_lut (min_freq=%d)" % a.fold_vocab,
        "rows_merged": rows, "vocab_size": vocab_size, "fold_vocab": a.fold_vocab,
        "seq_len": a.seq_len, "dtype": "int32", "shape": [vocab_size],
        "ids_folded_to_unk": {str(k): v for k, v in enumerate(n_rare)},
        "check_fold0": {"expected": a.expect_fold0, "got": n_rare[0], "ok": True},
        "check_folds1_4": "사용자가 cv5_stats.json 값을 알려 준 뒤 대조",
        "lut_sha256": files,
        "inputs_sha256": {os.path.basename(x): sha(x) for x in
                          (a.dev_tokens, a.meta, a.labels, a.folds, a.vocab_json)},
        "code_sha256": {n: sha(os.path.join(a.code, n)) for n in
                        ("train_cnn1d.py", "score_cv5_test.py", "ensemble_analysis.py")},
    }
    mp = os.path.join(a.out, "lut_manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    os.chmod(mp, 0o444)
    print(json.dumps({"lut_sha256": files, "ids_folded_to_unk": n_rare}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
