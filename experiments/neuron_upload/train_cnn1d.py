#!/usr/bin/env python3
"""1D-CNN OOF 학습 (뉴론 GPU). 정수 토큰 시퀀스 -> 악성 확률.

  # 합성 데이터 2,000행으로 전 과정 시험
  python train_cnn1d.py --synth-rows 2000 --folds folds_slim.parquet --out synth_run

  # 실제 토큰이 도착한 뒤
  python train_cnn1d.py --tokens tokens.parquet --folds folds_slim.parquet \
      --labels labels.parquet --out run1

  # torch 없이 데이터 조립/스키마/지표 경로만 검증
  python train_cnn1d.py --selftest

구조: Embedding -> Conv1d(k=3,5,7) 병렬 -> 전역 최대 풀링 -> 분류기.
OOF는 fold_assignment의 기존 fold를 그대로 쓴다 (split=dev만, test는 읽지 않는다).

어휘 사전은 여기서 만들지 않는다. 예약 id만 고정해 두고, 실제 매핑은 토큰이
도착한 뒤 dev에서만 만든다. 이 스크립트는 입력 id가 [0, vocab_size) 범위인지만 검사한다.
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
from ensemble_analysis import all_metrics, op_point_at_fpr   # 지표는 한 구현만 쓴다

SEQ_LEN = 2048
PAD_ID, UNK_ID = 0, 1
SEP_HOOK_ID, SEP_ENTRY_ID, SEP_BODY_ID = 2, 3, 4
RESERVED = 5                      # 실제 어휘 id는 5번부터
SEPS = {"<SEP_HOOK>": SEP_HOOK_ID, "<SEP_ENTRY>": SEP_ENTRY_ID, "<SEP_BODY>": SEP_BODY_ID}
OOF_COLS = ["sha256", "fold", "y_true", "score", "y_pred_proba"]
# 모델 입력은 토큰 시퀀스뿐이다. 아래 컬럼은 집계·필터에만 쓰고 모델에 넣지 않는다.
AGG_ONLY = ["ecosystem", "status", "dist_format", "version_malformed",
            "seq_len", "n_unk", "cnn_use", "exclude_reason", "dedup_unit_id"]


def load_vocab_json(path):
    """토큰화 산출물의 vocabulary.json. 특수 토큰이 size 안에 포함돼 있어야 한다."""
    with open(path, encoding="utf-8") as f:
        v = json.load(f)
    toks = v["tokens"]
    size = int(v["size"])
    if size != len(toks):
        sys.exit(f"{path}: size {size} != len(tokens) {len(toks)}")
    if int(v.get("pad_id", -1)) != PAD_ID or int(v.get("unk_id", -1)) != UNK_ID:
        sys.exit(f"{path}: pad_id/unk_id 가 {PAD_ID}/{UNK_ID} 가 아니다 "
                 f"({v.get('pad_id')}/{v.get('unk_id')})")
    head = list(toks[:RESERVED])
    want = ["<PAD>", "<UNK>"] + list(v.get("separators", []))
    if head[:len(want)] != want:
        sys.exit(f"{path}: 앞 {len(want)}개 토큰이 특수 토큰이 아니다: {head}")
    print(f"어휘 {path}: size={size} (특수 토큰 포함: {want}), "
          f"min_freq={v.get('min_freq')}, built_from={v.get('built_from')!r}, "
          f"seq_len={v.get('sequence_length')}")
    return size, v


# ------------------------------------------------------------------ 데이터

def build_vocab(str_tokens_path, folds_path, out_json, token_col="tokens",
                min_count=1):
    """어휘 사전을 **dev 전체에서 한 번** 만든다. 폴드별로 만들지 않는다.

    폴드별로 만들면 폴드마다 id 공간이 달라져 OOF를 한 모델처럼 다룰 수 없고,
    test 토큰을 넣으면 평가가 오염된다. 그래서 split=dev 행만 세고, test 행은
    읽지도 않았음을 메타데이터에 남긴다.
    """
    folds = pd.read_parquet(folds_path, columns=["sha256", "split"])
    dev_sha = set(folds.loc[folds["split"] == "dev", "sha256"])
    test_sha = set(folds.loc[folds["split"] != "dev", "sha256"])
    tk = pd.read_parquet(str_tokens_path)
    used = tk["sha256"].isin(dev_sha)
    if int(tk.loc[~used, "sha256"].isin(test_sha).sum()):
        print(f"주의: 입력에 test/기타 행 {int((~used).sum()):,}개가 있다 — 어휘에서 제외한다")

    from collections import Counter
    cnt = Counter()
    for seq in tk.loc[used, token_col]:
        if seq is not None:
            cnt.update(str(t) for t in seq)
    types = [t for t, c in cnt.most_common() if c >= min_count]
    vocab = {t: i + RESERVED for i, t in enumerate(types)}
    meta = {"reserved": {"<PAD>": PAD_ID, "<UNK>": UNK_ID, **SEPS},
            "vocab_size": RESERVED + len(vocab), "n_types": len(vocab),
            "min_count": min_count, "built_from_rows": int(used.sum()),
            "dev_rows_total": len(dev_sha), "test_rows_included": 0,
            "token_occurrences": int(sum(cnt.values()))}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "vocab": vocab}, f, ensure_ascii=False)
    print(f"어휘 사전 -> {out_json}: {json.dumps(meta, ensure_ascii=False)}")
    return out_json


def inner_split_by_component(comp, tr, seed, frac=0.15):
    """학습 행을 **성분(component_id) 단위**로 쪼개 내부 검증분을 만든다.

    같은 성분이 학습과 내부 검증에 함께 들어가면 조기 종료 판단이 그 성분을
    외운 상태로 내려져 누수가 된다. 행 단위로 자르면 그 일이 반드시 생긴다.
    반환 전에 두 쪽의 성분 교집합이 0인지 검사한다.
    """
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
    assert not (sf & si), f"학습/내부검증 성분 겹침 {len(sf & si)}개"
    assert inner.size and fit.size, (inner.size, fit.size)
    return fit, inner, len(si), len(sf)



def pad_batch(seqs, seq_len=SEQ_LEN):
    """가변 길이 시퀀스를 (n, seq_len) int32로. 초과는 절단, 부족은 PAD_ID."""
    n = len(seqs)
    X = np.full((n, seq_len), PAD_ID, dtype=np.int32)
    lens = np.zeros(n, dtype=np.int32)
    # ponytail: 행 루프. 117k x 2048이면 수 초 걸린다. 더 커지면 pyarrow
    # ListArray를 flat + offsets로 받아 벡터화할 것.
    for i, s in enumerate(seqs):
        a = np.asarray(s, dtype=np.int64)
        a = a[:seq_len]
        X[i, :a.size] = a
        lens[i] = a.size
    return X, lens


def exclusion_report(meta, out_dir):
    """cnn_use=False 행을 라벨·생태계별로 센다. OOF에는 넣지 않는다."""
    bad = meta[~meta["cnn_use"].astype(bool)]
    tab = pd.crosstab(bad["ecosystem"], bad["label"], margins=True)
    by_reason = bad["exclude_reason"].value_counts(dropna=False)
    print(f"cnn_use=False {len(bad):,}행 — OOF에 넣지 않는다")
    print(tab.to_string())
    print("제외 사유별:", by_reason.to_dict())
    os.makedirs(out_dir, exist_ok=True)
    tab.to_csv(os.path.join(out_dir, "excluded_by_label_ecosystem.csv"))
    by_reason.rename("rows").to_csv(os.path.join(out_dir, "excluded_by_reason.csv"))
    # 생태계별 사용 비율 (악성 gem 같은 편중을 드러낸다)
    use = meta.groupby(["ecosystem", "label"])["cnn_use"].agg(["size", "sum"])
    use["used_pct"] = use["sum"] / use["size"] * 100
    use.to_csv(os.path.join(out_dir, "usage_by_label_ecosystem.csv"))
    print(use.round(2).to_string())
    return {"excluded_rows": int(len(bad)),
            "excluded_by_reason": {str(k): int(v) for k, v in by_reason.items()},
            "excluded_by_label": {int(k): int(v) for k, v in
                                  bad["label"].value_counts().items()},
            "excluded_by_ecosystem": {str(k): int(v) for k, v in
                                      bad["ecosystem"].value_counts().items()}}


def load_data(a):
    """토큰 + fold + 라벨을 조립한다. 반환: (meta df, X, y, fold, lens, stats)"""
    tk = pd.read_parquet(a.tokens)
    if a.token_col not in tk.columns:
        sys.exit(f"{a.tokens}: 토큰 컬럼 '{a.token_col}'이 없다 (컬럼: {list(tk.columns)})")
    if "sha256" not in tk.columns:
        sys.exit(f"{a.tokens}: sha256 컬럼이 없다")
    if tk["sha256"].duplicated().any():
        sys.exit(f"{a.tokens}: sha256 중복 {int(tk['sha256'].duplicated().sum())}건")

    folds = pd.read_parquet(a.folds)
    for c in ("sha256", "split", "fold"):
        if c not in folds.columns:
            sys.exit(f"{a.folds}: '{c}' 컬럼이 없다")
    cols = ["sha256", "fold"] + (["component_code"] if "component_code"
                                 in folds.columns else [])
    dev = folds.loc[folds["split"] == "dev", cols]   # test는 읽지 않는다
    stats = {"tokens_rows": len(tk), "dev_rows": len(dev)}

    # 양쪽에 같은 이름의 컬럼이 있으면 merge 가 fold_x/fold_y 로 쪼갠다.
    # folds 파일을 정본으로 쓰되, 값이 다르면 조용히 넘기지 않고 멈춘다.
    dup = [c for c in tk.columns if c in dev.columns and c != "sha256"]
    df = dev.merge(tk, on="sha256", how="inner", suffixes=("", "__tk"))
    for c in dup:
        bad = int((df[c].to_numpy() != df[c + "__tk"].to_numpy()).sum())
        if bad:
            sys.exit(f"'{c}' 가 {a.folds} 와 {a.tokens} 에서 {bad}행 다르다")
        df = df.drop(columns=[c + "__tk"])
    if dup:
        print(f"토큰 파일과 겹친 컬럼 {dup}: 값 일치 확인 후 folds 쪽을 쓴다")
    stats["joined_rows"] = len(df)
    stats["dev_without_tokens"] = len(dev) - len(df)

    # cnn_meta: cnn_use=True 만 학습·평가한다
    if a.meta:
        mt = pd.read_parquet(a.meta)
        need = {"sha256", "cnn_use"}
        if not need <= set(mt.columns):
            sys.exit(f"{a.meta}: {sorted(need - set(mt.columns))} 컬럼 없음")
        cols = ["sha256", "cnn_use"] + [c for c in
                ("exclude_reason", "dedup_unit_id") if c in mt.columns]
        df = df.merge(mt[cols], on="sha256", how="left")
        if df["cnn_use"].isna().any():
            sys.exit(f"{a.meta}: cnn_use 가 없는 행 {int(df['cnn_use'].isna().sum())}개")

    if "label" not in df.columns:
        if not a.labels:
            sys.exit("라벨이 없다. fold_assignment에는 label 컬럼이 없으므로 "
                     "--labels <sha256,label parquet>를 주거나 토큰 파일에 label을 넣을 것")
        lb = pd.read_parquet(a.labels)
        if not {"sha256", "label"} <= set(lb.columns):
            sys.exit(f"{a.labels}: sha256/label 컬럼이 필요하다")
        before = len(df)
        df = df.merge(lb[["sha256", "label"]], on="sha256", how="inner")
        stats["rows_without_label"] = before - len(df)
    if df.empty:
        sys.exit("조인 결과가 비었다 — sha256 형식/분할을 확인할 것")

    if a.meta:
        stats["cnn_use_true"] = int(df["cnn_use"].astype(bool).sum())
        stats["cnn_use_false"] = int((~df["cnn_use"].astype(bool)).sum())
        stats.update(exclusion_report(df, a.out))
        df = df[df["cnn_use"].astype(bool)].reset_index(drop=True)
        print(f"cnn_use=True {len(df):,}행으로 학습·평가한다", flush=True)

    # 빈 입력은 학습에서 빼되 건수를 남긴다 (seq_len 컬럼이 있으면 그것으로 판정)
    if "seq_len" in df.columns:
        nraw = df["seq_len"].astype("int64")
    else:
        nraw = df[a.token_col].map(lambda s: 0 if s is None else len(s))
    stats["empty_input_rows"] = int((nraw == 0).sum())
    keep = nraw > 0
    if stats["empty_input_rows"]:
        # 나중에 표 모델 결과로 채울 대상이므로 sha256을 따로 남긴다
        os.makedirs(a.out, exist_ok=True)
        ep = os.path.join(a.out, "empty_input_sha256.csv")
        df.loc[~keep, ["sha256", "fold"]].to_csv(ep, index=False)
        stats["empty_input_list"] = ep
        print(f"빈 입력 {stats['empty_input_rows']:,}행 -> {ep} (학습에서 제외)")
    df = df.loc[keep].reset_index(drop=True)

    # 고정 길이 리스트면 그대로 쌓는다 (행 루프 회피)
    col = df[a.token_col]
    try:
        first = np.asarray(col.iloc[0])
        fixed = all(len(np.asarray(x)) == a.seq_len for x in col.head(64))
    except Exception:
        fixed = False
    if fixed and len(first) == a.seq_len:
        X = np.stack([np.asarray(x, dtype=np.int32) for x in col])
        lens = (X != PAD_ID).sum(axis=1).astype(np.int32)
        if "seq_len" in df.columns:
            sl = df["seq_len"].to_numpy()
            d_ = int((np.minimum(sl, a.seq_len) != lens).sum())
            if d_:
                print(f"주의: seq_len 컬럼과 PAD 기준 길이가 다른 행 {d_:,}개")
    else:
        X, lens = pad_batch(df[a.token_col].tolist(), a.seq_len)
    stats["rows_used"] = int(len(df))
    stats["len_min"], stats["len_max"] = int(lens.min()), int(lens.max())
    stats["len_mean"] = float(lens.mean())
    stats["truncated_rows"] = int((nraw.loc[keep].to_numpy() > a.seq_len).sum())

    bad = int((X < 0).sum() + (X >= a.vocab_size).sum())
    if bad:
        sys.exit(f"토큰 id가 [0,{a.vocab_size}) 범위를 벗어난 값 {bad}개 "
                 f"(최대 {int(X.max())}) — --vocab-size를 맞추거나 토큰화를 확인할 것")
    for nm, i in SEPS.items():
        stats[f"rows_with_{nm}"] = int((X == i).any(axis=1).sum())

    y = df["label"].to_numpy().astype(np.float32)
    fold = df["fold"].to_numpy().astype(np.int64)
    for c in AGG_ONLY:                 # 집계 전용 컬럼은 meta 로만 넘긴다
        if c in df.columns:
            stats.setdefault("agg_only_present", []).append(c)
    comp = (df["component_code"].to_numpy() if "component_code" in df.columns
            else None)
    stats["components"] = int(len(np.unique(comp))) if comp is not None else None
    if comp is None:
        print("경고: folds 파일에 component_code가 없다 — 성분 단위 내부 검증 불가")
    stats["pos"] = int((y == 1).sum())
    stats["folds"] = {int(k): int(v) for k, v in
                      pd.Series(fold).value_counts().sort_index().items()}
    keep_meta = ["sha256", "fold"] + [c for c in AGG_ONLY if c in df.columns]
    return df[keep_meta], X, y, fold, lens, stats, comp


def make_synth(path, folds_path, rows, vocab_size, seq_len, seed=0):
    """같은 규격의 합성 데이터. 성능 보고용이 아니고 경로 검증용이다.
    실제 sha256과 fold를 쓰기 위해 fold_assignment의 dev에서 표본을 뽑는다."""
    rng = np.random.default_rng(seed)
    fa = pd.read_parquet(folds_path)
    dev = fa.loc[fa["split"] == "dev", "sha256"]
    if len(dev) < rows:
        sys.exit(f"dev 행수 {len(dev)} < 요청 {rows}")
    sha = dev.sample(n=rows, random_state=seed).to_numpy()
    y = rng.integers(0, 2, rows)
    seqs, empties = [], 0
    for i in range(rows):
        if i % 100 == 0:                      # 빈 입력 경로도 시험한다
            seqs.append(np.zeros(0, dtype=np.int32)); empties += 1; continue
        n = int(rng.integers(50, seq_len + 200))          # 절단 경로도 시험한다
        t = rng.integers(RESERVED, vocab_size, n).astype(np.int32)
        # 구분자 3종을 섞어 넣는다
        for sid in (SEP_HOOK_ID, SEP_ENTRY_ID, SEP_BODY_ID):
            pos = rng.integers(0, max(n, 1), max(1, n // 400))
            t[pos] = sid
        if y[i] == 1:                     # 라벨과 상관있는 신호를 심어 학습 경로 확인
            t[rng.integers(0, max(n, 1), max(2, n // 50))] = RESERVED
        seqs.append(t)
    pd.DataFrame({"sha256": sha, "tokens": seqs, "label": y.astype(np.int8)}).to_parquet(
        path, index=False)
    print(f"합성 데이터 {rows:,}행 -> {path} (빈 입력 {empties}행 포함)")
    return path


# ------------------------------------------------------------------ 모델

def build_model(vocab_size, emb_dim, n_filters, kernels, dropout):
    import torch
    from torch import nn

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
            self.convs = nn.ModuleList(
                [nn.Conv1d(emb_dim, n_filters, k, padding=k // 2) for k in kernels])
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(n_filters * len(kernels), 1)

        def forward(self, x):
            # x: (B, L) int64. PAD 위치는 풀링에서 제외한다 (안 하면 PAD가 최대값을
            # 차지해 길이에 따라 출력이 흔들린다).
            m = (x != PAD_ID).unsqueeze(1)                 # (B,1,L)
            h = self.emb(x).transpose(1, 2)                # (B,E,L)
            outs = []
            for cv in self.convs:
                z = torch.relu(cv(h))[..., :x.size(1)]     # (B,F,L)
                z = z.masked_fill(~m, float("-inf"))
                z = z.max(dim=2).values
                outs.append(torch.nan_to_num(z, neginf=0.0))
            return self.fc(self.drop(torch.cat(outs, dim=1))).squeeze(1)

    return TextCNN()


def fold_vocab_lut(x_src, tr, vocab_size, min_freq):
    """학습 폴드의 시퀀스에서만 토큰 id 출현을 세고, min_freq 미만인 id 를
    UNK 로 보내는 조회표를 만든다. PAD/UNK/SEP 는 건드리지 않는다."""
    cnt = np.zeros(vocab_size, dtype=np.int64)
    for i in range(0, len(tr), 4096):            # 메모리 절약: 조금씩 센다
        blk = x_src[tr[i:i + 4096]]
        cnt += np.bincount(blk.ravel(), minlength=vocab_size)[:vocab_size]
    lut = np.arange(vocab_size, dtype=np.int32)
    rare = cnt < min_freq
    rare[:RESERVED] = False                      # 특수 토큰은 보존
    lut[rare] = UNK_ID
    return lut, int(rare.sum()), cnt


def torch_predict_fold(X, y, args, dev_name, x_src=None):
    """fold 하나를 학습하고 홀드아웃 점수(logit)를 돌려주는 함수를 만든다.

    x_src 가 주어지면 **폴드별 어휘**를 쓴다: 학습 폴드에서만 센 빈도로 조회표를
    만들어 X 의 내용을 제자리 갱신한다 (X 를 읽는 쪽 참조는 그대로 둔다).
    """
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device(dev_name)

    def infer(model, idx):
        model.eval()
        out = np.empty(len(idx), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(idx), args.eval_batch):
                j = idx[i:i + args.eval_batch]
                xb = torch.from_numpy(X[j].astype(np.int64)).to(device)
                out[i:i + len(j)] = model(xb).float().cpu().numpy()
        return out

    def run(tr, te, k, ckpt_dir, fold_all=None, comp_all=None):
        torch.manual_seed(args.seed + k)
        if x_src is not None:
            # 폴드별 어휘: 학습 폴드(tr)만으로 세고, 학습·평가 **양쪽**에 적용한다.
            lut, n_rare, cnt = fold_vocab_lut(x_src, tr, args.vocab_size,
                                              args.fold_vocab)
            np.take(lut, x_src, out=X)           # X 내용을 제자리 갱신
            used = int((cnt > 0).sum())
            unk_pct = float((X == UNK_ID).mean()) * 100
            print(f"  fold {k}: 폴드별 어휘 — 학습 폴드에 등장한 id {used:,}개, "
                  f"{args.fold_vocab}회 미만이라 UNK 로 접은 id {n_rare:,}개 "
                  f"-> 전체 토큰 중 UNK {unk_pct:.3f}%", flush=True)
        model = build_model(args.vocab_size, args.emb_dim, args.n_filters,
                            args.kernels, args.dropout).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
        lossf = nn.BCEWithLogitsLoss()

        # 조기 종료/epoch 수는 **학습 폴드 안에서 떼어낸 검증분**으로 정한다.
        # 평가 폴드(te)의 성능은 절대 보지 않는다 — 그러면 OOF가 오염된다.
        inner, tr_fit = np.empty(0, dtype=int), tr
        if args.epochs <= 0:
            if comp_all is None:
                sys.exit("조기 종료에는 component_code가 필요하다 "
                         "(folds 파일에 없으면 --epochs N으로 고정 epoch을 쓸 것)")
            tr_fit, inner, n_ci, n_cf = inner_split_by_component(
                comp_all, tr, args.seed + k, args.inner_frac)
            # 평가 폴드와 학습/내부검증의 성분 겹침도 0이어야 한다 (release_v2 보장)
            ca = np.asarray(comp_all)
            s_te = set(np.unique(ca[te]).tolist())
            ov_fit = len(s_te & set(np.unique(ca[tr_fit]).tolist()))
            ov_inn = len(s_te & set(np.unique(ca[inner]).tolist()))
            if ov_fit or ov_inn:
                sys.exit(f"fold {k}: 평가 폴드와 성분 겹침 "
                         f"(학습 {ov_fit}, 내부검증 {ov_inn}) — fold 구성 확인")
            print(f"  fold {k}: 학습 {len(tr_fit):,}행/{n_cf:,}성분, "
                  f"내부검증 {len(inner):,}행/{n_ci:,}성분 | 성분 겹침 "
                  f"학습∩내부검증 0, 평가∩학습 0, 평가∩내부검증 0", flush=True)

        ds = TensorDataset(torch.from_numpy(X[tr_fit].astype(np.int64)),
                           torch.from_numpy(y[tr_fit]))
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"),
                        drop_last=False)

        last = os.path.join(ckpt_dir, f"fold{k}_last.pt")
        best = os.path.join(ckpt_dir, f"fold{k}_best.pt")
        start, best_ap, bad = 0, -1.0, 0
        if args.resume and os.path.exists(last):
            st = torch.load(last, map_location=device, weights_only=False)
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
            start, best_ap, bad = st["epoch"] + 1, st.get("best_ap", -1.0), st.get("bad", 0)
            print(f"  fold {k}: 체크포인트 재개 (epoch {start}, best_ap {best_ap:.5f})",
                  flush=True)

        max_ep = args.epochs if args.epochs > 0 else args.max_epochs
        hist = []
        for ep in range(start, max_ep):
            model.train()
            tot, nb, t0 = 0.0, 0, time.time()
            for xb, yb in dl:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = lossf(model(xb), yb)
                loss.backward()
                opt.step()
                tot += float(loss.detach()); nb += 1
            msg = f"  fold {k} epoch {ep}: loss {tot / max(nb, 1):.5f}"
            ap = None
            if len(inner):
                _, ap, _ = all_metrics(y[inner].astype(int), infer(model, inner), args.fpr)
                msg += f" / inner AP {ap:.5f}"
                if ap > best_ap:
                    best_ap, bad = ap, 0
                    torch.save({"model": model.state_dict(), "epoch": ep,
                                "inner_ap": ap}, best)
                    msg += " *best*"
                else:
                    bad += 1
            hist.append({"fold": int(k), "epoch": ep, "loss": tot / max(nb, 1),
                         "inner_ap": ap})
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": ep, "best_ap": best_ap, "bad": bad}, last)
            print(f"{msg} ({time.time() - t0:.0f}s)", flush=True)
            if len(inner) and bad >= args.patience:
                print(f"  fold {k}: 내부 검증 {args.patience}회 미개선 -> 조기 종료",
                      flush=True)
                break

        if len(inner) and os.path.exists(best):
            st = torch.load(best, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            print(f"  fold {k}: best epoch {st['epoch']} 복원 "
                  f"(inner AP {st['inner_ap']:.5f})", flush=True)
        pd.DataFrame(hist).to_csv(os.path.join(ckpt_dir, f"fold{k}_history.csv"),
                                  index=False)
        return infer(model, te)

    return run


# ------------------------------------------------------------------ OOF

def run_oof(meta, y, fold, args, predict_fold, out_dir, comp=None):
    """fold별로 학습/예측해 OOF를 만든다. 완료된 fold는 건너뛴다 (재개)."""
    ckpt = os.path.join(out_dir, "ckpt")
    os.makedirs(ckpt, exist_ok=True)
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(fold)):
        done = os.path.join(ckpt, f"oof_fold{k}.npy")
        te = np.flatnonzero(fold == k)
        if args.resume and os.path.exists(done):
            oof[te] = np.load(done)
            print(f"fold {k}: 완료본 사용 ({len(te):,}행)", flush=True)
            continue
        tr = np.flatnonzero(fold != k)
        print(f"fold {k}: 학습 {len(tr):,} / 평가 {len(te):,}", flush=True)
        t0 = time.time()
        try:
            oof[te] = predict_fold(tr, te, int(k), ckpt, fold, comp)
        except TypeError:
            oof[te] = predict_fold(tr, te, int(k), ckpt)   # selftest의 단순 함수
        np.save(done, oof[te])
        print(f"fold {k}: {time.time() - t0:.0f}s", flush=True)
    if np.isnan(oof).any():
        sys.exit(f"OOF에 결측 {int(np.isnan(oof).sum())}행")

    proba = 1.0 / (1.0 + np.exp(-oof))
    res = pd.DataFrame({"sha256": meta["sha256"].to_numpy(), "fold": fold,
                        "y_true": y.astype(np.int8), "score": oof,
                        "y_pred_proba": proba})[OOF_COLS]
    path = os.path.join(out_dir, "cnn1d.parquet")
    res.to_parquet(path, index=False)
    return res, path


def contrast_oof(meta, y, fold, comp, seed=42):
    """대조 실험: 시퀀스 길이와 **행별** 사전 밖 토큰 비율 두 값만으로 로지스틱 회귀.
    같은 폴드·같은 행을 쓰고, 폴드별로 나머지 폴드로 학습해 누수를 막는다.
    CNN이 이 단순한 신호를 얼마나 넘는지 보려는 대조군이다."""
    from ensemble_analysis import logit_fit, logit_predict
    sl = meta["seq_len"].to_numpy(dtype=np.float64)
    nu = meta["n_unk"].to_numpy(dtype=np.float64)
    oov = nu / np.maximum(sl, 1.0)
    F = np.column_stack([sl / 2048.0, oov])          # 스케일만 맞춘다
    out = np.full(len(y), np.nan)
    coefs = {}
    for k in sorted(np.unique(fold)):
        te = fold == k
        w = logit_fit(F[~te], y[~te].astype(np.float64), l2=1e-6)
        out[te] = logit_predict(F[te], w)
        coefs[int(k)] = [float(x) for x in w]
    print("대조 로지스틱 계수 (절편, seq_len/2048, oov_ratio):")
    for k, w in coefs.items():
        print(f"  fold {k}: {[round(x, 4) for x in w]}")
    print(f"  행별 oov 평균: 정상 {oov[y == 0].mean()*100:.4f}% / "
          f"악성 {oov[y == 1].mean()*100:.4f}%")
    print(f"  풀드 oov: 정상 {nu[y == 0].sum()/sl[y == 0].sum()*100:.4f}% / "
          f"악성 {nu[y == 1].sum()/sl[y == 1].sum()*100:.4f}%", flush=True)
    return out, {"coefs": coefs,
                 "oov_rowmean_benign_pct": float(oov[y == 0].mean() * 100),
                 "oov_rowmean_malicious_pct": float(oov[y == 1].mean() * 100),
                 "oov_pooled_benign_pct":
                     float(nu[y == 0].sum() / sl[y == 0].sum() * 100),
                 "oov_pooled_malicious_pct":
                     float(nu[y == 1].sum() / sl[y == 1].sum() * 100)}


def block_metrics(y, s, comp, eco, fpr, n_boot, seed):
    from ensemble_analysis import ComponentBootstrap, ci
    auc, ap, r5 = all_metrics(y, s, fpr)
    thr, tp, fp = op_point_at_fpr(y, s, fpr)
    out = {"rows": int(len(y)), "pos": int((y == 1).sum()),
           "auc": auc, "ap": ap, f"recall_fpr{fpr:g}": r5,
           "thr": thr, "tp": int(tp), "fp": int(fp)}
    if n_boot > 0:
        boot = ComponentBootstrap(comp, seed)
        A = np.asarray([all_metrics(y[r], s[r], fpr) for r in boot.rowsets(n_boot)],
                       float)
        for i, nm in enumerate(["auc", "ap", f"recall_fpr{fpr:g}"]):
            lo, hi = ci(A[:, i])
            out[f"{nm}_lo"], out[f"{nm}_hi"] = lo, hi
        out["n_boot"], out["boot_seed"] = n_boot, seed
    out["by_ecosystem"] = {}
    for e in sorted(pd.unique(eco)):
        m = np.asarray(eco) == e
        if m.sum() < 2 or len(set(y[m])) < 2:
            continue
        a2, p2, r2 = all_metrics(y[m], s[m], fpr)
        out["by_ecosystem"][str(e)] = {"rows": int(m.sum()),
                                       "pos": int((y[m] == 1).sum()),
                                       "auc": a2, "ap": p2,
                                       f"recall_fpr{fpr:g}": r2}
    return out


def dedup_mask(meta):
    """dedup_unit_id 묶음에서 sha256 오름차순 첫 행만 True."""
    if "dedup_unit_id" not in meta.columns:
        return np.ones(len(meta), bool), {}
    idx = (meta.reset_index(drop=True).sort_values("sha256")
           .groupby("dedup_unit_id", sort=False).head(1).index)
    k = np.zeros(len(meta), bool)
    k[np.asarray(idx)] = True
    g = meta.groupby("dedup_unit_id").size()
    return k, {"units": int(len(g)), "dup_units": int((g >= 2).sum()),
               "dup_rows": int(g[g >= 2].sum()), "kept": int(k.sum()),
               "dropped": int((~k).sum())}


def report(res, fpr, out_dir, stats):
    y = res["y_true"].to_numpy()
    s = res["score"].to_numpy()
    rows = [{"scope": "overall", **dict(zip(["auc", "ap", f"recall_fpr{fpr:g}"],
                                            all_metrics(y, s, fpr)))}]
    for k in sorted(res["fold"].unique()):
        m = res["fold"].to_numpy() == k
        rows.append({"scope": f"fold{k}",
                     **dict(zip(["auc", "ap", f"recall_fpr{fpr:g}"],
                                all_metrics(y[m], s[m], fpr)))})
    mt = pd.DataFrame(rows)
    mt.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    thr, tp, fp = op_point_at_fpr(y, s, fpr)
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({**stats, "thr_at_fpr": thr, "tp_at_fpr": tp, "fp_at_fpr": fp},
                  f, ensure_ascii=False, indent=2)
    print()
    print(mt.to_string(index=False))
    print(f"FPR<={fpr:g} 운영점: 임계 {thr:.6f}, 탐지 {tp:,}, 오탐 {fp:,}")
    return mt


# ------------------------------------------------------------------ main

def main(argv=None):
    p = argparse.ArgumentParser(description="1D-CNN OOF 학습")
    p.add_argument("--tokens", default="tokens.parquet")
    p.add_argument("--folds", default="folds_slim.parquet")
    p.add_argument("--labels", default="")
    p.add_argument("--token-col", default="tokens")
    p.add_argument("--out", default="cnn_run")
    p.add_argument("--seq-len", type=int, default=SEQ_LEN)
    p.add_argument("--vocab-size", type=int, default=20000)
    p.add_argument("--fold-vocab", type=int, default=0, metavar="MIN_FREQ",
                   help="폴드별 어휘. 학습 폴드에서 MIN_FREQ회 미만인 토큰 id를 "
                        "학습·평가 양쪽에서 UNK로 접는다. 0이면 끈다. "
                        "주의: 저장된 input_ids는 이미 전역 어휘(min_freq=5, "
                        "dev 전체)를 통과한 결과라 더 지우는 것만 가능하다 — "
                        "누수를 줄이지만 제거하지는 않는다")
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--n-filters", type=int, default=128)
    p.add_argument("--kernels", default="3,5,7")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=0,
                   help="0이면 내부 검증분 기반 조기 종료 (권장). >0이면 고정 epoch")
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--inner-frac", type=float, default=0.15,
                   help="내부 검증으로 떼어낼 학습 행 비율 (성분 단위로 자른다)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true", help="GPU 없이 강제 실행")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--synth-rows", type=int, default=0,
                   help=">0이면 그 행수의 합성 데이터를 만들어 쓴다")
    p.add_argument("--build-vocab", default="",
                   help="문자열 토큰 parquet 경로. dev 전체에서 어휘를 한 번 만들고 종료")
    p.add_argument("--vocab", default="", help="어휘 json (vocab_size 검증에 사용)")
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--meta", default="", help="cnn_meta_slim.parquet (cnn_use 필터)")
    p.add_argument("--vocab-json", default="", help="vocabulary.json (어휘 크기)")
    p.add_argument("--contrast", action="store_true",
                   help="길이+사전밖비율 2변수 로지스틱 대조 실험도 돌린다")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--selftest", action="store_true",
                   help="torch 없이 조립/스키마/지표 경로만 검증")
    a = p.parse_args(argv)
    a.kernels = [int(x) for x in a.kernels.split(",") if x.strip()]

    if a.selftest:
        return selftest(a)

    os.makedirs(a.out, exist_ok=True)
    if a.build_vocab:
        build_vocab(a.build_vocab, a.folds, os.path.join(a.out, "vocab.json"),
                    a.token_col, a.min_count)
        return 0
    if a.vocab_json:
        vs, _vj = load_vocab_json(a.vocab_json)
        if vs != a.vocab_size:
            print(f"--vocab-size {a.vocab_size} -> {vs} (vocabulary.json 기준)")
            a.vocab_size = vs
    if a.vocab:
        with open(a.vocab, encoding="utf-8") as f:
            vm = json.load(f)["meta"]
        if vm["vocab_size"] != a.vocab_size:
            print(f"--vocab-size {a.vocab_size} -> {vm['vocab_size']} (어휘 json 기준)")
            a.vocab_size = vm["vocab_size"]
        print(f"어휘 메타: {json.dumps(vm, ensure_ascii=False)}")
    if a.synth_rows > 0:
        a.tokens = make_synth(os.path.join(a.out, "synth_tokens.parquet"), a.folds,
                              a.synth_rows, a.vocab_size, a.seq_len, a.seed)

    import torch
    print(f"torch {torch.__version__} / cuda available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda {torch.version.cuda} / 장치 {torch.cuda.device_count()}개")
        for i in range(torch.cuda.device_count()):
            pr = torch.cuda.get_device_properties(i)
            print(f"  [{i}] {pr.name} / {pr.total_memory / 1e9:.1f}GB / sm_{pr.major}{pr.minor}")
    dev_name = "cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda"
    if dev_name == "cpu" and not a.cpu:
        print("경고: CUDA를 못 찾아 CPU로 돈다 — GPU 잡이면 환경을 확인할 것")
    print(f"장치: {dev_name}", flush=True)

    meta, X, y, fold, lens, stats, comp = load_data(a)
    stats["device"] = dev_name
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)

    x_src = None
    if a.fold_vocab > 0:
        # 원본을 따로 보관하고, 폴드마다 X 내용을 다시 매긴다
        x_src = X.copy()
        stats["fold_vocab_min_freq"] = int(a.fold_vocab)
        stats["fold_vocab_note"] = (
            "저장된 input_ids 는 이미 전역 어휘(min_freq=5, dev 전체)를 통과한 "
            "결과이므로 폴드별 재필터는 더 지우는 것만 가능하다. 비-UNK id 집합 "
            "자체가 전역 빈도를 담고 있어 누수를 줄이지만 제거하지는 않는다.")
        print(f"폴드별 어휘 사용 (min_freq={a.fold_vocab}) — "
              f"{stats['fold_vocab_note']}", flush=True)

    res, path = run_oof(meta, y, fold, a,
                        torch_predict_fold(X, y, a, dev_name, x_src),
                        a.out, comp)
    report(res, a.fpr, a.out, stats)

    # ---- 보고: CNN + 대조 실험, 전체/묶음당 1행, 생태계별, component 부트스트랩 ----
    yi = res["y_true"].to_numpy()
    eco = (meta["ecosystem"].to_numpy() if "ecosystem" in meta.columns
           else np.array(["?"] * len(yi)))
    kmask, dstat = dedup_mask(meta)
    print()
    print(f"묶음(dedup_unit_id): {dstat}", flush=True)

    scores = {"cnn1d": res["score"].to_numpy()}
    extra = {}
    if a.contrast:
        if not {"seq_len", "n_unk"} <= set(meta.columns):
            print("경고: seq_len/n_unk 가 없어 대조 실험을 건너뛴다")
        else:
            print()
            print("[대조] 길이 + 행별 사전밖비율 2변수 로지스틱", flush=True)
            cs, cinfo = contrast_oof(meta, yi.astype(np.float32), fold, comp, a.seed)
            scores["contrast_len_oov"] = cs
            extra["contrast"] = cinfo
            pd.DataFrame({"sha256": meta["sha256"].to_numpy(), "fold": fold,
                          "y_true": yi.astype(np.int8), "score": cs,
                          "y_pred_proba": cs})[OOF_COLS].to_parquet(
                os.path.join(a.out, "contrast_len_oov.parquet"), index=False)

    blocks, rows = {}, []
    for nm, sc in scores.items():
        blocks[nm] = {}
        for bname, m in (("all_rows", np.ones(len(yi), bool)),
                         ("dedup_one_per_unit", kmask)):
            b = block_metrics(yi[m], sc[m], comp[m], eco[m], a.fpr,
                              a.n_boot, a.seed)
            blocks[nm][bname] = b
            rows.append({"model": nm, "block": bname, "scope": "overall",
                         **{k: v for k, v in b.items() if k != "by_ecosystem"}})
            for e, v in b["by_ecosystem"].items():
                rows.append({"model": nm, "block": bname, "scope": e, **v})
            print(f"  {nm:18} {bname:20} AUC={b['auc']:.6f} AP={b['ap']:.6f} "
                  f"R@{a.fpr:g}={b[f'recall_fpr{a.fpr:g}']:.6f} "
                  f"(n={b['rows']:,})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "metrics_full.csv"), index=False)
    with open(os.path.join(a.out, "summary_full.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "dedup": dstat, "blocks": blocks, **extra},
                  f, ensure_ascii=False, indent=2, default=float)

    print(f"\nOOF: {path}")
    print(f"스키마: {list(res.columns)} / {len(res):,}행")
    if a.synth_rows > 0:
        print("합성 데이터 결과다. 성능으로 읽지 말 것 — 경로 검증용이다.")
    return 0


def selftest(a):
    """torch 없이: 조립 -> 빈 입력 제외 -> 절단 -> OOF 스키마 -> 지표."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        # 가짜 fold 파일
        n = 500
        sha = np.array([f"{i:064x}" for i in range(n)])
        fa = pd.DataFrame({"sha256": sha, "split": ["dev"] * (n - 50) + ["test"] * 50,
                           "fold": list(np.arange(n - 50) % 5) + [None] * 50})
        fp = os.path.join(td, "folds.parquet"); fa.to_parquet(fp, index=False)

        rng = np.random.default_rng(0)
        seqs, labels = [], []
        for i in range(n - 50):
            if i < 7:
                seqs.append(np.zeros(0, dtype=np.int32))          # 빈 입력 7행
            elif i < 10:
                seqs.append(rng.integers(RESERVED, 100, 60).astype(np.int32))  # 초과 아님
            else:
                ln = 40 if i % 3 else 300                          # 일부는 절단 대상
                seqs.append(rng.integers(RESERVED, 100, ln).astype(np.int32))
            labels.append(i % 2)
        seqs[11] = np.r_[seqs[11], np.full(5, SEP_HOOK_ID, dtype=np.int32)]
        tp = os.path.join(td, "tokens.parquet")
        pd.DataFrame({"sha256": sha[:n - 50], "tokens": seqs,
                      "label": np.array(labels, dtype=np.int8)}).to_parquet(tp, index=False)

        a.tokens, a.folds, a.seq_len, a.vocab_size = tp, fp, 200, 1000
        meta, X, y, fold, lens, st, comp = load_data(a)
        assert st["empty_input_rows"] == 7, st
        assert st["rows_used"] == n - 50 - 7, st
        assert X.shape == (st["rows_used"], 200)
        assert st["truncated_rows"] > 0 and lens.max() == 200, (st, lens.max())
        assert st[f"rows_with_<SEP_HOOK>"] >= 1, st
        assert (X[lens < 200][0][lens[lens < 200][0]:] == PAD_ID).all()   # 뒤는 PAD
        assert set(st["folds"]) == {0, 1, 2, 3, 4}, st

        # 성분 단위 내부 검증 분할: 양쪽 성분 교집합이 0이어야 한다
        cc = np.repeat(np.arange(len(y) // 3 + 1), 3)[:len(y)]   # 성분당 3행
        for kk in sorted(np.unique(fold)):
            trx = np.flatnonzero(fold != kk)
            fit, inn, nci, ncf = inner_split_by_component(cc, trx, 0, 0.2)
            assert set(cc[fit]).isdisjoint(set(cc[inn])), kk
            assert len(fit) + len(inn) == len(trx)
            assert 0.08 <= len(inn) / len(trx) <= 0.45, len(inn) / len(trx)
            assert nci == len(set(cc[inn])) and ncf == len(set(cc[fit]))
        # 같은 seed면 같은 분할 (재개 시 분할이 바뀌면 누수가 된다)
        a1 = inner_split_by_component(cc, np.arange(len(y)), 7, 0.2)
        a2_ = inner_split_by_component(cc, np.arange(len(y)), 7, 0.2)
        assert np.array_equal(a1[1], a2_[1])

        # 범위 밖 토큰은 중단시킨다
        bad = os.path.join(td, "bad.parquet")
        pd.DataFrame({"sha256": sha[:3], "tokens": [[1, 2], [5, 99999], [3]],
                      "label": [0, 1, 0]}).to_parquet(bad, index=False)
        a2 = argparse.Namespace(**vars(a)); a2.tokens = bad
        try:
            load_data(a2)
            raise AssertionError("범위 밖 토큰을 잡지 못했다")
        except SystemExit as e:
            assert "범위" in str(e), e

        # OOF 조립/스키마/지표 (모델 대신 라벨과 상관있는 난수 점수)
        out = os.path.join(td, "run"); os.makedirs(out, exist_ok=True)
        a.resume = True
        def fake(tr, te, k, ck):
            return y[te] * 1.5 + rng.normal(0, 1, len(te))
        res, path = run_oof(meta, y, fold, a, fake, out)
        assert list(res.columns) == OOF_COLS, res.columns
        assert len(res) == st["rows_used"] and res["score"].notna().all()
        assert np.allclose(res["y_pred_proba"], 1 / (1 + np.exp(-res["score"])))
        assert res["y_pred_proba"].between(0, 1).all()
        assert sorted(res["fold"].unique()) == [0, 1, 2, 3, 4]
        assert os.path.exists(os.path.join(out, "ckpt", "oof_fold0.npy"))
        # 재개: 두 번째 호출은 저장본을 쓰므로 동일해야 한다
        res2, _ = run_oof(meta, y, fold, a, lambda *x: (_ for _ in ()).throw(
            AssertionError("재개가 안 됐다")), out)
        assert np.array_equal(res["score"].to_numpy(), res2["score"].to_numpy())
        mt = report(res, a.fpr, out, st)
        assert mt.iloc[0]["auc"] > 0.7 and len(mt) == 6
        assert os.path.exists(os.path.join(out, "metrics.csv"))
        assert json.load(open(os.path.join(out, "stats.json"), encoding="utf-8"))["pos"] > 0
    print("selftest OK (torch 미사용 경로)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
