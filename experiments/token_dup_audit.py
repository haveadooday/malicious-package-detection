#!/usr/bin/env python3
"""폴드 간 동일 토큰열 감사. **dev 전용 — test 를 읽지 않는다.**

행마다 정수 시퀀스 전체의 해시와 앞 512토큰의 해시를 만들고,
평가 폴드의 행 중 같은 해시가 **다른 폴드에** 존재하는 행을 센다.
폴드는 component 단위로 묶여 있으므로 다른 폴드의 행은 원칙적으로 다른
component 다 — 그렇지 않은 경우가 있으면 fold 구성 버그이므로 따로 센다.

출력
  token_hashes.parquet : sha256, fold, y_true, ecosystem, component_code,
                         seq_hash, pre512_hash, dup_other_fold, dup_other_fold_512
  token_dup_summary.json / .csv : 라벨·생태계별 건수와 비율

  $ python token_dup_audit.py --tokens sequences_dev_L2048_slim.parquet \\
        --meta cnn_meta_slim.parquet --folds folds_slim.parquet \\
        --labels labels.parquet --out dup_audit
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PRE = 512


def row_hashes(tokens_path, token_col, batch=4096):
    """메모리를 아끼려 row group 단위로 읽어 해시만 남긴다."""
    pf = pq.ParquetFile(tokens_path)
    sh, full, pre = [], [], []
    n = 0
    for b in pf.iter_batches(batch_size=batch, columns=["sha256", token_col]):
        d = b.to_pydict()
        for s, ids in zip(d["sha256"], d[token_col]):
            arr = np.asarray(ids, dtype=np.int32)
            sh.append(s)
            full.append(hashlib.sha256(arr.tobytes()).hexdigest()[:32])
            pre.append(hashlib.sha256(arr[:PRE].tobytes()).hexdigest()[:32])
        n += len(d["sha256"])
        if n % 20480 == 0:
            print(f"  해시 {n:,}행", flush=True)
    print(f"  해시 완료 {n:,}행", flush=True)
    return pd.DataFrame({"sha256": sh, "seq_hash": full, "pre512_hash": pre})


def dup_flags(df, hcol, fcol="fold", ccol="component_code"):
    """같은 해시가 **다른 폴드에** 있는 행을 True. 같은 해시 안에서 서로 다른
    component 가 여러 폴드에 걸쳐 있는 경우를 함께 센다."""
    g = df.groupby(hcol)
    nfold = g[fcol].transform("nunique")
    flag = (nfold > 1).to_numpy()
    # 같은 해시 + 같은 component 가 여러 폴드에 걸침 => fold 구성 버그 신호
    key = df[hcol].astype(str) + "\x00" + df[ccol].astype(str)
    same_comp_multi = df.groupby(key)[fcol].transform("nunique") > 1
    return flag, int(same_comp_multi.sum())


def block(df, flag, tag):
    out = {"tag": tag, "rows": int(len(df)),
           "dup_rows": int(flag.sum()),
           "dup_pct": round(float(flag.mean()) * 100, 4)}
    by = {}
    for key, cols in (("label", "y_true"), ("ecosystem", "ecosystem")):
        t = {}
        for v in sorted(pd.unique(df[cols])):
            m = (df[cols] == v).to_numpy()
            t[str(v)] = {"rows": int(m.sum()), "dup": int((m & flag).sum()),
                         "pct": round(float(flag[m].mean()) * 100, 4)}
        by[key] = t
    # 라벨 x 생태계
    ce = {}
    for e in sorted(pd.unique(df["ecosystem"])):
        for v in sorted(pd.unique(df["y_true"])):
            m = ((df["ecosystem"] == e) & (df["y_true"] == v)).to_numpy()
            if m.sum():
                ce[f"{e}/{v}"] = {"rows": int(m.sum()),
                                  "dup": int((m & flag).sum()),
                                  "pct": round(float(flag[m].mean()) * 100, 4)}
    out["by"] = by
    out["by_eco_label"] = ce
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="sequences_dev_L2048_slim.parquet")
    p.add_argument("--token-col", default="input_ids")
    p.add_argument("--meta", default="cnn_meta_slim.parquet")
    p.add_argument("--folds", default="folds_slim.parquet")
    p.add_argument("--labels", default="labels.parquet")
    p.add_argument("--out", default="dup_audit")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    fa = pd.read_parquet(a.folds)
    dev = fa.loc[fa["split"] == "dev", ["sha256", "fold", "component_code"]]
    print(f"dev {len(dev):,}행 (test 는 읽지 않는다)")

    H = row_hashes(a.tokens, a.token_col)
    df = dev.merge(H, on="sha256", how="inner")
    lb = pd.read_parquet(a.labels)[["sha256", "label"]]
    df = df.merge(lb, on="sha256", how="inner").rename(columns={"label": "y_true"})

    tk = pd.read_parquet(a.tokens, columns=["sha256", "ecosystem"])
    df = df.merge(tk, on="sha256", how="left")

    mt = pd.read_parquet(a.meta)[["sha256", "cnn_use"]]
    df = df.merge(mt, on="sha256", how="left")
    print(f"조인 {len(df):,}행 / cnn_use=True {int(df['cnn_use'].astype(bool).sum()):,}")
    # CNN 이 실제로 평가한 행만 본다 (결론이 그 행 집합 위에 있다)
    df = df[df["cnn_use"].astype(bool)].reset_index(drop=True)
    print(f"감사 대상 {len(df):,}행", flush=True)

    res = {}
    f_full, bug_full = dup_flags(df, "seq_hash")
    f_pre, bug_pre = dup_flags(df, "pre512_hash")
    df["dup_other_fold"] = f_full
    df["dup_other_fold_512"] = f_pre

    res["exact"] = block(df, f_full, "완전 일치 (2048토큰 전체)")
    res["exact"]["same_component_across_folds"] = bug_full
    res["prefix512"] = block(df, f_pre, f"앞 {PRE}토큰 일치")
    res["prefix512"]["same_component_across_folds"] = bug_pre
    res["first_seen_rows"] = int((~f_full).sum())
    res["first_seen_rows_512"] = int((~f_pre).sum())

    for k in ("exact", "prefix512"):
        r = res[k]
        print(f"\n=== {r['tag']} ===")
        print(f"  폴드 간 중복 {r['dup_rows']:,}행 / {r['rows']:,} "
              f"({r['dup_pct']}%)")
        print(f"  같은 해시+같은 component 가 여러 폴드에 걸친 행: "
              f"{r['same_component_across_folds']:,} (0이어야 정상)")
        print(f"  {'구분':14}{'행수':>9}{'중복':>9}{'비율':>9}")
        for v, d in r["by"]["label"].items():
            print(f"  {'라벨 ' + v:14}{d['rows']:>9,}{d['dup']:>9,}{d['pct']:>8.3f}%")
        for v, d in r["by"]["ecosystem"].items():
            print(f"  {v:14}{d['rows']:>9,}{d['dup']:>9,}{d['pct']:>8.3f}%")
        for v, d in r["by_eco_label"].items():
            print(f"  {v:14}{d['rows']:>9,}{d['dup']:>9,}{d['pct']:>8.3f}%")

    cols = ["sha256", "fold", "y_true", "ecosystem", "component_code",
            "seq_hash", "pre512_hash", "dup_other_fold", "dup_other_fold_512"]
    hp = os.path.join(a.out, "token_hashes.parquet")
    df[cols].to_parquet(hp, index=False)
    with open(os.path.join(a.out, "token_dup_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n{hp} / token_dup_summary.json")
    print("test 행은 읽지 않았다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
