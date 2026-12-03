#!/usr/bin/env python3
"""재고 대조 + 대상 목록 생성. 파일을 열지 않는다 (이름·크기만 본다).

낸다
  1. targets_test.csv       : test 28,994행 [sha256, ecosystem, filename]  **라벨 없음**
  2. targets_dev_sample.csv : dev 표본 (생태계×라벨 6칸 각 150건, 설치훅 npm >=200 포함)
                              시드 고정. [sha256, ecosystem, filename, label, has_install_hook]
  3. inventory_match.json   : 로컬 보관분과의 대조 결과 (생태계별 보유/미보유 건수·용량)

  $ python inventory_match.py --roots "D:/professor/bkc" --out inventory
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

SEED = 42
EXTS = (".tgz", ".whl", ".gem", ".tar.gz", ".zip", ".tar.bz2", ".egg")
PER_CELL = 150
MIN_HOOK_NPM = 200


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def scan(roots):
    """보관 파일 인덱스: basename(소문자) -> (경로, 바이트). 파일을 열지 않는다."""
    idx, n, dup = {}, 0, 0
    for r in roots:
        if not os.path.isdir(r):
            print(f"  (없음) {r}")
            continue
        for dp, _, fns in os.walk(r):
            for fn in fns:
                low = fn.lower()
                if not low.endswith(EXTS):
                    continue
                n += 1
                k = low
                if k in idx:
                    dup += 1
                    continue
                try:
                    sz = os.path.getsize(os.path.join(dp, fn))
                except OSError:
                    sz = -1
                idx[k] = (os.path.join(dp, fn), sz)
        print(f"  스캔 {r}: 누적 {n:,}개")
    print(f"  파일 {n:,}개 / 고유 이름 {len(idx):,}개 / 이름 중복 {dup:,}개")
    return idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", default="D:/professor/bkc")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--out", default="inventory")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cols = ["sha256", "ecosystem", "archive_name", "dist_format", "label"]
    b = pd.read_parquet("final_benign.parquet", columns=cols)
    m = pd.read_parquet("final_malicious_all.parquet", columns=cols)
    X = pd.concat([b, m], ignore_index=True)
    fa = pd.read_parquet(a.folds, columns=["sha256", "split", "fold"])
    X = fa.merge(X, on="sha256", how="inner")
    X["filename"] = X["archive_name"].astype(str).str.replace("\\", "/", regex=False) \
                                     .str.rsplit("/", n=1).str[-1]
    print(f"전체 조인 {len(X):,}행  (dev {int((X.split == 'dev').sum()):,} / "
          f"test {int((X.split == 'test').sum()):,})")

    # ---------- 1. test 목록 (라벨 제외) ----------
    ts = X[X["split"] == "test"][["sha256", "ecosystem", "filename"]].copy()
    if len(ts) != 28994:
        sys.exit(f"test 행수 {len(ts)} != 28,994")
    assert "label" not in ts.columns
    p_ts = os.path.join(a.out, "targets_test.csv")
    ts.to_csv(p_ts, index=False)
    print(f"\ntargets_test.csv: {len(ts):,}행, 컬럼 {list(ts.columns)} (라벨 없음)")
    print(ts.groupby("ecosystem").size().to_string())

    # ---------- 2. dev 표본 ----------
    dv = X[X["split"] == "dev"].copy()
    hk = pd.read_parquet(a.features, columns=["sha256", "static_install_hook"])
    dv = dv.merge(hk, on="sha256", how="left")
    dv["has_install_hook"] = (dv["static_install_hook"].fillna(0) > 0).astype(int)
    nh = int(((dv.ecosystem == "npm") & (dv.has_install_hook == 1)).sum())
    print(f"\ndev 설치훅 npm: {nh:,}건")

    rng = np.random.default_rng(SEED)
    picks = []
    for e in sorted(dv["ecosystem"].unique()):
        for lab in (0, 1):
            sub = dv[(dv.ecosystem == e) & (dv.label == lab)]
            k = min(PER_CELL, len(sub))
            take = sub.iloc[rng.choice(len(sub), k, replace=False)]
            picks.append(take)
            print(f"  {e:5} label={lab}: {len(sub):>7,} 중 {k} 추출")
    S = pd.concat(picks, ignore_index=True)
    # 설치훅 npm 보강
    cur = int(((S.ecosystem == "npm") & (S.has_install_hook == 1)).sum())
    if cur < MIN_HOOK_NPM:
        pool = dv[(dv.ecosystem == "npm") & (dv.has_install_hook == 1)
                  & (~dv.sha256.isin(S.sha256))]
        need = min(MIN_HOOK_NPM - cur, len(pool))
        add = pool.iloc[rng.choice(len(pool), need, replace=False)]
        S = pd.concat([S, add], ignore_index=True)
        print(f"  설치훅 npm 보강: {cur} -> {cur + need} (+{need})")
    S = S.drop_duplicates("sha256").reset_index(drop=True)
    p_ds = os.path.join(a.out, "targets_dev_sample.csv")
    S[["sha256", "ecosystem", "filename", "label", "has_install_hook"]].to_csv(
        p_ds, index=False)
    print(f"targets_dev_sample.csv: {len(S):,}행 (시드 {SEED})")
    print(S.groupby(["ecosystem", "label"]).size().to_string())
    print(f"  설치훅 npm {int(((S.ecosystem == 'npm') & (S.has_install_hook == 1)).sum()):,}건")

    # ---------- 3. 로컬 보관분 대조 ----------
    print(f"\n로컬 스캔 ({a.roots})")
    idx = scan([r.strip() for r in a.roots.split(",")])

    res = {}
    for tag, F in (("test", ts), ("dev_sample", S)):
        F = F.copy()
        F["key"] = F["filename"].str.lower()
        F["found"] = F["key"].isin(idx)
        F["bytes"] = F["key"].map(lambda k: idx.get(k, (None, 0))[1])
        g = F.groupby("ecosystem").agg(
            total=("sha256", "size"), found=("found", "sum"),
            found_gb=("bytes", lambda s: round(s.sum() / 1024**3, 2)))
        g["missing"] = g["total"] - g["found"]
        g["found_pct"] = (g["found"] / g["total"] * 100).round(2)
        print(f"\n=== {tag} 대조 ===")
        print(g.to_string())
        print(f"  합계: {int(g.total.sum()):,}건 중 보유 {int(g.found.sum()):,} "
              f"({g.found.sum() / g.total.sum() * 100:.2f}%), "
              f"미보유 {int(g.missing.sum()):,}, 보유분 {g.found_gb.sum():.2f} GB")
        res[tag] = {"by_ecosystem": json.loads(g.to_json(orient="index")),
                    "total": int(g.total.sum()), "found": int(g.found.sum()),
                    "missing": int(g.missing.sum()),
                    "found_gb": float(g.found_gb.sum())}
        F[F["found"]][["sha256", "ecosystem", "filename"]].to_csv(
            os.path.join(a.out, f"{tag}_found.csv"), index=False)
        F[~F["found"]][["sha256", "ecosystem", "filename"]].to_csv(
            os.path.join(a.out, f"{tag}_missing.csv"), index=False)

    res["seed"] = SEED
    res["per_cell"] = PER_CELL
    res["min_hook_npm"] = MIN_HOOK_NPM
    res["local_index_size"] = len(idx)
    res["roots"] = a.roots
    res["note"] = ("파일을 열지 않았다 (이름·크기만). test 목록에 라벨을 넣지 않았다. "
                   "dev 표본에는 검증 집계를 위해 라벨과 설치훅 표시를 넣었다.")
    with open(os.path.join(a.out, "inventory_match.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n산출물 sha256")
    for q in (p_ts, p_ds, os.path.join(a.out, "inventory_match.json")):
        print(f"  {sha(q)}  {os.path.basename(q)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
