#!/usr/bin/env python3
"""터졌던 집계 단계(ci 키 정합성)만 실제 OOF 로 검증한다. sklearn 불필요.

이전 실패:  KeyError: '동적 전체 제외'
  ab 키   = "동적 전체 제외 (모델 (c) 재사용)"
  oofs 키 = "AB__동적 전체 제외"
  ci_rows 가 k.replace("AB__","") 로 ab 를 찾아 터졌다.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_analysis import ComponentBootstrap

LIMS = [0.05, 0.01, 0.002, 0.001]
SEED = 42


def Q(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def recall_at(y, s, lim):
    neg = np.sort(s[y == 0])
    N = neg.size
    if N == 0:
        return float("nan")
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    k = np.flatnonzero(c <= lim * N)
    if not k.size:
        return float("nan")
    return float(((s >= float(u[k[0]])) & (y == 1)).sum() / max(1, (y == 1).sum()))


def load_ext_oof(path, dev_sha, y, fold, tag):
    d = pd.read_parquet(path)
    need = {"sha256", "fold", "y_true", "score"}
    assert need.issubset(d.columns), f"{tag}: 스키마 부족"
    assert len(d) == len(dev_sha), f"{tag}: 행수 불일치"
    m = pd.DataFrame({"sha256": dev_sha}).merge(d, on="sha256", how="left")
    assert not m["score"].isna().any(), f"{tag}: 결측"
    assert (m["y_true"].to_numpy().astype(int) == y).all(), f"{tag}: 라벨 불일치"
    assert (m["fold"].to_numpy() == fold).all(), f"{tag}: 폴드 불일치"
    return m["score"].to_numpy(float)


def aggregate(oofs, res, ab, y, boot, n_boot):
    """수정된 집계 블록과 동일한 로직."""
    base3 = oofs["catboost"]
    base2 = oofs["AB__전체 86"]
    bad = ([k for k in oofs if not k.startswith("AB__") and k not in res]
           + [k for k in oofs if k.startswith("AB__")
              and k.replace("AB__", "") not in ab])
    if bad:
        raise KeyError(f"oofs 키가 res/ab 에 없다 {bad}")
    idxs = list(boot.rowsets(n_boot))
    rows = []
    for k in sorted(oofs):
        isab = k.startswith("AB__")
        nm = k.replace("AB__", "")
        base = base2 if isab else base3
        store, bname = (ab, "전체 86") if isab else (res, "catboost")
        if nm == bname:
            continue
        acc = {l: [] for l in LIMS}
        for idx in idxs:
            yb = y[idx]
            if len(set(yb.tolist())) < 2:
                continue
            for l in LIMS:
                acc[l].append(recall_at(yb, oofs[k][idx], l)
                              - recall_at(yb, base[idx], l))
        for l in LIMS:
            lo, hi = Q(acc[l])
            dd = store[nm][f"recall_fpr{l:g}"] - store[bname][f"recall_fpr{l:g}"]
            rows.append({"group": bname, "name": nm, "limit": l, "delta": dd,
                         "lo": lo, "hi": hi})
    return rows


def main():
    dev = pd.read_parquet("dev_features.parquet",
                          columns=["sha256", "label", "fold", "component_id"])
    y = dev["label"].to_numpy().astype(int)
    fold = dev["fold"].to_numpy()
    dev_sha = dev["sha256"].to_numpy()
    comp = pd.factorize(dev["component_id"])[0]
    boot = ComponentBootstrap(comp, SEED)
    print(f"dev {len(dev):,}행 / 성분 {len(np.unique(comp)):,}")

    s_c = load_ext_oof("test_eval/dev_oof_c_static_name_old_37.parquet",
                       dev_sha, y, fold, "모델 (c)")
    s_a = load_ext_oof("test_eval/dev_oof_a_default_86.parquet",
                       dev_sha, y, fold, "모델 (a)")
    s_sv = load_ext_oof("svm_full/dev_oof_svm_rbf_full.parquet",
                        dev_sha, y, fold, "svm_rbf")
    print("  세 OOF 모두 dev 행 순서로 정렬 확인")

    def met(s):
        return {f"recall_fpr{l:g}": recall_at(y, s, l) for l in LIMS}

    # ---- 수정 후 키 규약 (ab 키 == oofs 키에서 AB__ 뗀 것) ----
    C_KEY = "동적 전체 제외"
    res = {"catboost": met(s_a), "svm_rbf": met(s_sv)}
    ab = {"전체 86": met(s_a), C_KEY: met(s_c)}
    oofs = {"catboost": s_a, "svm_rbf": s_sv,
            "AB__전체 86": s_a, "AB__" + C_KEY: s_c}

    rows = aggregate(oofs, res, ab, y, boot, 5)
    assert len(rows) == 2 * len(LIMS), len(rows)
    names = sorted({r["name"] for r in rows})
    assert names == sorted(["svm_rbf", C_KEY]), names
    print(f"\n[통과] 수정 후 집계: {len(rows)}행, 조건 {names}")
    for r in rows:
        if r["limit"] == 0.05:
            print(f"    {r['group']:<9} vs {r['name']:<14} "
                  f"@R@5% {r['delta']:+.6f}  CI[{r['lo']:+.6f}, {r['hi']:+.6f}]")

    # ---- 이전 키 규약이 정말 터지는지 확인 (회귀 방지) ----
    ab_old = {"전체 86": met(s_a), C_KEY + " (모델 (c) 재사용)": met(s_c)}
    try:
        aggregate(oofs, res, ab_old, y, boot, 2)
    except KeyError as e:
        print(f"\n[통과] 이전 키 규약은 선검사에서 막힌다: {e}")
    else:
        print("\n[실패] 이전 키 규약이 통과했다 — 선검사가 작동하지 않는다")
        return 1

    # ---- 정렬 안 된 OOF 를 거부하는지 ----
    sh = pd.read_parquet("test_eval/dev_oof_c_static_name_old_37.parquet")
    sh = sh.iloc[::-1].reset_index(drop=True)
    sh.to_parquet("t32_shuffled.parquet", index=False)
    s_sh = load_ext_oof("t32_shuffled.parquet", dev_sha, y, fold, "역순")
    assert np.array_equal(s_sh, s_c), "정렬이 역순 파일을 복원하지 못했다"
    os.remove("t32_shuffled.parquet")
    print("[통과] 행 순서가 뒤집힌 OOF 도 sha256 기준으로 정렬 복원된다")
    print("\n세 검사 모두 통과. test 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
