#!/usr/bin/env python3
"""dev-test 내용 중복 검사.

**test 피처는 읽는다. test 라벨은 읽지 않는다.** 코드로 강제한다 —
test 프레임에서 label 을 즉시 지우고, 이후 어떤 집계도 라벨로 쪼개지 않는다.

1. 대리 지표 검증 (dev 전용)
   "정적 피처 벡터가 같다" 가 "토큰열이 같다" 를 얼마나 잘 대리하는지 라벨별로.
   내용이 달라도 벡터가 같은 경우(빈 패키지 등)를 과검출로 센다.
2. test 행 중 dev 에 같은 정적 벡터가 있는 행의 수·비율을 **생태계별로만**.

  $ python devtest_dup_check.py
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_test as E


def vec_hashes(df, cols):
    """행별 정적 피처 벡터 해시. 열 순서 고정, float32 바이트. NaN 은 바이트로
    비교되므로 일관되게 처리된다."""
    M = np.empty((len(df), len(cols)), dtype=np.float32)
    for i, c in enumerate(cols):
        M[:, i] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
    out = [hashlib.sha256(r.tobytes()).hexdigest()[:32]
           for r in np.ascontiguousarray(M)]
    deg = (np.isnan(M) | (M == 0)).all(axis=1)   # 전부 0/결측 = 퇴화 벡터
    return out, deg


def dup_in_other_fold(h, fold):
    s = pd.DataFrame({"h": h, "f": fold})
    return (s.groupby("h")["f"].transform("nunique") > 1).to_numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=".")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--hashes", default="dup_audit/token_hashes.parquet")
    p.add_argument("--out", default="devtest_dup")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}

    # ---------------- 공통: 정적 피처 열 확정 ----------------
    dv = E.assemble("dev", a.data_dir, a.folds)
    SCOLS = sorted(c for c in dv.columns if c.startswith("static_"))
    SCOLS = [c for c in SCOLS
             if pd.api.types.is_numeric_dtype(dv[c]) or
             pd.api.types.is_bool_dtype(dv[c])]
    print(f"정적 피처 벡터 = static_* 수치열 {len(SCOLS)}개")
    res["static_cols"] = SCOLS
    res["static_cols_sha256"] = hashlib.sha256(
        ("\n".join(SCOLS) + "\n").encode()).hexdigest()
    print(f"  열 목록 sha256 {res['static_cols_sha256']}")

    # ---------------- 1. 대리 지표 검증 (dev) ----------------
    print(f"\n{'=' * 78}\n1. 대리 지표 검증 (dev 전용)\n{'=' * 78}")
    print(f"dev {len(dv):,}행")
    vh, deg = vec_hashes(dv, SCOLS)
    dv = dv.assign(vhash=vh, degenerate=deg)
    print(f"퇴화 벡터(전부 0/결측): {int(deg.sum()):,}행 "
          f"({deg.mean() * 100:.3f}%)")

    H = pd.read_parquet(a.hashes)[["sha256", "seq_hash", "fold", "y_true",
                                   "ecosystem", "component_code"]]
    j = H.merge(dv[["sha256", "vhash", "degenerate"]], on="sha256", how="inner")
    print(f"토큰열 해시와 조인: {len(j):,}행 (CNN 평가 대상)")

    tok_dup = dup_in_other_fold(j["seq_hash"].to_numpy(), j["fold"].to_numpy())
    vec_dup = dup_in_other_fold(j["vhash"].to_numpy(), j["fold"].to_numpy())
    y = j["y_true"].to_numpy().astype(int)

    print(f"\n{'구분':10}{'행수':>9}{'토큰중복':>10}{'벡터중복':>10}"
          f"{'둘다':>9}{'벡터만':>9}{'토큰만':>9}{'재현율':>9}{'정밀도':>9}")
    tab = {}
    for lab, m in (("전체", np.ones(len(j), bool)),
                   ("정상", y == 0), ("악성", y == 1)):
        t, v = tok_dup[m], vec_dup[m]
        both = int((t & v).sum()); vo = int((~t & v).sum())
        to = int((t & ~v).sum())
        rec = both / max(1, t.sum())        # 토큰중복을 벡터가 잡는 비율
        pre = both / max(1, v.sum())        # 벡터중복이 실제 토큰중복인 비율
        print(f"{lab:10}{int(m.sum()):>9,}{int(t.sum()):>10,}"
              f"{int(v.sum()):>10,}{both:>9,}{vo:>9,}{to:>9,}"
              f"{rec * 100:>8.2f}%{pre * 100:>8.2f}%")
        tab[lab] = {"rows": int(m.sum()), "token_dup": int(t.sum()),
                    "vec_dup": int(v.sum()), "both": both,
                    "vec_only": vo, "token_only": to,
                    "recall_pct": round(rec * 100, 3),
                    "precision_pct": round(pre * 100, 3)}
    res["proxy_validation"] = tab

    # 과검출의 정체: 벡터만 중복인 행 중 퇴화 벡터 비중
    vo_mask = (~tok_dup) & vec_dup
    if vo_mask.sum():
        dg = j["degenerate"].to_numpy()[vo_mask]
        print(f"\n벡터만 중복인 {int(vo_mask.sum()):,}행 중 퇴화 벡터 "
              f"{int(dg.sum()):,}행 ({dg.mean() * 100:.2f}%)")
        res["vec_only_degenerate_pct"] = round(float(dg.mean()) * 100, 3)
    print("\n판정: 재현율 = 토큰 중복을 벡터 해시가 잡아내는 비율,")
    print("      정밀도 = 벡터 중복 중 실제로 토큰열도 같은 비율.")
    print("      정밀도가 낮으면 대리 지표가 중복을 과하게 잡는다.")

    # ---------------- 2. test 행 중 dev 에 같은 벡터 ----------------
    print(f"\n{'=' * 78}\n2. test 행 중 dev 에 같은 정적 벡터가 있는 행"
          f"\n{'=' * 78}")
    tsx = E.assemble("test", a.data_dir, a.folds)
    # ★ test 라벨을 쓰지 않는다 — 즉시 제거하고 이후 접근을 막는다
    tsx = tsx.drop(columns=[c for c in ("label",) if c in tsx.columns])
    assert "label" not in tsx.columns, "test 라벨이 남아 있다"
    print(f"test {len(tsx):,}행 (라벨 열 제거됨: "
          f"{'label' not in tsx.columns})")
    if len(tsx) != 28994:
        sys.exit(f"test 행수 {len(tsx)} != 28,994")

    tvh, tdeg = vec_hashes(tsx, SCOLS)
    devset = set(dv["vhash"])
    hit = np.array([h in devset for h in tvh])
    eco = tsx["ecosystem"].to_numpy()
    print(f"\n{'생태계':10}{'test 행수':>11}{'dev에 동일벡터':>16}{'비율':>9}"
          f"{'퇴화벡터':>10}")
    t2 = {}
    for e, m in [("전체", np.ones(len(tsx), bool))] + \
                [(x, eco == x) for x in sorted(pd.unique(eco))]:
        print(f"{e:10}{int(m.sum()):>11,}{int(hit[m].sum()):>16,}"
              f"{hit[m].mean() * 100:>8.3f}%{int(tdeg[m].sum()):>10,}")
        t2[e] = {"test_rows": int(m.sum()), "in_dev": int(hit[m].sum()),
                 "pct": round(float(hit[m].mean()) * 100, 3),
                 "degenerate": int(tdeg[m].sum())}
    # 퇴화 벡터를 뺀 보수적 수치
    nd = ~tdeg
    print(f"\n퇴화 벡터 제외: test {int(nd.sum()):,}행 중 "
          f"{int((hit & nd).sum()):,}행 ({(hit & nd).sum() / max(1, nd.sum()) * 100:.3f}%)")
    t2["_excl_degenerate"] = {
        "test_rows": int(nd.sum()), "in_dev": int((hit & nd).sum()),
        "pct": round(float((hit & nd).sum() / max(1, nd.sum())) * 100, 3)}
    res["test_vs_dev"] = t2
    res["note"] = ("test 피처만 사용. test 라벨은 읽지 않았고 라벨별 집계도 "
                   "하지 않았다. 생태계별 집계만 냈다.")

    pd.DataFrame({"sha256": tsx["sha256"], "ecosystem": eco,
                  "vhash": tvh, "in_dev": hit,
                  "degenerate": tdeg}).to_parquet(
        os.path.join(a.out, "test_vec_in_dev.parquet"), index=False)
    with open(os.path.join(a.out, "devtest_dup_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n{a.out}/devtest_dup_summary.json, test_vec_in_dev.parquet")
    print("test 라벨은 읽지 않았다. 지표를 다시 내지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
