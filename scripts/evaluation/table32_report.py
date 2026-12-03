#!/usr/bin/env python3
"""표3·표2를 한 줄에 한 모델(조건)씩 낸다. 표 형식을 쓰지 않는다."""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

L = ["recall_fpr0.05", "recall_fpr0.01", "recall_fpr0.002", "recall_fpr0.001"]
PREP = {}


def prep_short(nm):
    v = PREP.get(nm)
    s = (v[0] if isinstance(v, list) and v else str(v)) if v else "?"
    if "CatBoost native" in s:
        return "native+cat"
    if "정수 코드화" in s:
        return "대치+정수코드화"
    if "one-hot" in s and "표준화" in s:
        return "대치+표준화+onehot"
    if "재사용" in s:
        return "native+cat(재사용)"
    return s[:26]


def main():
    t3 = pd.read_csv("table32/table3.csv", index_col=0)
    t2 = pd.read_csv("table32/table2.csv", index_col=0)
    ci = pd.read_csv("table32/paired_ci.csv")
    pr = json.load(open("table32/preprocessing.json", encoding="utf-8"))
    global PREP
    PREP = pr["per_model"]

    ci05 = {(r.group, r["name"]): r for _, r in
            ci[np.isclose(ci["limit"], 0.05)].iterrows()}

    def cistr(group, nm):
        r = ci05.get((group, nm))
        if r is None:
            return "기준"
        return (f"{r['delta']:+.6f} CI[{r['lo']:+.6f}, {r['hi']:+.6f}] "
                f"{'유의' if (r['lo'] > 0 or r['hi'] < 0) else '유의하지 않다'}")

    out = []
    out.append("=" * 118)
    out.append("표 3 — 모델 12종 (dev OOF, 동결 86피처, release_v2 5겹, 시드 42)")
    out.append("형식: 이름 | 전처리 | AUC | AP | R@5% | R@1% | R@0.2% | R@0.1% | "
               "CatBoost 대비 R@5% 차이 CI")
    out.append("=" * 118)
    order = t3["auc"].sort_values(ascending=False).index
    for nm in order:
        r = t3.loc[nm]
        out.append(
            f"{nm} | {prep_short(nm)} | AUC {r['auc']:.6f} | AP {r['ap']:.6f} | "
            f"R@5% {r[L[0]]:.6f} | R@1% {r[L[1]]:.6f} | "
            f"R@0.2% {r[L[2]]:.6f} | R@0.1% {r[L[3]]:.6f} | "
            f"{cistr('catboost', nm)}")
        if "auc_flipped" in t3.columns and pd.notna(r.get("auc_flipped")):
            out.append(f"    └ 부호 뒤집은 AUC {r['auc_flipped']:.6f} "
                       f"(이전 스크리닝은 AUC<0.5 면 뒤집어 보고했다)")

    out.append("")
    out.append("=" * 118)
    out.append("표 2 — CatBoost 특징군 제거 (dev OOF)")
    out.append("형식: 조건 | 피처수 | AUC | AP | R@5% | R@1% | R@0.2% | R@0.1% | "
               "전체 86 대비 R@5% 차이 CI")
    out.append("=" * 118)
    for nm in t2.index:
        r = t2.loc[nm]
        nf = int(r["n_features"]) if pd.notna(r.get("n_features")) else 86
        out.append(
            f"{nm} | {nf}개 | AUC {r['auc']:.6f} | AP {r['ap']:.6f} | "
            f"R@5% {r[L[0]]:.6f} | R@1% {r[L[1]]:.6f} | "
            f"R@0.2% {r[L[2]]:.6f} | R@0.1% {r[L[3]]:.6f} | "
            f"{cistr('전체 86', nm)}")

    out.append("")
    out.append("=" * 118)
    out.append("낮은 FPR 상한에서의 쌍대 CI (R@1% / R@0.2% / R@0.1%)")
    out.append("=" * 118)
    for g, lab in (("catboost", "표3"), ("전체 86", "표2")):
        for lim, ln in ((0.01, "R@1%"), (0.002, "R@0.2%"), (0.001, "R@0.1%")):
            sub = ci[(ci.group == g) & np.isclose(ci["limit"], lim)]
            for _, r in sub.iterrows():
                out.append(f"[{lab}] {r['name']} @{ln} {r['delta']:+.6f} "
                           f"CI[{r['lo']:+.6f}, {r['hi']:+.6f}] "
                           f"{'유의' if (r['lo'] > 0 or r['hi'] < 0) else '유의하지 않다'}")

    out.append("")
    out.append(f"LR max_iter={pr['lr_max_iter']} (수렴경고 "
               f"{pr['lr_convergence_warnings']}건) / 시드 {pr['seed']} / "
               f"dev_only={pr['dev_only']}")
    out.append(f"피처 목록 sha256 {pr['feature_list_sha256'][:32]}…")
    out.append(f"없는 라이브러리: {pr['missing_libraries']}")

    txt = "\n".join(out)
    io.open("report.txt", "w", encoding="utf-8", newline="\n").write(txt)
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
