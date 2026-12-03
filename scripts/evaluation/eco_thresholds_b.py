#!/usr/bin/env python3
"""파이프라인 모델 (b) 의 생태계별 임계값. **dev OOF 만 쓴다. test 를 읽지 않는다.**

규칙은 FREEZE.md 와 같다: 해당 집단의 **정상 행** FPR 이 상한 이하가 되는
**가장 낮은 점수**. 경보는 `score >= threshold`. 동점 행은 쪼개지 않는다.

낸다
  - 생태계·상한마다 임계값 / 오탐 건수 / Recall / 임계값의 component 부트스트랩 CI
  - 오탐 20건 미만이면 "표본 부족" 표시
  - 전체 임계값 vs 생태계별 임계값: 전체 Recall 과 생태계별 Recall 나란히

  $ python eco_thresholds_b.py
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
from ensemble_analysis import ComponentBootstrap

LIMS = [0.01, 0.005, 0.002, 0.001]
MIN_FP = 20          # 이보다 적으면 표본 부족
MODEL = "b_static_name_37"


def lowest_thr(y, s, lim):
    """FPR<=lim 을 만족하는 가장 낮은 점수. 없으면 +inf."""
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return np.inf
    uniq = np.unique(s)
    cnt = N - np.searchsorted(neg, uniq, side="left")
    ok = np.flatnonzero(cnt <= lim * N)
    return float(uniq[ok[0]]) if ok.size else np.inf


def at(y, s, t):
    al = s >= t
    tp = int((al & (y == 1)).sum()); fp = int((al & (y == 0)).sum())
    npos = int((y == 1).sum()); nneg = int((y == 0).sum())
    return {"tp": tp, "fp": fp, "alerts": int(al.sum()),
            "recall": tp / npos if npos else float("nan"),
            "fpr_actual": fp / nneg if nneg else float("nan"),
            "pos": npos, "neg": nneg}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof", default=f"test_eval/dev_oof_{MODEL}.parquet")
    p.add_argument("--freeze", default="test_eval/freeze_inputs.json")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="eco_thresholds")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    oo = pd.read_parquet(a.oof)
    dv = E.assemble("dev", a.data_dir, a.folds)
    if "split" in dv.columns and set(dv["split"].unique()) != {"dev"}:
        sys.exit("입력에 dev 외 split 이 있다")
    j = oo.merge(dv[["sha256", "ecosystem", "component_id"]], on="sha256",
                 how="inner")
    if len(j) != len(oo):
        sys.exit(f"조인 손실 {len(oo)} -> {len(j)}")
    y = j["y_true"].to_numpy().astype(int)
    s = j["score"].to_numpy()
    eco = j["ecosystem"].to_numpy()
    comp = pd.factorize(j["component_id"])[0]
    print(f"모델 ({MODEL}) dev OOF {len(j):,}행 / 악성 {int((y == 1).sum()):,} / "
          f"정상 {int((y == 0).sum()):,} / 성분 {len(np.unique(comp)):,}")
    ECOS = sorted(pd.unique(eco))
    print(f"생태계 {ECOS}")
    print("규칙: 해당 집단 정상 행의 FPR<=상한 이 되는 가장 낮은 점수, "
          "score >= threshold, 동점 비분할")

    # ---- 생태계별 임계값 + 부트스트랩 CI ----
    rows, eco_thr = [], {}
    print(f"\n{'=' * 96}\n생태계별 임계값 (dev OOF)\n{'=' * 96}")
    print(f"{'생태계':7}{'상한':8}{'정상행':>8}{'임계값':>14}{'오탐':>7}"
          f"{'실제FPR':>9}{'Recall':>9}{'임계값 95% CI':>30}  비고")
    for e in ECOS:
        m = eco == e
        be = ComponentBootstrap(comp[m], a.seed)
        eco_thr[e] = {}
        for lim in LIMS:
            t = lowest_thr(y[m], s[m], lim)
            st = at(y[m], s[m], t)
            ts = []
            for idx in be.rowsets(a.n_boot):
                yy, ss = y[m][idx], s[m][idx]
                if (yy == 0).sum() == 0:
                    continue
                v = lowest_thr(yy, ss, lim)
                if np.isfinite(v):
                    ts.append(v)
            lo, hi = ((float(np.percentile(ts, 2.5)),
                       float(np.percentile(ts, 97.5))) if ts else
                      (float("nan"), float("nan")))
            flag = "표본 부족" if st["fp"] < MIN_FP else ""
            print(f"{e:7}{lim * 100:>6.1f}%{st['neg']:>8,}{t:>14.8f}"
                  f"{st['fp']:>7,}{st['fpr_actual'] * 100:>8.3f}%"
                  f"{st['recall']:>9.4f}  [{lo:.8f}, {hi:.8f}]  {flag}")
            eco_thr[e][f"fpr{lim:g}"] = t
            rows.append({"scope": e, "limit": lim, "threshold": t,
                         "thr_lo": lo, "thr_hi": hi,
                         "insufficient_sample": st["fp"] < MIN_FP, **st})
    print(f"\n* 오탐 {MIN_FP}건 미만 = 표본 부족. dev 정상 행수: "
          + ", ".join(f"{e} {int((eco == e) & (y == 0)).sum() if False else int(((eco == e) & (y == 0)).sum()):,}"
                      for e in ECOS))

    # ---- 전체(전역) 임계값도 같은 상한으로 ----
    gb = ComponentBootstrap(comp, a.seed)
    glob = {}
    print(f"\n{'=' * 96}\n전역 임계값 (같은 상한, 전체 정상 행 기준)\n{'=' * 96}")
    print(f"{'상한':8}{'임계값':>14}{'오탐':>7}{'실제FPR':>9}{'Recall':>9}"
          f"{'임계값 95% CI':>30}")
    for lim in LIMS:
        t = lowest_thr(y, s, lim)
        st = at(y, s, t)
        ts = []
        for idx in gb.rowsets(a.n_boot):
            v = lowest_thr(y[idx], s[idx], lim)
            if np.isfinite(v):
                ts.append(v)
        lo, hi = (float(np.percentile(ts, 2.5)), float(np.percentile(ts, 97.5)))
        print(f"{lim * 100:>6.1f}%{t:>14.8f}{st['fp']:>7,}"
              f"{st['fpr_actual'] * 100:>8.3f}%{st['recall']:>9.4f}"
              f"  [{lo:.8f}, {hi:.8f}]")
        glob[f"fpr{lim:g}"] = t
        rows.append({"scope": "전역", "limit": lim, "threshold": t,
                     "thr_lo": lo, "thr_hi": hi,
                     "insufficient_sample": st["fp"] < MIN_FP, **st})

    # ---- 전역 vs 생태계별: 전체·생태계별 Recall 나란히 ----
    print(f"\n{'=' * 96}\n전역 임계값 vs 생태계별 임계값\n{'=' * 96}")
    cmp_rows = []
    for lim in LIMS:
        k = f"fpr{lim:g}"
        g_t = glob[k]
        # 생태계별 임계값을 각 행에 적용
        per = np.array([eco_thr[e][k] for e in eco])
        for mode, thr_vec in (("전역", np.full(len(y), g_t)),
                              ("생태계별", per)):
            al = s >= thr_vec
            tp = int((al & (y == 1)).sum()); fp = int((al & (y == 0)).sum())
            rec = tp / int((y == 1).sum())
            fpr = fp / int((y == 0).sum())
            line = {"limit": lim, "mode": mode, "recall_all": rec,
                    "fpr_all": fpr, "tp": tp, "fp": fp}
            for e in ECOS:
                m = eco == e
                a2 = al[m]
                tpe = int((a2 & (y[m] == 1)).sum())
                fpe = int((a2 & (y[m] == 0)).sum())
                line[f"recall_{e}"] = tpe / max(1, int((y[m] == 1).sum()))
                line[f"fpr_{e}"] = fpe / max(1, int((y[m] == 0).sum()))
            cmp_rows.append(line)
        g, pr = cmp_rows[-2], cmp_rows[-1]
        print(f"\n상한 {lim * 100:g}%")
        print(f"  {'':10}{'전체Recall':>11}{'전체FPR':>10}"
              + "".join(f"{e + ' R':>10}{e + ' FPR':>11}" for e in ECOS))
        for r in (g, pr):
            print(f"  {r['mode']:10}{r['recall_all']:>11.4f}"
                  f"{r['fpr_all'] * 100:>9.3f}%"
                  + "".join(f"{r['recall_' + e]:>10.4f}"
                            f"{r['fpr_' + e] * 100:>10.3f}%" for e in ECOS))
        print(f"  차이(생태계별-전역) 전체Recall {pr['recall_all'] - g['recall_all']:+.4f}"
              f" / 전체FPR {(pr['fpr_all'] - g['fpr_all']) * 100:+.3f}pp")

    df = pd.DataFrame(rows)
    cf = pd.DataFrame(cmp_rows)
    p1 = os.path.join(a.out, "eco_thresholds_b.csv")
    p2 = os.path.join(a.out, "eco_vs_global_recall.csv")
    df.to_csv(p1, index=False); cf.to_csv(p2, index=False)
    meta = {"model": MODEL, "source_oof": a.oof,
            "rule": ("해당 집단 정상 행의 FPR<=상한 이 되는 가장 낮은 점수. "
                     "score >= threshold. 동점 비분할."),
            "limits": LIMS, "min_fp_for_sufficiency": MIN_FP,
            "n_boot": a.n_boot, "boot_seed": a.seed,
            "dev_only": True,
            "note": ("dev OOF 만으로 정했다. test 를 보고 고르거나 조정하지 "
                     "않았다. 주 결과(전역 임계값)를 대체하지 않는 사후 분석이다. "
                     "착안 계기는 1차 test 열람에서 관찰된 npm 오탐 편중이다."),
            "eco_thresholds": eco_thr, "global_thresholds": glob}
    p3 = os.path.join(a.out, "eco_thresholds_b.json")
    with open(p3, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 96}\n산출물 sha256\n{'=' * 96}")
    sums = []
    for q in (p1, p2, p3):
        h = hashlib.sha256(open(q, "rb").read()).hexdigest()
        print(f"  {h}  {os.path.basename(q)}")
        sums.append(f"{h}  {os.path.basename(q)}")
    sp = os.path.join(a.out, "SHA256SUMS")
    with open(sp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(sums) + "\n")
    print(f"  (목록: {sp}, 자기 자신 미포함)")
    print("\nFREEZE.md 는 건드리지 않았다. test 는 읽지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
