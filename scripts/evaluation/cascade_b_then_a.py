#!/usr/bin/env python3
"""2단 구조 임계값. **dev OOF 만 쓴다. test 를 읽지 않는다.**

1단: 모델 (b) 점수 >= 생태계별 0.5% 임계값 인 행만 통과
2단: 통과한 행에 모델 (a) 점수를 적용

임계값 규칙은 기존과 같다 — FPR 이 상한 이하가 되는 **가장 낮은 점수**,
`score >= threshold`, 동점 비분할.

2단 FPR 분모는 두 가지로 모두 낸다 (지시문의 "전체 정상 대비"가 1순위):
  all_benign    : 해당 생태계의 **전체** 정상 (1단에서 걸러진 것 포함)  <= 주 기준
  passed_benign : 1단을 통과한 정상만

`dyn_is_missing=1` 행 처리 세 가지를 비교한다.
  as_is  : 그대로 (a) 점수를 쓴다
  alert  : 2단을 통과시킨다 (동적 결과가 없으면 보수적으로 경보)
  fallback_b : (a) 대신 (b) 점수를 쓴다 (생태계별 2단 임계값을 (b) 척도로 다시 정한다)

  $ python cascade_b_then_a.py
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

STAGE1_LIM = 0.005
STAGE2_LIMS = [0.002, 0.001]
MIN_FP = 20


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def lowest_thr_cnt(scores_neg, cand, max_fp):
    """정상 점수 집합에서 오탐이 max_fp 이하가 되는 가장 낮은 후보 점수."""
    if cand.size == 0:
        return np.inf
    neg = np.sort(scores_neg)
    cnt = neg.size - np.searchsorted(neg, cand, side="left")
    ok = np.flatnonzero(cnt <= max_fp)
    return float(cand[ok[0]]) if ok.size else np.inf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof-a", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--oof-b", default="test_eval/dev_oof_b_static_name_37.parquet")
    p.add_argument("--eco-thr", default="eco_thresholds/eco_thresholds_b.json")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--out", default="cascade")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("입력")
    for q in (a.oof_a, a.oof_b, a.eco_thr):
        print(f"  {sha(q)}  {q}")
    ET = json.load(open(a.eco_thr, encoding="utf-8"))
    t1 = {e: v[f"fpr{STAGE1_LIM:g}"] for e, v in ET["eco_thresholds"].items()}
    print(f"\n1단 임계값 ((b), 생태계별 {STAGE1_LIM * 100:g}%): "
          + ", ".join(f"{e} {v:.8f}" for e, v in sorted(t1.items())))

    oa = pd.read_parquet(a.oof_a).rename(columns={"score": "s_a"})
    ob = pd.read_parquet(a.oof_b)[["sha256", "score"]].rename(
        columns={"score": "s_b"})
    dv = E.assemble("dev", a.data_dir, a.folds)
    if "split" in dv.columns and set(dv["split"].unique()) != {"dev"}:
        sys.exit("입력에 dev 외 split 이 있다")
    ft = pd.read_parquet(a.features, columns=["sha256", "dyn_is_missing"])
    j = oa.merge(ob, on="sha256").merge(
        dv[["sha256", "ecosystem"]], on="sha256").merge(ft, on="sha256")
    if len(j) != len(oa):
        sys.exit(f"조인 손실 {len(oa)} -> {len(j)}")
    y = j["y_true"].to_numpy().astype(int)
    sa, sb = j["s_a"].to_numpy(), j["s_b"].to_numpy()
    eco = j["ecosystem"].to_numpy()
    miss = j["dyn_is_missing"].fillna(0).to_numpy().astype(bool)
    ECOS = sorted(pd.unique(eco))
    print(f"dev {len(j):,}행 / 악성 {int((y == 1).sum()):,} / "
          f"정상 {int((y == 0).sum()):,} / dyn_is_missing {int(miss.sum()):,}")

    # ---------------- 1단 ----------------
    pass1 = np.zeros(len(j), bool)
    for e in ECOS:
        m = eco == e
        pass1[m] = sb[m] >= t1[e]
    print(f"\n{'=' * 92}\n1단: (b) 생태계별 {STAGE1_LIM * 100:g}% 임계값 통과"
          f"\n{'=' * 92}")
    print(f"{'생태계':7}{'전체':>9}{'통과':>9}{'통과율':>9}"
          f"{'통과 악성':>10}{'통과 정상':>10}{'통과내 악성비':>13}"
          f"{'탈락 악성':>10}{'악성 유실률':>12}")
    s1 = {}
    for e in ["전체"] + ECOS:
        m = np.ones(len(j), bool) if e == "전체" else (eco == e)
        pm = m & pass1
        npos = int((y[m] == 1).sum()); nneg = int((y[m] == 0).sum())
        ppos = int((y[pm] == 1).sum()); pneg = int((y[pm] == 0).sum())
        lost = npos - ppos
        print(f"{e:7}{int(m.sum()):>9,}{int(pm.sum()):>9,}"
              f"{pm.sum() / m.sum() * 100:>8.2f}%{ppos:>10,}{pneg:>10,}"
              f"{ppos / max(1, pm.sum()) * 100:>12.2f}%{lost:>10,}"
              f"{lost / max(1, npos) * 100:>11.2f}%")
        s1[e] = {"rows": int(m.sum()), "passed": int(pm.sum()),
                 "pass_pct": round(float(pm.sum() / m.sum()) * 100, 3),
                 "passed_pos": ppos, "passed_neg": pneg,
                 "pos_share_in_passed": round(ppos / max(1, pm.sum()) * 100, 3),
                 "pos_total": npos, "neg_total": nneg,
                 "pos_lost_at_stage1": lost,
                 "pos_lost_pct": round(lost / max(1, npos) * 100, 3)}

    # ---------------- 2단 ----------------
    rows, cmp_rows = [], []
    for mode in ("as_is", "alert", "fallback_b"):
        for lim in STAGE2_LIMS:
            thr2, forced = {}, {}
            alert = np.zeros(len(j), bool)
            for e in ECOS:
                m = eco == e
                nneg_all = int((y[m] == 0).sum())
                budget = lim * nneg_all              # 전체 정상 대비 오탐 예산
                cand_m = m & pass1
                if mode == "alert":
                    # 동적 결측 행은 무조건 경보 -> 그 정상분이 예산을 먼저 쓴다
                    forced_m = cand_m & miss
                    forced[e] = int((y[forced_m] == 0).sum())
                    budget -= forced[e]
                    sel = cand_m & ~miss
                    sc = sa
                elif mode == "fallback_b":
                    sel = cand_m
                    sc = np.where(miss, sb, sa)      # 결측 행만 (b) 점수
                else:
                    sel = cand_m
                    sc = sa
                neg_sel = sc[sel & (y == 0)]
                cand = np.unique(sc[sel])
                t = lowest_thr_cnt(neg_sel, cand, max(0.0, budget))
                thr2[e] = t
                alert[sel] = sc[sel] >= t
                if mode == "alert":
                    alert[cand_m & miss] = True
            tp = int((alert & (y == 1)).sum()); fp = int((alert & (y == 0)).sum())
            rec = tp / int((y == 1).sum())
            fpr = fp / int((y == 0).sum())
            line = {"mode": mode, "stage2_limit": lim, "recall_all": rec,
                    "fpr_all_benign": fpr, "tp": tp, "fp": fp,
                    "thresholds": {e: thr2[e] for e in ECOS}}
            for e in ECOS:
                m = eco == e
                am = alert[m]
                tpe = int((am & (y[m] == 1)).sum())
                fpe = int((am & (y[m] == 0)).sum())
                line[f"recall_{e}"] = tpe / max(1, int((y[m] == 1).sum()))
                line[f"fpr_all_{e}"] = fpe / max(1, int((y[m] == 0).sum()))
                pb = int(((eco == e) & pass1 & (y == 0)).sum())
                line[f"fpr_passed_{e}"] = fpe / max(1, pb)
                line[f"fp_{e}"] = fpe
                line[f"insufficient_{e}"] = fpe < MIN_FP
            rows.append(line)

    print(f"\n{'=' * 92}\n2단: 통과 행에 (a) 적용. FPR 분모 = **해당 생태계 전체 정상**"
          f"\n{'=' * 92}")
    for mode in ("as_is", "alert", "fallback_b"):
        print(f"\n[dyn_is_missing 처리: {mode}]")
        print(f"  {'상한':7}{'전체Recall':>11}{'전체FPR':>10}{'FP':>7}"
              + "".join(f"{e + ' R':>10}{e + ' FPR':>10}{e + ' FP':>8}" for e in ECOS))
        for r in [x for x in rows if x["mode"] == mode]:
            flags = "".join(" *" + e for e in ECOS if r[f"insufficient_{e}"])
            print(f"  {r['stage2_limit'] * 100:>5.1f}%{r['recall_all']:>11.4f}"
                  f"{r['fpr_all_benign'] * 100:>9.3f}%{r['fp']:>7,}"
                  + "".join(f"{r['recall_' + e]:>10.4f}"
                            f"{r['fpr_all_' + e] * 100:>9.3f}%{r['fp_' + e]:>8,}"
                            for e in ECOS) + flags)
    print(f"\n  * = 해당 생태계 오탐 {MIN_FP}건 미만 (표본 부족)")

    # ---------------- 단독 비교 ----------------
    print(f"\n{'=' * 92}\n단독 대조 (전역 임계값, 같은 상한)\n{'=' * 92}")
    def solo(s, lim, tag):
        neg = s[y == 0]
        t = lowest_thr_cnt(neg, np.unique(s), lim * neg.size)
        al = s >= t
        tp = int((al & (y == 1)).sum()); fp = int((al & (y == 0)).sum())
        r = {"mode": tag, "stage2_limit": lim, "threshold": t,
             "recall_all": tp / int((y == 1).sum()),
             "fpr_all_benign": fp / neg.size, "tp": tp, "fp": fp}
        for e in ECOS:
            m = eco == e
            r[f"recall_{e}"] = int((al[m] & (y[m] == 1)).sum()) / max(1, int((y[m] == 1).sum()))
        cmp_rows.append(r)
        return r
    hdr = f"  {'구성':22}{'상한':7}{'전체Recall':>11}{'전체FPR':>10}" + \
          "".join(f"{e + ' R':>10}" for e in ECOS)
    print(hdr)
    for tag, s in (("(b) 단독", sb), ("(a) 단독", sa)):
        for lim in STAGE2_LIMS:
            r = solo(s, lim, tag)
            print(f"  {tag:22}{lim * 100:>5.1f}%{r['recall_all']:>11.4f}"
                  f"{r['fpr_all_benign'] * 100:>9.3f}%"
                  + "".join(f"{r['recall_' + e]:>10.4f}" for e in ECOS))
    for mode in ("as_is", "alert", "fallback_b"):
        for r in [x for x in rows if x["mode"] == mode]:
            print(f"  {'2단 ' + mode:22}{r['stage2_limit'] * 100:>5.1f}%"
                  f"{r['recall_all']:>11.4f}{r['fpr_all_benign'] * 100:>9.3f}%"
                  + "".join(f"{r['recall_' + e]:>10.4f}" for e in ECOS))

    # ---------------- 1단 유실 분석 ----------------
    lost = (y == 1) & ~pass1
    print(f"\n{'=' * 92}\n1단에서 잃는 몫 (2단에 못 간 악성)\n{'=' * 92}")
    print(f"  총 {int(lost.sum()):,}행 "
          f"({lost.sum() / max(1, (y == 1).sum()) * 100:.2f}% of 악성 "
          f"{int((y == 1).sum()):,})")
    for e in ECOS:
        m = (eco == e)
        print(f"    {e:6} {int((lost & m).sum()):>7,} / 악성 "
              f"{int((y[m] == 1).sum()):>7,} "
              f"({(lost & m).sum() / max(1, (y[m] == 1).sum()) * 100:>6.2f}%)")
    print(f"  그중 dyn_is_missing: {int((lost & miss).sum()):,} "
          f"({(lost & miss).sum() / max(1, lost.sum()) * 100:.2f}%)")
    print(f"  (a) 단독 0.2% 가 잡았을 악성 중 1단 탈락분: "
          f"{int((lost & (sa >= cmp_rows[2]['threshold'])).sum()):,}")

    # ---------------- dyn_is_missing 처리 차이 ----------------
    print(f"\n{'=' * 92}\ndyn_is_missing 처리에 따른 차이\n{'=' * 92}")
    print(f"  결측 행 {int(miss.sum()):,} (정상 {int((y[miss] == 0).sum()):,} / "
          f"악성 {int((y[miss] == 1).sum()):,}), 1단 통과 "
          f"{int((miss & pass1).sum()):,}")
    print(f"  {'상한':7}{'as_is':>12}{'alert':>12}{'fallback_b':>12}  (전체 Recall)")
    for lim in STAGE2_LIMS:
        g = {r["mode"]: r for r in rows if r["stage2_limit"] == lim}
        print(f"  {lim * 100:>5.1f}%" + "".join(
            f"{g[m]['recall_all']:>12.4f}" for m in ("as_is", "alert", "fallback_b")))
    for lim in STAGE2_LIMS:
        g = {r["mode"]: r for r in rows if r["stage2_limit"] == lim}
        print(f"  {lim * 100:>5.1f}% 실제 전체 FPR" + "".join(
            f"{g[m]['fpr_all_benign'] * 100:>11.3f}%" for m in ("as_is", "alert", "fallback_b")))

    df = pd.DataFrame(rows + cmp_rows)
    p1 = os.path.join(a.out, "cascade_metrics.csv")
    df.drop(columns=["thresholds"], errors="ignore").to_csv(p1, index=False)
    meta = {"stage1": {"model": "b_static_name_37", "limit": STAGE1_LIM,
                       "thresholds": t1, "summary": s1},
            "stage2": {"model": "a_default_86", "limits": STAGE2_LIMS,
                       "fpr_denominator": "해당 생태계 전체 정상 (1단 탈락 포함)",
                       "rows": rows},
            "solo": cmp_rows,
            "stage1_lost_pos": int(lost.sum()),
            "stage1_lost_pos_pct": round(float(lost.sum() / (y == 1).sum()) * 100, 3),
            "dyn_is_missing": {"rows": int(miss.sum()),
                               "neg": int((y[miss] == 0).sum()),
                               "pos": int((y[miss] == 1).sum()),
                               "passed_stage1": int((miss & pass1).sum())},
            "dev_only": True, "min_fp_for_sufficiency": MIN_FP,
            "note": ("dev OOF 만으로 정했다. test 를 보고 고르거나 조정하지 않았다. "
                     "주 결과(전역 임계값 단독)를 대체하지 않는 사후 분석이다."),
            "inputs": {q: sha(q) for q in (a.oof_a, a.oof_b, a.eco_thr)}}
    p2 = os.path.join(a.out, "cascade.json")
    with open(p2, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n산출물 sha256")
    sums = []
    for q in (p1, p2):
        h = sha(q); print(f"  {h}  {os.path.basename(q)}")
        sums.append(f"{h}  {os.path.basename(q)}")
    with open(os.path.join(a.out, "SHA256SUMS"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(sums) + "\n")
    print("\ntest 는 읽지 않았다. FREEZE.md 를 건드리지 않았다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
