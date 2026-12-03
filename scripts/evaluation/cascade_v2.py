#!/usr/bin/env python3
"""2단 구조 v2. **dev OOF 만 쓴다. test 를 읽지 않는다.**

1단 (비용 필터): (b) 점수 >= 생태계별 임계값 (FPR 5% / 10% / 20%)
2단 (판정): (a) 의 생태계별 임계값을 **전체 정상 기준으로 한 번** 정한다
            (FPR 0.5% / 0.2% / 0.1%). 통과 행에서 다시 정하지 않는다.
경보 = 1단 통과 AND (a) 점수 >= 그 임계값

동적 결과가 없는 행(dyn_is_missing=1)은 **fallback_b**:
  (a) 대신 (b) 점수를 쓰고, 같은 상한의 (b) 생태계별 임계값과 비교한다.

임계값 규칙은 기존과 같다 — FPR 이 상한 이하가 되는 **가장 낮은 점수**,
`score >= threshold`, 동점 비분할.

  $ python cascade_v2.py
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

S1_LIMS = [0.05, 0.10, 0.20]
S2_LIMS = [0.005, 0.002, 0.001]
MIN_FP = 20


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def lowest_thr(y, s, lim):
    """해당 집단 정상 행의 FPR<=lim 이 되는 가장 낮은 점수."""
    neg = np.sort(s[y == 0]); N = neg.size
    if N == 0:
        return np.inf
    uniq = np.unique(s)
    cnt = N - np.searchsorted(neg, uniq, side="left")
    ok = np.flatnonzero(cnt <= lim * N)
    return float(uniq[ok[0]]) if ok.size else np.inf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof-a", default="test_eval/dev_oof_a_default_86.parquet")
    p.add_argument("--oof-b", default="test_eval/dev_oof_b_static_name_37.parquet")
    p.add_argument("--features", default="dev_features.parquet")
    p.add_argument("--folds", default="fold_assignment.parquet")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--out", default="cascade_v2")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("입력")
    for q in (a.oof_a, a.oof_b):
        print(f"  {sha(q)}  {q}")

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
    NPOS, NNEG = int((y == 1).sum()), int((y == 0).sum())
    print(f"dev {len(j):,}행 / 악성 {NPOS:,} / 정상 {NNEG:,} / "
          f"dyn_is_missing {int(miss.sum()):,} "
          f"(정상 {int((y[miss] == 0).sum()):,} / 악성 {int((y[miss] == 1).sum()):,})")

    # ---------- 임계값 (전부 전체 정상 기준, 생태계별) ----------
    T1 = {l: {} for l in S1_LIMS}       # (b), 1단
    T2A = {l: {} for l in S2_LIMS}      # (a), 2단
    T2B = {l: {} for l in S2_LIMS}      # (b), 2단 fallback
    for e in ECOS:
        m = eco == e
        for l in S1_LIMS:
            T1[l][e] = lowest_thr(y[m], sb[m], l)
        for l in S2_LIMS:
            T2A[l][e] = lowest_thr(y[m], sa[m], l)
            T2B[l][e] = lowest_thr(y[m], sb[m], l)

    print(f"\n{'=' * 100}\n2단 임계값: (a) 생태계별, **전체 정상 기준**, 한 번만 정한다"
          f"\n{'=' * 100}")
    print(f"{'생태계':7}{'정상행':>8}" + "".join(
        f"{'FPR' + str(l * 100) + '%':>16}" for l in S2_LIMS))
    s2info = {}
    for e in ECOS:
        m = eco == e
        line = f"{e:7}{int((y[m] == 0).sum()):>8,}"
        s2info[e] = {}
        for l in S2_LIMS:
            t = T2A[l][e]
            fp = int(((sa[m] >= t) & (y[m] == 0)).sum())
            flag = "*" if fp < MIN_FP else " "
            line += f"{t:>13.8f}{flag}fp{fp}"
            s2info[e][f"fpr{l:g}"] = {"threshold": t, "fp": fp,
                                      "insufficient": fp < MIN_FP}
        print(line)
    print(f"  * = 오탐 {MIN_FP}건 미만 (표본 부족)")

    # ---------- 1단 문턱별 통과율 ----------
    print(f"\n{'=' * 100}\n1단 (비용 필터): (b) 생태계별 임계값"
          f"\n{'=' * 100}")
    print("정상 통과율 = 실제 운영에서 **샌드박스(동적 분석) 대상이 되는 비율**")
    print(f"\n{'문턱':7}{'생태계':7}{'악성 통과(=1단 Recall)':>24}"
          f"{'정상 통과(=샌드박스 대상)':>26}{'통과 행수':>11}")
    pass1 = {}
    s1info = {}
    for l in S1_LIMS:
        pm = np.zeros(len(j), bool)
        for e in ECOS:
            m = eco == e
            pm[m] = sb[m] >= T1[l][e]
        pass1[l] = pm
        s1info[l] = {"thresholds": T1[l]}
        for e in ["전체"] + ECOS:
            m = np.ones(len(j), bool) if e == "전체" else (eco == e)
            pp = m & pm
            rp = (y[pp] == 1).sum() / max(1, (y[m] == 1).sum())
            rn = (y[pp] == 0).sum() / max(1, (y[m] == 0).sum())
            print(f"{str(int(l * 100)) + '%':7}{e:7}{rp * 100:>22.2f}%"
                  f"{rn * 100:>24.2f}%{int(pp.sum()):>11,}")
            s1info[l][e] = {"pos_pass_pct": round(float(rp) * 100, 3),
                            "neg_pass_pct": round(float(rn) * 100, 3),
                            "rows_passed": int(pp.sum()),
                            "pos_passed": int((y[pp] == 1).sum()),
                            "neg_passed": int((y[pp] == 0).sum())}
        print()

    # ---------- 조합 ----------
    def alert_mask(pm, l2):
        """경보 = 1단 통과 AND (2단 임계값 통과). 결측 행은 fallback_b."""
        al = np.zeros(len(j), bool)
        for e in ECOS:
            m = eco == e
            ok_a = (sa >= T2A[l2][e]) & m & ~miss
            ok_b = (sb >= T2B[l2][e]) & m & miss      # fallback_b
            al |= (ok_a | ok_b)
        return al & pm

    rows = []
    print(f"{'=' * 100}\n조합별 결과 (경보 = 1단 통과 AND 2단 임계값 통과, 결측=fallback_b)"
          f"\n{'=' * 100}")
    base = {}
    for l2 in S2_LIMS:
        bm = alert_mask(np.ones(len(j), bool), l2)      # 1단 없음 = 기준선
        base[l2] = bm
    for l2 in S2_LIMS:
        bm = base[l2]
        btp = int((bm & (y == 1)).sum())
        print(f"\n[2단 상한 {l2 * 100:g}%]  1단 없음(기준선): "
              f"Recall {btp / NPOS:.4f} / 실제FPR "
              f"{int((bm & (y == 0)).sum()) / NNEG * 100:.3f}% / TP {btp:,}")
        print(f"  {'1단':7}{'전체Recall':>11}{'손실pp':>9}{'잃은악성':>10}"
              f"{'전체FPR':>10}" + "".join(
                  f"{e + ' R':>10}{e + ' FPR':>10}" for e in ECOS))
        for l1 in [None] + S1_LIMS:
            pm = np.ones(len(j), bool) if l1 is None else pass1[l1]
            al = alert_mask(pm, l2)
            tp = int((al & (y == 1)).sum()); fp = int((al & (y == 0)).sum())
            lost = btp - tp
            tag = "없음" if l1 is None else f"{int(l1 * 100)}%"
            line = {"stage1_limit": l1, "stage2_limit": l2,
                    "recall_all": tp / NPOS, "fpr_all": fp / NNEG,
                    "tp": tp, "fp": fp, "baseline_tp": btp,
                    "lost_pos_vs_solo": lost,
                    "loss_pp": (btp - tp) / NPOS * 100}
            out = (f"  {tag:7}{tp / NPOS:>11.4f}"
                   f"{-(btp - tp) / NPOS * 100:>+9.2f}{lost:>10,}"
                   f"{fp / NNEG * 100:>9.3f}%")
            for e in ECOS:
                m = eco == e
                tpe = int((al[m] & (y[m] == 1)).sum())
                fpe = int((al[m] & (y[m] == 0)).sum())
                re_ = tpe / max(1, int((y[m] == 1).sum()))
                fe_ = fpe / max(1, int((y[m] == 0).sum()))
                line[f"recall_{e}"] = re_; line[f"fpr_{e}"] = fe_
                line[f"fp_{e}"] = fpe
                line[f"insufficient_{e}"] = fpe < MIN_FP
                out += f"{re_:>10.4f}{fe_ * 100:>9.3f}%"
            print(out + ("".join(" *" + e for e in ECOS
                                 if line[f"insufficient_{e}"])))
            rows.append(line)

    # ---------- 결측 처리 몫 ----------
    print(f"\n{'=' * 100}\n결측 행(fallback_b) 기여\n{'=' * 100}")
    print(f"  dyn_is_missing {int(miss.sum()):,}행 "
          f"(정상 {int((y[miss] == 0).sum()):,} / 악성 {int((y[miss] == 1).sum()):,})")
    for l2 in S2_LIMS:
        bm = base[l2]
        print(f"  2단 {l2 * 100:g}%: 결측 행에서 경보 "
              f"{int((bm & miss).sum()):,} "
              f"(악성 {int((bm & miss & (y == 1)).sum()):,} / "
              f"정상 {int((bm & miss & (y == 0)).sum()):,}), "
              f"(b) 임계값 {{{', '.join(f'{e}:{T2B[l2][e]:.6f}' for e in ECOS)}}}")

    df = pd.DataFrame(rows)
    p1 = os.path.join(a.out, "cascade_v2_metrics.csv")
    df.to_csv(p1, index=False)
    meta = {"stage1": {"model": "b_static_name_37", "limits": S1_LIMS,
                       "role": "비용 필터. 정상 통과율 = 샌드박스 대상 비율",
                       "summary": {str(k): v for k, v in s1info.items()}},
            "stage2": {"model": "a_default_86", "limits": S2_LIMS,
                       "fpr_denominator": "해당 생태계 전체 정상",
                       "fixed_once": True, "thresholds_a": {str(k): v for k, v in T2A.items()},
                       "thresholds_b_fallback": {str(k): v for k, v in T2B.items()},
                       "per_eco": s2info},
            "dyn_is_missing_handling": "fallback_b ((b) 점수 + (b) 생태계별 임계값)",
            "dyn_is_missing": {"rows": int(miss.sum()),
                               "neg": int((y[miss] == 0).sum()),
                               "pos": int((y[miss] == 1).sum())},
            "rows": rows, "dev_only": True, "min_fp_for_sufficiency": MIN_FP,
            "note": ("dev OOF 만으로 정했다. test 를 보고 고르거나 조정하지 않았다. "
                     "주 결과(전역 임계값 단독)를 대체하지 않는 사후 분석이다."),
            "inputs": {q: sha(q) for q in (a.oof_a, a.oof_b)}}
    p2 = os.path.join(a.out, "cascade_v2.json")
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
