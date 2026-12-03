# -*- coding: utf-8 -*-
"""R0·R1·R2 를 나란히 보고한다. 저장된 OOF 와 results.json 만 읽는다 — 재학습 없음."""
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"C:\work\release_v2"
OUT = os.path.join(R, "regroup")
sys.path.insert(0, R)
os.chdir(R)
from ensemble_analysis import all_metrics  # noqa: E402

LIMS = [0.05, 0.01, 0.002, 0.001]
RUNS = ["R0", "R1", "R2"]
# 기존(동결) 분할의 first-seen 80,961 기준값 — 사용자 제시
FS_REF = {"n": 80961, "auc": 0.993051,
          "r": [0.976699, 0.937657, 0.849969, 0.807750]}


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def thr_at(y, s, lim):
    neg = np.sort(s[y == 0]); N = neg.size
    u = np.unique(s)
    c = N - np.searchsorted(neg, u, "left")
    ok = np.flatnonzero(c <= lim * N)
    if not ok.size:
        return float("nan"), float("nan"), 0, float("nan")
    t = float(u[ok[0]])
    fp = int(((s >= t) & (y == 0)).sum())
    rec = float(((s >= t) & (y == 1)).sum() / max(1, (y == 1).sum()))
    return t, fp / max(1, N), fp, rec


def block(y, s):
    auc, ap, _ = all_metrics(y, s, 0.05)
    o = {"n": int(y.size), "pos": int((y == 1).sum()), "auc": float(auc), "ap": float(ap),
         "at": {}}
    for l in LIMS:
        t, fpr, fp, rec = thr_at(y, s, l)
        o["at"]["%g" % l] = {"threshold": t, "recall": rec, "fpr_actual": fpr, "fp": fp}
    return o


def fr(d, k):
    """fold_rows 등 json 왕복으로 키가 문자열이 된 사전에서 꺼낸다."""
    return d.get(k, d.get(str(k)))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    res = {}
    with io.open(os.path.join(OUT, "results.json"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                res[d["run"]] = d          # 같은 run 이 여러 번이면 마지막 것

    th = pd.read_parquet("dup_audit/token_hashes.parquet", columns=["sha256", "seq_hash"])
    eco = {}
    for f in ("final_malicious_all.parquet", "final_benign.parquet"):
        t = pq.read_table(f, columns=["sha256", "ecosystem"])
        eco.update(dict(zip(t.column("sha256").to_pylist(),
                            t.column("ecosystem").to_pylist())))

    extra = {}
    for run in RUNS:
        p = os.path.join(OUT, "oof_%s.parquet" % run)
        if not os.path.exists(p) or run not in res:
            print("없음: %s — 건너뛴다" % p)
            continue
        d = pd.read_parquet(p).merge(th, on="sha256", how="left")
        d["eco"] = d.sha256.map(eco)
        y = d.y_true.to_numpy(); s = d.score.to_numpy()
        has = d.seq_hash.notna().to_numpy()
        e = {"file": {"path": p, "sha256": sha256_of(p), "bytes": os.path.getsize(p)}}

        # first-seen: 같은 토큰열이 다른 폴드에 없는 행 (각 분할에서 다시 계산)
        sub = d[has]
        hf = sub.groupby("seq_hash").fold.nunique()
        fs_hash = set(hf[hf == 1].index)
        fsm = has.copy()
        fsm[has] = sub.seq_hash.isin(fs_hash).to_numpy()
        e["first_seen"] = block(y[fsm], s[fsm])

        # 폴드별 (폴드 안에서 기준 산출)
        e["by_fold"] = {}
        for k in sorted(d.fold.unique()):
            m = (d.fold == k).to_numpy()
            b = block(y[m], s[m])
            b["eco"] = d.loc[m, "eco"].value_counts().to_dict()
            e["by_fold"][int(k)] = b

        # 가장 큰 그룹이 들어간 폴드
        vc = d.group.value_counts()
        big = vc.index[0]
        bm = (d.group == big).to_numpy()
        e["largest_group"] = {"size": int(vc.iloc[0]),
                              "folds": {int(k): int(v) for k, v in
                                        d.loc[bm, "fold"].value_counts().sort_index().items()},
                              "pos": int((y[bm] == 1).sum()), "neg": int((y[bm] == 0).sum()),
                              "eco": d.loc[bm, "eco"].value_counts().to_dict()}
        extra[run] = e

    have = [r for r in RUNS if r in res and r in extra]

    def diffs(a, b, tag):
        A, B = res[a][tag], res[b][tag]
        o = {"auc": B["auc"] - A["auc"], "ap": B["ap"] - A["ap"]}
        for l in LIMS:
            o["r%g" % l] = B["at"]["%g" % l]["recall"] - A["at"]["%g" % l]["recall"]
        return o

    rep = {"runs": {r: {"split_check": res[r]["split_check"],
                        "split_file": res[r].get("split_file"),
                        "resolved_fold0": res[r].get("resolved_fold0"),
                        "elapsed_s": res[r].get("elapsed_s"),
                        "gate": res[r].get("gate"),
                        "vs_frozen": res[r].get("vs_frozen"),
                        "all_117241": res[r]["all_117241"],
                        "tok_113251": res[r]["tok_113251"],
                        "eco": res[r]["eco"],
                        "boot": res[r].get("boot"),
                        **extra[r]} for r in have},
           "first_seen_frozen_ref": FS_REF, "diff": {}}
    for a, b in (("R0", "R1"), ("R1", "R2")):
        if a in have and b in have:
            rep["diff"]["%s-%s" % (b, a)] = {t: diffs(a, b, t)
                                             for t in ("all_117241", "tok_113251")}

    jp = os.path.join(OUT, "regroup_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False, indent=2,
                                                        default=float))

    L = []
    P = L.append
    P("== 분할 ==")
    P("%-24s %12s %12s %12s" % ("항목", *have))
    rows = [("그룹 수", "n_groups"), ("최대 그룹 크기", "largest_group"),
            ("그룹이 폴드에 걸침", "group_split_across_folds"),
            ("component 폴드에 걸침", "component_id_split_across_folds"),
            ("다른폴드 같은토큰열", "rows_with_same_tokens_in_other_fold")]
    for lab, k in rows:
        P("%-24s %12s %12s %12s" % (lab, *[rep["runs"][r]["split_check"][k] for r in have]))
    P("")
    for r in have:
        c = rep["runs"][r]["split_check"]
        P("%s 폴드별 행수   %s" % (r, [fr(c["fold_rows"], k) for k in range(5)]))
        P("%s 폴드별 악성비 %s" % (r, [fr(c["fold_pos_rate"], k) for k in range(5)]))
    P("")
    for tag in ("all_117241", "tok_113251", "first_seen"):
        P("== %s ==" % tag)
        P("%-5s %8s %9s %9s %9s %9s %9s %9s" % ("run", "n", "AUC", "AP",
                                                "R@5%", "R@1%", "R@0.2%", "R@0.1%"))
        for r in have:
            b = rep["runs"][r][tag]
            P("%-5s %8d %9.6f %9.6f %9.6f %9.6f %9.6f %9.6f"
              % (r, b["n"], b["auc"], b["ap"],
                 *[b["at"]["%g" % l]["recall"] for l in LIMS]))
        if tag == "first_seen":
            P("%-5s %8d %9.6f %9s %9.6f %9.6f %9.6f %9.6f"
              % ("동결", FS_REF["n"], FS_REF["auc"], "-", *FS_REF["r"]))
        P("")
    P("== 폴드별 (기준을 폴드 안에서 산출) ==")
    P("%-5s %4s %7s %9s %9s %9s %9s %9s  %s"
      % ("run", "폴드", "n", "AUC", "R@5%", "실오탐5%", "R@0.2%", "실오탐.2%", "생태계 행수"))
    for r in have:
        for k in range(5):
            b = fr(rep["runs"][r]["by_fold"], k)
            a5, a2 = b["at"]["0.05"], b["at"]["0.002"]
            P("%-5s %4d %7d %9.6f %9.6f %9.6f %9.6f %9.6f  %s"
              % (r, k, b["n"], b["auc"], a5["recall"], a5["fpr_actual"],
                 a2["recall"], a2["fpr_actual"],
                 " ".join("%s %d" % (e, n) for e, n in sorted(b["eco"].items()))))
        P("")
    P("== 가장 큰 그룹이 들어간 폴드 ==")
    for r in have:
        g = rep["runs"][r]["largest_group"]
        P("%-5s 크기 %5d (악성 %d 정상 %d, %s)  폴드 %s"
          % (r, g["size"], g["pos"], g["neg"],
             " ".join("%s %d" % kv for kv in sorted(g["eco"].items())), g["folds"]))
    P("")
    P("== 차이 (짝지은 비교가 아니다 — 분할이 다르다) ==")
    for key, dd in rep["diff"].items():
        for tag in ("all_117241", "tok_113251"):
            d = dd[tag]
            P("%-7s %-12s AUC %+.6f  R@5%% %+.6f  R@1%% %+.6f  R@0.2%% %+.6f  R@0.1%% %+.6f"
              % (key, tag, d["auc"], d["r0.05"], d["r0.01"], d["r0.002"], d["r0.001"]))
    P("")
    P("== 부트스트랩 95%% CI (그룹 단위 재표집, 1000회, seed 42) ==")
    for r in have:
        b = rep["runs"][r].get("boot")
        if not b:
            P("%-5s 없음 (R0 는 사전 지시대로 돌리지 않았다)" % r)
            continue
        for tag in ("all_117241", "tok_113251"):
            c = b[tag]
            P("%-5s %-12s AUC [%.6f, %.6f]  R@5%% [%.6f, %.6f]  R@1%% [%.6f, %.6f]  "
              "R@0.2%% [%.6f, %.6f]  R@0.1%% [%.6f, %.6f]"
              % (r, tag, *c["auc_ci"], *c["r0.05_ci"], *c["r0.01_ci"],
                 *c["r0.002_ci"], *c["r0.001_ci"]))
    P("")
    P("== 생태계별 (5%% 기준을 그 생태계 안에서 산출) ==")
    P("%-5s %-5s %7s %9s %9s %9s %7s" % ("run", "eco", "n", "AUC", "R@5%", "실오탐", "오탐"))
    for r in have:
        for e, v in sorted(rep["runs"][r]["eco"].items()):
            P("%-5s %-5s %7d %9.6f %9.6f %9.6f %7d"
              % (r, e, v["n"], v["auc"], v["fpr05_recall"], v["fpr05_actual"], v["fpr05_fp"]))
        P("")
    txt = "\n".join(L)
    tp = os.path.join(OUT, "regroup_tables.txt")
    io.open(tp, "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    print("저장 %s  %d B  sha256 %s" % (jp, os.path.getsize(jp), sha256_of(jp)))
    print("저장 %s  %d B  sha256 %s" % (tp, os.path.getsize(tp), sha256_of(tp)))


if __name__ == "__main__":
    main()
