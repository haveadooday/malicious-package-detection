# -*- coding: utf-8 -*-
"""[D] R2 의 8,738행 그룹의 정체 — 개발 데이터만. 읽기만 한다. test 는 열지 않는다.

토큰열 내용은 적지 않는다. 길이와 사전 밖 토큰 비율만 쓴다.
"""
import csv
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"C:\work\release_v2"
OUT = os.path.join(R, "review4", "D")
SM = r"D:\professor\gdrive_dl\staging_manifest_20261021.csv"
os.chdir(R)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return {"n": int(v.size), "min": float(v.min()), "p25": float(np.percentile(v, 25)),
            "median": float(np.median(v)), "p75": float(np.percentile(v, 75)),
            "max": float(v.max()), "mean": float(v.mean())}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"inputs": {}}

    sp = pd.read_parquet("regroup/split_R2.parquet")          # sha256, fold, group
    fa = pd.read_parquet("fold_assignment.parquet",
                         columns=["sha256", "split", "component_id", "group_id"])
    fa = fa[fa.split == "dev"]
    th = pd.read_parquet("dup_audit/token_hashes.parquet",
                         columns=["sha256", "seq_hash", "component_code"])
    sl = pd.read_parquet("seqlen_nunk.parquet")               # sha256, seq_len, n_unk
    cols = ["sha256", "ecosystem", "package_name", "version", "archive_name", "label"]
    lab = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in
                     ("final_malicious_all.parquet", "final_benign.parquet")],
                    ignore_index=True)
    pb = pd.read_parquet("inventory/path_bucket.parquet")
    pb = pb[pb.split == "dev"][["sha256", "bkt"]]

    d = (sp.merge(fa[["sha256", "component_id", "group_id"]], on="sha256", how="left")
           .merge(th, on="sha256", how="left")
           .merge(sl, on="sha256", how="left")
           .merge(lab, on="sha256", how="left")
           .merge(pb, on="sha256", how="left"))
    assert len(d) == 117241, len(d)
    d["base"] = d.archive_name.map(lambda s: os.path.basename(s) if isinstance(s, str) else "")
    d["oov"] = d.n_unk / d.seq_len.replace(0, np.nan)

    for f in ("regroup/split_R2.parquet", "fold_assignment.parquet",
              "dup_audit/token_hashes.parquet", "seqlen_nunk.parquet",
              "inventory/path_bucket.parquet"):
        rep["inputs"][f] = {"sha256": sha256_of(f), "bytes": os.path.getsize(f)}

    # 출처
    rows = []
    with io.open(SM, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            src = r["source"] or ""
            rows.append((os.path.basename(r["staged"]), r["label"],
                         "datadog" if "datadog" in src else
                         "malregistry" if "malregistry" in src else "benign_src"))
    sm = pd.DataFrame(rows, columns=["base", "mlab", "src"])
    smm = sm[sm.mlab == "malicious"]
    b2s = smm.groupby("base").src.agg(lambda v: "+".join(sorted(set(v))))
    dd, mr = set(b2s[b2s == "datadog"].index), set(b2s[b2s == "malregistry"].index)

    def src_of(bkt, base, y):
        if y == 0:
            return "정상(수집경로 구분 없음)"
        t = []
        if isinstance(bkt, str) and bkt.startswith("BKC"):
            t.append("BKC")
        if base in dd:
            t.append("DataDog")
        if base in mr:
            t.append("malregistry")
        return "+".join(t) if t else "미분류"

    # ---------------- 가장 큰 그룹 ----------------
    vc = d.group.value_counts()
    big = vc.index[0]
    g = d[d.group == big].copy()
    print("=== R2 가장 큰 그룹 ===")
    print("행 수 %d  (R2 그룹 총 %d개, 2위 크기 %d)" % (len(g), d.group.nunique(), vc.iloc[1]))
    g["src"] = [src_of(r.bkt, r.base, r.label) for r in g.itertuples()]

    hv = g.seq_hash.dropna()
    top5 = hv.value_counts().head(5)
    rep["big_group"] = {
        "rows": int(len(g)),
        "fold": {int(k): int(v) for k, v in g.fold.value_counts().items()},
        "label": {int(k): int(v) for k, v in g.label.value_counts().items()},
        "ecosystem": {str(k): int(v) for k, v in g.ecosystem.value_counts().items()},
        "source": {str(k): int(v) for k, v in g.src.value_counts().items()},
        "rows_with_tokens": int(hv.size),
        "rows_without_tokens": int(len(g) - hv.size),
        "unique_seq_hash": int(hv.nunique()),
        "top5_seq_hash_rows": [int(v) for v in top5.values],
        "unique_package_name": int(g.package_name.nunique()),
        "unique_name_version": int(g[["package_name", "version"]].drop_duplicates().shape[0]),
        "unique_version_strings": int(g.version.nunique()),
        "unique_component_id": int(g.component_id.nunique()),
        "unique_group_id": int(g.group_id.nunique()),
        "seq_len": q(g.seq_len), "oov_ratio": q(g.oov),
    }
    B = rep["big_group"]
    print("라벨 %s  생태계 %s" % (B["label"], B["ecosystem"]))
    print("출처 %s" % B["source"])
    print("폴드 %s" % B["fold"])
    print("토큰 있는 행 %d / 없는 행 %d" % (B["rows_with_tokens"], B["rows_without_tokens"]))
    print("고유 토큰열 %d개   상위 5개 토큰열의 행 수 %s" % (B["unique_seq_hash"], B["top5_seq_hash_rows"]))
    print("고유 패키지 이름 %d  고유 (이름,버전) %d  고유 버전 문자열 %d"
          % (B["unique_package_name"], B["unique_name_version"], B["unique_version_strings"]))
    print("합쳐진 기존 연결 성분 component_id %d개  group_id %d개"
          % (B["unique_component_id"], B["unique_group_id"]))
    print("토큰열 길이  %s" % B["seq_len"])
    print("사전 밖 비율 %s" % B["oov_ratio"])

    for lo in (2, 5, 10, 20, 50):
        n = int((g.seq_len <= lo).sum())
        rep["big_group"].setdefault("short_rows", {})["<=%d" % lo] = n
    for hi in (0.3, 0.5, 0.7, 0.9):
        n = int((g.oov >= hi).sum())
        rep["big_group"].setdefault("high_oov_rows", {})[">=%.1f" % hi] = n
    print("길이 짧은 행 %s" % rep["big_group"]["short_rows"])
    print("사전 밖 비율 높은 행 %s" % rep["big_group"]["high_oov_rows"])

    # ---------------- 합쳐지는 고리 ----------------
    # 같은 seq_hash 가 서로 다른 component_id 를 잇는다 → 그 토큰열이 고리다
    gt = g.dropna(subset=["seq_hash"])
    link = gt.groupby("seq_hash").component_id.nunique()
    bridges = link[link > 1].sort_values(ascending=False)
    print("\n=== 성분을 잇는 토큰열(고리) ===")
    print("고리가 된 토큰열 %d개 / 그룹 안 고유 토큰열 %d개" % (len(bridges), int(gt.seq_hash.nunique())))
    bl = []
    for h in bridges.index[:15]:
        sel = gt[gt.seq_hash == h]
        bl.append({"rows": int(len(sel)), "component_ids_linked": int(sel.component_id.nunique()),
                   "seq_len": int(sel.seq_len.iloc[0]),
                   "n_unk": int(sel.n_unk.iloc[0]),
                   "oov_ratio": float(sel.oov.iloc[0]),
                   "label": {int(k): int(v) for k, v in sel.label.value_counts().items()},
                   "ecosystem": {str(k): int(v) for k, v in sel.ecosystem.value_counts().items()},
                   "unique_package_name": int(sel.package_name.nunique())})
    rep["bridges"] = {"n_bridge_hashes": int(len(bridges)),
                      "n_unique_hashes_in_group": int(gt.seq_hash.nunique()),
                      "top15": bl,
                      "bridge_seq_len": q([gt[gt.seq_hash == h].seq_len.iloc[0]
                                           for h in bridges.index]),
                      "bridge_oov": q([gt[gt.seq_hash == h].oov.iloc[0]
                                       for h in bridges.index])}
    print("%-7s %-8s %-7s %-7s %-9s %s" % ("행수", "성분수", "길이", "사전밖", "사전밖비율", "라벨/생태계/이름수"))
    for b in bl:
        print("%-7d %-8d %-7d %-7d %-9.4f %s %s 이름 %d"
              % (b["rows"], b["component_ids_linked"], b["seq_len"], b["n_unk"],
                 b["oov_ratio"], b["label"], b["ecosystem"], b["unique_package_name"]))
    print("고리 토큰열 길이 분포  %s" % rep["bridges"]["bridge_seq_len"])
    print("고리 토큰열 사전밖 분포 %s" % rep["bridges"]["bridge_oov"])

    # 고리 길이별 분해 — 판단 근거
    bi = pd.DataFrame([{"h": h, "rows": int(len(gt[gt.seq_hash == h])),
                        "comps": int(gt[gt.seq_hash == h].component_id.nunique()),
                        "seq_len": int(gt[gt.seq_hash == h].seq_len.iloc[0]),
                        "oov": float(gt[gt.seq_hash == h].oov.iloc[0])}
                       for h in bridges.index])
    rep["bridges"]["by_length"] = {}
    for nm, m in (("길이<=20", bi.seq_len <= 20), ("길이 21~99", (bi.seq_len > 20) & (bi.seq_len < 100)),
                  ("길이>=100", bi.seq_len >= 100)):
        rep["bridges"]["by_length"][nm] = {
            "bridge_hashes": int(m.sum()), "rows": int(bi.loc[m, "rows"].sum()),
            "components_linked_sum": int(bi.loc[m, "comps"].sum()),
            "max_components_one_hash": int(bi.loc[m, "comps"].max()) if int(m.sum()) else 0}
    print()
    print("고리 길이별 분해:")
    for nm, v in rep["bridges"]["by_length"].items():
        print("  %-12s 토큰열 %3d개  걸린 행 %5d  이은 성분 합 %5d  한 토큰열 최대 성분 %d"
              % (nm, v["bridge_hashes"], v["rows"], v["components_linked_sum"],
                 v["max_components_one_hash"]))
    rep["bridges"]["oov_ge_0.3_hashes"] = int((bi.oov >= 0.3).sum())
    print("  사전 밖 비율 0.3 이상인 고리 토큰열 %d개" % rep["bridges"]["oov_ge_0.3_hashes"])

    # ---------------- 상위 10 그룹 ----------------
    print("\n=== R2 새 그룹 크기 상위 10 ===")
    rep["top10_groups"] = []
    print("%-5s %-7s %-22s %-28s %-7s %s" % ("순위", "크기", "라벨", "생태계", "성분수", "고유토큰열"))
    for i, (gid, n) in enumerate(vc.head(10).items(), 1):
        sel = d[d.group == gid]
        o = {"rank": i, "size": int(n),
             "label": {int(k): int(v) for k, v in sel.label.value_counts().items()},
             "ecosystem": {str(k): int(v) for k, v in sel.ecosystem.value_counts().items()},
             "unique_component_id": int(sel.component_id.nunique()),
             "unique_seq_hash": int(sel.seq_hash.dropna().nunique()),
             "fold": {int(k): int(v) for k, v in sel.fold.value_counts().items()},
             "unique_package_name": int(sel.package_name.nunique())}
        rep["top10_groups"].append(o)
        print("%-5d %-7d %-22s %-28s %-7d %d" % (i, n, str(o["label"]), str(o["ecosystem"]),
                                                 o["unique_component_id"], o["unique_seq_hash"]))

    # ---------------- 참고: 전체에서 토큰열이 성분을 잇는 규모 ----------------
    allt = d.dropna(subset=["seq_hash"])
    la = allt.groupby("seq_hash").component_id.nunique()
    rep["global_bridges"] = {
        "unique_seq_hash": int(allt.seq_hash.nunique()),
        "bridge_hashes": int((la > 1).sum()),
        "rows_on_bridge_hashes": int(allt.seq_hash.isin(la[la > 1].index).sum())}
    print("\n개발 데이터 전체: 고유 토큰열 %d개 중 성분을 잇는 것 %d개, 그 토큰열에 걸린 행 %d"
          % (rep["global_bridges"]["unique_seq_hash"], rep["global_bridges"]["bridge_hashes"],
             rep["global_bridges"]["rows_on_bridge_hashes"]))

    jp = os.path.join(OUT, "D_report.json")
    io.open(jp, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False,
                                                        indent=2, default=float))
    print("\n저장 %s  %d B  sha256 %s" % (jp, os.path.getsize(jp), sha256_of(jp)))


if __name__ == "__main__":
    main()
