#!/usr/bin/env python3
"""K3 (가): 6단계 feat.jsonl 의 동적 값만 파일의 원래 값으로 바꾼 사본을 만든다 (정적·토큰은 그대로). 계산만."""
import json, sys
import pandas as pd
sys.path.insert(0, "/srv/detect/ops/paper")
from k3_report import csv_val
R3 = sys.argv[1]
tr = pd.read_csv(f"{R3}/unseen_200.csv", dtype={"version": str, "package_name": str})
keys = [json.loads(x)["key"] for x in open(f"{R3}/download_in.jsonl", encoding="utf-8")]
tr["key"] = keys; tr = tr.set_index("key")
dcols = [c for c in tr.columns if c.startswith("dyn_")]
assert len(dcols) == 49
n = 0
with open(f"{R3}/s6A/feat.jsonl", "w", encoding="utf-8") as f:
    for line in open(f"{R3}/s6B/feat.jsonl", encoding="utf-8"):
        r = json.loads(line)
        r["dyn"] = {c: csv_val(tr.loc[r["id"], c]) for c in dcols}
        r["dyn_source"] = "file_original"
        f.write(json.dumps(r) + "\n"); n += 1
print("featA", n)
