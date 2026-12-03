import csv
import hashlib
import io
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"C:\Users\USER\Downloads\release_v2 (2)")
OUT = ROOT / "outputs" / "name_audit"
OUT.mkdir(parents=True, exist_ok=True)
NORMALIZE = lambda s: re.sub(r"[-_.]+", "-", s).lower()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, destination):
    req = urllib.request.Request(url, headers={"User-Agent": "Codex-name-feature-audit/1"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read()
        headers = {k: response.headers.get(k) for k in ("Last-Modified", "ETag")}
    destination.write_bytes(data)
    return {"url": url, "sha256": sha(destination), "http_headers": headers}


def write_names(path, names):
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write("rank,package_name,normalized_name\n")
        for i, name in enumerate(names, 1):
            stream.write(f"{i},{json.dumps(name, ensure_ascii=False)},{json.dumps(NORMALIZE(name), ensure_ascii=False)}\n")
    return sha(path)


started = datetime.now(timezone.utc).isoformat()
pypi_raw = OUT / "pypi_source_2026-11-01.csv"
gem_raw = OUT / "gem_source_2026-05-17.json"
pypi_source = fetch("https://hugovk.dev/top-pypi-packages/top-pypi-packages.csv", pypi_raw)
gem_source = fetch("https://gist.githubusercontent.com/skatkov/ee1a1876b936abf710baee364cd06e8b/raw/451d6cd857b1c8392250aa77d9f196007b04bef3/json", gem_raw)

pypi_rows = list(csv.DictReader(io.StringIO(pypi_raw.read_text(encoding="utf-8"))))
gem_rows = json.loads(gem_raw.read_text(encoding="utf-8"))
assert len(pypi_rows) >= 15000 and len(gem_rows) == 5000
pypi_names = [row["project"] for row in pypi_rows[:15000]]
gem_names = [row["name"] for row in gem_rows[:2999]]

folds = pd.read_parquet(SRC / "fold_assignment.parquet", columns=["sha256", "split"])
benign = pd.read_parquet(SRC / "final_benign.parquet", columns=["sha256", "ecosystem", "package_name", "label"])
assert benign.sha256.is_unique and folds.sha256.is_unique
benign = benign.merge(folds, on="sha256", how="inner", validate="one_to_one")
dev_npm = benign.loc[(benign.split == "dev") & (benign.ecosystem == "npm") & (benign.label == 0), "package_name"].dropna()
counts = dev_npm.value_counts()
ranked = sorted(counts.items(), key=lambda pair: (-pair[1], NORMALIZE(pair[0]), pair[0]))
assert len(ranked) >= 5000
npm_names = [name for name, _ in ranked[:5000]]

refs = {}
for eco, names in (("pypi", pypi_names), ("gem", gem_names), ("npm", npm_names)):
    path = OUT / f"reference_{eco}.csv"
    refs[eco] = {"path": path.name, "count": len(names), "sha256": write_names(path, names),
                 "unique_normalized": len({NORMALIZE(n) for n in names})}

manifest = {
    "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    "started_at_utc": started,
    "normalization": "re.sub(r'[-_.]+', '-', name).lower()",
    "pypi_source": pypi_source,
    "gem_source": gem_source,
    "npm_source": {
        "method": "release_v2 final_benign joined to fold_assignment; dev npm benign only; count descending, normalized name then raw name ascending; first 5000",
        "final_benign_sha256": sha(SRC / "final_benign.parquet"),
        "fold_assignment_sha256": sha(SRC / "fold_assignment.parquet"),
        "dev_npm_rows": len(dev_npm),
        "dev_npm_unique_names": len(counts),
    },
    "references": refs,
    "evidence_scope": "Frozen before this audit's feature extraction and dev-only comparison; historical pre-existing evaluation freeze cannot be established.",
}
(OUT / "reference_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
