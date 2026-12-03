import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rapidfuzz import distance, process

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"C:\Users\USER\Downloads\release_v2 (2)")
OUT = ROOT / "outputs" / "name_audit"
MANIFEST = json.loads((OUT / "reference_manifest.json").read_text(encoding="utf-8"))
COLS = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
        "name_keyboard_typo", "name_contains_popular", "name_length", "name_digit_hyphen_ratio"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def grams(name):
    return frozenset(name[i:i + 3] for i in range(len(name) - 2))


def keyboard_neighbors():
    rows = ("1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm")
    positions = {c: (r, i) for r, row in enumerate(rows) for i, c in enumerate(row)}
    result = {}
    for c, (r, i) in positions.items():
        result[c] = {other for other, (rr, ii) in positions.items()
                     if other != c and abs(rr - r) <= 1 and abs(ii - i) <= 1}
    return result


NEIGHBORS = keyboard_neighbors()


class Reference:
    def __init__(self, ecosystem):
        path = OUT / MANIFEST["references"][ecosystem]["path"]
        assert sha(path) == MANIFEST["references"][ecosystem]["sha256"]
        with path.open(encoding="utf-8", newline="") as stream:
            items = list(csv.DictReader(stream))
        self.names = list(dict.fromkeys(row["normalized_name"] for row in items))
        self.name_set = set(self.names)
        self.gsets = [grams(x) for x in self.names]
        self.index = defaultdict(list)
        self.empty = []
        for i, gs in enumerate(self.gsets):
            if not gs:
                self.empty.append(i)
            for g in gs:
                self.index[g].append(i)

    def nearest(self, query, scorer):
        # More than two results allow for normalized aliases in the fixed list.
        hits = process.extract(query, self.names, scorer=scorer, limit=8)
        for candidate, score, _ in hits:
            if candidate != query:
                assert candidate in self.name_set
                return score, candidate
        raise AssertionError("No non-self reference candidate")

    def jaccard(self, query):
        qg = grams(query)
        if not qg:
            for i in self.empty:
                if self.names[i] != query:
                    return 1.0, self.names[i]
            return 0.0, None
        candidates = set()
        for g in qg:
            candidates.update(self.index.get(g, ()))
        best = 0.0
        partner = None
        for i in candidates:
            candidate = self.names[i]
            if candidate == query:
                continue
            g = self.gsets[i]
            value = len(qg & g) / len(qg | g)
            if value > best or (value == best and partner is not None and candidate < partner):
                best, partner = value, candidate
        return best, partner

    def keyboard_typo(self, query):
        for i, c in enumerate(query):
            for replacement in NEIGHBORS.get(c, ()):
                if query[:i] + replacement + query[i + 1:] in self.name_set:
                    return True
        return False

    def contains(self, query):
        # Proper substring only: full-string equality is self comparison.
        for start in range(len(query)):
            for stop in range(start + 1, len(query) + 1):
                if stop - start == len(query):
                    continue
                if query[start:stop] in self.name_set:
                    return True
        return False


folds = pd.read_parquet(SRC / "fold_assignment.parquet", columns=["sha256", "split"])
old = pd.read_parquet(SRC / "name_features.parquet")
assert folds.sha256.is_unique
old = old[old.sha256.isin(folds.sha256)].copy()
assert old.sha256.is_unique
retained = old.merge(folds, on="sha256", how="inner", validate="one_to_one")
assert len(retained) == 146235 and retained.sha256.is_unique

refs = {eco: Reference(eco) for eco in ("pypi", "gem", "npm")}
cache = {}
records = []
witness = []
for row in retained.itertuples(index=False):
    ecosystem = row.ecosystem
    package_name = row.package_name
    name = norm(package_name)
    key = (ecosystem, name)
    if key not in cache:
        ref = refs[ecosystem]
        min_distance, nearest = ref.nearest(name, distance.Levenshtein.distance)
        normalized_distance, norm_nearest = ref.nearest(name, distance.Levenshtein.normalized_distance)
        jaccard_max, jaccard_nearest = ref.jaccard(name)
        cache[key] = (int(min_distance), float(normalized_distance), float(jaccard_max),
                      ref.keyboard_typo(name), ref.contains(name), nearest, norm_nearest, jaccard_nearest)
        assert nearest != name and norm_nearest != name and jaccard_nearest != name
        if len(cache) % 10000 == 0:
            print(f"unique names processed: {len(cache)}", flush=True)
    lev, nlev, jac, keyboard, contains, nearest, norm_nearest, jaccard_nearest = cache[key]
    # Preserve original feature semantics for these two reference-independent columns.
    raw_length = len(package_name)
    separator_chars = "-_." if ecosystem == "pypi" else "-_"
    ratio = sum(c.isdigit() or c in separator_chars for c in package_name) / raw_length if raw_length else 0.0
    records.append((row.ecosystem, package_name, row.version, row.sha256,
                    lev, nlev, jac, keyboard, contains, raw_length, ratio))
    witness.append((row.sha256, nearest, norm_nearest, jaccard_nearest))

columns = ["ecosystem", "package_name", "version", "sha256"] + COLS
new = pd.DataFrame.from_records(records, columns=columns)
assert new.sha256.is_unique and len(new) == 146235
assert "name_in_reference" not in new.columns and len(COLS) == 7
new_path = OUT / "name_features_self_excluded.parquet"
new.to_parquet(new_path, index=False)
witness_path = OUT / "name_match_witness.parquet"
pd.DataFrame(witness, columns=["sha256", "levenshtein_reference", "normalized_levenshtein_reference", "jaccard_reference"]).to_parquet(witness_path, index=False)

summary = {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
           "reference_manifest_sha256": sha(OUT / "reference_manifest.json"),
           "original_name_features_sha256": sha(SRC / "name_features.parquet"),
           "output_sha256": sha(new_path), "witness_sha256": sha(witness_path),
           "rows": len(new), "unique_ecosystem_names": len(cache),
           "split_counts": retained.split.value_counts().to_dict(),
           "method": {"normalization": MANIFEST["normalization"],
                      "self_exclusion": "exclude every reference whose normalized name equals normalized query, for all reference comparisons",
                      "jaccard": "set of contiguous character trigrams; empty/empty=1; max excluding self",
                      "keyboard": "one QWERTY adjacent key substitution in the frozen reference",
                      "contains": "a proper substring of the normalized query is a frozen reference name",
                      "length_ratio": "raw length and digit/separator ratio; PyPI separators -_.; gem/npm separators -_"}}
(OUT / "extraction_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
