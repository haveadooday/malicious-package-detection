"""Apply the frozen name references to new packages.

Requires pandas, pyarrow (for Parquet), and rapidfuzz. This implements the same
seven feature formulas as the audited reextract_names.py, without its release
specific input paths and quarantine join.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import distance, process


FEATURE_COLUMNS = [
    "name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
    "name_keyboard_typo", "name_contains_popular", "name_length",
    "name_digit_hyphen_ratio",
]
ECOSYSTEMS = ("pypi", "gem", "npm")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(name):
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
    def __init__(self, ecosystem, directory, manifest):
        spec = manifest["references"][ecosystem]
        path = Path(directory) / spec["path"]
        if sha256_file(path) != spec["sha256"]:
            raise ValueError(f"Frozen reference SHA-256 mismatch: {path}")
        with path.open(encoding="utf-8", newline="") as stream:
            items = list(csv.DictReader(stream))
        if len(items) != spec["count"]:
            raise ValueError(f"Reference row count mismatch: {path}")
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
        # The original extraction used eight hits to skip normalized aliases.
        hits = process.extract(query, self.names, scorer=scorer, limit=8)
        for candidate, score, _ in hits:
            if candidate != query:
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
        for start in range(len(query)):
            for stop in range(start + 1, len(query) + 1):
                if stop - start == len(query):
                    continue
                if query[start:stop] in self.name_set:
                    return True
        return False


def extract_features(data, references_dir):
    """Return identifiers plus the seven audited name features."""
    references_dir = Path(references_dir)
    manifest = json.loads((references_dir / "reference_manifest.json").read_text(encoding="utf-8"))
    required = {"ecosystem", "package_name"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if data[list(required)].isna().any().any():
        raise ValueError("ecosystem and package_name must not be null")
    if not data.ecosystem.isin(ECOSYSTEMS).all():
        raise ValueError("ecosystem must be one of pypi, gem, npm")
    if "sha256" in data and (data.sha256.isna().any() or not data.sha256.is_unique):
        raise ValueError("sha256 must be non-null and unique when provided")
    refs = {eco: Reference(eco, references_dir, manifest) for eco in ECOSYSTEMS}
    cache = {}
    records = []
    for ecosystem, package_name in data[["ecosystem", "package_name"]].itertuples(index=False, name=None):
        if not isinstance(package_name, str):
            raise ValueError("package_name must be a string")
        name = normalize(package_name)
        key = (ecosystem, name)
        if key not in cache:
            ref = refs[ecosystem]
            min_distance, nearest = ref.nearest(name, distance.Levenshtein.distance)
            normalized_distance, norm_nearest = ref.nearest(name, distance.Levenshtein.normalized_distance)
            jaccard_max, jaccard_nearest = ref.jaccard(name)
            cache[key] = (int(min_distance), float(normalized_distance), float(jaccard_max),
                          ref.keyboard_typo(name), ref.contains(name))
            assert nearest != name and norm_nearest != name and jaccard_nearest != name
        lev, nlev, jac, keyboard, contains = cache[key]
        raw_length = len(package_name)
        separator_chars = "-_." if ecosystem == "pypi" else "-_"
        ratio = sum(c.isdigit() or c in separator_chars for c in package_name) / raw_length if raw_length else 0.0
        records.append((lev, nlev, jac, keyboard, contains, raw_length, ratio))
    metadata_columns = [c for c in ("ecosystem", "package_name", "version", "sha256") if c in data]
    features = pd.DataFrame.from_records(records, columns=FEATURE_COLUMNS, index=data.index)
    return pd.concat([data[metadata_columns].copy(), features], axis=1).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input .parquet or .csv with ecosystem and package_name")
    parser.add_argument("--output", required=True, type=Path, help="Output .parquet or .csv")
    parser.add_argument("--references", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory containing reference_manifest.json and three reference CSV files")
    args = parser.parse_args()
    if args.input.suffix.lower() == ".parquet":
        data = pd.read_parquet(args.input)
    elif args.input.suffix.lower() == ".csv":
        data = pd.read_csv(args.input, dtype={"ecosystem": "string", "package_name": "string",
                                              "version": "string", "sha256": "string"})
    else:
        parser.error("--input must end in .parquet or .csv")
    result = extract_features(data, args.references)
    if args.output.suffix.lower() == ".parquet":
        result.to_parquet(args.output, index=False)
    elif args.output.suffix.lower() == ".csv":
        result.to_csv(args.output, index=False)
    else:
        parser.error("--output must end in .parquet or .csv")
    print(f"Wrote {len(result)} rows to {args.output}; SHA-256 {sha256_file(args.output)}")


if __name__ == "__main__":
    main()
