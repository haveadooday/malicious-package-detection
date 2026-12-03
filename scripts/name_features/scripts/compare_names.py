import hashlib
import json
import re
import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"C:\Users\USER\Downloads\release_v2 (2)")
OUT = ROOT / "outputs" / "name_audit"
COLS = ["name_min_levenshtein", "name_norm_levenshtein", "name_jaccard_max",
        "name_keyboard_typo", "name_contains_popular", "name_length", "name_digit_hyphen_ratio"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


folds = pd.read_parquet(SRC / "fold_assignment.parquet", columns=["sha256", "split", "fold", "group_id", "component_id"])
old = pd.read_parquet(SRC / "name_features.parquet")
new = pd.read_parquet(OUT / "name_features_self_excluded.parquet")
benign = pd.read_parquet(SRC / "final_benign.parquet", columns=["sha256", "label", "group_id"]).drop(columns="group_id")
malicious = pd.read_parquet(SRC / "final_malicious_all.parquet", columns=["sha256", "label", "group_id"]).drop(columns="group_id")
labels = pd.concat([benign, malicious], ignore_index=True)
labels = labels[labels.sha256.isin(folds.sha256)]
assert labels.sha256.is_unique and len(labels) == 146235
old = old[old.sha256.isin(folds.sha256)]
assert old.sha256.is_unique
assert new.sha256.is_unique and len(new) == 146235
assert "group_id" not in old and "group_id" not in new

dev = folds.loc[folds.split == "dev", ["sha256", "fold"]]
comparison = (dev.merge(labels, on="sha256", validate="one_to_one")
              .merge(old, on="sha256", validate="one_to_one")
              .merge(new, on="sha256", validate="one_to_one", suffixes=("_old", "_new")))
assert len(comparison) == len(dev) == 117241
assert comparison.sha256.is_unique
assert set(comparison.label) == {0, 1}

changes = {}
for column in COLS:
    a, b = comparison[column + "_old"], comparison[column + "_new"]
    if pd.api.types.is_bool_dtype(a):
        different = a != b
    else:
        different = ~((a - b).abs() <= 1e-12)
    changes[column] = int(different.sum())
    comparison[column + "_changed"] = different
comparison["any_changed"] = comparison[[c + "_changed" for c in COLS]].any(axis=1)
changed_rows = int(comparison.any_changed.sum())
reference_sets = {}
for eco in ("pypi", "gem", "npm"):
    with (OUT / f"reference_{eco}.csv").open(encoding="utf-8", newline="") as stream:
        reference_sets[eco] = {row["normalized_name"] for row in csv.DictReader(stream)}
new_membership = comparison.apply(
    lambda row: re.sub(r"[-_.]+", "-", row.package_name_old).lower() in reference_sets[row.ecosystem_old],
    axis=1)
membership_changed = comparison.name_in_reference != new_membership

distribution = []
for label, part in comparison.groupby("label"):
    for feature in ("name_min_levenshtein", "name_jaccard_max"):
        for version in ("old", "new"):
            values = part[feature + "_" + version]
            distribution.append({"label": int(label), "feature": feature, "version": version,
                                 "n": len(values), "min": float(values.min()),
                                 "p10": float(values.quantile(.1)), "p25": float(values.quantile(.25)),
                                 "median": float(values.median()), "p75": float(values.quantile(.75)),
                                 "p90": float(values.quantile(.9)), "max": float(values.max()),
                                 "mean": float(values.mean())})

eco_changes = []
for (eco, label), part in comparison.groupby(["ecosystem_old", "label"]):
    eco_changes.append({"ecosystem": eco, "label": int(label), "n": len(part),
                        "any_changed": int(part.any_changed.sum()),
                        "lev_changed": int(part.name_min_levenshtein_changed.sum()),
                        "jaccard_changed": int(part.name_jaccard_max_changed.sum()),
                        "old_min0": int((part.name_min_levenshtein_old == 0).sum()),
                        "new_min0": int((part.name_min_levenshtein_new == 0).sum()),
                        "old_reference_flag": int(part.name_in_reference.sum())})

summary = {
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "comparison_scope": "release_v2 dev only; test not included",
    "dev_rows": len(comparison), "all_retained_rows": len(new),
    "changed_rows_any_of_seven": changed_rows,
    "changed_rows_by_feature": changes,
    "old_min_distance_zero_dev": int((comparison.name_min_levenshtein_old == 0).sum()),
    "old_reference_flag_true_dev": int(comparison.name_in_reference.sum()),
    "old_reference_flag_true_and_min_zero_dev": int(((comparison.name_in_reference) & (comparison.name_min_levenshtein_old == 0)).sum()),
    "old_vs_new_reference_membership_changed_dev": int(membership_changed.sum()),
    "changed_rows_with_reference_membership_changed": int((comparison.any_changed & membership_changed).sum()),
    "changed_rows_with_reference_membership_unchanged": int((comparison.any_changed & ~membership_changed).sum()),
    "new_min_distance_zero_dev": int((comparison.name_min_levenshtein_new == 0).sum()),
    "distribution": distribution,
    "by_ecosystem_label": eco_changes,
    "attribution": "Changed comparisons cannot be uniquely attributed to self exclusion because the original reference lists and extraction code are absent; this audit uses newly frozen reference snapshots and an explicit implementation. Reference-independent length and ratio preserve observed legacy ecosystem-specific formulas.",
    "historical_conclusion": "No zero Levenshtein distance is observed even among old rows flagged as in reference; thus no evidence of self-comparison in stored values. Without original lists/code this does not prove the historical implementation.",
}
(OUT / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
pd.DataFrame(distribution).to_csv(OUT / "label_distributions.csv", index=False)
pd.DataFrame(eco_changes).to_csv(OUT / "ecosystem_label_changes.csv", index=False)
print(json.dumps({k: v for k, v in summary.items() if k not in ("distribution", "by_ecosystem_label")}, ensure_ascii=False, indent=2))
