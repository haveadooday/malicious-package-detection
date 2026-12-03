"""Summarize feature coverage by package ecosystem."""
import argparse
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


KEYS = {"ecosystem", "package_name", "version", "sha256", "archive_name", "label"}
MEANS = {
    "static_parse_failures", "static_oversize_skipped", "static_entropy_max",
    "static_entropy_mean", "static_string_entropy_max",
}
STRINGS = {"static_parse_method", "dist_format"}


def _read(path):
    return pd.read_csv(path) if str(path).lower().endswith(".csv") else pd.read_parquet(path)


def _ecosystems(*frames):
    values = set()
    for frame in frames:
        if "ecosystem" in frame:
            values.update(frame["ecosystem"].dropna().astype(str))
    return sorted(values)


def _metrics(frame, feature, ecosystem):
    if feature not in frame or "ecosystem" not in frame:
        return None
    series = frame.loc[frame["ecosystem"].astype("string") == ecosystem, feature]
    if series.empty:
        return None
    missing = series.isna().mean() * 100
    valid = series.dropna()
    if is_bool_dtype(series.dtype):
        rate = valid.astype(bool).sum() / len(series) * 100
    else:
        numeric = pd.to_numeric(valid, errors="coerce")
        rate = numeric.gt(0).sum() / len(series) * 100
    mean = pd.to_numeric(valid, errors="coerce").mean() if feature in MEANS else None
    return float(rate), float(missing), None if pd.isna(mean) else float(mean)


def _summary(current, before=None):
    ecosystems = _ecosystems(current, before if before is not None else pd.DataFrame())
    features = sorted((set(current.columns) | (set(before.columns) if before is not None else set())) - KEYS - STRINGS)
    rows = []
    for feature in features:
        if not (feature in current and (is_numeric_dtype(current[feature]) or is_bool_dtype(current[feature]))):
            continue
        row = {"feature": feature}
        for eco in ecosystems:
            now = _metrics(current, feature, eco)
            old = _metrics(before, feature, eco) if before is not None else None
            if now:
                if before is None:
                    row[f"{eco}__pct"] = now[0]
                else:
                    row[f"{eco}__after_pct"] = now[0]
                    row[f"{eco}__before_pct"] = old[0] if old else pd.NA
                    row[f"{eco}__delta_pct"] = now[0] - old[0] if old else pd.NA
                row[f"{eco}__missing_pct"] = now[1]
                if before is not None:
                    row[f"{eco}__after_missing_pct"] = now[1]
                    row[f"{eco}__before_missing_pct"] = old[1] if old else pd.NA
                    row[f"{eco}__missing_delta_pct"] = now[1] - old[1] if old else pd.NA
                if now[2] is not None:
                    if before is None:
                        row[f"{eco}__mean"] = now[2]
                    else:
                        row[f"{eco}__after_mean"] = now[2]
                        row[f"{eco}__before_mean"] = old[2] if old else pd.NA
                        row[f"{eco}__mean_delta"] = now[2] - old[2] if old and old[2] is not None else pd.NA
        rows.append(row)
    count = {"feature": "count"}
    for eco in ecosystems:
        count[f"{eco}__count"] = int((current["ecosystem"].astype("string") == eco).sum())
    rows.append(count)
    return pd.DataFrame(rows)


def _distributions(frame):
    rows = []
    if "ecosystem" not in frame:
        return pd.DataFrame(rows)
    for feature in sorted(STRINGS & set(frame.columns)):
        for eco, group in frame.groupby("ecosystem", dropna=False):
            total = len(group)
            counts = group[feature].value_counts(dropna=False)
            for value, count in counts.items():
                label = "<missing>" if pd.isna(value) else str(value)
                rows.append({"feature": f"{feature}={label}", "ecosystem": eco,
                             "count": int(count), "pct": count / total * 100})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Report non-zero feature rates by ecosystem")
    parser.add_argument("--input", required=True)
    parser.add_argument("--compare")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    current = _read(args.input)
    before = _read(args.compare) if args.compare else None
    report = _summary(current, before)
    print(report.to_string(index=False))
    distributions = _distributions(current)
    if not distributions.empty:
        print("\nString distributions")
        print(distributions.to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
