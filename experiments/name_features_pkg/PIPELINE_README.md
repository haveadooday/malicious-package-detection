# Frozen name feature bundle

This bundle contains the audited `name_features_self_excluded.parquet`, the
three frozen reference lists, the exact release-specific extraction script,
and a reusable script for new packages.

## Inputs and checksums

| File | SHA-256 |
|---|---|
| `name_features_self_excluded.parquet` | `f8600b75dd145729e22f5dba78e15012950659c9b2f6ad43869fb95baf269240` |
| `reference_pypi.csv` (15,000) | `58aa143bc26f9d9dabafbc48ce0e8889f0ee272b39b8cd640630ac7bd0c73dc9` |
| `reference_gem.csv` (2,999) | `51bdf6f483d871dd542f35a0734f1392472b63d6b694af85714f6a5d597cfc3a` |
| `reference_npm.csv` (5,000) | `cf11616263d9151574ff65b2eae17037d9827f00720e0f8e13bccdd9c1e61217` |

`reference_manifest.json` records source URLs, download time, raw-source hashes,
and the npm list construction method. `extraction_manifest.json` records the
original batch output hash and feature definitions.

## Apply to new packages

Use Python 3.12 with `pandas==3.0.1`, `pyarrow==26.0.1`, and
`rapidfuzz==3.14.6` for the closest match to the audit environment.

```bash
python -m pip install pandas==3.0.1 pyarrow==26.0.1 rapidfuzz==3.14.6
python compute_name_features.py --input new_packages.parquet --output new_name_features.parquet --references .
```

The input needs `ecosystem` (`pypi`, `gem`, or `npm`) and `package_name`.
`version` and `sha256` are passed through when present. A unique `sha256` is
recommended for downstream joins. CSV input and output are also supported.
The output contains only the identifiers and these seven columns:

`name_min_levenshtein`, `name_norm_levenshtein`, `name_jaccard_max`,
`name_keyboard_typo`, `name_contains_popular`, `name_length`, and
`name_digit_hyphen_ratio`.

The script checks all three reference files against `reference_manifest.json`
before calculating any features. It applies the PEP 503 normalization
`re.sub(r"[-_.]+", "-", name).lower()` and excludes every reference with the
same normalized name. It never creates `name_in_reference`.

The historical `scripts/reextract_names.py` is the exact code used to produce
the audited parquet from `release_v2`; it contains environment-specific input
paths. `compute_name_features.py` uses the same formulas with portable paths.
Its output was checked for exact equality against 170 rows sampled across the
three ecosystems, including short names.

## Interpretation limit

The npm list was selected from the release's benign `dev` data. Removing each
query's own name does not remove other benign names or related names from that
list. Treat npm similarity features as potentially carrying this residual
label association. The reference lists were frozen before this audit's
extraction, but their historical availability before earlier model evaluation
cannot be proven retroactively.
