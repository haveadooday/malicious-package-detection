# Plan: give the stage-6 Full model its original name features (prepared 2026-11-26; NOT applied)

Status: nothing changed. This lists where the code and configuration would change once the original popular-name list file
(the one passed to the extractor's `extract_name(package_name, popular_names)` when a_default_86 was trained) is provided.
First-stage Static-N (b_static_name_37) stays on the frozen bundle (it matches its training).

## What the original computation needs (from the extractor source, commit 2409814)
- `src/features/name_features.py: extract_name(package_name, popular_names)` — one list for all ecosystems, rapidfuzz
  Damerau-Levenshtein, case-sensitive, no normalisation, no self exclusion; all 7 values are None if the list is empty.
- The name passed in is **parsed from the archive file name**, not the registry name: `src/features/base.py:_parse_name_version`
  strips .tar.gz/.tgz/.whl/.gem/.zip and takes the text before the last '-' (wheel: before the first '-').
  On this server the archive file names are the registry file names, e.g. a scoped npm package `@scope/css-color` is stored as
  `css-color-5.0.1.tgz` (the scope is not in the file name) and PyPI sdists keep underscores (`django_content_editor-9.0.2.tar.gz`).
  How the training corpus named its files is **unconfirmed**; if it differs, values will not match even with the right list.

## Change points (when the list file arrives and the owner approves)
1. Input file: copy the list to `/srv/detect/inputs/stage6/name_original/` (root 444) and record its sha256.
2. `stage6/stage6_config.json`: new key, e.g. `"full_name_features": {"method": "extractor_extract_name", "popular_names": <path>, "sha256": <hex>}`.
   Keep `"name_bundle"` for reference/analysis.
3. `stage6/s6_feat.py` (venv_feat, has the extractor and rapidfuzz): after static extraction, compute
   `extract_name(_parse_name_version(basename(path), dist_format)[0], popular_names)` for each job and write it as `"name_orig"` in feat.jsonl.
   Check the list sha256 first; stop (exit 3) if it differs or the list is empty. `pipeline/extract_batch.py` (shared with the first stage) is not touched.
4. `stage6/s6_full.py`: when `full_name_features` is set, take the 7 name values for the Full model from `r["name_orig"]`
   instead of `name_features(cfg["name_bundle"], …)`; stop if any is missing.
5. Regression check before switching (same idea as the CNN check): compute the original-method values for the K3 sample
   (192 archives in /srv/detect/data/repro3) and compare them with `orig__name_*` in benign_test_unseen_200_names.parquet;
   switch only if they match exactly (or the owner accepts the differences). Keep this as a start-of-run check in stage 6.
6. Not changed by the switch: CNN, combiner, thresholds, first-stage scoring, review site, `s6_watch.py` (it calls stage6.py).
7. Open decision for the owner: whether to re-score the second-stage rows already produced (stage6.sqlite `stage2`, and the
   review site's `s2_combined`/labels/tiers) with the switched Full, or to apply it only to new items.
8. Analysis scripts that compute Full scores themselves (ops/repro/score_ab.py, ops/paper/k3_report.py, k3_names_pqrs.py) would need the same switch to stay comparable.
