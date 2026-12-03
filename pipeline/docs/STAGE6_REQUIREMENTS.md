# Stage 6 requirements (recorded 2026-11-25, before stage 6 is built)

Stage 6 is not built yet. These are conditions the user set that the build must satisfy.

## CNN regression check (user decision 2026-11-25, reproduction check 2 passed)

- Regression set: `/srv/detect/inputs/repro/tok_cnn_ref_200.parquet`
  (sha256 9e3ddbb8873e1438b478dc78931a602228b776ea58975e52683575df525a8696; 200 test benign packages, npm 80 / PyPI 80 / gem 40).
- Input: the reference `input_ids` column. Lookup tables: `/srv/detect/inputs/stage6/lut/fold{0..4}_lut.npy` only
  (sha256 in `lut_manifest.json`, confirmed in `lut_confirmed.txt`). Weights: `/srv/detect/inputs/stage6/model/fold{0..4}_best.pt`,
  loaded with `torch.load(..., weights_only=True)`.
- Tolerances (absolute difference, logit scale):
  - per fold, `logit_fold{k}` vs `ref_logit_fold{k}`: **0.005**
  - five-logit mean `s_cnn5` vs `ref_s_cnn5`: **0.002**
- If any row exceeds a tolerance, stage 6 stops (does not score) and logs ERROR.
- `ref_s_blend5` is not used until the user says so.
- Values seen on this server (torch 2.9.1+cpu, 2 threads): per-fold max 0.00131–0.00234, s_cnn5 max 0.00077.

## Other fixed inputs

- Tokenizer: bundle `/srv/detect/inputs/tokenizer_r2` (hook-first-v2.1, run with venv_feat in a limited child process).
  Reproduction check 2 (가): 162/162 exact matches of input_ids, seq_len and n_unk.
- Venv for CNN: `/opt/detect/venv_cnn` (torch 2.9.1+cpu, hash-locked, see `env/requirements-cnn.lock.txt`).

## Built 2026-11-25 (not connected to the queue)

- Code: `/srv/detect/stage6/` — `stage6.py JOBS OUT` runs `s6_feat` (venv_feat) → `s6_full` (venv_detect) → `s6_cnn` (venv_cnn).
  Config `stage6_config.json` holds only values copied from ANNEX_F §4·§5 / ANNEX_G §1.5 (machine-checked against both texts).
- Combined score = `ensemble_analysis.logit_predict` (probability). Rows with tokens use the 2-input meta-learner, rows
  whose tokenizer status is not `ok` use the 1-input meta-learner (ANNEX_F §2·§8, ANNEX_G §1.4). Alert = `score >= threshold`.
- The CNN regression check runs first on every run and stops scoring if any row exceeds a tolerance.

## Not covered by ANNEX_F / ANNEX_G (no rule chosen; reported to the owner)

1. Missing `static_parse_method` (the model's only categorical feature): the model file does not record how missing was
   encoded in training. Such rows are not scored. (0 of ~88,000 production rows so far had it missing.)
2. Tokenizer child failure (time-out, crash, memory limit): no rule. Such rows get no combined score.
3. ANNEX_F §6 DataDog-PyPI rule is about dataset provenance and does not apply to newly collected packages; not implemented.
4. No dynamic result: the extractor's own representation (`dyn_is_missing=1`, other dynamic features missing) is used,
   as in training data; ANNEX does not discuss it.

## Known mismatch: name features of the Full model (recorded 2026-11-26, owner's finding; code and config not changed)
- Source of the name features each model was trained with (owner's eval_test.py on the PC):
  - a_default_86 (Full, used in stage 6) and c_static_name_old_37: the original name features (name_features.parquet), computed by the extractor's `extract_name(package_name, popular_names)` with one popular-name list for all ecosystems (Damerau-Levenshtein on raw names). That list file is not on the server.
  - d_full_name_new_86 (Full-N) and b_static_name_37 (Static-N): re-extracted name features from the frozen name bundle (`/srv/detect/src_review/name_bundle`, per-ecosystem lists frozen 2026-11-05, PEP 503 normalisation, plain Levenshtein, self excluded).
- The server computes name features only with the frozen bundle (`stage6_config.json` "name_bundle", `s6_full.name_features`). The first-stage Static-N therefore matches its training; **the stage-6 Full model receives name features computed differently from its training.** All stage-6 scores so far (combined score, 최우선/제보 후보) were produced this way.
- Not changed for now (owner's decision). The effect is measured on the K3 sample (P/Q/R/S comparison). If the original list file is provided, the change points are listed in the K3 follow-up report; nothing is switched without the owner's approval.
