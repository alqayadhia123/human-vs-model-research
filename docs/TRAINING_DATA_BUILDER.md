# Training Data Builder

## Purpose
Builds two separate, provenance-preserving supervised datasets from **official competition training members only**. It does not train models and never reads test rows or sample-submission scores as labels.

## Outputs
- `binary_detection.csv`: all verified training rows; target `synthetic` is 0 for `real` and 1 for any official generator label `G1..G9`.
- `generator_attribution.csv`: synthetic rows only; `target_generator` preserves the single source generator and `G1..G9` are nine independent one-vs-rest targets. Exactly one target is positive for each row; no softmax or sum-to-one assumption is applied to model scores.
- `feature_columns.json`: explicit feature allowlist. Metadata is excluded.
- `training_data_manifest.json`: archive and per-member SHA-256, counts, source locations, feature columns, and output hashes.

Both datasets retain `row_id`, `table_id`, `source_file`, `source_split`, `source_sha256`, and 1-based `source_row_number` as provenance metadata. These columns are not model features. The union of table-specific feature columns is retained with missing values where a table does not contain a column; fit all imputers/encoders inside each training fold.

## Run
```bash
python -m dal_turing.training_data.builder /path/to/dal-tabular-turing.zip --output data/training
```

For tests/fixtures only, the Python API accepts explicit `table_ids` and `expected_tables`. The CLI defaults to the official 38 training tables (T01–T38).

## Fail-closed rules
The builder blocks on missing required tables, invalid/unknown labels, null or duplicate row IDs, cross-table row-ID overlap, missing target columns, and collisions between source feature names and reserved metadata/target names. It reads only `train/Txx.csv` members. External Kaggle datasets, external pretrained models, and test data are not admitted.

## Important
A successful build is a data-preparation result, **not permission to train**. Official competition metric/rules review, full archive audit, feature-policy approval, and grouped/leave-one-table-out validation design remain separate release gates.
