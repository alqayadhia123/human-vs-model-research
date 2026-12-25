# Controlled model comparison

## Objective
Compare ExtraTrees, LightGBM and CatBoost on identical Leave-One-Table-Out (LOTO)
folds for the official DAL training tables. The runner reads only the two
training datasets emitted by `dal_turing.training_data.builder`.

## Fairness and leakage controls
- The held-out table is identical across all selected model families.
- Feature allowlists exclude row IDs, table IDs, source metadata and targets.
- Numeric imputation and categorical vocabulary are fitted only on the
  training complement for each fold.
- Each task/fold feature transform is fitted once and reused across all model
  families and all nine attribution heads.
- Detection is binary real-vs-synthetic. Per-generator detection AUC is
  evaluated by restricting held-out labels to real and that generator.
- Attribution is evaluated on synthetic rows only with nine independent
  one-vs-rest binary heads. No softmax normalization is imposed.
- Undefined AUC pairs are retained with an explicit reason; they are not
  silently converted to 0.5 or dropped from the audit trail.
- No test rows, external data, submission generation, or final model export.

## Install
```bash
pip install -e ".[dev,ml,benchmark]"
```

## Run a smoke test
```bash
python -m dal_turing.training.compare_models \
  --binary data/training/binary_detection.csv \
  --attribution data/training/generator_attribution.csv \
  --output artifacts/model_comparison_smoke \
  --models extratrees lightgbm catboost --trees 50 --max-folds 2
```

## Run all 38 folds
```bash
python -m dal_turing.training.compare_models \
  --binary data/training/binary_detection.csv \
  --attribution data/training/generator_attribution.csv \
  --features data/training/feature_columns.json \
  --output artifacts/model_comparison_full \
  --models extratrees lightgbm catboost --trees 300 --threads 2
```

The runner checkpoints after every completed table. Re-running with the same
output directory and exact configuration resumes completed folds. A changed
configuration is rejected to prevent mixing results. Use a fresh output
directory for a new seed, estimator count, feature set, or model selection.

## Outputs
- `comparison_metrics.csv`: per-table, per-generator AUC and undefined reasons.
- `comparison_predictions.csv`: held-out probabilities from each model/task.
- `comparison_timings.csv`: preprocessing and fit times per model/task.
- `comparison_folds.csv`: fold row counts, feature widths and preprocessing time.
- `comparison_report.json`: summary and explicit non-official aggregation warning.
- `checkpoint_*.csv` and `comparison_checkpoint_config.json`: resumability.

## Interpretation
The displayed equal-weight mean over defined pairs is provisional only. The
competition's official aggregation must be independently confirmed before any
number is described as the competition score. Select a candidate only after
reviewing both task AUCs, table-level variance, undefined-pair coverage,
runtime, and repeatability across seeds.
