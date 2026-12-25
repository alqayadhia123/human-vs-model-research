# Dal Tabular Turing Test — Research & Reproducible Baselines

A reproducible, competition-compliant workspace for the Dal Tabular Turing Test.

## Current status
- Phase 0: repository inventory and preliminary artifact review.
- Phase 1: schema-safe validation and data audit utilities.
- Training is intentionally blocked until the complete competition archive is inspected and the 38-table layout, labels, and sample-submission schema are verified.

## Competition constraints
- Use competition files only. No external datasets or external pretrained models.
- Never hand-label test rows.
- Additional synthetic data, if used, must be generated only from competition data and documented with fixed seeds.
- Output columns must follow the official sample submission exactly: `row_id,synthetic,G1,...,G9`.
- G1–G9 scores are independent ranking scores; they do **not** need to sum to one.
- Validation must avoid row-level leakage across train/validation splits. Cross-table and leave-one-table-out evaluation are required before claiming generalization.

## Repository layout
- `src/dal_turing/audit.py`: archive inventory and CSV structural audit.
- `src/dal_turing/validation.py`: submission schema and score validation.
- `tests/`: deterministic unit tests.
- `configs/`: experiment settings.
- `reports/`: human-reviewed audit outputs (do not commit raw competition data).
- `data/`: local Kaggle input only; ignored by Git.

## Uploaded forensic audit bundle (2026-12-25)
- Preserved source summaries: `data/diagnostics/uploaded_2026-12-25/raw/`.
- Classification and severity report: `reports/uploaded_audit_classification_2026-12-25.md`.
- Reusable fail-closed classifier: `src/dal_turing/diagnostics/uploaded_audit_classifier.py`.
- This bundle reports 50 train/test overlapping rows, a target-like `G1` field in a test-role file, and a sample-submission schema mismatch. It is a two-file manifest, not the full T01–T38 competition archive.
- These diagnostic CSV summaries are a documented exception to the general rule that raw competition inputs under `data/` remain local/ignored. They are user-supplied audit outputs, not raw competition rows.
- Training remains blocked until raw files and provenance resolve the findings.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Audit an archive
```bash
python -m dal_turing.audit /path/to/dal-tabular-turing.zip --out reports/archive_audit.json
```

The audit records full SHA-256 hashes, archive member paths, CSV dimensions, columns, dtypes, missingness, duplicate rows, and candidate identifier/label columns. It does not infer that matching rows prove leakage.

## Validate a submission
```bash
python -m dal_turing.validation submission.csv sample_submission.csv
```

## Evidence policy
No model score, Kaggle submission, CI success, or reproducibility claim is made unless supported by an actual run artifact and its provenance metadata.
