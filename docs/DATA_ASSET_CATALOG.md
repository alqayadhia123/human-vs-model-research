# Data Asset Catalog

This catalog separates official competition inputs, labeled local-evaluation assets, diagnostics, and prediction candidates. Never mix their roles.

## Asset classes

| Class | Location | Purpose | Training use | Evaluation use |
|---|---|---|---|---|
| Official competition train tables | `data/raw/` or Kaggle competition input | Source features and train labels | Yes, subject to archive audit | OOF/local validation |
| Official competition test tables | Kaggle competition input | Inference features | No | Prediction only |
| Local truth labels | `data/processed/local_evaluation/` | Ground truth for a documented local evaluation subset | No test-label training | Yes, local evaluation only |
| Diagnostic fixtures/reports | `data/diagnostics/` | Parser, schema, overlap and gate tests | No | No model-quality claims |
| Submission candidates | `artifacts/submissions/candidates/` | Versioned prediction outputs | No | Candidate comparison |
| Promoted submission | `artifacts/submissions/approved/` | Explicitly approved best candidate | No | Final delivery only |

## Newly audited assets (2026-12-28)

### Local evaluation truth

- Intended repository path: `data/processed/local_evaluation/truth_train.csv`
- Manifest: `data/manifests/truth_train_2026-12-28.json`
- Rows: 94,447; tables: 37; T35 excluded.
- Labels: 92,497 real and 1,950 synthetic.
- SHA-256: `46cb15010b3a141b980593b27839cdf3850ff09d88e52dc9282a477457a741fc`.
- G7 count observed: 150; this differs from an earlier note of 200 and must be reconciled.

### Prediction candidate

- Intended repository path: `artifacts/submissions/candidates/submission_candidate_2026-12-28.csv`
- Rows: 71,118; columns: 11.
- SHA-256: `f1e298405a66b7dbeccaa78b93c1d206fdcca1fcc0c32095d5651952ecd8dfb0`.
- Structural checks passed on the uploaded file.
- Not proven to match official sample_submission row order or to outperform the current best.
- Must not replace a reference submission automatically.

## Required provenance for every new asset

Record:
1. Stable asset ID and classification.
2. Original filename and source URI/path.
3. SHA-256 of exact bytes.
4. Row/column counts and schema.
5. Label distribution, if applicable.
6. Included/excluded tables and rationale.
7. Whether the asset may be used for fitting, validation, inference, or submission.
8. Producing code commit, environment, and timestamp when known.
9. Verification status and unresolved discrepancies.

## Safety rules

- Never train on test labels or local truth labels.
- Never use `row_id` as a predictive feature.
- Keep test predictions separate from approved submissions.
- Do not assume generator scores must sum to one.
- Do not infer official metric performance from structural validation.
- Keep raw source assets immutable; create derived assets in separate paths.
