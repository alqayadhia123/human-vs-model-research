# Uploaded truth and submission audit — 2026-12-28

## Scope

Audited the three user-provided files:
- `truth_train_manifest.json`
- `truth_train (1).csv`
- `submission.csv`

This is a structural and provenance audit. It is not a model-quality evaluation and does not establish the official competition score.

## Truth data

- Shape: 94,447 rows × 4 columns.
- Columns: `row_id, table, synthetic, generator`.
- Tables: 37; T35 is absent.
- `synthetic=0`: 92,497 rows.
- `synthetic=1`: 1,950 rows.
- Null cells: 0.
- Duplicate row_id: 0.
- SHA-256: `46cb15010b3a141b980593b27839cdf3850ff09d88e52dc9282a477457a741fc`.
- The SHA-256 exactly matches the uploaded manifest.

### Generator counts observed in the CSV

| Label | Rows |
|---|---:|
| real | 92,497 |
| G1 | 250 |
| G2 | 200 |
| G3 | 250 |
| G4 | 250 |
| G5 | 200 |
| G6 | 200 |
| G7 | 150 |
| G8 | 200 |
| G9 | 250 |
| **Synthetic total** | **1,950** |

**Discrepancy:** historical project notes stated G7=200. The uploaded CSV contains G7=150. The uploaded file and its matching SHA-256 are the current evidence; do not rewrite labels to fit the earlier note. Reconcile against the original Kaggle source before treating the difference as resolved.

## Submission candidate

- Shape: 71,118 rows × 11 columns.
- Column order: `row_id, synthetic, G1, G2, G3, G4, G5, G6, G7, G8, G9`.
- Null cells: 0.
- Duplicate row_id: 0.
- All numeric values are finite and in [0,1].
- SHA-256: `f1e298405a66b7dbeccaa78b93c1d206fdcca1fcc0c32095d5651952ecd8dfb0`.
- Mean synthetic score: approximately 0.01998241.
- Synthetic score standard deviation: approximately 0.03863029.
- All G1–G9 scores vary; their row-wise sums are approximately 1.

The competition contract does not require G1–G9 to sum to 1. This candidate happens to be normalized; that is not a validation requirement.

The truth file and submission file have zero overlapping row_id values. This is consistent with a training/local-truth versus test-prediction split, but does not independently prove that the submission row IDs match the official sample_submission order.

## Classification and recommended use

| Asset | Classification | Permitted project use |
|---|---|---|
| truth_train.csv | Labeled local-evaluation truth | Local evaluation and table-aware diagnostics; never use as test labels |
| truth_train manifest | Provenance record | Reproducibility and integrity verification |
| submission.csv | Unverified prediction candidate | Candidate comparison and structural validation only; not canonical/best submission |

## Blocking checks before model evaluation or promotion

1. Compare candidate row IDs and order against the official `sample_submission.csv`.
2. Confirm the truth file is the authorized local evaluation split and document how it was generated.
3. Resolve the G7 count discrepancy against the original source.
4. Recompute per-table/per-generator metrics using the official metric implementation or a verified equivalent.
5. Preserve this file as a candidate; do not overwrite the best-known submission.
6. Do not submit to Kaggle or promote to main without explicit approval.

## Reproducibility

All file hashes in this report were computed from the user-uploaded files in this conversation. The truth manifest hash match was independently checked. No model was trained and no Kaggle submission was sent as part of this audit.
