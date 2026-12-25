# DAL Tabular Turing — Competition Archive Audit
**Audit date:** 2026-12-25  
**Scope:** Integrity and schema audit only. No model training, tuning, or submission replacement was performed.

## Provenance
- Source archive: `dal-tabular-turing.zip`
- SHA-256: `3f86fc9c2fa218b8fd17d73939138fb7b1917a47eb7be61d8a99cd6da480e01b`
- ZIP members: 77
- CSV members: 77 (38 train + 38 test + sample submission)
- Uncompressed member bytes: 33,559,878

## Structural checks

| Check | Observed | Result |
|---|---:|---|
| Training tables | 38 (T01–T38) | Pass |
| Test tables | 38 (T01–T38) | Pass |
| Train/test table pairing | 38 exact pairs | Pass |
| Training rows | 96,993 | Pass |
| Test rows | 71,118 | Pass |
| Sample submission rows | 71,118 | Pass |
| Sample submission columns | row_id, synthetic, G1–G9 | Pass |
| Global train row_id uniqueness | True | Pass |
| Global test row_id uniqueness | True | Pass |
| Train/test row_id overlap | 0 | Pass |
| Concatenated test row order vs sample submission | Exact match | Pass |
| Per-table train feature columns/order vs paired test | Exact match | Pass |
| Missing cells | 0 | Pass |
| Exact duplicate rows | 0 | Pass |

## Feature schema

- Feature identifiers range from `f01` through `f30`.
- The number of features varies by table (10–30); there is no single universal dense schema.
- `row_id` is metadata and must not be passed to a model as a predictive feature.
- `label` is present only in training files and must not be included in the feature matrix.
- `table_id` must be retained as metadata for grouping and validation, not used as a predictive feature by default.
- Paired train/test feature columns match exactly, including order, for all 38 tables.

## Global training label distribution

| Label | Rows |
|---|---:|
| real | 94,993 |
| G1 | 250 |
| G2 | 200 |
| G3 | 250 |
| G4 | 250 |
| G5 | 200 |
| G6 | 200 |
| G7 | 200 |
| G8 | 200 |
| G9 | 250 |
| **Total** | **96,993** |

The G1–G9 labels are independent generator classes for the competition's multi-output task. Do not apply Softmax or impose a sum-to-one constraint across the nine generator outputs.

## Table-level coverage warning

- T21 contains 957 real and 50 G8 rows; no G1–G7 or G9 examples.
- T30 contains 1,682 real and 50 G8 rows; no G1–G7 or G9 examples.
- Several other tables contain only real rows. A within-table split cannot evaluate generator classes absent from that table.
- This makes leave-one-table-out evaluation a distribution-shift test, not a guarantee that every held-out table contains every class. Report class coverage for each fold and do not silently discard unsupported classes.

## Gate decision

<badge>Archive integrity passed</badge>

The inspected archive passes the structural, pairing, row-ID, submission-order, paired-schema, missing-value, and exact-duplicate checks above. This is a data-integrity pass, **not** a model-readiness or competition-metric validation.

## Training remains blocked pending
1. CI success for the ingestion and archive-audit code.
2. Review of official competition rules and the exact scoring metric.
3. A documented preprocessing policy for the heterogeneous feature schemas and data types.
4. A fixed, reproducible table-grouped validation protocol with per-fold class-coverage reporting.
5. An explicit leakage review of feature and metadata handling.

## Reproducible entry point
Run the archive audit without training:

```bash
python -m dal_turing.ingestion.archive_audit /path/to/dal-tabular-turing.zip --output reports/dal_archive_audit
```

The reusable loader returns separate train/test dictionaries keyed by T01–T38 and the sample submission. It does not concatenate `table_id` into the model feature matrix.
