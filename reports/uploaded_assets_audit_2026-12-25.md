# Uploaded Assets Audit — 2026-12-25

## Scope and provenance

- Repository: `alqayadhia123/human-vs-model-research`
- Reviewed upload commit: `ceb2d0f59a05aa249d1d3f3a8efa72e673881b2a`
- Upload commit is on `main`.
- Review branch: `audit/uploaded-assets-review` (created from the uploaded `main` state).
- The connected GitHub identity has repository-level `admin` permission.
- This review is read-only with respect to the uploaded source assets. No uploaded file was overwritten or deleted.
- The uploaded commit contains 14 files: 2 notebooks and 12 CSV files.

## Classification

| Asset | Observed content | Project role | Decision |
|---|---|---|---|
| `5720140f6edd45f693d746a2c1d16a21.ipynb` | 18 cells, 9 code cells, no execution outputs; governance, ingestion, schema/integrity, row-overlap, split helpers, unverified local metric, submission validation | Clean source draft for Phase 0–1 audit | Keep as canonical source after fixes and move to a descriptive path |
| `58e446e5448c411cb6dbbf4516507912.ipynb` | Same 18-cell workflow with 9 executed cells and saved outputs | Execution evidence / smoke-test record | Archive separately; outputs are from a tiny local fixture, not the full competition dataset |
| `0fd69d5c23b74bae899711944def029e.csv` | Manifest: 7 CSV inputs; 3 train, 3 test, 1 sample submission; 30 rows per train/test file | Smoke-test manifest | Keep as fixture evidence, not as the competition manifest |
| `1f081a31baac4f0e91d11e5bd5eac4ae.csv` | Column profile for the same 7-file fixture; 23 column records | Smoke-test schema report | Keep as fixture evidence |
| `80414e6de369461883c038c710d449c5.csv`, `d18e6038828d4096b178bd0e60ef5f09.csv` | Two identical 3-row, 11-column sample-submission-shaped files; all scores are 0.5 | Toy submission templates | Keep only one canonical fixture copy; never treat as a scored prediction |
| `ac162926a5bb433ca3eb5ac40bd1bb74.csv`, `2832cd2ae8764300992539f2071ed853.csv`, `07b54c9bbb484a1ba158ff893c3b310f.csv` | Three numeric training fixtures, each 30 rows and columns `row_id,a` | Toy training inputs | Keep under test fixtures only |
| `d4d07a10fc454f6fa3b18b3fd9283089.csv`, `1046cb1d809a4049835cdb8d2709a172.csv`, `7eb2681e363748f2970038e20abd1fc8.csv` | Three numeric test fixtures, each 30 rows and columns `row_id,a` | Toy inference inputs | Keep under test fixtures only |
| `2337fd2beef44d93b7b39a06b471c117.csv`, `40a4f0de811e4a12a8a967595e00ecf0.csv` | Empty files (zero rows and no header) | No valid data role established | Exclude from ingestion; retain only in upload provenance/archive until owner confirms they are accidental |

## What the executed notebook actually tested

The executed notebook records:
- 7 CSV files total: 3 train files, 3 test files, and 1 sample-submission file.
- 90 training rows and 90 test rows in total.
- 30 rows per toy train/test table.
- One feature column (`a`) plus `row_id` in each toy data table.
- No exact row-hash overlaps among the compared same-schema files.
- 10 constant columns in the sample submission template.
- The sample submission was validated against itself and copied as a baseline with 0.5 values.

These outputs are useful as a smoke test of the notebook plumbing only. They do **not** establish that the 38-table competition archive was loaded, that the official dataset passed integrity checks, or that any model or submission achieved a competition score.

## Technical findings requiring correction

### P0 — Must fix before using this notebook on competition data

1. **Input discovery is too broad.** `INPUT_ROOT.rglob("*.csv")` loads every CSV below the input root. In Kaggle this can include unrelated attached datasets or helper CSVs. Restrict ingestion to the known competition dataset root and explicitly identify train, test, and sample-submission paths.
2. **Role detection is path-substring based.** `role_of()` searches for the words `train` and `test` anywhere in a path. Use validated path components and reject ambiguous/unknown paths.
3. **No 38-table completeness gate.** The notebook does not assert the expected table inventory, train/test pairing, or the expected sample-submission row IDs against the official files.
4. **The current split helper is not cross-table validation.** `within_table_stratified()` creates row-level folds within each table; it can place rows from the same table in train and validation. The imported `GroupKFold` is unused. Use explicit Leave-One-Table-Out evaluation for cross-table generalization, and separate it from within-table stratified validation.
5. **The metric simulator is explicitly unverified.** `local_score()` must not be treated as the official metric until its aggregation, handling of absent generators, and positive/negative populations are checked against the current competition Evaluation specification and a trusted reference implementation.
6. **Submission validation is incomplete.** It checks columns, length, unique IDs, ID set equality, and finite values, but not probability bounds, exact row ordering, or an independently supplied prediction file. The executed run validates the sample submission against itself, which is only a schema smoke test.
7. **The quality gate reports but does not enforce.** It writes counts but does not fail when required files, labels, ID constraints, or schema conditions are absent. Make the gate return explicit pass/fail blockers and prevent downstream training when blockers remain.

### P1 — Correctness and reproducibility improvements

8. The row-overlap audit compares only files with exactly equal ordered column tuples. Canonicalize compatible column sets before comparing, and report incompatible schemas separately.
9. The row-hash check uses 64-bit pandas hashes after converting values to strings. Document the collision limitation and verify candidate matches against canonical row values before calling them exact duplicates.
10. The duplicate audit checks whole-row duplicates but does not separately validate `row_id` uniqueness within every table and train/test ID disjointness.
11. The split helper's per-table minimum-class logic can assign a single fold or leave fold values at -1 for tables with insufficient class support. Validate class counts per table and emit an explicit unsupported-table report instead of silently mixing these cases.
12. Notebook output includes environment-specific local paths (for example `/home/user/fk/in`). Keep portable paths in source and treat saved output paths as historical execution evidence.
13. The two notebooks have hashed filenames and unclear canonical status. Rename the clean notebook as the source of truth and store the executed copy under an archive/evidence path with the fixture provenance.

## Recommended repository layout

```text
notebooks/
  01_dataset_audit.ipynb
  archive/
    01_dataset_audit_toy_smoke_test.ipynb
tests/
  fixtures/
    dal_toy_smoke/
      manifest.csv
      columns.csv
      train/
      test/
      sample_submission.csv
reports/
  uploaded_assets_audit_2026-12-25.md
```

The toy fixture must be explicitly labelled as synthetic test data and must never be mixed with competition training data.

## Approval and change boundary

The repository permission check returned `admin` for the connected GitHub identity. A separate review branch was created from the current uploaded `main` commit. No changes have been made to `main`, no merge or deployment was performed, and no uploaded source file has been deleted or overwritten.

Recommended next patch on `audit/uploaded-assets-review`:
1. Move/rename the two notebooks and toy CSVs into the layout above.
2. Keep the clean notebook as canonical; preserve the executed notebook as smoke-test evidence.
3. Add a tested Python ingestion module and tests for role detection, expected table inventory, ID uniqueness, and split semantics.
4. Correct the submission validator and disable training until the data quality gate passes.
