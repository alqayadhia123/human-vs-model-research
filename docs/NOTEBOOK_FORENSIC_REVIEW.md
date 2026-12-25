# Forensic Review of Existing DAL Notebooks

**Review date:** 2026-12-25  
**Repository:** `alqayadhia123/human-vs-model-research`  
**Reviewed branch:** `audit/uploaded-assets-review`  
**Scope:** Two committed notebooks, the research-reference workbook, and the current training-data builder. This is a source review, not a claim that the notebooks were rerun in this session.

## Executive decision
- `58e446e5448c411cb6dbbf4516507912.ipynb` contains saved execution outputs, but the outputs show a seven-file fixture (3 train + 3 test + 1 sample submission), 30 rows per table, and a three-row sample submission. The recorded input path is `/home/user/fk/in`, not evidence of a complete Kaggle competition run.
- `5720140f6edd45f693d746a2c1d16a21.ipynb` has the same forensic-audit structure but its code cells have null execution counts and empty outputs in the committed version.
- Both notebooks explicitly state that they do not train a model.
- No official 38-table training run, official metric reproduction, or valid model comparison is established by these two notebooks.

## 1. What the executed notebook actually does
The saved notebook has 18 cells and records:
1. Environment and experiment ID capture.
2. Recursive CSV discovery beneath an input root.
3. Role classification (train/test/sample submission).
4. File inventory and truncated digest capture.
5. Column profiles, missingness, constant columns, and duplicate-row counts.
6. Same-schema exact-row hash overlap scan.
7. Split helper definitions (within-table stratified and leave-one-table-out).
8. A local metric simulator explicitly labeled unverified.
9. Submission schema check and a copy of the sample submission as a baseline.
10. A small JSON quality-gate summary.

Saved environment output:
- Python 3.12.14
- pandas 2.2.3
- NumPy 1.26.4
- scikit-learn 1.6.1

The notebook's saved ingestion output lists 7 CSVs, 3 train files, 3 test files, 90 train rows, 90 test rows, and 3 sample-submission rows. This is a fixture-scale smoke run, not a competition-scale benchmark.

## 2. Defects and limitations to resolve before reuse
| Area | Finding | Required correction |
|---|---|---|
| Input discovery | Recursive search plus substring role detection can classify unrelated files by path text. | Restrict to exact official archive members/directories and explicit role metadata. |
| Memory | Every CSV is read into a `data` dictionary. | Stream/archive-read table-by-table; persist profiles and release frames. |
| File hashes | Manifest stores `sha256(path)[:16]`. | Persist all 64 hex characters; verify archive and member hashes. |
| Row overlap | `hash_pandas_object` produces 64-bit fingerprints; unique hashes are intersected. | Use canonical row serialization plus full digest, preserve multiplicity, and verify candidate matches against actual values. |
| Schema | Profiles use file basenames, which can collide across train/test folders. | Key by normalized relative path, table key, and split role. |
| CV | Fold helper uses the minimum class count; zero or one minority samples cannot support stratified CV. | Emit explicit infeasible-fold records and never silently assign a single fold as valid CV. |
| Metric | The notebook labels the metric simulator unverified. It uses an inner merge and does not first assert exact prediction/truth ID-set equality. | Implement against the official evaluation specification; assert one-to-one exact coverage; test synthetic edge cases. |
| Submission | The saved baseline validates a sample submission against itself. | Validate model predictions against the official sample template, including finite values, [0,1], exact IDs/order and schema. |
| Training | No model fit or feature-engineering execution occurs. | Keep audit and training notebooks separate. |

## 3. Existing builder in the repository
`src/dal_turing/training_data/builder.py` builds two training datasets from `train/T01.csv` through `train/T38.csv` only:
- binary detection: real vs synthetic;
- generator attribution: synthetic rows only, with independent G1–G9 one-vs-rest targets.

It records provenance metadata and excludes `row_id`, `table_id`, and source metadata from the feature allowlist. Its tests use small synthetic ZIP fixtures to test the builder contract; passing those tests is not evidence that the official archive was rebuilt in the current Kaggle session.

## 4. Repository provenance warning
The current repository tree also contains `dal-tabular-turing.zip` at the repository root (10,899,426 bytes), while the README says raw competition data should not be committed. I did not delete, move, or rewrite this archive. The owner should review the repository's competition-sharing rules and intended visibility before deciding whether it belongs in source control.

## 5. Relational synthetic-forensics notebook supplied in conversation
The previously supplied feature-engineering approach is a separate research candidate. Its useful feature families are:
- marginal distributions, rank/frequency/tail/rounding features;
- categorical rarity and unseen-level indicators;
- pairwise dependence and broken/unsupported relationships;
- PCA/covariance geometry and local-neighbour density;
- fold-specific reference pools built from real training rows.

It must not be copied wholesale until the conditional-feature dimensions, sparse generator coverage, reference-pool isolation, and memory complexity are repaired and unit-tested. The proposed design is to use its feature engine with two independent modeling tracks: binary detection and nine one-vs-rest attribution heads. Missing generator coverage in a fold must be reported as non-evaluable/unlearnable, not hidden by asserting all nine classes exist.

## 6. Reference database status
The workbook `kaggle_project_research_database.xlsx` contains 12 Kaggle notebook/write-up records and 8 competition controls. It is a discovery inventory, not a reproduced-code database. The workbook itself states that notebook source cells, version history, and dependency provenance have not yet been audited. License labels surfaced in search metadata must be rechecked on the actual source before code reuse.

## 7. Reproduction status
- Notebook source inspection: completed for the two committed notebooks.
- Saved output inspection: completed for the executed 7-file fixture notebook.
- Full 38-table run: not performed in this review.
- Official metric equivalence: not established.
- Model training/benchmark comparison: not performed.
- Kaggle execution/API connection: not performed.
