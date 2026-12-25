# Forensic Classification of Three Uploaded CSV Audit Reports

**Date:** 2026-12-25  
**Project:** `human-vs-model-research`  
**Branch:** `audit/uploaded-assets-review`  
**Scope:** Classify and cross-check the three uploaded CSV reports. These are audit summaries, not raw competition tables.

## Executive decision

**Classification: BLOCKED FORENSIC EVIDENCE — training must not proceed from this bundle.**

The reports describe a small, inconsistent dataset snapshot. They report 50 overlapping rows between a train file and a test file, a matching truncated file fingerprint across those roles, a target-like `G1` column in a test-role file, and a sample-submission schema that does not match the DAL project contract.

These findings are blockers for the reported snapshot. They do not establish that the full 38-table competition archive is contaminated; the uploaded manifest covers only two files and includes a `T00` table identifier.

## 1. Source inventory and provenance

| Uploaded source | Classified role | Rows × columns | SHA-256 |
|---|---|---:|---|
| `619b06699169404bb2cc53b422b06d8d.csv` | Cross-split overlap report | 1 × 3 | `4668ba3ea25e61214de6516cd7ef286db35ef55240f7f4e6474279d6827d1059` |
| `2268ec1c3945419bbb14fd85f165b0ea.csv` | Column-level schema/profile report | 18 × 7 | `6b6358927b13b5034fc340ce924acc3ab0eae93e7eb0e77dac94811f337ad9b1` |
| `c0c878deca884258a26675da741aa18b.csv` | File manifest and integrity summary | 2 × 9 | `6c1fa4c282fdac9cdac3fb7c60ec73142b6a676b0eb71d5d014e18458adddded` |

The original uploaded files are preserved without modification under:
`data/diagnostics/uploaded_2026-12-25/raw/`.

## 2. Classification by evidence type

### A. Cross-split contamination evidence — CRITICAL

The overlap report contains one record:

- `train/T02.csv`
- `test/T00.csv`
- `overlapping_rows = 50`

Both files are also listed in the manifest with 50 rows, 4 columns, and 1,329 bytes. Their reported digest is the same: `30df53f312620f54`.

**Interpretation:** the overlap report explicitly claims that all 50 rows overlap across train/test. The matching file size and 16-hex digest add a strong duplicate-file suspicion.

**Evidence limitation:** the manifest digest is only 16 hexadecimal characters (64 bits), not a complete SHA-256. The raw train/test files were not part of this upload, so byte-for-byte identity and the exact key used for the 50-row overlap cannot be independently re-computed from these three reports.

**Required action:** quarantine this snapshot from training; obtain the two raw CSVs; compute full SHA-256; compare raw bytes and row-level keys; determine whether overlap is caused by a duplicated file, reused IDs, or a flawed audit join.

### B. Schema and feature profile — HIGH

The profile lists 18 column records across:
- `train/T00.csv`
- `train/T01.csv`
- `train/T02.csv`
- `test/T00.csv`
- `sample_submission.csv`

Observed fields include `id`, `a`, `b`, and `G1`. The profile reports no missing values and no constant columns for the table files; the sample submission fields are constant.

Notable issues:
- `test/T00.csv` contains a column named `G1`. This is target-like under the project's G1–G9 terminology and must be quarantined until its meaning is confirmed.
- `sample_submission.csv` contains `id` and `x`, not the DAL contract columns `row_id`, `synthetic`, and `G1`–`G9`.
- The profile does not include the full set of T01–T38 tables.

**Interpretation:** this schema snapshot is not compatible with the currently documented DAL competition interface. Do not rename columns automatically; first establish which dataset/version generated these reports.

### C. Manifest and integrity — HIGH

The manifest contains only two entries:
- `train/T02.csv`: 50 rows, 4 columns, 1,329 bytes.
- `test/T00.csv`: 50 rows, 4 columns, 1,329 bytes.

Both have zero reported exact duplicate rows and zero reported missing-cell percentage. These clean per-file indicators do not negate the cross-split overlap.

The identifier `T00` is outside the competition table range T01–T38 used by this project. The bundle therefore appears to be a small fixture, a separate dataset version, or an incomplete export—not evidence of a complete official competition archive.

## 3. Severity-ranked findings

| ID | Severity | Finding | Decision |
|---|---|---|---|
| F-01 | Critical | 50 train/test overlapping rows reported | Block training |
| F-02 | High | Same 16-hex digest and byte size across train/test | Verify raw files with full SHA-256 |
| F-03 | High | `G1` appears in `test/T00.csv` | Treat as possible target leakage |
| F-04 | High | Submission fields `id,x` conflict with DAL interface | Resolve dataset/version |
| F-05 | High | Manifest has 2 entries, not the 77 CSV members expected for full archive | Do not treat as full dataset |
| F-06 | Medium | `T00` is outside T01–T38 naming | Confirm provenance |
| F-07 | Low | Reported files have zero missing cells and duplicate rows | Positive local quality indicators only |

## 4. Development added to the project

The reports have been preserved and a conservative classifier has been added:

- `src/dal_turing/diagnostics/uploaded_audit_classifier.py`
- `src/dal_turing/diagnostics/__init__.py`
- `tests/test_uploaded_audit_classifier.py`

The classifier:
1. Validates the required columns in each report.
2. Detects reported train/test overlap.
3. Flags matching cross-role size/digest fingerprints without overstating truncated-hash evidence.
4. Detects target-like columns in test-role files.
5. Checks sample-submission columns against the documented DAL contract.
6. Returns a machine-readable blocker decision and never authorizes training from these summary reports.

## 5. Reproduction

From the repository root:

```bash
python -m dal_turing.diagnostics.uploaded_audit_classifier \
  --overlap data/diagnostics/uploaded_2026-12-25/raw/row_overlap.csv \
  --profile data/diagnostics/uploaded_2026-12-25/raw/column_profile.csv \
  --manifest data/diagnostics/uploaded_2026-12-25/raw/file_manifest.csv \
  --output reports/uploaded_audit_classification.json
```

The command exits with status 2 when blockers exist. This is intentional fail-closed behavior.

## 6. Required evidence to clear the blockers

1. Supply the raw `train/T02.csv` and `test/T00.csv` files, not just their summaries.
2. Recompute complete SHA-256 digests and independently reproduce the 50-row overlap using the actual row identifier and normalized values.
3. Confirm whether `G1` is a target, an ordinary source feature, or a generator marker in this dataset version.
4. Supply the matching `sample_submission.csv` and official dataset/version reference.
5. Re-run the audit against the complete official archive (T01–T38), not this two-file manifest.

## Final gate

**Training status: BLOCKED.**  
**Raw uploaded reports: preserved.**  
**No model was trained and no existing benchmark submission was changed.**
