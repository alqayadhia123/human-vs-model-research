# Preliminary repository review — 2026-12-21

## Scope and evidence
Reviewed the GitHub repository root and fetched the text contents of five small CSV files. Inspected the saved Kaggle output-page snapshot named "DAL Tabular Turing Forensic 0865 Baseline" at the HTML/MHTML level. The ZIP archives themselves have not yet been extracted or audited in this review.

## Inventory observed
- `dal-tabular-turing.zip`: 10,899,426 bytes.
- `results.zip`: 12,212,355 bytes.
- `sample_submission (1).csv`: 6,827,372 bytes.
- Four files named `DAL Tabular Turing Forensic 0865 Baseline` and numbered copies, each 433,366 bytes.
- Five small CSV reports with opaque filenames.

## Findings
1. The small CSV reports refer to only `train/T00.csv`, `train/T01.csv`, `train/T02.csv`, and `test/T00.csv`; they do not establish coverage of all 38 competition tables.
2. `2268ec1c3945419bbb14fd85f165b0ea.csv` reports columns `id,a,b,G1` for T00–T02 and a sample schema `id,x`. This does not match the official submission schema described in the competition brief (`row_id,synthetic,G1,...,G9`). It may be a toy fixture, an intermediate artifact, or a report from another stage; provenance is unknown.
3. `62c127fb631a4169a5e7d1155b1f2eeb.csv` similarly covers only T00–T02 and lists just `id,G1` for each table.
4. `c0c878deca884258a26675da741aa18b.csv` reports the same 1,329-byte size and same truncated hash for `train/T02.csv` and `test/T00.csv`. This is a **candidate exact duplicate** requiring full-byte comparison against the source archive; it is not proof of leakage.
5. `619b06699169404bb2cc53b422b06d8d.csv` reports 50 overlapping rows between those same paths. The overlap methodology and source inputs are not present in the CSV, so this is a lead, not a confirmed leakage finding.
6. The Kaggle artifact is a saved **Output** page, not the notebook source. It exposes CatBoost output artifact names and a generated `submission.csv` entry, but the captured page does not establish the source code, score, validation design, or leaderboard result. The suffix `0865` in the title is not accepted as proof of a 0.865 score.
7. Multiple similarly named 433,366-byte saved pages may be duplicate snapshots. Their provenance and differences must be checked before treating them as independent experiments.

## Critical public-repository hygiene
The repository is currently public and contains `dal-tabular-turing.zip` plus `results.zip`. The competition rules supplied in the project brief prohibit external data, but do not by themselves clarify redistribution rights for the competition archive. To reduce accidental redistribution and preserve a clean research repository, keep competition input archives and row-level predictions out of the public Git history. The new `.gitignore` protects future untracked files only; it does not remove already committed files or erase their history.

## Phase-1 implementation
Added:
- package metadata and project README;
- archive structural audit with full SHA-256 and explicit role classification;
- strict submission validator using exact official column order, row ID integrity, finite [0,1] scores;
- tests for the validator and archive audit;
- initial pytest GitHub Actions workflow;
- experiment config that keeps training disabled pending data audit.

## Not yet verified
- ZIP member list and complete CSV schemas;
- whether the archive has exactly 38 train and 38 test tables;
- the exact training label representation and generator coverage;
- full-byte duplicate/overlap checks;
- model source code and true baseline score;
- pytest result and CI completion.

## Next gate
Attach `dal-tabular-turing.zip` in the chat (or provide an accessible extracted archive) and the actual Kaggle notebook source export (`.ipynb`). Then run the full audit, reconcile the reports against the archive, and only after that implement leakage-safe cross-table baselines.
