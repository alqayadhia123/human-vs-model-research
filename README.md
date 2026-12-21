# DAL Tabular Turing — Forensic Workbench

A competition-compliant research workspace for tabular synthetic-row detection, generator attribution, and forensic dataset auditing.

## Implemented in this branch
- Forensic profiler: schema, missingness, constants, candidate identifiers, duplicate rows, and candidate functional dependencies.
- Detection baselines: character-trigram TF-IDF + logistic regression (COLING-inspired) and hashed row features + ExtraTrees.
- Generator attribution: independent one-vs-rest heads for G1–G9; absent classes are undefined; scores are not softmax-normalized.
- Evaluation: ROC-AUC, average precision, balanced accuracy, and Brier score with explicit single-class handling.
- PostgreSQL metadata schema: dataset/table manifests, experiments, model runs, predictions, and reviewed forensic findings. Raw rows stay in local files.
- Streamlit local workbench: upload a competition ZIP/CSV, inspect training CSVs, profile columns, and export a JSON profile. Test paths are skipped.

## Not yet implemented
The two Transformer architectures from the COLING paper, cross-table experiment orchestration, production-grade attribution calibration/unknown-generator rejection, and end-to-end official competition scoring remain planned. The current implementation is a functional baseline layer, not a completed leaderboard solution.

## Research lineage and reuse
- Kindji et al. (2025), [Cross-table Synthetic Tabular Data Detection](https://aclanthology.org/2025.genaidetect-1.5/): independent implementation of selected baseline ideas; no claim that author code was extracted.
- [SynthAudit](https://github.com/rvndye/synthaudit), Apache-2.0: methodology inspiration for reference-free structural audits. This repository's profiler is independently implemented.
- [synthetic-data-validator](https://github.com/anushamukka9/synthetic-data-validator), MIT: metric selection inspiration (distribution, correlation, privacy proxy, utility). No source files copied.
- [Credit Risk synthetic-data benchmark](https://github.com/Mervecaliskann/synthetic-data-benchmark): experiment protocol inspiration only. Its external credit-risk data and generator outputs are not imported.

## Competition data boundaries
- Training and model fitting must use only competition training files and their labels.
- Test files are inference-only; test labels must never be accessed.
- No external datasets, pretrained models, or externally generated rows are used.
- G1–G9 are independent scores; their sum is not constrained to one.
- Cross-validation must group duplicate rows and include leave-one-table-out evaluation.
- Training remains blocked until the archive audit verifies all expected tables, labels, and row IDs.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,app]"
pytest -q
streamlit run app/streamlit_app.py
```

## PostgreSQL
Apply the metadata schema to a dedicated research database:
```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f database/schema.sql
```
The schema stores metadata and prediction scores, not raw competition rows. Keep raw CSV/Parquet files under the ignored local data directory and record SHA-256 hashes.

## CLI archive audit
```bash
python -m dal_turing.audit /path/to/dal-tabular-turing.zip --out reports/archive_audit.json
```

## Current execution gate
The current branch contains code and tests, but no model training or Kaggle inference is claimed. Before enabling training, inspect the complete archive, confirm all 38 training tables and label semantics, verify sample-submission row IDs, and produce a split/leakage manifest.

## Branch
research/cross-table-detection-benchmark — intentionally not merged into main.