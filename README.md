# DAL Tabular Turing — Forensic Workbench

A competition-compliant research workspace for synthetic-row detection, generator attribution, and forensic dataset auditing.

## Implemented components
- Forensic profiler: schema, missingness, constants, candidate identifiers, duplicate rows, and candidate functional dependencies.
- Binary detection: character-trigram TF-IDF + logistic regression and hashed row features + ExtraTrees.
- Optional deep detection: character-token Transformer and typed-column Transformer (PyTorch extra).
- Generator attribution: independent one-vs-rest heads for G1–G9; absent classes are undefined; scores are not softmax-normalized.
- Evaluation: ROC-AUC, average precision, balanced accuracy, and Brier score with explicit single-class handling.
- PostgreSQL metadata schema: dataset/table manifests, experiments, model runs, predictions, and reviewed forensic findings. Raw rows stay in local files.
- Streamlit local workbench: upload a competition ZIP/CSV, inspect training CSVs, profile columns, and export a JSON profile. Test paths are skipped.

## Model boundaries
The Transformer implementations are independent baseline implementations, not the authors' original code. The typed-column Transformer currently requires the same fitted column names/order at inference; it is not yet a fully table-agnostic cross-table model. Cross-table experiment orchestration, calibrated unknown-generator rejection, and official competition scoring remain planned. No leaderboard performance is claimed.

## Research lineage and reuse
- Kindji et al. (2025), [Cross-table Synthetic Tabular Data Detection](https://aclanthology.org/2025.genaidetect-1.5/): selected baseline ideas independently implemented; no claim that author code was extracted.
- [SynthAudit](https://github.com/rvndye/synthaudit), Apache-2.0: methodology inspiration for reference-free structural audits. The profiler here is independently implemented.
- [synthetic-data-validator](https://github.com/anushamukka9/synthetic-data-validator), MIT: metric selection inspiration. No source files copied.
- [Credit Risk synthetic-data benchmark](https://github.com/Mervecaliskann/synthetic-data-benchmark): experiment protocol inspiration only. Its external credit-risk data and generator outputs are not imported.

## Competition data boundaries
- Fit models only on labeled competition training rows.
- Test files are inference-only; test labels must never be accessed.
- No external datasets, pretrained models, or externally generated rows.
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

Install the optional PyTorch models separately:
```bash
pip install -e ".[deep]"
```

## PostgreSQL
```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f database/schema.sql
```
The schema stores metadata and prediction scores, not raw competition rows. Keep raw CSV/Parquet files in local data storage and record SHA-256 hashes.

## Archive audit
```bash
python -m dal_turing.audit /path/to/dal-tabular-turing.zip --out reports/archive_audit.json
```

## Current execution gate
Code and tests have been added, but training and Kaggle inference have not been run or claimed. Before enabling training, inspect the complete archive, confirm all 38 training tables and label semantics, verify sample-submission row IDs, and produce a split/leakage manifest.

## Working branch
research/cross-table-detection-benchmark — not merged into main.