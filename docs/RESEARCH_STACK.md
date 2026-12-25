# Research Software, Platforms, and Reference Sources

## Verified from the committed notebook output
| Component | Recorded version | Role |
|---|---:|---|
| Python | 3.12.14 | Notebook runtime |
| pandas | 2.2.3 | CSV ingestion and profiling |
| NumPy | 1.26.4 | Numeric operations and row-hash arrays |
| scikit-learn | 1.6.1 | StratifiedKFold and ROC-AUC helper |

The notebook kernel metadata says Python 3. The saved output path is `/home/user/fk/in`; therefore the saved run is not proof of execution in Kaggle. The current `pyproject.toml` declares NumPy and pandas, plus pytest/ruff as development extras; it does not currently pin scikit-learn or LightGBM/CatBoost.

## Platforms in the existing workflow
- **Kaggle Notebooks:** intended execution environment for the official competition files and experiments. Competition input should be attached through the competition dataset, not copied from unrelated local directories.
- **GitHub:** source control, reviewable branches, versioned configurations, and reproducible artifacts. Current CI uses GitHub Actions with Python 3.11 and runs `pip install -e ".[dev]"` followed by `pytest -q`.
- **Python environment:** use a lock file or exact environment manifest for reproducible runs; record Python, pandas, NumPy, scikit-learn, LightGBM/CatBoost versions, CUDA/runtime details where applicable.
- **PostgreSQL:** selected as the intended research metadata database because `configs/experiment.yaml` already specifies PostgreSQL and `DAL_DATABASE_URL`. It remains disabled and unprovisioned.
- **LightGBM / CatBoost / ExtraTrees:** candidate modeling libraries from the supplied research notebooks and project plan; they are not verified as installed or executed in the forensic notebook reviewed here.

## Research references discovered in the existing workbook
These links are methodology references only. Their source code, current license, version history, and dataset licenses are not yet independently verified. Do not import their datasets into DAL training.

| ID | Reference | Intended methodological use |
|---|---|---|
| KG001 | [Synthetic Data — Real vs Synthetic ML Experiment](https://www.kaggle.com/code/shadab80k/synthetic-data-real-vs-synthetic-ml-experiment) | Binary real-vs-synthetic detector design |
| KG002 | [Synthetic vs Original: Is the Data Lying?](https://www.kaggle.com/code/ozermehmet/synthetic-vs-original-is-the-data-lying) | Statistical comparison of synthetic and original data |
| KG003 | [Adversarial validation — detecting data drift](https://www.kaggle.com/code/nnjjpp/adversarial-validation-detecting-data-drift) | Distribution-shift diagnostics |
| KG004 | [Concept Drift-Adversarial Validation-SafeML](https://www.kaggle.com/code/kooaslansefat/concept-drift-adversarial-validation-safeml) | Drift workflow |
| KG005 | [CatBoost Pipeline + Nested CV + Optuna](https://www.kaggle.com/code/raphael2711/catboost-pipeline-nested-crossvalidation-optuna) | Model selection ideas; outer split must remain table-grouped |
| KG006 | [EDA + Adversarial Validation and Simple XGBoost](https://www.kaggle.com/code/shashwatraman/eda-adversarial-validation-and-simple-xgboost) | EDA and drift diagnostics |
| KG007 | [Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/code/lukasavicus/synthetic-financial-datasets-for-fraud-detection) | Synthetic-data analysis patterns only |
| KG008 | [GANs and Generative AI for Tabular Data](https://www.kaggle.com/code/abbas829/gans-and-generative-ai-for-tabular-data/notebook) | CTGAN/TVAE/CopulaGAN concepts, not a detector benchmark |
| KG009 | [Adversarial validation](https://www.kaggle.com/code/aryankaisth/adversarial-validation) | Secondary drift baseline |
| KG010 | [Correct time-aware cross-validation scheme](https://www.kaggle.com/code/kashnitsky/correct-time-aware-cross-validation-scheme) | Split-discipline concepts; time split is not a substitute for LOTO |
| KG011 | [10th place solution — tabular credit-card fraud](https://www.kaggle.com/competitions/playground-series-s3e4/writeups/melkozerov-leonid-10th-place-solution) | Imbalance and tuning ideas; do not reuse external data |
| KG012 | [Play S3E4 — Adversarial Validation](https://www.kaggle.com/code/craigmthomas/play-s3e4-adversarial-validation) | Secondary train/test shift diagnostic |

## Academic and technical references already present in project configuration
- [Cross-table detection (COLING 2025)](https://aclanthology.org/2025.genaidetect-1.5/) — cross-table generalization methodology.
- [XAI synthetic-data detection repository](https://github.com/bips-hb/XAI_syn_data_detection) — explainability ideas.
- [TPS9 Kaggle reference implementation](https://github.com/MelanieBierbaum/TPS9-Kaggle) — distribution-shift/ablation methodology.
- [Synthetic data tooling overview (Kaggle discussion)](https://www.kaggle.com/general/380147) — generator/fidelity concepts.

Each reference must be assigned a version/commit, source hash, exact dependency list, license verification, and a reuse decision before code is copied. External rows remain excluded from competition training.

## Recommended research pipeline
1. Official archive audit and immutable SHA-256 manifest.
2. Train-only label extraction and provenance-preserving builder.
3. Per-table schema profiling and feature-eligibility allowlist.
4. Relational feature extraction using fold-isolated real reference pools.
5. Binary detection model.
6. Nine independent one-vs-rest generator models.
7. Fixed LOTO and within-table validation folds; class-coverage report per fold.
8. Official metric implementation and adversarial/ablation diagnostics.
9. Submission validation against the official sample template.
10. Store metadata, metrics, hashes, and artifacts in PostgreSQL; keep raw rows outside the database.
