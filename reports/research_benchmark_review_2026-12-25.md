# Research benchmark review and training-data design
## DAL Tabular Turing / Human-vs-Model Research
**Review date:** 2026-12-25  
**Language:** English sources reviewed; Arabic-language coverage assessed separately.  
**Status:** Research design only. No external dataset is admitted into competition training.

## 1. Executive decision

Use the 38 official competition training tables as the only supervised source for the competition track. The repository's existing experiment contract sets `competition_compliance.external_datasets_allowed: false`; external Kaggle projects and papers are therefore methodological references, not training rows. Do not relax this gate unless the organizer's current written rules explicitly permit external data and the project owner approves the change.

The official sample-submission contract is `row_id,synthetic,G1,...,G9`. Keep `row_id` as metadata, not a predictive feature. Treat G1-G9 as independently evaluated scores unless the official metric specification proves otherwise; do not force them to sum to one.

## 2. Reference-project classification

| Reference | Language / origin | Relevant contribution | Permitted project use | Limitation |
|---|---|---|---|---|
| [DAL Tabular Turing Test](https://www.kaggle.com/competitions/dal-tabular-turing) | Kaggle, organizer benchmark | Primary task definition and official competition data | Sole source for competition training/evaluation | Official rules and metric must be checked in the competition Rules/Evaluation tabs at execution time |
| [Synthetic Data — Real vs Synthetic ML Experiment](https://www.kaggle.com/code/shadab80k/synthetic-data-real-vs-synthetic-ml-experiment) | English, Kaggle notebook | Real-vs-synthetic binary experiment on Adult Census Income | Methodological baseline and notebook-structure review | Not the DAL data; not imported into competition training |
| [TPS September 2021 CTGAN study](https://github.com/MelanieBierbaum/TPS9-Kaggle) | English, GitHub/Kaggle competition | Train/test distribution comparison, transformation ablations, LightGBM and Optuna | Reuse experimental design ideas: adversarial validation, controlled preprocessing ablations | Different task and data-generating process |
| [Synthcity tutorial](https://www.kaggle.com/general/380147) | English, Kaggle discussion/tutorial | Synthetic tabular generation and benchmarking concepts | Reference for generator families and fidelity/utility/privacy evaluation | Does not establish DAL labels or official scoring |
| [XAI synthetic tabular data detection](https://github.com/bips-hb/XAI_syn_data_detection) | English, research code | Real/synthetic comparisons, multiple generators, explainability; includes Kaggle-origin tables | Feature-diagnostic and explainability methodology | Research data are external; do not merge them into competition training |
| [Cross-table Synthetic Tabular Data Detection, GenAIDetect 2025](https://aclanthology.org/2025.genaidetect-1.5/) | English, peer-reviewed workshop proceedings | Table-agnostic detection; trigram LR, text transformer, table transformer; cross-generator and cross-table shift | Core methodological reference for unseen-table validation | Preliminary results; not a replacement for the DAL evaluation protocol |
| [Robust Detection under Schema Variability, AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/39422/43383) | English, research paper | Domain/schema variability and adversarially robust cross-table detection | Advanced validation and representation-learning reference | Requires careful reproduction and compute review before any implementation |
| [ALHD Arabic LLM-Generated Text Detection](https://zenodo.org/records/22829905) | Arabic, multilingual/Arabic NLP | Arabic human-vs-LLM text detection, dialect and genre coverage | Arabic-language documentation, reporting vocabulary, and a separate future text-domain research track | Text is not tabular data; cannot be treated as a comparable training dataset for this competition |

## 3. Arabic-language evidence and gap

The search located Arabic-language human-vs-model research for generated **text** (ALHD), but did not establish an Arabic Kaggle project or Arabic tabular benchmark that directly matches real-versus-synthetic **tabular row** detection with generator attribution. This is a scoped search finding, not proof that no such work exists.

Accordingly:
- Keep the core DAL dataset and labels unchanged.
- Write reports, data dictionaries, audit findings, and model cards bilingually (Arabic/English).
- Do not translate categorical values or alter feature values as a preprocessing step.
- If a separate Arabic tabular research extension is later approved, curate a new domain-specific benchmark with provenance, license, consent/privacy review where applicable, and a separate experiment namespace. Do not mix it into the competition leaderboard track.

## 4. Training-data architecture

### 4.1 Immutable source layer
- Preserve the original competition archive byte-for-byte.
- Record full SHA-256, file size, archive member path, row count, column order, dtypes, and source role.
- Do not commit raw competition rows to Git unless competition terms explicitly permit it.
- Treat uploaded diagnostic summaries as forensic evidence only, not as competition training data.

### 4.2 Canonical metadata-preserving layer
Each row must carry:
- `row_id` (identifier; excluded from model features),
- `table_id` (grouping metadata; excluded from model features by default),
- `source_file`, `source_split`, `source_sha256`,
- original feature names and types,
- verified target labels from train files only.

Do not force all heterogeneous tables into a lossy global schema. Preserve each table's native columns and add an explicit feature-view mapping.

### 4.3 Separate learning problems
1. **Binary detection:** real vs synthetic, using only verified train labels.
2. **Generator attribution:** G1-G9, trained only on rows with verified synthetic-generator labels. Use one-vs-rest or another method consistent with the official metric; do not infer a mutually exclusive softmax target without proof.
3. **Unknown/unsupported generator:** preserve a no-evidence/low-confidence state rather than inventing a class label.

### 4.4 Feature families
- Numeric: robust quantiles, rank/ECDF, skewness, tail ratios, rounding/precision, boundary mass, local density.
- Categorical: cardinality, entropy, rare-level mass, unseen-level rate, category co-occurrence.
- Relational: pairwise dependence, mutual information, conditional distributions, deterministic constraints.
- Structural: missingness signatures, constant columns, duplicate/near-duplicate evidence, schema/type signatures.
- Table-level: row/column counts, type composition, feature cardinality profile, schema fingerprint.

Fit every transform on the training fold only. Never use validation/test labels or fit statistics from held-out tables.

## 5. Validation design

Use a hierarchy rather than a single random split:
1. Within-table stratified split as a diagnostic baseline.
2. Grouped split by source file to prevent row-family leakage.
3. Leave-One-Table-Out (LOTO) as the primary generalization test.
4. Cross-generator holdout where generator identities and official labels support it.
5. Stress tests for schema changes, missing columns, high cardinality, imbalance, and low-sample tables.

Report per-table and per-generator metrics, confidence intervals, calibration, and failure cases. Do not report a single pooled score without table-level dispersion.

## 6. Model ladder

Start only after the data gates and official metric are verified:
- Baseline A: majority/constant and simple regularized logistic regression.
- Baseline B: ExtraTrees / RandomForest with explicit feature views.
- Baseline C: CatBoost and LightGBM, with table-aware validation.
- Research track: character n-gram row serialization and table-aware transformer baselines inspired by the cross-table literature.
- Explainability: permutation importance and SHAP-style diagnostics, interpreted per table and not as causal evidence.

Model selection must be based on the official competition metric or a documented faithful reproduction, not a convenient substitute.

## 7. Mandatory release gates

Training remains disabled until all are true:
- Complete archive inventory matches the official 38 train / 38 test layout.
- Raw-file provenance and full hashes are recorded.
- Every train table's target semantics are confirmed.
- Test files contain no prohibited labels or target leakage.
- Row IDs and duplicate/overlap audits pass or are formally resolved.
- Official metric and scoring aggregation are transcribed from the organizer's current rules.
- License/competition-rule review confirms allowed inputs.
- LOTO and grouped validation code passes tests.
- A human reviews the data dictionary and the first audit report.

No merge to `main`, no submission replacement, and no public release are authorized by this design document.

## 8. Reproducibility record

Every experiment should persist:
- git commit SHA and config SHA-256,
- input file hashes and row counts,
- package/runtime versions,
- random seeds,
- exact feature allowlist and excluded metadata,
- split manifest and table holdouts,
- model parameters,
- per-table/per-generator metrics,
- prediction file hash and submission validator output.

## 9. Sources

- DAL competition: https://www.kaggle.com/competitions/dal-tabular-turing
- Kaggle real-vs-synthetic notebook: https://www.kaggle.com/code/shadab80k/synthetic-data-real-vs-synthetic-ml-experiment
- TPS9 CTGAN study: https://github.com/MelanieBierbaum/TPS9-Kaggle
- Synthcity Kaggle tutorial: https://www.kaggle.com/general/380147
- XAI synthetic-data detection code: https://github.com/bips-hb/XAI_syn_data_detection
- Cross-table detection paper: https://aclanthology.org/2025.genaidetect-1.5/
- Schema variability paper: https://ojs.aaai.org/index.php/AAAI/article/download/39422/43383
- Arabic ALHD dataset: https://zenodo.org/records/22829905
