-- Initial source inventory from the existing Kaggle research workbook.
-- License claims are deliberately stored as metadata_claim_only until each source page,
-- source version, code, and dataset license are checked directly.
INSERT INTO research_sources
(source_type,title,canonical_url,platform,license_name,license_status,audit_status,notes)
VALUES
('kaggle_competition','Dal Tabular Turing Test','https://www.kaggle.com/competitions/dal-tabular-turing','Kaggle',NULL,'unverified','discovered','Official competition source; full rules and evaluation implementation still require direct verification.'),
('github_repository','DAL Forensic Research Engine notebook — executed fixture version','https://github.com/alqayadhia123/human-vs-model-research/blob/research/forensic-db-foundation/58e446e5448c411cb6dbbf4516507912.ipynb','GitHub',NULL,'unverified','source_reviewed','Saved outputs show a 7-CSV fixture run only; not a full competition run.'),
('github_repository','DAL Forensic Research Engine notebook — unexecuted version','https://github.com/alqayadhia123/human-vs-model-research/blob/research/forensic-db-foundation/5720140f6edd45f693d746a2c1d16a21.ipynb','GitHub',NULL,'unverified','source_reviewed','Committed code has empty outputs and null execution counts.'),
('kaggle_notebook','Synthetic Data — Real vs Synthetic ML Experiment','https://www.kaggle.com/code/shadab80k/synthetic-data-real-vs-synthetic-ml-experiment','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Method reference only. Adult Census Income rows are not allowed in DAL training; source cells and version history not yet audited.'),
('kaggle_notebook','Synthetic vs Original: Is the Data Lying?','https://www.kaggle.com/code/ozermehmet/synthetic-vs-original-is-the-data-lying','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Method reference only. External competition data excluded from DAL training; source cells not yet audited.'),
('kaggle_notebook','Adversarial validation — detecting data drift','https://www.kaggle.com/code/nnjjpp/adversarial-validation-detecting-data-drift','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Method reference for distribution-shift diagnostics; implementation not yet audited.'),
('kaggle_notebook','Concept Drift-Adversarial Validation-SafeML','https://www.kaggle.com/code/kooaslansefat/concept-drift-adversarial-validation-safeml','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Method reference only; code and runtime not audited.'),
('kaggle_notebook','CatBoost Pipeline + Nested crossvalidation + Optuna','https://www.kaggle.com/code/raphael2711/catboost-pipeline-nested-crossvalidation-optuna','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Nested tuning ideas only; preserve table-grouped outer validation.'),
('kaggle_notebook','EDA + Adversarial Validation and Simple XGBoost','https://www.kaggle.com/code/shashwatraman/eda-adversarial-validation-and-simple-xgboost','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','EDA and drift methodology only; source cells not audited.'),
('kaggle_notebook','Synthetic Financial Datasets for Fraud Detection','https://www.kaggle.com/code/lukasavicus/synthetic-financial-datasets-for-fraud-detection','Kaggle','Apache-2.0 (notebook search metadata claim)','metadata_claim_only','discovered','Dataset license is separate and unverified; external rows excluded from DAL training.'),
('kaggle_notebook','GANs and Generative AI for Tabular Data','https://www.kaggle.com/code/abbas829/gans-and-generative-ai-for-tabular-data/notebook','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Generator-method context only; source dataset is external and excluded from DAL training.'),
('kaggle_notebook','Adversarial validation','https://www.kaggle.com/code/aryankaisth/adversarial-validation','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Secondary drift baseline; code not audited.'),
('kaggle_notebook','Correct time-aware cross-validation scheme','https://www.kaggle.com/code/kashnitsky/correct-time-aware-cross-validation-scheme','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Conceptual split reference; time-based splitting is not a substitute for table-grouped validation.'),
('kaggle_writeup','10th place solution — Binary Classification with a Tabular Credit Card Fraud Dataset','https://www.kaggle.com/competitions/playground-series-s3e4/writeups/melkozerov-leonid-10th-place-solution','Kaggle',NULL,'unverified','discovered','Write-up methodology only; code availability and license not established; external data excluded.'),
('kaggle_notebook','Play S3E4 — Adversarial Validation','https://www.kaggle.com/code/craigmthomas/play-s3e4-adversarial-validation','Kaggle','Apache-2.0 (search metadata claim)','metadata_claim_only','discovered','Secondary train/test shift reference; source code not audited.')
ON CONFLICT (canonical_url) DO NOTHING;

INSERT INTO software_dependencies
(source_id,package_name,package_manager,observed_version,purpose,verified)
SELECT s.source_id, d.package_name, d.package_manager, d.observed_version, d.purpose, FALSE
FROM research_sources s
CROSS JOIN (VALUES
 ('Python','system','3.12.14','Version string recorded in saved notebook output; not rerun in this review.'),
 ('pandas','pip','2.2.3','Version string recorded in saved notebook output; not rerun in this review.'),
 ('NumPy','pip','1.26.4','Version string recorded in saved notebook output; not rerun in this review.'),
 ('scikit-learn','pip','1.6.1','Version string recorded in saved notebook output; not rerun in this review.')
) AS d(package_name,package_manager,observed_version,purpose)
WHERE s.canonical_url = 'https://github.com/alqayadhia123/human-vs-model-research/blob/research/forensic-db-foundation/58e446e5448c411cb6dbbf4516507912.ipynb'
ON CONFLICT (source_id, package_name, observed_version) DO NOTHING;
