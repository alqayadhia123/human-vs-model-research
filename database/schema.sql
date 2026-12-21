-- PostgreSQL metadata store. Raw competition rows remain in local parquet/CSV files.
CREATE TABLE IF NOT EXISTS datasets (
  dataset_id BIGSERIAL PRIMARY KEY,
  source_name TEXT NOT NULL,
  source_sha256 CHAR(64) NOT NULL,
  source_kind TEXT NOT NULL CHECK (source_kind IN ('competition_train','competition_test','derived')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(source_sha256, source_kind)
);
CREATE TABLE IF NOT EXISTS tables (
  table_id BIGSERIAL PRIMARY KEY,
  dataset_id BIGINT NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
  competition_table_id TEXT NOT NULL,
  split TEXT NOT NULL CHECK (split IN ('train','test')),
  row_count BIGINT NOT NULL CHECK (row_count >= 0),
  column_count INTEGER NOT NULL CHECK (column_count >= 0),
  schema_json JSONB NOT NULL,
  profile_json JSONB,
  content_sha256 CHAR(64) NOT NULL,
  UNIQUE(dataset_id, competition_table_id, split)
);
CREATE TABLE IF NOT EXISTS experiments (
  experiment_id BIGSERIAL PRIMARY KEY,
  name TEXT NOT NULL,
  git_commit CHAR(40),
  config_sha256 CHAR(64) NOT NULL,
  seed BIGINT NOT NULL,
  protocol TEXT NOT NULL CHECK (protocol IN ('within_table','leave_one_table_out','cross_generator','full_shift')),
  started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  completed_at TIMESTAMPTZ,
  status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned','running','succeeded','failed','blocked')),
  notes TEXT
);
CREATE TABLE IF NOT EXISTS model_runs (
  model_run_id BIGSERIAL PRIMARY KEY,
  experiment_id BIGINT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
  model_name TEXT NOT NULL,
  model_version TEXT NOT NULL,
  task TEXT NOT NULL CHECK (task IN ('detection','attribution','audit')),
  train_table_ids TEXT[] NOT NULL DEFAULT '{}',
  validation_table_id TEXT,
  metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
  artifact_uri TEXT,
  status TEXT NOT NULL DEFAULT 'planned'
);
CREATE TABLE IF NOT EXISTS predictions (
  prediction_id BIGSERIAL PRIMARY KEY,
  model_run_id BIGINT NOT NULL REFERENCES model_runs(model_run_id) ON DELETE CASCADE,
  table_id BIGINT NOT NULL REFERENCES tables(table_id) ON DELETE CASCADE,
  row_id TEXT NOT NULL,
  synthetic_score DOUBLE PRECISION CHECK (synthetic_score IS NULL OR synthetic_score BETWEEN 0 AND 1),
  generator_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(model_run_id, table_id, row_id)
);
CREATE TABLE IF NOT EXISTS forensic_findings (
  finding_id BIGSERIAL PRIMARY KEY,
  table_id BIGINT NOT NULL REFERENCES tables(table_id) ON DELETE CASCADE,
  finding_type TEXT NOT NULL,
  severity TEXT NOT NULL CHECK (severity IN ('info','low','medium','high','critical')),
  evidence_json JSONB NOT NULL,
  reviewed BOOLEAN NOT NULL DEFAULT FALSE,
  disposition TEXT CHECK (disposition IN ('target_leakage','structural_constraint','redundancy','unresolved')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_tables_competition_id ON tables(competition_table_id);
CREATE INDEX IF NOT EXISTS idx_model_runs_experiment ON model_runs(experiment_id);
CREATE INDEX IF NOT EXISTS idx_findings_review ON forensic_findings(reviewed, severity);
