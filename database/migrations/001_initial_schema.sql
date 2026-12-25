-- DAL Tabular Turing research database
-- PostgreSQL 15+. Metadata/provenance only: raw competition rows are NOT stored here.
-- Apply with: psql "$DAL_DATABASE_URL" -v ON_ERROR_STOP=1 -f database/migrations/001_initial_schema.sql

CREATE TABLE IF NOT EXISTS research_sources (
    source_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN
        ('kaggle_notebook','kaggle_competition','kaggle_writeup','github_repository','paper','documentation','dataset','other')),
    title TEXT NOT NULL,
    canonical_url TEXT NOT NULL UNIQUE,
    platform TEXT,
    publisher TEXT,
    version_ref TEXT,
    published_at DATE,
    accessed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    license_name TEXT,
    license_status TEXT NOT NULL DEFAULT 'unverified' CHECK (license_status IN
        ('verified','metadata_claim_only','restricted','unverified','not_applicable')),
    source_sha256 CHAR(64) CHECK (source_sha256 IS NULL OR source_sha256 ~ '^[0-9a-f]{64}$'),
    audit_status TEXT NOT NULL DEFAULT 'discovered' CHECK (audit_status IN
        ('discovered','metadata_reviewed','source_reviewed','reproduced','rejected')),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS software_dependencies (
    dependency_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id BIGINT REFERENCES research_sources(source_id) ON DELETE SET NULL,
    package_name TEXT NOT NULL,
    package_manager TEXT NOT NULL DEFAULT 'pip' CHECK (package_manager IN
        ('pip','conda','apt','system','kaggle_image','other')),
    requested_version TEXT,
    observed_version TEXT,
    license_name TEXT,
    purpose TEXT,
    verified BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (source_id, package_name, observed_version)
);

CREATE TABLE IF NOT EXISTS data_assets (
    asset_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id BIGINT REFERENCES research_sources(source_id) ON DELETE RESTRICT,
    asset_name TEXT NOT NULL,
    asset_role TEXT NOT NULL CHECK (asset_role IN
        ('competition_train','competition_test','sample_submission','derived_features',
         'audit_report','model_output','submission_candidate','research_fixture')),
    split_name TEXT,
    relative_path TEXT NOT NULL,
    sha256 CHAR(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    schema_sha256 CHAR(64) CHECK (schema_sha256 IS NULL OR schema_sha256 ~ '^[0-9a-f]{64}$'),
    row_count BIGINT CHECK (row_count IS NULL OR row_count >= 0),
    column_count INTEGER CHECK (column_count IS NULL OR column_count >= 0),
    external_data BOOLEAN NOT NULL DEFAULT FALSE,
    contains_labels BOOLEAN NOT NULL DEFAULT FALSE,
    raw_rows_stored_in_database BOOLEAN NOT NULL DEFAULT FALSE CHECK (raw_rows_stored_in_database = FALSE),
    verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (relative_path, sha256)
);

CREATE TABLE IF NOT EXISTS table_profiles (
    table_profile_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    asset_id BIGINT NOT NULL REFERENCES data_assets(asset_id) ON DELETE CASCADE,
    table_key TEXT NOT NULL,
    split_role TEXT NOT NULL CHECK (split_role IN ('train','test','sample_submission','other')),
    row_count BIGINT NOT NULL CHECK (row_count >= 0),
    column_count INTEGER NOT NULL CHECK (column_count >= 0),
    schema_sha256 CHAR(64) CHECK (schema_sha256 IS NULL OR schema_sha256 ~ '^[0-9a-f]{64}$'),
    missing_cells BIGINT CHECK (missing_cells IS NULL OR missing_cells >= 0),
    duplicate_rows BIGINT CHECK (duplicate_rows IS NULL OR duplicate_rows >= 0),
    profile_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (asset_id, table_key, split_role)
);

CREATE TABLE IF NOT EXISTS column_profiles (
    column_profile_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    table_profile_id BIGINT NOT NULL REFERENCES table_profiles(table_profile_id) ON DELETE CASCADE,
    column_name TEXT NOT NULL,
    ordinal_position INTEGER NOT NULL CHECK (ordinal_position > 0),
    physical_type TEXT,
    logical_type TEXT CHECK (logical_type IS NULL OR logical_type IN
        ('numeric','categorical','boolean','datetime','identifier','target','unknown')),
    missing_count BIGINT CHECK (missing_count IS NULL OR missing_count >= 0),
    distinct_count BIGINT CHECK (distinct_count IS NULL OR distinct_count >= 0),
    is_identifier BOOLEAN NOT NULL DEFAULT FALSE,
    is_target BOOLEAN NOT NULL DEFAULT FALSE,
    is_metadata BOOLEAN NOT NULL DEFAULT FALSE,
    feature_eligible BOOLEAN NOT NULL DEFAULT FALSE,
    exclusion_reason TEXT,
    statistics JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (table_profile_id, column_name),
    UNIQUE (table_profile_id, ordinal_position)
);

CREATE TABLE IF NOT EXISTS feature_sets (
    feature_set_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    feature_set_name TEXT NOT NULL,
    version TEXT NOT NULL,
    source_notebook_id BIGINT REFERENCES research_sources(source_id) ON DELETE SET NULL,
    feature_families TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    feature_definition JSONB NOT NULL,
    definition_sha256 CHAR(64) NOT NULL CHECK (definition_sha256 ~ '^[0-9a-f]{64}$'),
    leakage_review_status TEXT NOT NULL DEFAULT 'pending' CHECK (leakage_review_status IN
        ('pending','passed','failed','waived')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (feature_set_name, version)
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN
        ('planned','blocked','running','completed','failed','reviewed')),
    git_repository TEXT NOT NULL DEFAULT 'alqayadhia123/human-vs-model-research',
    git_branch TEXT NOT NULL,
    git_commit_sha CHAR(40) CHECK (git_commit_sha IS NULL OR git_commit_sha ~ '^[0-9a-f]{40}$'),
    config_path TEXT,
    config_sha256 CHAR(64) CHECK (config_sha256 IS NULL OR config_sha256 ~ '^[0-9a-f]{64}$'),
    random_seed BIGINT,
    environment JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
);

CREATE TABLE IF NOT EXISTS experiment_sources (
    experiment_id BIGINT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    source_id BIGINT NOT NULL REFERENCES research_sources(source_id) ON DELETE RESTRICT,
    reuse_kind TEXT NOT NULL CHECK (reuse_kind IN ('method_reference','code_reuse','benchmark','rules_reference')),
    review_notes TEXT,
    PRIMARY KEY (experiment_id, source_id, reuse_kind)
);

CREATE TABLE IF NOT EXISTS experiment_inputs (
    experiment_id BIGINT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    asset_id BIGINT NOT NULL REFERENCES data_assets(asset_id) ON DELETE RESTRICT,
    input_purpose TEXT NOT NULL CHECK (input_purpose IN
        ('training','reference_pool','validation','inference','submission_template','audit_only')),
    PRIMARY KEY (experiment_id, asset_id, input_purpose)
);

CREATE OR REPLACE FUNCTION enforce_experiment_input_policy()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    v_external BOOLEAN;
    v_role TEXT;
BEGIN
    SELECT external_data, asset_role INTO v_external, v_role
      FROM data_assets WHERE asset_id = NEW.asset_id;
    IF v_external AND NEW.input_purpose IN ('training','reference_pool','validation','inference') THEN
        RAISE EXCEPTION 'External data asset % is prohibited for competition experiment use', NEW.asset_id;
    END IF;
    IF NEW.input_purpose IN ('training','validation') AND v_role <> 'competition_train' THEN
        RAISE EXCEPTION 'Asset role % cannot be registered as a % input', v_role, NEW.input_purpose;
    END IF;
    IF NEW.input_purpose = 'inference' AND v_role NOT IN ('competition_test','derived_features') THEN
        RAISE EXCEPTION 'Asset role % cannot be registered as an inference input', v_role;
    END IF;
    IF NEW.input_purpose = 'submission_template' AND v_role <> 'sample_submission' THEN
        RAISE EXCEPTION 'Asset role % is not a sample-submission template', v_role;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_experiment_input_policy ON experiment_inputs;
CREATE TRIGGER trg_experiment_input_policy
BEFORE INSERT OR UPDATE ON experiment_inputs
FOR EACH ROW EXECUTE FUNCTION enforce_experiment_input_policy();

CREATE TABLE IF NOT EXISTS experiment_folds (
    fold_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    fold_key TEXT NOT NULL,
    strategy TEXT NOT NULL CHECK (strategy IN
        ('leave_one_table_out','group_k_fold','within_table_stratified','cross_generator_holdout','custom')),
    held_out_table_key TEXT,
    train_row_count BIGINT CHECK (train_row_count IS NULL OR train_row_count >= 0),
    validation_row_count BIGINT CHECK (validation_row_count IS NULL OR validation_row_count >= 0),
    split_sha256 CHAR(64) CHECK (split_sha256 IS NULL OR split_sha256 ~ '^[0-9a-f]{64}$'),
    class_coverage JSONB NOT NULL DEFAULT '{}'::jsonb,
    valid_for_official_metric BOOLEAN NOT NULL DEFAULT FALSE,
    exclusion_reason TEXT,
    UNIQUE (experiment_id, fold_key)
);

CREATE TABLE IF NOT EXISTS model_runs (
    model_run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    feature_set_id BIGINT REFERENCES feature_sets(feature_set_id) ON DELETE RESTRICT,
    task_type TEXT NOT NULL CHECK (task_type IN ('binary_detection','generator_attribution','auxiliary')),
    target_name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    model_status TEXT NOT NULL DEFAULT 'planned' CHECK (model_status IN
        ('planned','blocked','trained','evaluated','rejected')),
    hyperparameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    training_manifest_sha256 CHAR(64) CHECK (training_manifest_sha256 IS NULL OR training_manifest_sha256 ~ '^[0-9a-f]{64}$'),
    model_artifact_sha256 CHAR(64) CHECK (model_artifact_sha256 IS NULL OR model_artifact_sha256 ~ '^[0-9a-f]{64}$'),
    class_coverage JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (experiment_id, task_type, target_name, algorithm)
);

CREATE TABLE IF NOT EXISTS metric_results (
    metric_result_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    model_run_id BIGINT REFERENCES model_runs(model_run_id) ON DELETE CASCADE,
    fold_id BIGINT REFERENCES experiment_folds(fold_id) ON DELETE CASCADE,
    metric_name TEXT NOT NULL,
    evaluation_scope TEXT NOT NULL CHECK (evaluation_scope IN
        ('overall','table','table_generator','generator','fold')),
    table_key TEXT,
    generator_key TEXT CHECK (generator_key IS NULL OR generator_key IN
        ('G1','G2','G3','G4','G5','G6','G7','G8','G9')),
    metric_value DOUBLE PRECISION,
    positive_count BIGINT CHECK (positive_count IS NULL OR positive_count >= 0),
    negative_count BIGINT CHECK (negative_count IS NULL OR negative_count >= 0),
    is_defined BOOLEAN NOT NULL DEFAULT TRUE,
    undefined_reason TEXT,
    aggregation_policy TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((is_defined AND metric_value IS NOT NULL AND undefined_reason IS NULL)
        OR (NOT is_defined AND metric_value IS NULL AND undefined_reason IS NOT NULL)),
    CHECK (metric_value IS NULL OR
        (metric_value > '-Infinity'::DOUBLE PRECISION AND metric_value < 'Infinity'::DOUBLE PRECISION))
);

CREATE TABLE IF NOT EXISTS research_artifacts (
    artifact_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    model_run_id BIGINT REFERENCES model_runs(model_run_id) ON DELETE CASCADE,
    asset_id BIGINT REFERENCES data_assets(asset_id) ON DELETE RESTRICT,
    artifact_kind TEXT NOT NULL CHECK (artifact_kind IN
        ('manifest','feature_matrix','model','metrics','prediction','submission_candidate','log','report','notebook')),
    relative_path TEXT NOT NULL,
    sha256 CHAR(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    size_bytes BIGINT CHECK (size_bytes IS NULL OR size_bytes >= 0),
    media_type TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (experiment_id IS NOT NULL OR model_run_id IS NOT NULL OR asset_id IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS row_predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_run_id BIGINT NOT NULL REFERENCES model_runs(model_run_id) ON DELETE CASCADE,
    asset_id BIGINT NOT NULL REFERENCES data_assets(asset_id) ON DELETE RESTRICT,
    table_key TEXT NOT NULL,
    row_id TEXT NOT NULL,
    prediction_target TEXT NOT NULL CHECK (prediction_target IN
        ('synthetic','G1','G2','G3','G4','G5','G6','G7','G8','G9')),
    score DOUBLE PRECISION NOT NULL CHECK
        (score >= 0 AND score <= 1 AND score > '-Infinity'::DOUBLE PRECISION AND score < 'Infinity'::DOUBLE PRECISION),
    observed_label TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (model_run_id, asset_id, row_id, prediction_target)
);

CREATE OR REPLACE FUNCTION enforce_prediction_label_policy()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
DECLARE
    v_role TEXT;
BEGIN
    SELECT asset_role INTO v_role FROM data_assets WHERE asset_id = NEW.asset_id;
    IF v_role IN ('competition_test','sample_submission','submission_candidate')
       AND NEW.observed_label IS NOT NULL THEN
        RAISE EXCEPTION 'Labels must not be stored for test/submission assets';
    END IF;
    IF NEW.observed_label IS NOT NULL AND v_role NOT IN ('competition_train','research_fixture') THEN
        RAISE EXCEPTION 'Observed labels may only be stored for train data or isolated fixtures';
    END IF;
    IF NEW.observed_label IS NOT NULL AND NEW.observed_label NOT IN
       ('real','G1','G2','G3','G4','G5','G6','G7','G8','G9','0','1') THEN
        RAISE EXCEPTION 'Unsupported observed label: %', NEW.observed_label;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_prediction_label_policy ON row_predictions;
CREATE TRIGGER trg_prediction_label_policy
BEFORE INSERT OR UPDATE ON row_predictions
FOR EACH ROW EXECUTE FUNCTION enforce_prediction_label_policy();

CREATE TABLE IF NOT EXISTS audit_events (
    audit_event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_key TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('accepted','rejected','warning')),
    details JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_data_assets_role ON data_assets(asset_role);
CREATE INDEX IF NOT EXISTS idx_table_profiles_key ON table_profiles(table_key, split_role);
CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_model_runs_experiment ON model_runs(experiment_id, task_type);
CREATE INDEX IF NOT EXISTS idx_metrics_experiment ON metric_results(experiment_id, metric_name);
CREATE INDEX IF NOT EXISTS idx_metrics_pair ON metric_results(table_key, generator_key, metric_name);
CREATE INDEX IF NOT EXISTS idx_predictions_lookup ON row_predictions(asset_id, table_key, prediction_target);
CREATE INDEX IF NOT EXISTS idx_audit_events_entity ON audit_events(entity_type, entity_key, occurred_at DESC);
