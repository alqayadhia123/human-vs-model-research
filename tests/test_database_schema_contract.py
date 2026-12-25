from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = (ROOT / "database/migrations/001_initial_schema.sql").read_text(encoding="utf-8").lower()
SEED = (ROOT / "database/seeds/001_research_sources.sql").read_text(encoding="utf-8").lower()


def test_research_schema_has_core_normalized_entities():
    required = (
        "research_sources", "software_dependencies", "data_assets",
        "table_profiles", "column_profiles", "feature_sets", "experiments",
        "experiment_sources", "experiment_inputs", "experiment_folds",
        "model_runs", "metric_results", "research_artifacts",
        "row_predictions", "audit_events",
    )
    for table in required:
        assert f"create table if not exists {table}" in SCHEMA


def test_raw_competition_rows_are_prohibited_from_database():
    assert "raw_rows_stored_in_database = false" in SCHEMA


def test_external_and_test_assets_cannot_be_training_or_validation_inputs():
    assert "if v_external and new.input_purpose in ('training','reference_pool','validation','inference')" in SCHEMA
    assert "new.input_purpose in ('training','validation') and v_role <> 'competition_train'" in SCHEMA


def test_test_and_submission_labels_are_blocked():
    assert "trg_prediction_label_policy" in SCHEMA
    assert "observed labels may only be stored for train data or isolated fixtures" in SCHEMA
    assert "v_role in ('competition_test','sample_submission','submission_candidate')" in SCHEMA


def test_generator_targets_remain_independent_scores():
    assert "prediction_target in" in SCHEMA
    assert "'g1','g2','g3','g4','g5','g6','g7','g8','g9'" in SCHEMA
    assert "sum_to_one" not in SCHEMA


def test_research_seed_includes_writeup_type_in_schema_contract():
    assert "'kaggle_writeup'" in SCHEMA
    assert "10th place solution" in SEED
