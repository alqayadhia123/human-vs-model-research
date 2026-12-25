from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dal_turing.ingestion.dal_ingest import (
    discover,
    id_audit,
    leave_one_table_out,
    quality_gate,
    role_of,
    validate_submission,
    within_table_stratified,
)


def test_role_of_uses_exact_components_and_suffixes(tmp_path):
    root = tmp_path
    assert role_of(root / "train" / "T01.csv", root) == "train"
    assert role_of(root / "T02_test.csv", root) == "test"
    assert role_of(root / "sample_submission.csv", root) == "sample_submission"
    assert role_of(root / "training" / "T03.csv", root) == "unknown"
    assert role_of(root / "train" / "T04_test.csv", root) == "unknown"


def test_discover_keeps_empty_files_visible(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    (tmp_path / "train" / "T01.csv").write_text("row_id,label\n1,0\n")
    (tmp_path / "test" / "T01.csv").write_text("row_id\n2\n")
    (tmp_path / "sample_submission.csv").write_text("row_id,synthetic\n2,0.5\n")
    (tmp_path / "train" / "T02.csv").write_text("")
    inventory = discover(tmp_path)
    assert len(inventory) == 4
    assert inventory["is_empty"].sum() == 1
    assert set(inventory["table_id"].dropna()) == {"T01", "T02"}


def test_quality_gate_rejects_unpaired_tables_and_empty_files():
    inv = pd.DataFrame([
        {"path": "train/T01.csv", "role": "train", "table_id": "T01", "is_empty": False},
        {"path": "train/T02.csv", "role": "train", "table_id": "T02", "is_empty": True},
        {"path": "test/T01.csv", "role": "test", "table_id": "T01", "is_empty": False},
        {"path": "sample_submission.csv", "role": "sample_submission", "table_id": None, "is_empty": False},
    ])
    gate = quality_gate(inv, expected_tables=2)
    assert not gate.passed
    assert any("empty CSV" in item for item in gate.blockers)
    assert any("missing test partners" in item for item in gate.blockers)


def test_id_audit_detects_null_duplicate_and_overlap():
    tables = {
        "T01": {
            "train": pd.DataFrame({"row_id": [1, 1, None]}),
            "test": pd.DataFrame({"row_id": [1, 2]}),
        }
    }
    result = id_audit(tables).iloc[0]
    assert not result["train_unique"]
    assert result["train_missing"] == 1
    assert result["overlap_count"] == 1
    assert not result["disjoint"]


def test_id_audit_matches_numeric_ids_across_dtypes():
    tables = {
        "T01": {
            "train": pd.DataFrame({"row_id": [1, None]}),
            "test": pd.DataFrame({"row_id": [1.0, 2.0]}),
        }
    }
    result = id_audit(tables).iloc[0]
    assert result["overlap_count"] == 1
    assert not result["disjoint"]


def test_loto_holds_out_each_table():
    splits = list(leave_one_table_out(["A", "A", "B", "C"]))
    assert len(splits) == 3
    for train_idx, valid_idx, table in splits:
        assert set(np.array(["A", "A", "B", "C"])[valid_idx]) == {table}
        assert table not in set(np.array(["A", "A", "B", "C"])[train_idx])


def test_loto_rejects_one_table_and_missing_ids():
    with pytest.raises(ValueError):
        list(leave_one_table_out(["A", "A"]))
    with pytest.raises(ValueError):
        list(leave_one_table_out(["A", None]))


def test_within_table_stratified_supports_string_labels_and_flags_small_tables():
    tables = ["A"] * 8 + ["B"] * 3
    labels = ["real", "synthetic"] * 4 + ["real", "real", "synthetic"]
    folds, unsupported = within_table_stratified(tables, labels, n_splits=3, seed=7)
    assert set(folds[:8]) == {0, 1, 2}
    assert np.all(folds[8:] == -1)
    assert unsupported == ["B"]


def test_within_table_stratified_is_deterministic():
    tables = ["A"] * 12
    labels = [0, 1] * 6
    first, _ = within_table_stratified(tables, labels, n_splits=3, seed=42)
    second, _ = within_table_stratified(tables, labels, n_splits=3, seed=42)
    assert np.array_equal(first, second)


def test_validate_submission_rejects_missing_id_nan_and_out_of_range():
    sample = pd.DataFrame({"row_id": [1, 2], "synthetic": [0.0, 0.0]})
    bad = pd.DataFrame({"row_id": [1, None], "synthetic": [0.5, 1.2]})
    errors = validate_submission(bad, sample)
    assert "row_id contains missing values" in errors
    assert "values outside [0,1]" in errors


def test_validate_submission_accepts_valid_scores():
    sample = pd.DataFrame({"row_id": [1, 2], "synthetic": [0.0, 0.0]})
    sub = pd.DataFrame({"row_id": [1, 2], "synthetic": [0.2, 0.8]})
    assert validate_submission(sub, sample) == []
