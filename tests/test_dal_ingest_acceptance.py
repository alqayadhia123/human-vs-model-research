"""Acceptance tests for the DAL ingestion module.

These tests use only temporary toy fixtures; they do not represent the
competition's 38 source tables.
"""
import numpy as np
import pandas as pd

from dal_turing.ingestion.dal_ingest import (
    discover,
    leave_one_table_out,
    quality_gate,
    validate_submission,
    within_table_stratified,
)


def _mk(root):
    for role in ("train", "test"):
        (root / role).mkdir()
        for i in (1, 2):
            pd.DataFrame({
                "row_id": [f"{role}{i}_{j}" for j in range(10)],
                "a": range(10),
            }).to_csv(root / role / f"T0{i}_{role}.csv", index=False)
    pd.DataFrame({
        "row_id": ["x"],
        "synthetic": [0.5],
    }).to_csv(root / "sample_submission.csv", index=False)


def test_roles_and_gate(tmp_path):
    _mk(tmp_path)
    inventory = discover(tmp_path)
    assert set(inventory.role) == {"train", "test", "sample_submission"}
    assert quality_gate(inventory, expected_tables=2).passed
    assert not quality_gate(inventory, expected_tables=38).passed


def test_ambiguous_file_blocks_gate(tmp_path):
    _mk(tmp_path)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "helper.csv", index=False)
    inventory = discover(tmp_path)
    assert "unknown" in set(inventory.role)
    gate = quality_gate(inventory)
    assert not gate.passed
    assert any("ambiguous paths" in blocker for blocker in gate.blockers)


def test_empty_files_are_visible_and_block_gate(tmp_path):
    _mk(tmp_path)
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("")
    inventory = discover(tmp_path)
    assert empty_path in set(inventory.path)
    assert bool(inventory.loc[inventory.path == empty_path, "is_empty"].iloc[0])
    gate = quality_gate(inventory)
    assert not gate.passed
    assert any("empty CSV files" in blocker for blocker in gate.blockers)


def test_loto_splits_are_table_disjoint():
    table_ids = ["a"] * 5 + ["b"] * 5
    for train_idx, valid_idx, held_out in leave_one_table_out(table_ids):
        values = np.asarray(table_ids)
        assert set(values[valid_idx]) == {held_out}
        assert held_out not in set(values[train_idx])


def test_within_table_marks_unsupported_table():
    table_ids = ["a"] * 10 + ["b"] * 3
    labels = [0, 1] * 5 + [0, 0, 1]
    folds, unsupported = within_table_stratified(table_ids, labels)
    assert "b" in unsupported
    assert (folds[10:] == -1).all()
    assert (folds[:10] >= 0).all()


def test_submission_validator():
    sample = pd.DataFrame({"row_id": ["a", "b"], "synthetic": [0.1, 0.2]})
    assert validate_submission(sample, sample) == []
    out_of_range = sample.assign(synthetic=[0.1, 1.5])
    assert "values outside [0,1]" in validate_submission(out_of_range, sample)
    reversed_rows = sample.iloc[::-1].reset_index(drop=True)
    assert "row order differs" in validate_submission(reversed_rows, sample)
