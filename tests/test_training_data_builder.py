from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from dal_turing.training_data.builder import (
    TrainingDataBuildError,
    build_training_datasets,
)


def _archive(path, rows_by_table):
    with zipfile.ZipFile(path, "w") as archive:
        for table_id, rows in rows_by_table.items():
            frame = pd.DataFrame(rows)
            archive.writestr(f"train/{table_id}.csv", frame.to_csv(index=False))
        # Deliberately present but must never be read for training labels.
        archive.writestr("test/T01.csv", "row_id,feature\n999,999\n")
        archive.writestr("sample_submission.csv", "row_id,synthetic\n999,0.5\n")


def _rows(start):
    return {
        "row_id": [f"id-{start}", f"id-{start+1}", f"id-{start+2}"],
        "feature_num": [1.0, 2.0, 3.0],
        "feature_cat": ["a", "b", "a"],
        "label": ["real", "G1", "G9"],
    }


def test_builds_separate_binary_and_synthetic_only_attribution(tmp_path):
    archive = tmp_path / "source.zip"
    _archive(archive, {"T01": _rows(1), "T02": _rows(4)})
    out = tmp_path / "out"

    manifest = build_training_datasets(
        archive, out, expected_tables=2, table_ids=["T01", "T02"]
    )
    binary = pd.read_csv(out / "binary_detection.csv")
    attribution = pd.read_csv(out / "generator_attribution.csv")

    assert len(binary) == 6
    assert binary["synthetic"].tolist() == [0, 1, 1, 0, 1, 1]
    assert binary["target_generator"].fillna("real").tolist() == [
        "real", "G1", "G9", "real", "G1", "G9"
    ]
    assert len(attribution) == 4
    assert set(attribution["target_generator"]) == {"G1", "G9"}
    assert attribution[[f"G{i}" for i in range(1, 10)]].sum(axis=1).eq(1).all()
    assert set(binary["table_id"]) == {"T01", "T02"}
    assert set(binary["source_split"]) == {"train"}
    assert binary["source_sha256"].str.len().eq(64).all()
    assert "row_id" not in manifest["feature_columns"]
    assert "table_id" not in manifest["feature_columns"]
    assert manifest["external_data_used"] is False
    assert manifest["test_rows_used"] is False
    assert manifest["binary_real_rows"] == 2
    assert manifest["binary_synthetic_rows"] == 4
    assert manifest["attribution_rows"] == 4


def test_fails_on_unknown_labels(tmp_path):
    archive = tmp_path / "bad.zip"
    rows = _rows(1)
    rows["label"] = ["real", "G1", "made_up"]
    _archive(archive, {"T01": rows})
    with pytest.raises(TrainingDataBuildError, match="unknown labels"):
        build_training_datasets(archive, tmp_path / "out", 1, ["T01"])


def test_fails_on_duplicate_row_ids_across_tables(tmp_path):
    archive = tmp_path / "overlap.zip"
    first = _rows(1)
    second = _rows(1)
    _archive(archive, {"T01": first, "T02": second})
    with pytest.raises(TrainingDataBuildError, match="overlaps another training table"):
        build_training_datasets(archive, tmp_path / "out", 2, ["T01", "T02"])


def test_fails_when_required_train_member_missing(tmp_path):
    archive = tmp_path / "missing.zip"
    _archive(archive, {"T01": _rows(1)})
    with pytest.raises(TrainingDataBuildError, match="missing required"):
        build_training_datasets(archive, tmp_path / "out", 2, ["T01", "T02"])


def test_fails_on_missing_target_and_row_id(tmp_path):
    archive = tmp_path / "bad_schema.zip"
    rows = _rows(1)
    rows.pop("row_id")
    _archive(archive, {"T01": rows})
    with pytest.raises(TrainingDataBuildError, match="missing 'row_id'"):
        build_training_datasets(archive, tmp_path / "out", 1, ["T01"])


def test_rejects_reserved_feature_name_collision(tmp_path):
    archive = tmp_path / "collision.zip"
    rows = _rows(1)
    rows["G1"] = [0.0, 1.0, 0.0]
    _archive(archive, {"T01": rows})
    with pytest.raises(TrainingDataBuildError, match="collide"):
        build_training_datasets(archive, tmp_path / "out", 1, ["T01"])
