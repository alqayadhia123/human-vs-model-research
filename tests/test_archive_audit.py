from __future__ import annotations

import io
import zipfile

import pandas as pd

from dal_turing.ingestion.archive_audit import (
    EXPECTED_TABLES,
    audit_competition_archive,
    load_competition_archive,
)


def _write_csv(archive, name, frame):
    archive.writestr(name, frame.to_csv(index=False))


def _make_archive(path):
    labels = ["real", *[f"G{i}" for i in range(1, 10)]]
    test_ids = []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, table_id in enumerate(EXPECTED_TABLES):
            label = labels[index] if index < len(labels) else "real"
            _write_csv(archive, f"train/{table_id}.csv",
                       pd.DataFrame({"row_id": [f"train-{table_id}"],
                                     "f01": [index], "label": [label]}))
            test_id = f"test-{table_id}"
            test_ids.append(test_id)
            _write_csv(archive, f"test/{table_id}.csv",
                       pd.DataFrame({"row_id": [test_id], "f01": [index]}))
        _write_csv(archive, "sample_submission.csv",
                   pd.DataFrame({"row_id": test_ids, "synthetic": [0.1] * 38,
                                 **{f"G{i}": [0.2] * 38 for i in range(1, 10)}}))


def test_archive_audit_passes_complete_paired_fixture(tmp_path):
    archive_path = tmp_path / "fixture.zip"
    _make_archive(archive_path)
    result = audit_competition_archive(archive_path)
    assert result["passed"], result["blockers"]
    assert result["training_tables"] == 38
    assert result["test_tables"] == 38
    assert result["training_rows"] == 38
    assert result["test_rows"] == 38
    assert result["test_order_matches_sample"]


def test_loader_keeps_table_identity_outside_feature_columns(tmp_path):
    archive_path = tmp_path / "fixture.zip"
    _make_archive(archive_path)
    train, test, sample = load_competition_archive(archive_path)
    assert set(train) == set(EXPECTED_TABLES)
    assert set(test) == set(EXPECTED_TABLES)
    assert "table_id" not in train["T01"].columns
    assert "label" in train["T01"].columns
    assert "label" not in test["T01"].columns
    assert len(sample) == 38
