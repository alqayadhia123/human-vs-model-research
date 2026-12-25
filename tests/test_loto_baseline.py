import json

import pandas as pd
import pytest

from dal_turing.training.loto_baseline import _feature_columns, run_loto


def test_feature_allowlist_excludes_identifiers_and_targets():
    frame = pd.DataFrame({
        "row_id": ["a"], "table_id": ["T01"], "source_file": ["train/T01.csv"],
        "f01": [1.0], "synthetic": [0], "target_generator": [None], "G1": [0],
    })
    assert _feature_columns(frame) == ["f01"]


def test_loto_runner_rejects_missing_metadata(tmp_path):
    binary = tmp_path / "binary.csv"
    attribution = tmp_path / "attribution.csv"
    pd.DataFrame({"f01": [1], "synthetic": [0]}).to_csv(binary, index=False)
    pd.DataFrame({"f01": [1]}).to_csv(attribution, index=False)
    with pytest.raises(ValueError, match="binary dataset missing"):
        run_loto(binary, attribution, tmp_path / "out")


def test_loto_runner_runs_on_two_table_fixture(tmp_path):
    rows = []
    attr = []
    for table, offset in [("T01", 0), ("T02", 100), ("T03", 200)]:
        for i in range(40):
            if table == "T03":
                label, generator = 0, "real"
            elif i < 20:
                label, generator = 0, "real"
            elif i < 30:
                label, generator = 1, "G1"
            else:
                label, generator = 1, "G2"
            row_id = f"{table}-{i}"
            rows.append({
                "row_id": row_id, "table_id": table,
                "source_file": f"train/{table}.csv", "source_split": "train",
                "source_sha256": "a" * 64, "source_row_number": i + 1,
                "f01": float(offset + i),
                "f_mixed": float(i) if i % 2 else f"category-{i}",
                "synthetic": label,
                "target_generator": generator if label else None,
            })
            if label:
                attr.append({
                    "row_id": row_id, "table_id": table,
                    "source_file": f"train/{table}.csv", "source_split": "train",
                    "source_sha256": "a" * 64, "source_row_number": i + 1,
                    "f01": float(offset + i),
                    "f_mixed": float(i) if i % 2 else f"category-{i}",
                    "target_generator": generator,
                    **{f"G{j}": int(generator == f"G{j}") for j in range(1, 10)},
                })
    binary_path, attr_path = tmp_path / "binary.csv", tmp_path / "attr.csv"
    pd.DataFrame(rows).to_csv(binary_path, index=False)
    pd.DataFrame(attr).to_csv(attr_path, index=False)
    report = run_loto(
        binary_path, attr_path, tmp_path / "out",
        seed=7, n_estimators=10, max_folds=3,
    )
    assert report["folds_completed"] == 3
    assert report["test_rows_used"] is False
    assert report["submission_created"] is False
    assert (tmp_path / "out" / "loto_metrics.csv").exists()
    assert (tmp_path / "out" / "loto_predictions.csv").exists()
    assert json.loads((tmp_path / "out" / "loto_report.json").read_text())["protocol"] == "leave_one_table_out"
    assert report["defined_attribution_pairs"] >= 2
