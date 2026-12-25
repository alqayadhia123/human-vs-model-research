import json
import zipfile

import pandas as pd

from dal_turing.training.final_submission import create_submission, select_model
from dal_turing.training_data.builder import build_training_datasets


def _write_table(archive, table_id, train_rows):
    train = pd.DataFrame(train_rows)
    archive.writestr(f"train/{table_id}.csv", train.to_csv(index=False))
    test = pd.DataFrame({
        "row_id": [f"test-{table_id}"],
        "feature_num": [3.5],
        "feature_cat": ["heldout"],
    })
    archive.writestr(f"test/{table_id}.csv", test.to_csv(index=False))


def test_selects_highest_defined_provisional_loto_model(tmp_path):
    report = {
        "protocol": "identical_leave_one_table_out_folds",
        "aggregation_warning": "not official",
        "summary": [
            {"model": "extratrees", "detection_defined_pairs": 10,
             "attribution_defined_pairs": 8, "provisional_equal_weight_mean": 0.71},
            {"model": "lightgbm", "detection_defined_pairs": 10,
             "attribution_defined_pairs": 8, "provisional_equal_weight_mean": 0.75},
            {"model": "catboost", "detection_defined_pairs": 10,
             "attribution_defined_pairs": 0, "provisional_equal_weight_mean": 0.99},
        ],
    }
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(report))
    selected, details = select_model(path)
    assert selected == "lightgbm"
    assert details["official_metric_verified"] is False


def test_creates_schema_valid_submission_from_train_only_labels(tmp_path):
    archive_path = tmp_path / "competition.zip"
    sample_rows = []
    with zipfile.ZipFile(archive_path, "w") as archive:
        for table_number in range(1, 39):
            table_id = f"T{table_number:02d}"
            rows = [{"row_id": f"train-{table_id}-real", "feature_num": 0.0,
                     "feature_cat": "real", "label": "real"}]
            for generator_number in range(1, 10):
                rows.append({
                    "row_id": f"train-{table_id}-G{generator_number}",
                    "feature_num": float(generator_number),
                    "feature_cat": f"cat-{generator_number}",
                    "label": f"G{generator_number}",
                })
            _write_table(archive, table_id, rows)
            sample_rows.append({"row_id": f"test-{table_id}"})
        sample = pd.DataFrame({
            "row_id": [row["row_id"] for row in sample_rows],
            "synthetic": [0.5] * 38,
            **{f"G{i}": [0.0] * 38 for i in range(1, 10)},
        })
        archive.writestr("sample_submission.csv", sample.to_csv(index=False))

    training_dir = tmp_path / "training"
    build_training_datasets(archive_path, training_dir)
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps({
        "protocol": "identical_leave_one_table_out_folds",
        "aggregation_warning": "provisional only",
        "summary": [{
            "model": "extratrees", "detection_defined_pairs": 38,
            "attribution_defined_pairs": 342,
            "provisional_equal_weight_mean": 0.7,
        }],
    }))

    output = tmp_path / "submission"
    report = create_submission(
        archive_path,
        training_dir / "binary_detection.csv",
        training_dir / "generator_attribution.csv",
        training_dir / "feature_columns.json",
        comparison,
        output,
        seed=7,
        trees=5,
        threads=1,
    )

    submission = pd.read_csv(output / "submission.csv")
    assert report["status"] == "CREATED_AND_VALIDATED"
    assert report["selected_model"] == "extratrees"
    assert report["test_rows"] == 38
    assert report["validation"]["valid"] is True
    assert list(submission.columns) == [
        "row_id", "synthetic", *[f"G{i}" for i in range(1, 10)]
    ]
    assert submission["row_id"].tolist() == sample["row_id"].tolist()
    assert submission.drop(columns="row_id").notna().all().all()
    assert report["test_labels_used"] is False
    assert report["kaggle_submission_sent"] is False
