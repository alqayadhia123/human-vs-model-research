import pandas as pd

from dal_turing.training.compare_models import (
    MODEL_NAMES, _features, _normalise_categoricals,
)


def test_comparison_has_three_requested_model_families():
    assert MODEL_NAMES == ("extratrees", "lightgbm", "catboost")


def test_feature_policy_excludes_identifiers_and_targets():
    frame = pd.DataFrame({
        "row_id": ["r1"], "table_id": ["T01"], "f01": [1.0],
        "synthetic": [0], "target_generator": [None], "G1": [0],
    })
    assert _features(frame) == ["f01"]


def test_mixed_categorical_values_are_normalised_consistently():
    train = pd.DataFrame({"numeric": [1.0, 2.0], "mixed": [1, "x"]})
    valid = pd.DataFrame({"numeric": [3.0], "mixed": [2]})
    x_train, x_valid, numeric, categorical = _normalise_categoricals(train, valid)
    assert numeric == ["numeric"]
    assert categorical == ["mixed"]
    assert x_train["mixed"].tolist() == ["1", "x"]
    assert x_valid["mixed"].tolist() == ["2"]


def test_numeric_training_column_coerces_heldout_tokens_to_missing():
    train = pd.DataFrame({"numeric": [1.0, 2.0]})
    valid = pd.DataFrame({"numeric": ["not-a-number"]})
    x_train, x_valid, numeric, categorical = _normalise_categoricals(train, valid)
    assert numeric == ["numeric"]
    assert categorical == []
    assert x_valid["numeric"].isna().all()


def test_comparison_runner_executes_and_resumes_completed_loto_folds(tmp_path):
    from dal_turing.training.compare_models import run_comparison

    binary_rows, attribution_rows = [], []
    for table, offset in [("T01", 0), ("T02", 100)]:
        for i in range(40):
            label = 0 if i < 20 else 1
            generator = "real" if label == 0 else ("G1" if i < 30 else "G2")
            row_id = f"{table}-{i}"
            common = {
                "row_id": row_id, "table_id": table,
                "source_file": f"train/{table}.csv", "source_split": "train",
                "source_sha256": "b" * 64, "source_row_number": i + 1,
                "f01": float(offset + i), "fcat": f"c{i % 4}",
            }
            binary_rows.append({
                **common, "synthetic": label,
                "target_generator": generator if label else None,
            })
            if label:
                attribution_rows.append({
                    **common, "target_generator": generator,
                    **{f"G{j}": int(generator == f"G{j}") for j in range(1, 10)},
                })

    binary_path, attr_path = tmp_path / "binary.csv", tmp_path / "attr.csv"
    pd.DataFrame(binary_rows).to_csv(binary_path, index=False)
    pd.DataFrame(attribution_rows).to_csv(attr_path, index=False)
    output = tmp_path / "comparison"

    first = run_comparison(
        binary_path, attr_path, output, models=("extratrees",),
        seed=19, trees=10, threads=1, max_folds=2,
    )
    assert first["folds_completed"] == 2
    assert first["models"] == ["extratrees"]
    assert (output / "comparison_metrics.csv").exists()
    assert (output / "checkpoint_folds.csv").exists()

    resumed = run_comparison(
        binary_path, attr_path, output, models=("extratrees",),
        seed=19, trees=10, threads=1, max_folds=2,
    )
    assert resumed["folds_completed"] == 2
    assert len(pd.read_csv(output / "comparison_folds.csv")) == 2
