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
