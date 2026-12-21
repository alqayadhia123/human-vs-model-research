import pandas as pd
import pytest
from dal_turing.validation import EXPECTED_COLUMNS, validate_submission


def write_pair(tmp_path, sub, sample):
    sp, rp = tmp_path / "sub.csv", tmp_path / "sample.csv"
    sub.to_csv(sp, index=False)
    sample.to_csv(rp, index=False)
    return sp, rp


def frame(scores=(0.2, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    return pd.DataFrame([["r1", *scores]], columns=EXPECTED_COLUMNS)


def test_valid_submission_does_not_require_generator_sum_one(tmp_path):
    sub, sample = write_pair(tmp_path, frame(), frame())
    assert validate_submission(sub, sample)["valid"] is True


def test_rejects_nonfinite_scores(tmp_path):
    bad = frame((float("nan"), *([0.1] * 9)))
    sub, sample = write_pair(tmp_path, bad, frame())
    with pytest.raises(ValueError, match="finite"):
        validate_submission(sub, sample)


def test_rejects_out_of_range_scores(tmp_path):
    bad = frame((1.2, *([0.1] * 9)))
    sub, sample = write_pair(tmp_path, bad, frame())
    with pytest.raises(ValueError, match="\[0, 1\]"):
        validate_submission(sub, sample)


def test_rejects_row_order_mismatch(tmp_path):
    sub = pd.DataFrame([["r2", *([0.1] * 10)]], columns=EXPECTED_COLUMNS)
    sample = frame()
    sp, rp = write_pair(tmp_path, sub, sample)
    with pytest.raises(ValueError, match="order"):
        validate_submission(sp, rp)
