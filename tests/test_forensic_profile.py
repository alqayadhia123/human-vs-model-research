import pandas as pd

from dal_turing.forensics import profile_frame


def test_profile_detects_duplicates_and_dependency_candidates():
    frame = pd.DataFrame({"account": [1, 1, 2], "segment": ["A", "A", "B"], "amount": [5, 5, 9]})
    result = profile_frame(frame, table_id="T01")
    assert result["row_count"] == 3
    assert result["duplicate_rows"] == 1
    pairs = {(x["determinant"], x["dependent"]) for x in result["functional_dependency_candidates"]}
    assert ("account", "segment") in pairs


def test_profile_rejects_duplicate_column_names():
    frame = pd.DataFrame([[1, 2]], columns=["x", "x"])
    try:
        profile_frame(frame)
    except ValueError as exc:
        assert "duplicate column" in str(exc)
    else:
        raise AssertionError("expected duplicate column rejection")
