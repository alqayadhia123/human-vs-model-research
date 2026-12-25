import pandas as pd

from dal_turing.diagnostics.uploaded_audit_classifier import classify_uploaded_audits


def _write_inputs(root, *, overlap=50, test_has_g1=True, submission_cols=("id", "x")):
    overlap_path = root / "overlap.csv"
    profile_path = root / "profile.csv"
    manifest_path = root / "manifest.csv"
    pd.DataFrame([{
        "file_a": "train/T02.csv", "file_b": "test/T00.csv",
        "overlapping_rows": overlap,
    }]).to_csv(overlap_path, index=False)

    rows = []
    for file in ["train/T00.csv", "train/T01.csv", "train/T02.csv", "test/T00.csv"]:
        cols = ["id", "a", "b", "G1"] if (file != "test/T00.csv" or test_has_g1) else ["id", "a", "b"]
        for col in cols:
            rows.append({"file": file, "column": col, "dtype": "int64",
                         "kind": "numeric", "n_unique": 50, "missing_pct": 0.0,
                         "constant": False})
    for col in submission_cols:
        rows.append({"file": "sample_submission.csv", "column": col,
                     "dtype": "int64", "kind": "numeric", "n_unique": 1,
                     "missing_pct": 0.0, "constant": True})
    pd.DataFrame(rows).to_csv(profile_path, index=False)

    pd.DataFrame([
        {"file": "train/T02.csv", "rows": 50, "cols": 4, "bytes": 1329,
         "sha256": "30df53f312620f54", "dup_rows": 0,
         "missing_cells_pct": 0.0, "folder": "train", "role": "train"},
        {"file": "test/T00.csv", "rows": 50, "cols": 4, "bytes": 1329,
         "sha256": "30df53f312620f54", "dup_rows": 0,
         "missing_cells_pct": 0.0, "folder": "test", "role": "test"},
    ]).to_csv(manifest_path, index=False)
    return overlap_path, profile_path, manifest_path


def test_uploaded_reports_detect_cross_split_overlap_and_test_target(tmp_path):
    paths = _write_inputs(tmp_path)
    result = classify_uploaded_audits(*paths)
    assert result["classification"] == "BLOCKED_FORENSIC_EVIDENCE"
    assert result["training_allowed"] is False
    categories = {item["category"] for item in result["findings"]}
    assert "CROSS_SPLIT_ROW_OVERLAP" in categories
    assert "TEST_TARGET_LIKE_COLUMNS" in categories
    assert "SUBMISSION_SCHEMA_MISMATCH" in categories


def test_zero_overlap_does_not_override_schema_blockers(tmp_path):
    paths = _write_inputs(tmp_path, overlap=0, test_has_g1=False)
    result = classify_uploaded_audits(*paths)
    assert result["training_allowed"] is False
    assert any("sample_submission schema" in blocker for blocker in result["blockers"])
