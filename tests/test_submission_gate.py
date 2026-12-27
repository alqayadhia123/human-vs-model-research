import sqlite3

import numpy as np
import pandas as pd
import pytest

from dal_turing.submission_gate import add_cols, check_submission, stage_candidate


COLUMNS = ["row_id", "synthetic", *(f"G{i}" for i in range(1, 10))]


def _sample(tmp_path, rows=4):
    frame = pd.DataFrame({
        "row_id": [f"id-{i}" for i in range(rows)],
        **{name: np.zeros(rows) for name in COLUMNS[1:]},
    })
    sample = tmp_path / "sample_submission.csv"
    candidate = tmp_path / "candidate.csv"
    frame.to_csv(sample, index=False)
    frame.to_csv(candidate, index=False)
    return sample, candidate


def _db():
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE submissions (
            id INTEGER PRIMARY KEY,
            promoted_to_main INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("INSERT INTO submissions(id) VALUES (1)")
    conn.commit()
    add_cols(conn)
    conn.execute("""
        UPDATE submissions SET
            oof_score=0.8, oof_scheme='LOTO',
            oof_verified=1, oof_train_only=1,
            oof_selection_independent=1,
            oof_defined_pairs=20, oof_total_pairs=30,
            oof_protocol_sha256=?
        WHERE id=1
    """, ("a" * 64,))
    conn.commit()
    return conn


def test_valid_submission_passes_strict_gate(tmp_path):
    sample, candidate = _sample(tmp_path)
    result = check_submission(candidate, sample, n_rows=4)
    assert result["cols_ok"] == 1
    assert result["order_ok"] == 1
    assert result["range_ok"] == 1
    assert result["row_ids_unique"] == 1


def test_duplicate_row_id_is_rejected(tmp_path):
    sample, candidate = _sample(tmp_path)
    frame = pd.read_csv(candidate)
    frame.loc[1, "row_id"] = frame.loc[0, "row_id"]
    frame.to_csv(candidate, index=False)
    result = check_submission(candidate, sample, n_rows=4)
    assert result["row_ids_unique"] == 0
    assert result["order_ok"] == 0


def test_nan_and_out_of_range_scores_are_rejected(tmp_path):
    sample, candidate = _sample(tmp_path)
    frame = pd.read_csv(candidate)
    frame.loc[0, "G1"] = 1.2
    frame.loc[1, "G2"] = np.nan
    frame.to_csv(candidate, index=False)
    result = check_submission(candidate, sample, n_rows=4)
    assert result["range_ok"] == 0
    assert result["null_count"] > 0


def test_candidate_stages_without_overwriting_main_submission(tmp_path):
    sample, candidate = _sample(tmp_path)
    main = tmp_path / "submission.csv"
    main.write_text("protected-main-file", encoding="utf-8")
    conn = _db()

    ok, blockers, result = stage_candidate(
        conn, 1, candidate, sample, 0.7,
        margin=0.02, candidate_dir=tmp_path / "staged", n_rows=4,
    )

    assert ok is True
    assert blockers == []
    assert result["promoted_to_main"] is False
    assert main.read_text(encoding="utf-8") == "protected-main-file"
    assert result["candidate_path"]
    row = conn.execute(
        "SELECT promoted_to_main, gate_status FROM submissions WHERE id=1"
    ).fetchone()
    assert row == (0, "ACCEPTED_CANDIDATE")


def test_unreviewed_oof_blocks_candidate(tmp_path):
    sample, candidate = _sample(tmp_path)
    conn = _db()
    conn.execute("UPDATE submissions SET oof_verified=0 WHERE id=1")
    conn.commit()

    ok, blockers, _ = stage_candidate(
        conn, 1, candidate, sample, 0.7,
        candidate_dir=tmp_path / "staged", n_rows=4,
    )

    assert ok is False
    assert "oof_not_reviewed" in blockers
    assert not (tmp_path / "staged").exists()


def test_oof_score_must_exceed_margin(tmp_path):
    sample, candidate = _sample(tmp_path)
    conn = _db()

    ok, blockers, _ = stage_candidate(
        conn, 1, candidate, sample, 0.79,
        margin=0.02, candidate_dir=tmp_path / "staged", n_rows=4,
    )

    assert ok is False
    assert "not_better_than_current_by_margin" in blockers


def test_missing_submissions_table_is_not_created_implicitly():
    conn = sqlite3.connect(":memory:")
    with pytest.raises(RuntimeError, match="does not exist"):
        add_cols(conn)
