"""Fail-closed validation and candidate staging for competition submissions.

This module never overwrites the canonical submission.csv and never submits to Kaggle.
OOF evidence fields are attestations that must be populated only after a separate
review of the evaluation protocol and its provenance.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ALLOWED_OOF_SCHEMES = {"LOTO", "within_table_cv"}
OOF_COLUMNS = [
    ("oof_verified", "INTEGER NOT NULL DEFAULT 0"),
    ("oof_train_only", "INTEGER NOT NULL DEFAULT 0"),
    ("oof_selection_independent", "INTEGER NOT NULL DEFAULT 0"),
    ("oof_defined_pairs", "INTEGER"),
    ("oof_total_pairs", "INTEGER"),
    ("oof_protocol_sha256", "TEXT"),
    ("gate_status", "TEXT"),
    ("candidate_path", "TEXT"),
]
SUBMISSION_COLUMNS = [
    ("file_sha256", "TEXT"),
    ("oof_det_auc", "REAL"),
    ("oof_att_auc", "REAL"),
    ("oof_score", "REAL"),
    ("oof_scheme", "TEXT"),
    ("order_ok", "INTEGER"),
    ("lb_score", "REAL"),
    ("promoted_to_main", "INTEGER NOT NULL DEFAULT 0"),
    *OOF_COLUMNS,
]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_cols(conn: sqlite3.Connection) -> None:
    """Apply an additive SQLite migration to an existing submissions table."""
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='submissions'"
    ).fetchone()
    if table is None:
        raise RuntimeError("SQLite table 'submissions' does not exist; refusing implicit schema creation")

    existing = {row[1] for row in conn.execute("PRAGMA table_info(submissions)")}
    if "id" not in existing:
        raise RuntimeError("submissions table must contain an id column")

    for column, sql_type in SUBMISSION_COLUMNS:
        if column not in existing:
            conn.execute(f'ALTER TABLE submissions ADD COLUMN "{column}" {sql_type}')
    conn.commit()


def check_submission(
    path: str | Path,
    sample_path: str | Path,
    n_rows: int | None = 71118,
) -> dict[str, Any]:
    """Validate schema, row identity/order, uniqueness, nulls and probability values."""
    path, sample_path = Path(path), Path(sample_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    sub = pd.read_csv(path, dtype={"row_id": "string"})
    sample = pd.read_csv(sample_path, dtype={"row_id": "string"})
    expected_columns = list(sample.columns)

    schema_ok = (
        bool(expected_columns)
        and expected_columns[0] == "row_id"
        and len(expected_columns) == 11
        and expected_columns[1:] == ["synthetic", *(f"G{i}" for i in range(1, 10))]
        and list(sub.columns) == expected_columns
    )
    score_columns = expected_columns[1:] if expected_columns else []
    numeric = sub[score_columns].apply(pd.to_numeric, errors="coerce") if (
        schema_ok and all(c in sub.columns for c in score_columns)
    ) else pd.DataFrame(index=sub.index)

    numeric_values = numeric.to_numpy(dtype=float) if not numeric.empty else np.empty((len(sub), 0))
    finite_ok = bool(numeric_values.size and np.isfinite(numeric_values).all())
    range_ok = bool(finite_ok and ((numeric_values >= 0) & (numeric_values <= 1)).all())

    row_ids_ok = (
        "row_id" in sub.columns
        and "row_id" in sample.columns
        and sub["row_id"].notna().all()
        and sample["row_id"].notna().all()
        and sub["row_id"].is_unique
        and sample["row_id"].is_unique
    )
    order_ok = bool(
        row_ids_ok
        and len(sub) == len(sample)
        and sub["row_id"].equals(sample["row_id"])
    )
    rows_ok = bool(
        len(sub) == len(sample)
        and (n_rows is None or len(sub) == n_rows)
    )
    null_count = int(sub.isna().sum().sum())

    return {
        "row_count": int(len(sub)),
        "null_count": null_count,
        "cols_ok": int(schema_ok),
        "order_ok": int(order_ok),
        "range_ok": int(range_ok),
        "rows_ok": int(rows_ok),
        "row_ids_unique": int(row_ids_ok),
        "finite_ok": int(finite_ok),
        "sha": sha256_file(path),
    }


def _oof_blockers(row: sqlite3.Row | tuple, columns: list[str], current_best_score: float,
                  margin: float) -> list[str]:
    record = dict(zip(columns, row))
    blockers: list[str] = []

    score = record.get("oof_score")
    if score is None:
        blockers.append("no_oof_score")
    else:
        try:
            score = float(score)
            if not math.isfinite(score) or not 0 <= score <= 1:
                blockers.append("invalid_oof_score")
            elif score < current_best_score + margin:
                blockers.append("not_better_than_current_by_margin")
        except (TypeError, ValueError):
            blockers.append("invalid_oof_score")

    if record.get("oof_scheme") not in ALLOWED_OOF_SCHEMES:
        blockers.append("oof_scheme_unrecognized")
    if record.get("oof_verified") != 1:
        blockers.append("oof_not_reviewed")
    if record.get("oof_train_only") != 1:
        blockers.append("oof_train_only_not_confirmed")
    if record.get("oof_selection_independent") != 1:
        blockers.append("oof_selection_not_independent")

    defined = record.get("oof_defined_pairs")
    total = record.get("oof_total_pairs")
    if not isinstance(defined, int) or not isinstance(total, int) or total <= 0:
        blockers.append("oof_coverage_missing")
    elif defined <= 0 or defined > total:
        blockers.append("oof_coverage_invalid")

    protocol_hash = record.get("oof_protocol_sha256")
    if not isinstance(protocol_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", protocol_hash):
        blockers.append("oof_protocol_hash_missing_or_invalid")
    return blockers


def stage_candidate(
    conn: sqlite3.Connection,
    sub_id: int,
    path: str | Path,
    sample_path: str | Path,
    current_best_score: float,
    *,
    margin: float = 0.002,
    candidate_dir: str | Path = "/kaggle/working/candidates",
    n_rows: int | None = 71118,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate and stage an immutable candidate; never replace submission.csv."""
    if not math.isfinite(float(current_best_score)):
        raise ValueError("current_best_score must be finite")
    if not math.isfinite(float(margin)) or margin < 0:
        raise ValueError("margin must be finite and non-negative")

    add_cols(conn)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM submissions WHERE id=?", (sub_id,)).fetchone()
    if row is None:
        raise KeyError(f"submission id {sub_id} not found")

    validation = check_submission(path, sample_path, n_rows=n_rows)
    blockers = [
        key for key in ("rows_ok", "cols_ok", "order_ok", "range_ok", "row_ids_unique", "finite_ok")
        if not validation[key]
    ]
    if validation["null_count"]:
        blockers.append("nulls")

    columns = [item[1] for item in conn.execute("PRAGMA table_info(submissions)")]
    blockers.extend(_oof_blockers(
        [row[column] for column in columns], columns, float(current_best_score), float(margin)
    ))

    if blockers:
        conn.execute(
            "UPDATE submissions SET file_sha256=?, order_ok=?, promoted_to_main=0, "
            "gate_status='BLOCKED', candidate_path=NULL WHERE id=?",
            (validation["sha"], validation["order_ok"], sub_id),
        )
        conn.commit()
        return False, sorted(set(blockers)), validation

    source = Path(path).resolve()
    directory = Path(candidate_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"submission_candidate_{sub_id}_{validation['sha'][:12]}.csv"
    if destination.name.lower() == "submission.csv" or destination.exists():
        raise FileExistsError(f"candidate destination already exists; refusing overwrite: {destination}")
    if destination.resolve() == source:
        raise ValueError("candidate destination must differ from source")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".candidate-", suffix=".tmp", dir=directory, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        shutil.copyfile(source, temporary_path)
        if sha256_file(temporary_path) != validation["sha"]:
            raise IOError("candidate copy SHA-256 does not match validated source")
        os.replace(temporary_path, destination)
        temporary_path = None

        try:
            conn.execute(
                "UPDATE submissions SET file_sha256=?, order_ok=1, promoted_to_main=0, "
                "gate_status='ACCEPTED_CANDIDATE', candidate_path=? WHERE id=?",
                (validation["sha"], str(destination), sub_id),
            )
            conn.commit()
        except Exception:
            destination.unlink(missing_ok=True)
            conn.rollback()
            raise
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return True, [], {**validation, "candidate_path": str(destination),
                      "promoted_to_main": False}
