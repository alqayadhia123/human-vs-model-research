"""Dataset ingestion, quality gates, cross-table splits, and submission validation.
Identifiers remain metadata; callers must select model features explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

ROLES = ("train", "test", "sample_submission")
ROLE_SUFFIXES = {"train", "test"}


def _table_id(path: Path, role: str) -> str | None:
    stem = path.stem
    if role in {"train", "test"}:
        match = re.fullmatch(rf"(.+?)[_-]{role}", stem, flags=re.IGNORECASE)
        return match.group(1) if match else stem
    return None


def role_of(path: Path, root: Path) -> str:
    """Classify using exact directory components or a terminal filename token."""
    path, root = Path(path), Path(root)
    try:
        relative = path.relative_to(root)
    except ValueError:
        return "unknown"
    parts = [part.lower() for part in relative.parts]
    stem = Path(parts[-1]).stem.lower() if parts else ""
    if stem == "sample_submission" or stem.startswith("sample_submission_"):
        return "sample_submission"
    candidates = {part for part in parts[:-1] if part in ROLE_SUFFIXES}
    tokens = re.split(r"[_-]+", stem)
    if tokens and tokens[-1] in ROLE_SUFFIXES:
        candidates.add(tokens[-1])
    return next(iter(candidates)) if len(candidates) == 1 else "unknown"


def discover(root: Path) -> pd.DataFrame:
    """Inventory every CSV, including empty files, instead of silently dropping them."""
    root = Path(root)
    records = []
    for path in sorted(p for p in root.rglob("*.csv") if p.is_file()):
        role = role_of(path, root)
        records.append({
            "path": path,
            "role": role,
            "table_id": _table_id(path, role),
            "size_bytes": path.stat().st_size,
            "is_empty": path.stat().st_size == 0,
        })
    return pd.DataFrame(records, columns=[
        "path", "role", "table_id", "size_bytes", "is_empty"
    ])


@dataclass
class Gate:
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.blockers


def quality_gate(
    inv: pd.DataFrame,
    expected_tables: int | None = None,
    expected_test_rows: int | None = None,
) -> Gate:
    """Fail closed on ambiguous, empty, incomplete, or unpaired inputs."""
    missing_columns = {"path", "role"} - set(inv.columns)
    g = Gate()
    if missing_columns:
        g.blockers.append(f"inventory missing columns: {sorted(missing_columns)}")
        return g
    for role in ROLES:
        if (inv["role"] == role).sum() == 0:
            g.blockers.append(f"no files with role {role}")
    if (inv["role"] == "sample_submission").sum() > 1:
        g.blockers.append("multiple sample_submission files")
    if (inv["role"] == "unknown").any():
        paths = inv.loc[inv["role"] == "unknown", "path"].astype(str).tolist()[:5]
        g.blockers.append(f"ambiguous paths: {paths}")
    if "is_empty" in inv.columns and inv["is_empty"].fillna(True).any():
        paths = inv.loc[inv["is_empty"].fillna(True), "path"].astype(str).tolist()[:5]
        g.blockers.append(f"empty CSV files: {paths}")

    train, test = inv.loc[inv.role == "train"], inv.loc[inv.role == "test"]
    if len(train) != len(test):
        g.blockers.append(f"train/test file counts differ: {len(train)} vs {len(test)}")
    if expected_tables is not None and len(train) != expected_tables:
        g.blockers.append(f"expected {expected_tables} train tables, found {len(train)}")

    if "table_id" in inv.columns and len(train) and len(test):
        train_ids = train["table_id"].dropna().astype(str)
        test_ids = test["table_id"].dropna().astype(str)
        if train_ids.duplicated().any():
            g.blockers.append("duplicate train table_id values")
        if test_ids.duplicated().any():
            g.blockers.append("duplicate test table_id values")
        missing_test = sorted(set(train_ids) - set(test_ids))
        missing_train = sorted(set(test_ids) - set(train_ids))
        if missing_test:
            g.blockers.append(f"train tables missing test partners: {missing_test[:10]}")
        if missing_train:
            g.blockers.append(f"test tables missing train partners: {missing_train[:10]}")

    if expected_test_rows is not None:
        sample_paths = inv.loc[inv.role == "sample_submission", "path"]
        if len(sample_paths) == 1:
            try:
                sample = pd.read_csv(sample_paths.iloc[0])
                if len(sample) != expected_test_rows:
                    g.blockers.append(
                        f"sample_submission rows: expected {expected_test_rows}, found {len(sample)}"
                    )
            except Exception as exc:
                g.blockers.append(f"cannot read sample_submission: {type(exc).__name__}: {exc}")
    return g


def id_audit(tables: Mapping[str, Mapping[str, pd.DataFrame]]) -> pd.DataFrame:
    """Audit row_id presence, nulls, uniqueness, and train/test disjointness."""
    rows = []
    for name, pair in tables.items():
        row = {"table": name}
        for role in ("train", "test"):
            frame = pair.get(role)
            if frame is None or "row_id" not in frame.columns:
                row[f"{role}_row_id_present"] = False
                row[f"{role}_missing"] = None
                row[f"{role}_unique"] = False
                row[f"{role}_rows"] = None
            else:
                ids = frame["row_id"]
                row[f"{role}_row_id_present"] = True
                row[f"{role}_missing"] = int(ids.isna().sum())
                row[f"{role}_unique"] = bool(ids.is_unique and ids.notna().all())
                row[f"{role}_rows"] = len(frame)
        if (
            pair.get("train") is None or pair.get("test") is None
            or "row_id" not in pair["train"].columns
            or "row_id" not in pair["test"].columns
        ):
            row["disjoint"], row["overlap_count"] = False, None
        else:
            # Preserve scalar equality semantics across numeric dtypes (1 == 1.0).
            # Competition row IDs are scalar values; missing IDs are excluded.
            train_ids = set(pair["train"]["row_id"].dropna().tolist())
            test_ids = set(pair["test"]["row_id"].dropna().tolist())
            row["overlap_count"] = len(train_ids & test_ids)
            row["disjoint"] = row["overlap_count"] == 0
        rows.append(row)
    return pd.DataFrame(rows)


def leave_one_table_out(table_ids: Iterable[object]):
    """Yield positional train/validation indices for Leave-One-Table-Out CV."""
    t = np.asarray(list(table_ids), dtype=object)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("table_ids must be a non-empty one-dimensional sequence")
    if pd.isna(t).any():
        raise ValueError("table_ids contains missing values")
    unique_tables = pd.unique(t)
    if len(unique_tables) < 2:
        raise ValueError("LOTO requires at least two distinct tables")
    positions = np.arange(len(t))
    for table in unique_tables:
        valid_mask = t == table
        yield positions[~valid_mask], positions[valid_mask], table


def within_table_stratified(
    table_ids: Iterable[object],
    y: Iterable[object],
    n_splits: int = 5,
    seed: int = 0,
):
    """Create per-table stratified fold IDs; unsupported tables remain at fold=-1."""
    t = np.asarray(list(table_ids), dtype=object)
    labels = np.asarray(list(y), dtype=object)
    if t.ndim != 1 or labels.ndim != 1 or len(t) != len(labels) or len(t) == 0:
        raise ValueError("table_ids and y must be non-empty 1D sequences of equal length")
    if pd.isna(t).any() or pd.isna(labels).any():
        raise ValueError("table_ids and y must not contain missing values")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    fold = np.full(len(labels), -1, dtype=int)
    unsupported = []
    rng = np.random.default_rng(seed)
    for table in pd.unique(t):
        idx = np.flatnonzero(t == table)
        inverse, uniques = pd.factorize(labels[idx], sort=False)
        counts = np.bincount(inverse)
        k = min(n_splits, int(counts.min())) if len(counts) else 0
        if k < 2:
            unsupported.append(table)
            continue
        for class_index in range(len(counts)):
            positions = idx[inverse == class_index].copy()
            rng.shuffle(positions)
            for offset, position in enumerate(positions):
                fold[position] = offset % k
    return fold, unsupported


def validate_submission(
    sub: pd.DataFrame,
    sample: pd.DataFrame,
    strict_order: bool = True,
) -> list[str]:
    """Validate schema, row IDs, numeric scores, and [0, 1] bounds."""
    if "row_id" not in sub.columns or "row_id" not in sample.columns:
        return ["row_id column missing"]
    errs = []
    if list(sub.columns) != list(sample.columns):
        errs.append("columns differ")
    if len(sub) != len(sample):
        errs.append("row count differs")
    sub_ids, sample_ids = sub["row_id"], sample["row_id"]
    if sub_ids.isna().any():
        errs.append("row_id contains missing values")
    if sample_ids.isna().any():
        errs.append("sample row_id contains missing values")
    if not sub_ids.is_unique:
        errs.append("row_id not unique")
    if set(sub_ids.dropna().astype(str)) != set(sample_ids.dropna().astype(str)):
        errs.append("row_id set differs")
    if strict_order and len(sub_ids) == len(sample_ids):
        left = sub_ids.astype("string").fillna("<NA>").to_numpy(dtype=str)
        right = sample_ids.astype("string").fillna("<NA>").to_numpy(dtype=str)
        if not np.array_equal(left, right):
            errs.append("row order differs")
    score_columns = [c for c in sample.columns if c != "row_id"]
    missing_scores = [c for c in score_columns if c not in sub.columns]
    if missing_scores:
        errs.append(f"missing score columns: {missing_scores}")
        return errs
    numeric = sub[score_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        errs.append("NaN/inf or non-numeric scores present")
    elif ((numeric < 0) | (numeric > 1)).any():
        errs.append("values outside [0,1]")
    return errs
