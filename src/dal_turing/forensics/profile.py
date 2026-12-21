"""Reference-free structural profiling; findings are evidence, not verdicts."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pandas as pd


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def profile_frame(frame: pd.DataFrame, *, table_id: str = "unknown") -> dict:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.columns.duplicated().any():
        raise ValueError("duplicate column names are not supported")
    columns = []
    for name in frame.columns:
        series = frame[name]
        columns.append({
            "name": str(name),
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_fraction": float(series.isna().mean()) if len(series) else 0.0,
            "distinct_count": int(series.nunique(dropna=True)),
            "constant": bool(series.nunique(dropna=False) <= 1),
            "candidate_identifier": bool(re.search(r"(^id$|row.?id|uuid|index)", str(name), re.I)),
        })
    dependencies = []
    # A -> B is only reported when every observed A value maps to exactly one B value.
    for source in frame.columns:
        if frame[source].nunique(dropna=False) > min(len(frame), 500):
            continue
        grouped = frame.groupby(source, dropna=False, observed=False)
        for target in frame.columns:
            if source == target:
                continue
            max_targets = int(grouped[target].nunique(dropna=False).max()) if len(frame) else 0
            if max_targets <= 1 and frame[source].nunique(dropna=False) > 1:
                dependencies.append({"determinant": str(source), "dependent": str(target), "kind": "functional_dependency_candidate"})
    row_hashes = []
    for row in frame.itertuples(index=False, name=None):
        payload = json.dumps([_json_value(v) for v in row], sort_keys=True, default=str, separators=(",", ":"))
        row_hashes.append(hashlib.sha256(payload.encode("utf-8")).hexdigest())
    duplicate_hash_count = len(row_hashes) - len(set(row_hashes))
    return {
        "table_id": table_id,
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": columns,
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_row_hashes": int(duplicate_hash_count),
        "functional_dependency_candidates": dependencies,
        "warning": "Candidates require domain review; deterministic structure is not automatically leakage.",
    }
