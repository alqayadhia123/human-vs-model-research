"""Auditable loader and integrity audit for the DAL competition ZIP.

This module never trains a model. It loads each table separately and keeps
table_id as metadata, outside the feature frame.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd

EXPECTED_TABLES = tuple(f"T{i:02d}" for i in range(1, 39))
LABEL = "label"
SUBMISSION_COLUMNS = ["row_id", "synthetic", *[f"G{i}" for i in range(1, 10)]]


def _read_csv(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(archive.read(member)))


def load_competition_archive(path: str | Path):
    """Return (train_by_table, test_by_table, sample_submission).

    Table identity is represented by dictionary keys, not appended as a
    predictive column. The label is retained only in the train frames.
    """
    with zipfile.ZipFile(path) as archive:
        train, test = {}, {}
        for table_id in EXPECTED_TABLES:
            train[table_id] = _read_csv(archive, f"train/{table_id}.csv")
            test[table_id] = _read_csv(archive, f"test/{table_id}.csv")
        sample = _read_csv(archive, "sample_submission.csv")
    return train, test, sample


def audit_competition_archive(path: str | Path) -> dict:
    path = Path(path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    blockers: list[str] = []
    warnings: list[str] = []
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            blockers.append("duplicate ZIP member paths")
        expected = {"sample_submission.csv"}
        expected |= {f"train/{t}.csv" for t in EXPECTED_TABLES}
        expected |= {f"test/{t}.csv" for t in EXPECTED_TABLES}
        csv_members = {m for m in members if m.lower().endswith(".csv")}
        if csv_members != expected:
            blockers.append(
                f"CSV member set mismatch: missing={sorted(expected-csv_members)}, "
                f"unexpected={sorted(csv_members-expected)}"
            )
        if not expected.issubset(set(members)):
            return {"sha256": sha256, "archive_members": len(members),
                    "blockers": blockers, "warnings": warnings, "passed": False}

        train, test, sample = {}, {}, _read_csv(archive, "sample_submission.csv")
        for table_id in EXPECTED_TABLES:
            train[table_id] = _read_csv(archive, f"train/{table_id}.csv")
            test[table_id] = _read_csv(archive, f"test/{table_id}.csv")

    train_rows = sum(map(len, train.values()))
    test_rows = sum(map(len, test.values()))
    train_ids = pd.concat([df.get("row_id", pd.Series(dtype=object))
                           for df in train.values()], ignore_index=True)
    test_ids = pd.concat([df.get("row_id", pd.Series(dtype=object))
                          for df in test.values()], ignore_index=True)
    sample_ids = sample.get("row_id", pd.Series(dtype=object))

    for table_id in EXPECTED_TABLES:
        tr, te = train[table_id], test[table_id]
        if LABEL not in tr.columns:
            blockers.append(f"{table_id}: training label column missing")
        if "row_id" not in tr.columns or "row_id" not in te.columns:
            blockers.append(f"{table_id}: row_id missing")
        if LABEL in te.columns:
            blockers.append(f"{table_id}: test data unexpectedly contains label")
        if list(tr.drop(columns=[LABEL], errors="ignore").columns) != list(te.columns):
            blockers.append(f"{table_id}: train/test feature schema or order mismatch")
        if tr.isna().any().any() or te.isna().any().any():
            warnings.append(f"{table_id}: missing values detected")
        if tr.duplicated().any() or te.duplicated().any():
            warnings.append(f"{table_id}: exact duplicate rows detected")

    if train_ids.isna().any() or not train_ids.is_unique:
        blockers.append("training row_id values are missing or not globally unique")
    if test_ids.isna().any() or not test_ids.is_unique:
        blockers.append("test row_id values are missing or not globally unique")
    if len(set(train_ids.dropna().tolist()) & set(test_ids.dropna().tolist())):
        blockers.append("train/test row_id overlap detected")
    if len(sample) != test_rows:
        blockers.append(f"sample_submission rows {len(sample)} != test rows {test_rows}")
    if list(sample.columns) != SUBMISSION_COLUMNS:
        blockers.append(f"sample_submission columns/order mismatch: {list(sample.columns)}")
    if not test_ids.reset_index(drop=True).equals(sample_ids.reset_index(drop=True)):
        blockers.append("concatenated test row order differs from sample_submission")

    class_counts: dict[str, int] = {}
    per_table = []
    labels_seen = set()
    for table_id, frame in train.items():
        counts = frame[LABEL].value_counts(dropna=False) if LABEL in frame else pd.Series(dtype=int)
        row = {"table_id": table_id, "rows": len(frame),
               "feature_count": len(frame.columns) - (LABEL in frame.columns) - ("row_id" in frame.columns)}
        for label, count in counts.items():
            label = str(label)
            labels_seen.add(label)
            class_counts[label] = class_counts.get(label, 0) + int(count)
            row[label] = int(count)
        per_table.append(row)

    expected_labels = {"real", *[f"G{i}" for i in range(1, 10)]}
    if labels_seen != expected_labels:
        blockers.append(f"training label vocabulary mismatch: {sorted(labels_seen)}")
    for row in per_table:
        for label in expected_labels:
            row.setdefault(label, 0)

    return {
        "archive": path.name,
        "sha256": sha256,
        "archive_members": len(members),
        "csv_members": len(csv_members),
        "training_tables": len(train),
        "test_tables": len(test),
        "training_rows": train_rows,
        "test_rows": test_rows,
        "sample_submission_rows": len(sample),
        "training_row_id_unique": bool(train_ids.is_unique and train_ids.notna().all()),
        "test_row_id_unique": bool(test_ids.is_unique and test_ids.notna().all()),
        "train_test_row_id_overlap": len(set(train_ids.dropna().tolist()) & set(test_ids.dropna().tolist())),
        "test_order_matches_sample": bool(test_ids.reset_index(drop=True).equals(sample_ids.reset_index(drop=True))),
        "global_label_counts": class_counts,
        "feature_schemas_per_table_match": not any("schema" in b for b in blockers),
        "blockers": blockers,
        "warnings": warnings,
        "passed": not blockers,
        "per_table": per_table,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/dal_archive_audit"))
    args = parser.parse_args()
    result = audit_competition_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(result.get("per_table", [])).to_csv(args.output / "class_distribution_by_table.csv", index=False)
    print(json.dumps({k: v for k, v in result.items() if k != "per_table"}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
