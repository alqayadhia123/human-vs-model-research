"""Read-only structural audit for competition ZIP archives."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
import pandas as pd


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify_role(path: str) -> str:
    parts = [p.lower() for p in Path(path).parts]
    if "train" in parts:
        return "train"
    if "test" in parts:
        return "test"
    if Path(path).name.lower() == "sample_submission.csv":
        return "sample_submission"
    return "other"


def audit_archive(archive_path: str | Path, *, max_csv_bytes: int = 50_000_000) -> dict:
    archive_path = Path(archive_path)
    report: dict = {
        "archive": archive_path.name,
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "members": [],
        "csv_files": [],
        "errors": [],
    }
    with zipfile.ZipFile(archive_path) as zf:
        infos = zf.infolist()
        report["member_count"] = len(infos)
        seen = set()
        for info in infos:
            if info.is_dir():
                continue
            item = {"path": info.filename, "size": info.file_size, "role": classify_role(info.filename)}
            report["members"].append(item)
            if info.filename in seen:
                report["errors"].append(f"duplicate archive member: {info.filename}")
            seen.add(info.filename)
            if not info.filename.lower().endswith(".csv"):
                continue
            if info.file_size > max_csv_bytes:
                report["errors"].append(f"CSV exceeds audit size cap: {info.filename}")
                continue
            try:
                raw = zf.read(info)
                frame = pd.read_csv(pd.io.common.BytesIO(raw))
                report["csv_files"].append({
                    **item,
                    "sha256": sha256_bytes(raw),
                    "rows": int(len(frame)),
                    "columns_count": int(len(frame.columns)),
                    "columns": [str(c) for c in frame.columns],
                    "dtypes": {str(c): str(t) for c, t in frame.dtypes.items()},
                    "missing_cells": int(frame.isna().sum().sum()),
                    "missing_pct": float(frame.isna().mean().mean() * 100) if frame.size else 0.0,
                    "duplicate_rows": int(frame.duplicated().sum()),
                    "candidate_id_columns": [str(c) for c in frame.columns if re.search(r"(^id$|row.?id|index)", str(c), re.I)],
                    "candidate_label_columns": [str(c) for c in frame.columns if re.fullmatch(r"synthetic|G[1-9]", str(c), re.I)],
                })
            except Exception as exc:  # report, do not silently discard
                report["errors"].append(f"{info.filename}: {type(exc).__name__}: {exc}")
    report["csv_count"] = len(report["csv_files"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--out", default="reports/archive_audit.json")
    args = parser.parse_args()
    report = audit_archive(args.archive)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("archive", "archive_sha256", "member_count", "csv_count", "errors")}, indent=2))


if __name__ == "__main__":
    main()
