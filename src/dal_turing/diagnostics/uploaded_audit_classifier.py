"""Classification and cross-validation of uploaded forensic CSV reports.

This consumes audit summaries, not the underlying competition tables. It
therefore reports evidence and blockers but never certifies data as clean.
"""
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


REQUIRED = {
    "overlap": {"file_a", "file_b", "overlapping_rows"},
    "profile": {"file", "column", "dtype", "kind", "n_unique", "missing_pct", "constant"},
    "manifest": {"file", "rows", "cols", "bytes", "sha256", "dup_rows",
                 "missing_cells_pct", "folder", "role"},
}


def classify_uploaded_audits(overlap_path: str | Path,
                             profile_path: str | Path,
                             manifest_path: str | Path) -> dict:
    """Return a conservative evidence classification and training blockers."""
    paths = {
        "overlap": Path(overlap_path),
        "profile": Path(profile_path),
        "manifest": Path(manifest_path),
    }
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    blockers: list[str] = []
    warnings: list[str] = []
    findings: list[dict] = []

    for name, frame in frames.items():
        missing = REQUIRED[name] - set(frame.columns)
        if missing:
            blockers.append(f"{name} report missing columns: {sorted(missing)}")

    if blockers:
        return {"classification": "INVALID_AUDIT_INPUTS", "training_allowed": False,
                "blockers": blockers, "warnings": warnings, "findings": findings}

    overlap = frames["overlap"]
    profile = frames["profile"]
    manifest = frames["manifest"]

    # Validate report-level consistency before interpreting findings.
    if overlap.empty or manifest.empty or profile.empty:
        blockers.append("one or more audit reports are empty")

    for row in overlap.itertuples(index=False):
        count = int(row.overlapping_rows)
        if count > 0:
            findings.append({
                "severity": "CRITICAL",
                "category": "CROSS_SPLIT_ROW_OVERLAP",
                "files": [str(row.file_a), str(row.file_b)],
                "overlapping_rows": count,
                "interpretation": "Reported row overlap crosses train/test roles.",
            })
            blockers.append(
                f"cross-split overlap reported: {row.file_a} vs {row.file_b} ({count} rows)"
            )

    # Identical byte size plus identical truncated digest is strong suspicion,
    # but the 16-hex digest in this manifest is not a full SHA-256 proof.
    for i, left in manifest.iterrows():
        for j, right in manifest.iterrows():
            if j <= i or left["role"] == right["role"]:
                continue
            digest_left, digest_right = str(left["sha256"]), str(right["sha256"])
            if (int(left["bytes"]) == int(right["bytes"])
                    and digest_left == digest_right):
                findings.append({
                    "severity": "HIGH",
                    "category": "CROSS_ROLE_FILE_FINGERPRINT_MATCH",
                    "files": [str(left["file"]), str(right["file"])],
                    "bytes": int(left["bytes"]),
                    "reported_digest": digest_left,
                    "digest_length_hex": len(digest_left),
                    "interpretation": (
                        "Same size and reported digest across roles; obtain full "
                        "SHA-256 and compare raw bytes before asserting identity."
                    ),
                })
                warnings.append(
                    f"cross-role fingerprint match needs full-hash/raw-byte confirmation: "
                    f"{left['file']} and {right['file']}"
                )

    # A label-like G* field in test is a leakage/schema blocker until the
    # competition's official schema proves it is an ordinary feature.
    test_files = set(manifest.loc[manifest["role"].astype(str).str.lower() == "test", "file"])
    for file in sorted(test_files):
        cols = set(profile.loc[profile["file"] == file, "column"].astype(str))
        suspicious = sorted(c for c in cols if c.lower() in {"label", "synthetic"}
                            or (len(c) > 1 and c[0].upper() == "G" and c[1:].isdigit()))
        if suspicious:
            findings.append({
                "severity": "HIGH",
                "category": "TEST_TARGET_LIKE_COLUMNS",
                "file": file,
                "columns": suspicious,
                "interpretation": "Target-like columns occur in a test-role file.",
            })
            blockers.append(f"target-like columns in test file {file}: {suspicious}")

    # Sample submission schema is checked against the known DAL competition
    # contract documented by this project, not guessed from the profile.
    sample_cols = profile.loc[
        profile["file"] == "sample_submission.csv", "column"
    ].astype(str).tolist()
    expected = ["row_id", "synthetic", *[f"G{i}" for i in range(1, 10)]]
    if sample_cols and sample_cols != expected:
        findings.append({
            "severity": "HIGH",
            "category": "SUBMISSION_SCHEMA_MISMATCH",
            "observed_columns": sample_cols,
            "expected_columns": expected,
        })
        blockers.append("sample_submission schema differs from DAL project contract")

    # This uploaded report bundle is visibly a small subset, not a full
    # competition manifest: T00 and only two manifested CSV files.
    manifested = set(manifest["file"].astype(str))
    if len(manifested) < 77:
        warnings.append(
            f"manifest covers {len(manifested)} files, not the expected 77-member "
            "competition CSV inventory"
        )
    if any("T00" in f for f in manifested):
        warnings.append("T00 naming differs from the expected competition table IDs T01-T38")

    return {
        "classification": "BLOCKED_FORENSIC_EVIDENCE" if blockers else "REVIEW_REQUIRED",
        "training_allowed": False,
        "manifested_files": sorted(manifested),
        "profiled_file_count": int(profile["file"].nunique()),
        "overlap_pairs": int((overlap["overlapping_rows"] > 0).sum()),
        "findings": findings,
        "blockers": blockers,
        "warnings": warnings,
        "notes": [
            "These CSVs are audit summaries, not raw train/test data.",
            "A 16-hex digest is truncated; it is not a full SHA-256 verification.",
            "Do not infer official competition semantics from these toy-scale reports.",
        ],
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlap", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="reports/uploaded_audit_classification.json")
    args = parser.parse_args()
    result = classify_uploaded_audits(args.overlap, args.profile, args.manifest)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["blockers"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
