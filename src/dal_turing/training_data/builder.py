"""Build provenance-preserving training tables from the official DAL archive.

No model is trained here. The builder emits two independent supervised datasets:
(1) binary real-vs-synthetic detection and (2) synthetic-only G1..G9 one-vs-rest
attribution. Table/source identifiers remain metadata and are never feature inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd

EXPECTED_TABLES = tuple(f"T{i:02d}" for i in range(1, 39))
LABEL_COLUMN = "label"
ROW_ID_COLUMN = "row_id"
REAL_LABEL = "real"
GENERATORS = tuple(f"G{i}" for i in range(1, 10))
METADATA_COLUMNS = (
    "row_id", "table_id", "source_file", "source_split",
    "source_sha256", "source_row_number",
)
BINARY_TARGET = "synthetic"
ATTRIBUTION_TARGET = "target_generator"
RESERVED = set(METADATA_COLUMNS) | {BINARY_TARGET, ATTRIBUTION_TARGET, *GENERATORS}


class TrainingDataBuildError(RuntimeError):
    """Raised when source data do not satisfy the fail-closed training contract."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _expected_members(table_ids: Iterable[str]) -> set[str]:
    return {f"train/{table_id}.csv" for table_id in table_ids}


def _validate_label_values(frame: pd.DataFrame, member: str) -> None:
    if LABEL_COLUMN not in frame.columns:
        raise TrainingDataBuildError(f"{member}: missing required '{LABEL_COLUMN}' column")
    if frame[LABEL_COLUMN].isna().any():
        raise TrainingDataBuildError(f"{member}: missing target labels")
    observed = set(frame[LABEL_COLUMN].astype(str).unique())
    allowed = {REAL_LABEL, *GENERATORS}
    unknown = sorted(observed - allowed)
    if unknown:
        raise TrainingDataBuildError(f"{member}: unknown labels {unknown}")
    if not observed:
        raise TrainingDataBuildError(f"{member}: no target labels")


def build_training_datasets(
    archive_path: str | Path,
    output_dir: str | Path,
    expected_tables: int = 38,
    table_ids: Iterable[str] | None = None,
) -> dict:
    """Create binary and generator-attribution CSVs plus provenance manifests.

    The input is the official competition ZIP. Only train/<table>.csv members
    are read. Test files and sample_submission are never used to construct labels.
    """
    archive_path, output_dir = Path(archive_path), Path(output_dir)
    if not archive_path.is_file():
        raise TrainingDataBuildError(f"archive not found: {archive_path}")
    ids = tuple(table_ids) if table_ids is not None else EXPECTED_TABLES
    if len(ids) != expected_tables:
        raise TrainingDataBuildError(
            f"expected {expected_tables} table IDs in configuration, received {len(ids)}"
        )
    if len(set(ids)) != len(ids):
        raise TrainingDataBuildError("duplicate table IDs in configuration")
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()

    table_frames: list[pd.DataFrame] = []
    source_manifest: list[dict] = []
    all_row_ids: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        expected = _expected_members(ids)
        missing = sorted(expected - names)
        if missing:
            raise TrainingDataBuildError(f"archive missing required training members: {missing}")
        for table_id in ids:
            member = f"train/{table_id}.csv"
            payload = archive.read(member)
            frame = pd.read_csv(__import__("io").BytesIO(payload))
            _validate_label_values(frame, member)
            if ROW_ID_COLUMN not in frame.columns:
                raise TrainingDataBuildError(f"{member}: missing '{ROW_ID_COLUMN}'")
            if frame[ROW_ID_COLUMN].isna().any():
                raise TrainingDataBuildError(f"{member}: null row_id values")
            if not frame[ROW_ID_COLUMN].is_unique:
                raise TrainingDataBuildError(f"{member}: duplicate row_id values")
            ids_as_text = frame[ROW_ID_COLUMN].astype(str)
            overlap = all_row_ids.intersection(ids_as_text.tolist())
            if overlap:
                raise TrainingDataBuildError(
                    f"{member}: row_id overlaps another training table: {sorted(overlap)[:5]}"
                )
            all_row_ids.update(ids_as_text.tolist())

            features = [c for c in frame.columns if c not in {ROW_ID_COLUMN, LABEL_COLUMN}]
            collisions = sorted(set(features) & RESERVED)
            if collisions:
                raise TrainingDataBuildError(
                    f"{member}: feature names collide with reserved metadata/targets: {collisions}"
                )
            labels = frame[LABEL_COLUMN].astype(str)
            synthetic = labels.ne(REAL_LABEL).astype("int8")
            source = pd.DataFrame({
                "row_id": frame[ROW_ID_COLUMN],
                "table_id": table_id,
                "source_file": member,
                "source_split": "train",
                "source_sha256": _sha256(payload),
                "source_row_number": range(1, len(frame) + 1),
            })
            for col in features:
                source[col] = frame[col]
            source[BINARY_TARGET] = synthetic
            source[ATTRIBUTION_TARGET] = labels.where(synthetic.eq(1), pd.NA)
            for generator in GENERATORS:
                source[generator] = (labels.eq(generator) & synthetic.eq(1)).astype("int8")
            table_frames.append(source)
            counts = labels.value_counts().to_dict()
            source_manifest.append({
                "table_id": table_id,
                "source_file": member,
                "source_sha256": _sha256(payload),
                "rows": int(len(frame)),
                "real_rows": int(labels.eq(REAL_LABEL).sum()),
                "synthetic_rows": int(synthetic.sum()),
                "generator_counts": {g: int(counts.get(g, 0)) for g in GENERATORS},
                "feature_columns": features,
            })

    if not table_frames:
        raise TrainingDataBuildError("no training tables were loaded")
    combined = pd.concat(table_frames, ignore_index=True, sort=False)
    feature_columns = sorted({
        col for item in source_manifest for col in item["feature_columns"]
    })
    # Stable output order: provenance, feature union, then targets.
    binary_columns = [
        *METADATA_COLUMNS, *feature_columns, ATTRIBUTION_TARGET, BINARY_TARGET
    ]
    attribution_columns = [
        *METADATA_COLUMNS, *feature_columns, ATTRIBUTION_TARGET, *GENERATORS
    ]
    binary = combined[binary_columns].copy()
    attribution = combined.loc[combined[BINARY_TARGET].eq(1), attribution_columns].copy()

    if binary.empty or attribution.empty:
        raise TrainingDataBuildError("binary or synthetic-only attribution dataset is empty")
    if not binary[BINARY_TARGET].isin([0, 1]).all():
        raise TrainingDataBuildError("binary target is not strictly binary")
    if not attribution[list(GENERATORS)].sum(axis=1).eq(1).all():
        raise TrainingDataBuildError("generator targets are not exactly one-hot")
    if attribution[ATTRIBUTION_TARGET].isna().any():
        raise TrainingDataBuildError("synthetic attribution rows have missing generator labels")

    output_dir.mkdir(parents=True, exist_ok=True)
    binary_path = output_dir / "binary_detection.csv"
    attribution_path = output_dir / "generator_attribution.csv"
    binary_tmp = output_dir / ".binary_detection.csv.tmp"
    attribution_tmp = output_dir / ".generator_attribution.csv.tmp"
    binary.to_csv(binary_tmp, index=False)
    attribution.to_csv(attribution_tmp, index=False)
    binary_tmp.replace(binary_path)
    attribution_tmp.replace(attribution_path)

    manifest = {
        "schema_version": "1.0",
        "builder": "dal_turing.training_data.builder",
        "source_archive": archive_path.name,
        "source_archive_sha256": archive_sha,
        "source_split_used": ["train"],
        "external_data_used": False,
        "test_rows_used": False,
        "training_enabled": False,
        "table_count": len(source_manifest),
        "binary_rows": int(len(binary)),
        "binary_real_rows": int(binary[BINARY_TARGET].eq(0).sum()),
        "binary_synthetic_rows": int(binary[BINARY_TARGET].eq(1).sum()),
        "attribution_rows": int(len(attribution)),
        "generator_counts": {
            g: int(attribution[ATTRIBUTION_TARGET].eq(g).sum()) for g in GENERATORS
        },
        "metadata_columns_excluded_from_features": list(METADATA_COLUMNS),
        "feature_columns": feature_columns,
        "binary_target": BINARY_TARGET,
        "attribution_targets": list(GENERATORS),
        "attribution_population": "synthetic_training_rows_only",
        "generator_encoding": "nine_independent_one_vs_rest_binary_targets; exactly one positive per source row",
        "tables": source_manifest,
        "outputs": {
            "binary_detection.csv": _sha256(binary_path.read_bytes()),
            "generator_attribution.csv": _sha256(attribution_path.read_bytes()),
        },
    }
    manifest_path = output_dir / "training_data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="official DAL competition ZIP")
    parser.add_argument("--output", type=Path, default=Path("data/training"))
    parser.add_argument("--expected-tables", type=int, default=38)
    args = parser.parse_args()
    try:
        result = build_training_datasets(
            args.archive, args.output, expected_tables=args.expected_tables
        )
    except (TrainingDataBuildError, zipfile.BadZipFile, pd.errors.ParserError) as exc:
        parser.exit(2, f"BLOCKED: {exc}\n")
    print(json.dumps({
        "status": "BUILT_NOT_TRAINED",
        "output": str(args.output),
        "binary_rows": result["binary_rows"],
        "attribution_rows": result["attribution_rows"],
        "feature_count": len(result["feature_columns"]),
        "archive_sha256": result["source_archive_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
