"""Fit the selected LOTO winner on all train rows and create a validated submission.

Only train/<Txx>.csv labels are used for fitting. Test rows are used only for
feature transformation and inference. The model is selected from the LOTO
comparison report's provisional equal-weight mean; the report preserves the
warning that this is not confirmed as the official evaluator aggregation.
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from dal_turing.training.compare_models import (
    GENERATORS, _make_model, _transform_fold,
)
from dal_turing.validation import EXPECTED_COLUMNS, validate_submission

TABLE_IDS = tuple(f"T{i:02d}" for i in range(1, 39))
FORBIDDEN_TEST_TARGETS = {"label", "synthetic", *GENERATORS}


def select_model(report_path: str | Path) -> tuple[str, dict]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report.get("protocol") != "identical_leave_one_table_out_folds":
        raise ValueError("comparison report does not use the required identical LOTO protocol")
    summaries = report.get("summary", [])
    by_name = {row.get("model"): row for row in summaries}
    candidates = []
    for name in ("extratrees", "lightgbm", "catboost"):
        row = by_name.get(name)
        if not row:
            continue
        score = row.get("provisional_equal_weight_mean")
        if score is None:
            continue
        if not row.get("detection_defined_pairs") or not row.get("attribution_defined_pairs"):
            continue
        candidates.append((float(score), name, row))
    if not candidates:
        raise ValueError("no model has defined detection and attribution LOTO metrics")
    # Stable tie break: preserve the order ExtraTrees, LightGBM, CatBoost.
    candidates.sort(key=lambda item: (-item[0], ("extratrees", "lightgbm", "catboost").index(item[1])))
    _, selected, details = candidates[0]
    return selected, {
        "selected_model": selected,
        "selection_basis": "highest provisional equal-weight mean of defined LOTO task means",
        "selected_summary": details,
        "warning": report.get("aggregation_warning"),
        "official_metric_verified": False,
    }


def _read_test_and_sample(archive_path: str | Path):
    test_frames = []
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        required = {f"test/{table_id}.csv" for table_id in TABLE_IDS}
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"archive missing required test members: {missing}")
        sample_candidates = [
            n for n in names
            if Path(n).name.lower() in {"sample_submission.csv", "sample_submission (1).csv"}
        ]
        if len(sample_candidates) != 1:
            raise ValueError(f"expected exactly one sample submission CSV, found {sample_candidates}")
        sample = pd.read_csv(archive.open(sample_candidates[0]), dtype={"row_id": "string"})
        if list(sample.columns) != EXPECTED_COLUMNS:
            raise ValueError(
                f"sample schema mismatch: expected {EXPECTED_COLUMNS}, got {list(sample.columns)}"
            )
        for table_id in TABLE_IDS:
            member = f"test/{table_id}.csv"
            frame = pd.read_csv(archive.open(member), dtype={"row_id": "string"})
            if "row_id" not in frame.columns:
                raise ValueError(f"{member}: missing row_id")
            if frame["row_id"].isna().any() or frame["row_id"].duplicated().any():
                raise ValueError(f"{member}: null or duplicate row_id")
            collisions = sorted(FORBIDDEN_TEST_TARGETS & set(frame.columns))
            if collisions:
                raise ValueError(f"{member}: target-like columns in test data: {collisions}")
            frame.insert(1, "table_id", table_id)
            test_frames.append(frame)
    test = pd.concat(test_frames, ignore_index=True, sort=False)
    if test["row_id"].duplicated().any():
        raise ValueError("test row_id overlaps across tables")
    if sample["row_id"].isna().any() or sample["row_id"].duplicated().any():
        raise ValueError("sample row_id must be non-null and unique")
    if set(test["row_id"].astype(str)) != set(sample["row_id"].astype(str)):
        raise ValueError("test row_id set does not exactly match sample submission")
    return test, sample


def _fit_predict(model_name, x_train, y_train, x_test, seed, trees, threads):
    y = np.asarray(y_train, dtype=np.int8)
    if np.unique(y).size < 2:
        return np.zeros(x_test.shape[0], dtype=float), {
            "trained": False, "reason": "target has fewer than two classes in full training data"
        }
    model = _make_model(model_name, seed, trees, threads)
    started = time.perf_counter()
    model.fit(x_train, y)
    fit_seconds = time.perf_counter() - started
    classes = np.asarray(model.classes_)
    if 1 not in classes:
        scores = np.zeros(x_test.shape[0], dtype=float)
    else:
        scores = np.asarray(model.predict_proba(x_test))[:, int(np.flatnonzero(classes == 1)[0])]
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError(f"{model_name}: invalid prediction scores")
    return scores, {"trained": True, "fit_seconds": fit_seconds}


def create_submission(
    archive_path: str | Path,
    binary_csv: str | Path,
    attribution_csv: str | Path,
    feature_columns_json: str | Path,
    comparison_report: str | Path,
    output_dir: str | Path,
    seed: int = 20261225,
    trees: int = 300,
    threads: int = 2,
) -> dict:
    selected, selection = select_model(comparison_report)
    binary = pd.read_csv(binary_csv, dtype={"row_id": "string"})
    attribution = pd.read_csv(attribution_csv, dtype={"row_id": "string"})
    features = json.loads(Path(feature_columns_json).read_text(encoding="utf-8"))
    if not features or any(c in {"row_id", "table_id", "source_file", "source_split",
                                  "source_sha256", "source_row_number", "synthetic",
                                  "target_generator", *GENERATORS} for c in features):
        raise ValueError("feature allowlist is empty or includes metadata/targets")
    if not set(features).issubset(binary.columns) or not set(features).issubset(attribution.columns):
        raise ValueError("feature allowlist is not present in both training datasets")
    if binary["table_id"].nunique() != 38:
        raise ValueError("expected all 38 training tables")
    test, sample = _read_test_and_sample(archive_path)
    x_test = test.reindex(columns=features)

    xb_train, xb_test, binary_prep_seconds, binary_width = _transform_fold(
        binary[features], x_test
    )
    binary_scores, binary_fit = _fit_predict(
        selected, xb_train, binary["synthetic"], xb_test, seed, trees, threads
    )

    xa_train, xa_test, attribution_prep_seconds, attribution_width = _transform_fold(
        attribution[features], x_test
    )
    generator_scores = {}
    generator_fit = {}
    for index, generator in enumerate(GENERATORS, start=1):
        scores, fit_info = _fit_predict(
            selected, xa_train, attribution[generator], xa_test,
            seed + index, trees, threads,
        )
        generator_scores[generator] = scores
        generator_fit[generator] = fit_info

    prediction = pd.DataFrame({
        "row_id": test["row_id"].astype(str),
        "synthetic": binary_scores,
        **generator_scores,
    })
    prediction = sample[["row_id"]].astype({"row_id": "string"}).merge(
        prediction, on="row_id", how="left", validate="one_to_one", sort=False
    )
    prediction = prediction[EXPECTED_COLUMNS]
    if prediction.isna().any().any():
        raise ValueError("submission contains missing predictions after row_id alignment")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    submission_path = out / "submission.csv"
    prediction.to_csv(submission_path, index=False)
    validation = validate_submission(submission_path, _write_sample(sample, out / "sample_submission.csv"))
    manifest = {
        "status": "CREATED_AND_VALIDATED",
        "submission_file": submission_path.name,
        "selected_model": selected,
        "selection": selection,
        "seed": seed,
        "trees_or_iterations": trees,
        "threads": threads,
        "train_rows": int(len(binary)),
        "synthetic_train_rows": int(len(attribution)),
        "test_rows": int(len(test)),
        "test_tables": int(test["table_id"].nunique()),
        "binary_feature_width": binary_width,
        "attribution_feature_width": attribution_width,
        "binary_preprocessing_seconds": binary_prep_seconds,
        "attribution_preprocessing_seconds": attribution_prep_seconds,
        "binary_fit": binary_fit,
        "attribution_fit": generator_fit,
        "validation": validation,
        "test_labels_used": False,
        "external_data_used": False,
        "kaggle_submission_sent": False,
        "generator_scores_sum_to_one_required": False,
    }
    (out / "submission_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _write_sample(sample: pd.DataFrame, path: Path) -> Path:
    sample.to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--comparison-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission"))
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    report = create_submission(
        args.archive, args.binary, args.attribution, args.features,
        args.comparison_report, args.output, args.seed, args.trees, args.threads,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
