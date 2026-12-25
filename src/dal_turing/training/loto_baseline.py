"""Leakage-aware LOTO baseline for DAL detection and generator attribution.

Uses only builder outputs derived from official train tables. This module does not
read test labels, submit predictions, or claim official-metric equivalence until
the competition evaluator's aggregation is independently confirmed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GENERATORS = tuple(f"G{i}" for i in range(1, 10))
META = {
    "row_id", "table_id", "source_file", "source_split",
    "source_sha256", "source_row_number",
}
TARGETS = {"synthetic", "target_generator", *GENERATORS}


def _feature_columns(frame: pd.DataFrame, requested: list[str] | None = None) -> list[str]:
    candidates = requested if requested is not None else list(frame.columns)
    columns = [c for c in candidates if c in frame.columns and c not in META | TARGETS]
    if not columns:
        raise ValueError("No eligible feature columns remain after metadata/target exclusion")
    return columns


def _pipeline(x: pd.DataFrame, seed: int, n_estimators: int) -> Pipeline:
    numeric = list(x.select_dtypes(include=["number", "bool"]).columns)
    categorical = [c for c in x.columns if c not in numeric]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                      keep_empty_features=True)),
            ("scale", StandardScaler(with_mean=False)),
        ])
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2,
                                     max_categories=64, sparse_output=True)),
        ])
        transformers.append(("categorical", categorical_pipe, categorical))
    prep = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    model = ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", prep), ("model", model)])


def _positive_probability(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    classes = model.named_steps["model"].classes_
    if 1 not in classes:
        return np.zeros(len(x), dtype=float)
    index = int(np.flatnonzero(classes == 1)[0])
    return model.predict_proba(x)[:, index]


def _fit_score(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int,
    n_estimators: int,
) -> tuple[np.ndarray | None, str | None]:
    y_train = train[target].astype(int)
    if y_train.nunique() < 2:
        return None, "training fold contains fewer than two target classes"
    if valid.empty:
        return None, "validation fold contains no rows"
    x_train = train[feature_cols].copy()
    x_valid = valid[feature_cols].copy()
    numeric_columns = set(x_train.select_dtypes(include=["number", "bool"]).columns)
    categorical_columns = [c for c in feature_cols if c not in numeric_columns]
    # A feature may mix strings and numbers across source tables. Normalize only
    # categorical values, using training-fold types, before fitting OneHotEncoder.
    for column in categorical_columns:
        x_train[column] = x_train[column].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )
        x_valid[column] = x_valid[column].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )
    model = _pipeline(x_train, seed, n_estimators)
    model.fit(x_train, y_train)
    return _positive_probability(model, x_valid), None


def run_loto(
    binary_csv: str | Path,
    attribution_csv: str | Path,
    output_dir: str | Path,
    feature_columns_json: str | Path | None = None,
    seed: int = 20261221,
    n_estimators: int = 200,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Run table-held-out detection and nine independent OVR attribution heads."""
    binary = pd.read_csv(binary_csv)
    attribution = pd.read_csv(attribution_csv)
    required_binary = META | {"synthetic", "target_generator"}
    required_attr = META | {"target_generator", *GENERATORS}
    if missing := required_binary - set(binary.columns):
        raise ValueError(f"binary dataset missing columns: {sorted(missing)}")
    if missing := required_attr - set(attribution.columns):
        raise ValueError(f"attribution dataset missing columns: {sorted(missing)}")
    if binary["table_id"].isna().any() or attribution["table_id"].isna().any():
        raise ValueError("table_id metadata contains null values")
    if not binary["synthetic"].isin([0, 1]).all():
        raise ValueError("binary target must contain only 0/1")
    if not attribution["target_generator"].isin(GENERATORS).all():
        raise ValueError("attribution target contains unknown generator labels")
    if not attribution[list(GENERATORS)].sum(axis=1).eq(1).all():
        raise ValueError("attribution labels are not exactly one-hot")
    if binary["row_id"].astype(str).duplicated().any():
        raise ValueError("binary row_id values are not unique")
    if attribution["row_id"].astype(str).duplicated().any():
        raise ValueError("attribution row_id values are not unique")

    requested = None
    if feature_columns_json:
        requested = json.loads(Path(feature_columns_json).read_text(encoding="utf-8"))
    feature_cols = _feature_columns(binary, requested)
    attr_features = _feature_columns(attribution, requested)
    if feature_cols != attr_features:
        raise ValueError("binary and attribution feature allowlists differ")

    tables = sorted(binary["table_id"].astype(str).unique())
    if max_folds is not None:
        if max_folds < 1:
            raise ValueError("max_folds must be >= 1")
        tables = tables[:max_folds]

    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for fold_number, held_out in enumerate(tables, start=1):
        b_train = binary[binary["table_id"].astype(str) != held_out]
        b_valid = binary[binary["table_id"].astype(str) == held_out]
        b_scores, b_reason = _fit_score(
            b_train, b_valid, feature_cols, "synthetic", seed + fold_number,
            n_estimators,
        )
        if b_scores is not None:
            pred = b_valid[["row_id", "table_id"]].copy()
            pred["target"] = "synthetic"
            pred["score"] = b_scores
            prediction_frames.append(pred)

        a_train = attribution[attribution["table_id"].astype(str) != held_out]
        a_valid = attribution[attribution["table_id"].astype(str) == held_out]
        attribution_trained = 0
        for generator in GENERATORS:
            scores, reason = _fit_score(
                a_train, a_valid, feature_cols, generator, seed + fold_number,
                n_estimators,
            )
            if scores is None:
                metric_rows.append({
                    "table_id": held_out, "generator": generator,
                    "task": "attribution", "auc": None, "defined": False,
                    "reason": reason,
                })
                continue
            attribution_trained += 1
            pred = a_valid[["row_id", "table_id"]].copy()
            pred["target"] = generator
            pred["score"] = scores
            prediction_frames.append(pred)

        fold_rows.append({
            "held_out_table": held_out,
            "binary_train_rows": int(len(b_train)),
            "binary_valid_rows": int(len(b_valid)),
            "binary_model_trained": b_scores is not None,
            "binary_block_reason": b_reason,
            "attribution_train_rows": int(len(a_train)),
            "attribution_valid_rows": int(len(a_valid)),
            "attribution_heads_trained": attribution_trained,
        })

        # Detection AUC: one generator against real rows, separately per table.
        if b_scores is not None:
            labels = b_valid["target_generator"].fillna("real").astype(str)
            for generator in GENERATORS:
                mask = labels.isin(["real", generator])
                y_pair = labels.loc[mask].eq(generator).astype(int)
                defined = y_pair.nunique() == 2
                auc = float(roc_auc_score(y_pair, b_scores[mask.to_numpy()])) if defined else None
                metric_rows.append({
                    "table_id": held_out, "generator": generator,
                    "task": "detection", "auc": auc, "defined": defined,
                    "reason": None if defined else "table has no real-vs-generator pair",
                })

        # Attribution AUC: one generator against all other synthetic labels.
        for generator in GENERATORS:
            if generator not in a_train[generator].unique() and int(a_train[generator].sum()) == 0:
                train_reason = "generator absent from LOTO training complement"
            else:
                train_reason = None
            if train_reason:
                continue
            model_pred = next(
                (p for p in reversed(prediction_frames)
                 if p["table_id"].astype(str).eq(held_out).all()
                 and p["target"].eq(generator).all()),
                None,
            )
            if model_pred is None or a_valid.empty:
                continue
            y_pair = a_valid[generator].astype(int)
            defined = y_pair.nunique() == 2
            auc = float(roc_auc_score(y_pair, model_pred["score"])) if defined else None
            metric_rows.append({
                "table_id": held_out, "generator": generator,
                "task": "attribution", "auc": auc, "defined": defined,
                "reason": None if defined else "held-out table lacks positive or negative attribution rows",
            })

    metrics = pd.DataFrame(metric_rows)
    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames else pd.DataFrame(columns=["row_id", "table_id", "target", "score"])
    )
    if not predictions.empty:
        if not np.isfinite(predictions["score"]).all():
            raise ValueError("non-finite validation predictions")
        if not predictions["score"].between(0, 1).all():
            raise ValueError("validation scores outside [0,1]")

    defined = metrics[metrics["defined"] & metrics["auc"].notna()] if not metrics.empty else metrics
    detection = defined.loc[defined["task"] == "detection", "auc"]
    attribution_auc = defined.loc[defined["task"] == "attribution", "auc"]
    det_mean = float(detection.mean()) if len(detection) else None
    attr_mean = float(attribution_auc.mean()) if len(attribution_auc) else None
    score = (
        0.5 * det_mean + 0.5 * attr_mean
        if det_mean is not None and attr_mean is not None else None
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "loto_predictions.csv", index=False)
    metrics.to_csv(out / "loto_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "loto_folds.csv", index=False)
    report = {
        "protocol": "leave_one_table_out",
        "model": "ExtraTreesClassifier with fold-fitted imputation and one-hot encoding",
        "feature_columns": feature_cols,
        "metadata_excluded": sorted(META),
        "n_estimators": n_estimators,
        "seed": seed,
        "folds_requested": len(tables),
        "folds_completed": len(fold_rows),
        "defined_detection_pairs": int(len(detection)),
        "defined_attribution_pairs": int(len(attribution_auc)),
        "mean_detection_auc": det_mean,
        "mean_attribution_auc": attr_mean,
        "provisional_weighted_mean": score,
        "aggregation_warning": "Configured mean-over-defined-pairs; verify against official evaluator before treating as competition score.",
        "test_rows_used": False,
        "external_data_used": False,
        "submission_created": False,
    }
    (out / "loto_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/loto_baseline"))
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--estimators", type=int, default=200)
    parser.add_argument("--max-folds", type=int, default=None,
                        help="Optional development limit; omit for all tables.")
    args = parser.parse_args()
    report = run_loto(
        args.binary, args.attribution, args.output, args.features,
        args.seed, args.estimators, args.max_folds,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
