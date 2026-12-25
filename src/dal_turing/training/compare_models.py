"""Fair, fold-cached comparison of ExtraTrees, LightGBM and CatBoost.

All three estimators receive the same fold-fitted sparse feature matrix and the
same LOTO train/validation rows. Test data are never read. Attribution remains
nine independent one-vs-rest binary heads; scores are not softmax-normalized.
"""
from __future__ import annotations

import argparse
import importlib.util
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from dal_turing.training.loto_baseline import GENERATORS, META, TARGETS

MODEL_NAMES = ("extratrees", "lightgbm", "catboost")


def _features(frame: pd.DataFrame, requested: list[str] | None = None) -> list[str]:
    columns = requested if requested is not None else list(frame.columns)
    result = [c for c in columns if c in frame.columns and c not in META | TARGETS]
    if not result:
        raise ValueError("No eligible model features remain")
    return result


def _normalise_categoricals(train: pd.DataFrame, valid: pd.DataFrame):
    x_train, x_valid = train.copy(), valid.copy()
    numeric = list(x_train.select_dtypes(include=["number", "bool"]).columns)
    categorical = [c for c in x_train.columns if c not in numeric]
    for col in numeric:
        # A column can be numeric in the training complement but contain a
        # non-numeric token only in the held-out table. Coerce it to missing;
        # the imputer is still fitted on training rows only.
        x_train[col] = pd.to_numeric(x_train[col], errors="coerce")
        x_valid[col] = pd.to_numeric(x_valid[col], errors="coerce")
    for col in categorical:
        x_train[col] = x_train[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
        x_valid[col] = x_valid[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
    return x_train, x_valid, numeric, categorical


def _transform_fold(train: pd.DataFrame, valid: pd.DataFrame):
    x_train, x_valid, numeric, categorical = _normalise_categoricals(train, valid)
    transformers = []
    if numeric:
        transformers.append(("num", SimpleImputer(strategy="median", keep_empty_features=True), numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2,
                                     max_categories=64, sparse_output=True)),
        ])
        transformers.append(("cat", cat_pipe, categorical))
    prep = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    started = time.perf_counter()
    xtr = prep.fit_transform(x_train)
    xva = prep.transform(x_valid)
    elapsed = time.perf_counter() - started
    return xtr, xva, elapsed, int(xtr.shape[1])


def _make_model(name: str, seed: int, trees: int, threads: int):
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=trees, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", random_state=seed, n_jobs=threads,
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=trees, learning_rate=0.05, num_leaves=31,
            max_depth=-1, min_child_samples=20, subsample=0.9,
            colsample_bytree=0.9, class_weight="balanced",
            random_state=seed, n_jobs=threads, verbosity=-1,
        )
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=trees, depth=6, learning_rate=0.05,
            loss_function="Logloss", eval_metric="AUC",
            auto_class_weights="Balanced", random_seed=seed,
            thread_count=threads, verbose=False, allow_writing_files=False,
        )
    raise ValueError(f"Unknown model: {name}")


def _probability(model, x) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if 1 not in classes:
        return np.zeros(x.shape[0], dtype=float)
    return np.asarray(model.predict_proba(x))[:, int(np.flatnonzero(classes == 1)[0])]


def _fit_one(name, x_train, y_train, x_valid, seed, trees, threads):
    y = np.asarray(y_train, dtype=np.int8)
    if np.unique(y).size < 2:
        return None, "training fold contains fewer than two target classes", 0.0
    model = _make_model(name, seed, trees, threads)
    started = time.perf_counter()
    model.fit(x_train, y)
    fit_seconds = time.perf_counter() - started
    scores = _probability(model, x_valid)
    if not np.isfinite(scores).all():
        raise ValueError(f"{name}: non-finite validation probabilities")
    return scores, None, fit_seconds


def run_comparison(
    binary_csv: str | Path,
    attribution_csv: str | Path,
    output_dir: str | Path,
    feature_columns_json: str | Path | None = None,
    models: tuple[str, ...] = MODEL_NAMES,
    seed: int = 20261225,
    trees: int = 300,
    threads: int = 2,
    max_folds: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the identical LOTO folds across the selected model families."""
    unknown = set(models) - set(MODEL_NAMES)
    if unknown or not models:
        raise ValueError(f"Invalid model selection: {sorted(unknown)}")
    missing = [m for m in models if m == "lightgbm" and importlib.util.find_spec("lightgbm") is None]
    missing += [m for m in models if m == "catboost" and importlib.util.find_spec("catboost") is None]
    if missing:
        raise RuntimeError(f"Optional model dependencies missing: {sorted(set(missing))}")

    binary, attribution = pd.read_csv(binary_csv), pd.read_csv(attribution_csv)
    required_binary = META | {"synthetic", "target_generator"}
    required_attr = META | {"target_generator", *GENERATORS}
    if absent := required_binary - set(binary.columns):
        raise ValueError(f"binary dataset missing columns: {sorted(absent)}")
    if absent := required_attr - set(attribution.columns):
        raise ValueError(f"attribution dataset missing columns: {sorted(absent)}")
    if binary["table_id"].isna().any() or attribution["table_id"].isna().any():
        raise ValueError("null table_id values")
    if not binary["synthetic"].isin([0, 1]).all():
        raise ValueError("synthetic target must be binary")
    if not attribution["target_generator"].isin(GENERATORS).all():
        raise ValueError("unknown attribution target")
    if not attribution[list(GENERATORS)].sum(axis=1).eq(1).all():
        raise ValueError("attribution labels must be exactly one-hot")
    if binary["row_id"].astype(str).duplicated().any():
        raise ValueError("duplicate binary row_id")
    if attribution["row_id"].astype(str).duplicated().any():
        raise ValueError("duplicate attribution row_id")

    requested = json.loads(Path(feature_columns_json).read_text()) if feature_columns_json else None
    feature_cols = _features(binary, requested)
    if feature_cols != _features(attribution, requested):
        raise ValueError("feature allowlists differ between tasks")
    tables = sorted(binary["table_id"].astype(str).unique())
    if max_folds is not None:
        if max_folds < 1:
            raise ValueError("max_folds must be >= 1")
        tables = tables[:max_folds]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_config = {
        "models": list(models), "seed": seed, "trees": trees, "threads": threads,
        "features": feature_cols, "tables": tables,
        "binary_sha256": hashlib.sha256(Path(binary_csv).read_bytes()).hexdigest(),
        "attribution_sha256": hashlib.sha256(Path(attribution_csv).read_bytes()).hexdigest(),
    }
    config_path = out / "comparison_checkpoint_config.json"
    if resume and config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != checkpoint_config:
            raise ValueError("resume configuration or input data hashes differ from checkpoint")
    else:
        config_path.write_text(json.dumps(checkpoint_config, indent=2), encoding="utf-8")

    def _load_checkpoint(name, columns):
        path = out / f"checkpoint_{name}.csv"
        return pd.read_csv(path) if resume and path.exists() else pd.DataFrame(columns=columns)

    metrics_checkpoint = _load_checkpoint("metrics", ["table_id", "model", "task", "generator", "auc", "defined", "reason"])
    timings_checkpoint = _load_checkpoint("timings", ["table_id", "model", "task", "preprocess_seconds", "fit_seconds", "prediction_rows", "blocked_reason"])
    predictions_checkpoint = _load_checkpoint("predictions", ["row_id", "table_id", "model", "task", "target", "score"])
    folds_checkpoint = _load_checkpoint("folds", ["held_out_table"])
    completed_tables = set(folds_checkpoint.get("held_out_table", pd.Series(dtype=str)).astype(str))
    metric_rows = metrics_checkpoint.to_dict("records")
    timing_rows = timings_checkpoint.to_dict("records")
    prediction_frames = [predictions_checkpoint] if not predictions_checkpoint.empty else []
    fold_rows = folds_checkpoint.to_dict("records")

    for fold_no, held_out in enumerate(tables, start=1):
        if held_out in completed_tables:
            continue
        b_train = binary[binary["table_id"].astype(str) != held_out]
        b_valid = binary[binary["table_id"].astype(str) == held_out]
        a_train = attribution[attribution["table_id"].astype(str) != held_out]
        a_valid = attribution[attribution["table_id"].astype(str) == held_out]

        # Preprocessing is fitted once per task/fold, then reused by all models
        # and all nine attribution heads. Validation rows never fit transforms.
        xb_tr, xb_va, b_prep_s, b_width = _transform_fold(
            b_train[feature_cols], b_valid[feature_cols])
        xa_tr, xa_va, a_prep_s, a_width = _transform_fold(
            a_train[feature_cols], a_valid[feature_cols]) if len(a_train) and len(a_valid) else (None, None, 0.0, 0)

        fold_rows.append({
            "held_out_table": held_out,
            "binary_train_rows": len(b_train), "binary_valid_rows": len(b_valid),
            "attribution_train_rows": len(a_train), "attribution_valid_rows": len(a_valid),
            "binary_feature_width": b_width, "attribution_feature_width": a_width,
            "binary_preprocess_seconds": b_prep_s, "attribution_preprocess_seconds": a_prep_s,
        })

        for model_name in models:
            model_seed = seed + fold_no
            b_scores, b_reason, b_fit_s = _fit_one(
                model_name, xb_tr, b_train["synthetic"], xb_va, model_seed, trees, threads)
            timing_rows.append({"table_id": held_out, "model": model_name, "task": "detection",
                                "preprocess_seconds": b_prep_s, "fit_seconds": b_fit_s,
                                "prediction_rows": len(b_valid), "blocked_reason": b_reason})
            if b_scores is not None:
                pred = b_valid[["row_id", "table_id"]].copy()
                pred["model"], pred["task"], pred["target"], pred["score"] = model_name, "detection", "synthetic", b_scores
                prediction_frames.append(pred)
                labels = b_valid["target_generator"].fillna("real").astype(str)
                for generator in GENERATORS:
                    mask = labels.isin(["real", generator]).to_numpy()
                    y_pair = labels.loc[mask].eq(generator).astype(int)
                    defined = y_pair.nunique() == 2
                    auc = float(roc_auc_score(y_pair, b_scores[mask])) if defined else None
                    metric_rows.append({"table_id": held_out, "model": model_name,
                                        "task": "detection", "generator": generator,
                                        "auc": auc, "defined": defined,
                                        "reason": None if defined else "held-out table lacks real/generator pair"})

            for generator in GENERATORS:
                y_train = a_train[generator].astype(int)
                if xa_tr is None:
                    scores, reason, fit_s = None, "no synthetic rows in training or validation fold", 0.0
                else:
                    scores, reason, fit_s = _fit_one(
                        model_name, xa_tr, y_train, xa_va, model_seed, trees, threads)
                timing_rows.append({"table_id": held_out, "model": model_name,
                                    "task": f"attribution:{generator}",
                                    "preprocess_seconds": a_prep_s, "fit_seconds": fit_s,
                                    "prediction_rows": len(a_valid), "blocked_reason": reason})
                if scores is None:
                    metric_rows.append({"table_id": held_out, "model": model_name,
                                        "task": "attribution", "generator": generator,
                                        "auc": None, "defined": False, "reason": reason})
                    continue
                pred = a_valid[["row_id", "table_id"]].copy()
                pred["model"], pred["task"], pred["target"], pred["score"] = model_name, "attribution", generator, scores
                prediction_frames.append(pred)
                y_valid = a_valid[generator].astype(int)
                defined = y_valid.nunique() == 2
                auc = float(roc_auc_score(y_valid, scores)) if defined else None
                metric_rows.append({"table_id": held_out, "model": model_name,
                                    "task": "attribution", "generator": generator,
                                    "auc": auc, "defined": defined,
                                    "reason": None if defined else "held-out table lacks positive or negative class"})

        # Durable fold checkpoint: a timeout after this point does not discard
        # completed folds. Resume is guarded by an exact config fingerprint.
        pd.DataFrame(metric_rows).to_csv(out / "checkpoint_metrics.csv", index=False)
        pd.DataFrame(timing_rows).to_csv(out / "checkpoint_timings.csv", index=False)
        (pd.concat(prediction_frames, ignore_index=True) if prediction_frames else
         pd.DataFrame(columns=["row_id", "table_id", "model", "task", "target", "score"])
         ).to_csv(out / "checkpoint_predictions.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(out / "checkpoint_folds.csv", index=False)

    metrics = pd.DataFrame(metric_rows)
    timings = pd.DataFrame(timing_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    metrics.to_csv(out / "comparison_metrics.csv", index=False)
    timings.to_csv(out / "comparison_timings.csv", index=False)
    predictions.to_csv(out / "comparison_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "comparison_folds.csv", index=False)

    summaries = []
    for model_name in models:
        row = {"model": model_name}
        for task in ("detection", "attribution"):
            part = metrics[(metrics["model"] == model_name) & (metrics["task"] == task)]
            valid_auc = part.loc[part["defined"] & part["auc"].notna(), "auc"]
            row[f"{task}_mean_auc"] = float(valid_auc.mean()) if len(valid_auc) else None
            row[f"{task}_defined_pairs"] = int(len(valid_auc))
            row[f"{task}_undefined_pairs"] = int(len(part) - len(valid_auc))
        row["provisional_equal_weight_mean"] = (
            0.5 * row["detection_mean_auc"] + 0.5 * row["attribution_mean_auc"]
            if row["detection_mean_auc"] is not None and row["attribution_mean_auc"] is not None
            else None
        )
        summaries.append(row)
    summary = {
        "protocol": "identical_leave_one_table_out_folds",
        "models": list(models), "folds_requested": len(tables),
        "folds_completed": len(fold_rows), "features": feature_cols,
        "estimators_or_iterations": trees, "threads_per_model": threads,
        "preprocessing": "fold-fitted once per task/fold and shared across model families",
        "attribution": "nine independent one-vs-rest heads; no softmax",
        "summary": summaries,
        "aggregation_warning": "Equal-weight mean over defined table-generator AUC pairs is provisional; do not call it the official competition score until official aggregation is verified.",
        "test_rows_used": False, "external_data_used": False, "submission_created": False,
    }
    (out / "comparison_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/model_comparison"))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore checkpoints only when using a fresh output directory.")
    args = parser.parse_args()
    report = run_comparison(
        args.binary, args.attribution, args.output, args.features,
        tuple(args.models), args.seed, args.trees, args.threads, args.max_folds,
        not args.no_resume)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
