"""Metrics that keep detection and generator attribution separate."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score


def binary_metrics(y_true, scores) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(scores, dtype=float)
    valid = np.isfinite(p)
    y, p = y[valid], p[valid]
    if len(np.unique(y)) < 2:
        return {"roc_auc": None, "average_precision": None, "balanced_accuracy": None, "brier_score": None, "n": int(len(y)), "status": "undefined_single_class"}
    pred = (p >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier_score": float(brier_score_loss(y, p)),
        "n": int(len(y)),
        "status": "ok",
    }
