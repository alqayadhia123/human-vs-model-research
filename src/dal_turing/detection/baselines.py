"""Table-agnostic detection baselines with train-only fitting."""
from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def _row_text(frame: pd.DataFrame, *, seed: int) -> list[str]:
    rng = random.Random(seed)
    texts = []
    for row in frame.to_dict(orient="records"):
        items = [f"{str(k)}={str(v)}" for k, v in row.items()]
        rng.shuffle(items)
        texts.append(" | ".join(items))
    return texts


def _row_dicts(frame: pd.DataFrame) -> list[dict[str, float]]:
    rows = []
    for record in frame.to_dict(orient="records"):
        features: dict[str, float] = {}
        numeric_values = []
        for key, value in record.items():
            if pd.isna(value):
                features[f"{key}::__MISSING__"] = 1.0
                continue
            if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
                number = float(value)
                if np.isfinite(number):
                    features[f"{key}::__NUM__"] = number
                    numeric_values.append(number)
                else:
                    features[f"{key}::__NONFINITE__"] = 1.0
            else:
                features[f"{key}::={str(value)[:160]}"] = 1.0
        if numeric_values:
            arr = np.asarray(numeric_values, dtype=float)
            features["__row_numeric_mean__"] = float(np.mean(arr))
            features["__row_numeric_std__"] = float(np.std(arr))
            features["__row_numeric_min__"] = float(np.min(arr))
            features["__row_numeric_max__"] = float(np.max(arr))
        rows.append(features)
    return rows


class TrigramDetector:
    """COLING-inspired character-trigram logistic regression baseline."""
    def __init__(self, *, seed: int = 20261221, max_features: int = 200_000):
        self.seed = seed
        self.model = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(3, 3), max_features=max_features, min_df=1),
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
        )

    def fit(self, frame: pd.DataFrame, labels: Iterable[int]):
        y = np.asarray(list(labels), dtype=int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("binary training labels must contain both 0 and 1")
        self.model.fit(_row_text(frame, seed=self.seed), y)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_row_text(frame, seed=self.seed))[:, 1]


class HashedExtraTreesDetector:
    """Nonlinear table-agnostic baseline using hashed row-level features."""
    def __init__(self, *, seed: int = 20261221, n_estimators: int = 400, n_features: int = 2**14):
        self.hasher = FeatureHasher(n_features=n_features, input_type="dict", alternate_sign=False)
        self.model = ExtraTreesClassifier(
            n_estimators=n_estimators, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed,
        )

    def fit(self, frame: pd.DataFrame, labels: Iterable[int]):
        y = np.asarray(list(labels), dtype=int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("binary training labels must contain both 0 and 1")
        self.model.fit(self.hasher.transform(_row_dicts(frame)), y)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.hasher.transform(_row_dicts(frame)))[:, 1]
