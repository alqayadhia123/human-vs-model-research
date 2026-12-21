"""Nine independent generator heads; scores are not normalized by softmax."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from dal_turing.detection.baselines import _row_dicts


class GeneratorAttributor:
    def __init__(self, *, generators=tuple(f"G{i}" for i in range(1, 10)), seed: int = 20261221, n_estimators: int = 300):
        self.generators = tuple(generators)
        self.seed = seed
        self.hasher = FeatureHasher(n_features=2**14, input_type="dict", alternate_sign=False)
        self.heads: dict[str, ExtraTreesClassifier] = {}
        self.undefined: list[str] = []
        self.n_estimators = n_estimators

    def fit(self, frame: pd.DataFrame, generator_labels):
        labels = np.asarray(generator_labels, dtype=object)
        if len(labels) != len(frame):
            raise ValueError("generator labels length must match frame")
        synthetic = pd.notna(labels) & (labels.astype(str) != "")
        x = self.hasher.transform(_row_dicts(frame.loc[synthetic]))
        y = labels[synthetic].astype(str)
        self.heads, self.undefined = {}, []
        for idx, generator in enumerate(self.generators):
            binary = (y == generator).astype(int)
            if len(np.unique(binary)) < 2:
                self.undefined.append(generator)
                continue
            head = ExtraTreesClassifier(
                n_estimators=self.n_estimators, min_samples_leaf=2, class_weight="balanced",
                n_jobs=-1, random_state=self.seed + idx,
            )
            head.fit(x, binary)
            self.heads[generator] = head
        return self

    def predict_scores(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = self.hasher.transform(_row_dicts(frame))
        scores = {}
        for generator in self.generators:
            if generator not in self.heads:
                scores[generator] = np.full(len(frame), np.nan)
            else:
                scores[generator] = self.heads[generator].predict_proba(x)[:, 1]
        return pd.DataFrame(scores, index=frame.index)
