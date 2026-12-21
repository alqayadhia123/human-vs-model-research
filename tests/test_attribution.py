import numpy as np
import pandas as pd

from dal_turing.attribution import GeneratorAttributor


def test_attribution_keeps_independent_scores_and_missing_class_undefined():
    frame = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "kind": ["a", "b", "a", "b", "c", "c"]})
    labels = ["G1", "G2", "G1", "G2", "G1", "G2"]
    model = GeneratorAttributor(generators=("G1", "G2", "G3"), seed=7, n_estimators=20).fit(frame, labels)
    scores = model.predict_scores(frame)
    assert list(scores.columns) == ["G1", "G2", "G3"]
    assert scores["G3"].isna().all()
    assert np.isfinite(scores[["G1", "G2"]].to_numpy()).all()
