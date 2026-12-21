import numpy as np
import pandas as pd

from dal_turing.detection import TrigramDetector, HashedExtraTreesDetector


def test_detection_baselines_fit_and_score():
    frame = pd.DataFrame({"value": ["real aa", "real ab", "fake xx", "fake xy", "real ac", "fake xz"]})
    labels = [0, 0, 1, 1, 0, 1]
    for model in (TrigramDetector(seed=3), HashedExtraTreesDetector(seed=3, n_estimators=20, n_features=256)):
        model.fit(frame, labels)
        scores = model.predict_proba(frame)
        assert scores.shape == (len(frame),)
        assert np.isfinite(scores).all()
        assert ((scores >= 0) & (scores <= 1)).all()
