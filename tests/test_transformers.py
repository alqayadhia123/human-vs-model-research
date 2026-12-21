import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from dal_turing.detection.transformers import TextTransformerDetector, TableTransformerDetector


def test_text_transformer_smoke():
    frame = pd.DataFrame({"text": ["human alpha", "human beta", "model xray", "model yankee"]})
    y = [0, 0, 1, 1]
    model = TextTransformerDetector(max_length=64, d_model=16, nhead=4, layers=1, epochs=1, batch_size=2, seed=2)
    model.fit(frame, y)
    scores = model.predict_proba(frame)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()


def test_table_transformer_smoke_and_schema_guard():
    frame = pd.DataFrame({"amount": [1.0, 2.0, 8.0, 9.0], "kind": ["a", "b", "x", "y"]})
    y = [0, 0, 1, 1]
    model = TableTransformerDetector(d_model=16, nhead=4, layers=1, epochs=1, batch_size=2, seed=2)
    model.fit(frame, y)
    assert model.predict_proba(frame).shape == (4,)
    with pytest.raises(ValueError):
        model.predict_proba(frame[["kind", "amount"]])
