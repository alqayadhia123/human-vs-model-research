"""Optional PyTorch Transformer detectors; all vocabularies/statistics fit on training rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def _torch_modules():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("Install the optional deep dependencies with: pip install -e '.[deep]'") from exc
    return torch, nn


def _fit_binary(model, torch, x, y, *, epochs, batch_size, learning_rate, seed):
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("binary training labels must contain both 0 and 1")
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=generator)
        for start in range(0, len(y), batch_size):
            indices = order[start:start + batch_size]
            batch = tuple(t[indices] for t in x)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batch)
            loss = loss_fn(logits.reshape(-1), y[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    return model


class TextTransformerDetector:
    """Character-token Transformer with a CLS binary classification head."""
    def __init__(self, *, max_length=512, d_model=96, nhead=4, layers=2,
                 epochs=8, batch_size=64, learning_rate=2e-4, seed=20261221):
        self.max_length, self.d_model, self.nhead, self.layers = max_length, d_model, nhead, layers
        self.epochs, self.batch_size = epochs, batch_size
        self.learning_rate, self.seed = learning_rate, seed
        self.vocab = None
        self.model = None
        self.torch = None

    def _texts(self, frame):
        rows = []
        for record in frame.to_dict(orient="records"):
            rows.append(" | ".join(f"{k}={v}" for k, v in record.items()))
        return rows

    def _encode(self, frame):
        torch = self.torch
        encoded = np.zeros((len(frame), self.max_length), dtype=np.int64)
        for i, text in enumerate(self._texts(frame)):
            ids = [2] + [self.vocab.get(ch, 1) for ch in text[:self.max_length - 2]] + [3]
            encoded[i, :len(ids)] = ids
        return torch.as_tensor(encoded, dtype=torch.long)

    def fit(self, frame: pd.DataFrame, labels):
        torch, nn = _torch_modules()
        self.torch = torch
        y = np.asarray(labels, dtype=np.float32)
        if len(frame) != len(y):
            raise ValueError("labels length must match frame")
        if self.max_length < 8 or self.d_model % self.nhead:
            raise ValueError("max_length must be >= 8 and d_model divisible by nhead")
        texts = self._texts(frame)
        alphabet = sorted({ch for text in texts for ch in text})
        self.vocab = {ch: i + 4 for i, ch in enumerate(alphabet)}
        x = self._encode(frame)
        target = torch.as_tensor(y, dtype=torch.float32)

        class Network(nn.Module):
            def __init__(self, vocab_size, max_length, d_model, nhead, layers):
                super().__init__()
                self.token = nn.Embedding(vocab_size, d_model, padding_idx=0)
                self.position = nn.Embedding(max_length, d_model)
                layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                                   dropout=0.1, batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
                self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
            def forward(self, ids):
                positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
                hidden = self.token(ids) + self.position(positions)
                hidden = self.encoder(hidden, src_key_padding_mask=(ids == 0))
                return self.head(hidden[:, 0]).squeeze(-1)

        self.model = Network(len(self.vocab) + 4, self.max_length, self.d_model, self.nhead, self.layers)
        self.model = _fit_binary(self.model, torch, (x,), target, epochs=self.epochs,
                                 batch_size=self.batch_size, learning_rate=self.learning_rate, seed=self.seed)
        return self

    def predict_proba(self, frame):
        if self.model is None:
            raise RuntimeError("fit must be called before predict_proba")
        self.model.eval()
        with self.torch.no_grad():
            logits = self.model(self._encode(frame))
            return self.torch.sigmoid(logits).cpu().numpy()


class TableTransformerDetector:
    """Typed-column Transformer with train-fitted numeric quantiles and category vocabularies."""
    def __init__(self, *, d_model=96, nhead=4, layers=2, epochs=8, batch_size=64,
                 learning_rate=2e-4, seed=20261221):
        self.d_model, self.nhead, self.layers = d_model, nhead, layers
        self.epochs, self.batch_size = epochs, batch_size
        self.learning_rate, self.seed = learning_rate, seed
        self.columns = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.quantiles = {}
        self.category_maps = {}
        self.model = None
        self.torch = None

    def _transform(self, frame):
        torch = self.torch
        if list(frame.columns) != self.columns:
            raise ValueError("inference columns/order must match the fitted training schema")
        numeric = np.zeros((len(frame), len(self.numeric_columns), 2), dtype=np.float32)
        for j, column in enumerate(self.numeric_columns):
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            missing = ~np.isfinite(values)
            q = self.quantiles[column]
            scaled = np.zeros(len(values), dtype=np.float32)
            if len(q) > 1:
                valid = ~missing
                scaled[valid] = np.interp(values[valid], q, np.linspace(0.0, 1.0, len(q))).astype(np.float32)
            numeric[:, j, 0] = scaled
            numeric[:, j, 1] = missing.astype(np.float32)
        categorical = np.zeros((len(frame), len(self.categorical_columns)), dtype=np.int64)
        for j, column in enumerate(self.categorical_columns):
            mapping = self.category_maps[column]
            values = frame[column].where(frame[column].notna(), "__MISSING__").astype(str)
            categorical[:, j] = [mapping.get(v, 0) for v in values]
        return (torch.as_tensor(numeric, dtype=torch.float32),
                torch.as_tensor(categorical, dtype=torch.long))

    def fit(self, frame: pd.DataFrame, labels):
        torch, nn = _torch_modules()
        self.torch = torch
        y = np.asarray(labels, dtype=np.float32)
        if len(frame) != len(y) or frame.shape[1] == 0:
            raise ValueError("non-empty frame and matching labels are required")
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.columns = list(frame.columns)
        self.numeric_columns = [c for c in self.columns if is_numeric_dtype(frame[c])]
        self.categorical_columns = [c for c in self.columns if c not in self.numeric_columns]
        for column in self.numeric_columns:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            self.quantiles[column] = np.unique(np.quantile(values, np.linspace(0, 1, min(101, max(2, len(values)))))) if len(values) else np.array([0.0])
        for column in self.categorical_columns:
            values = frame[column].where(frame[column].notna(), "__MISSING__").astype(str)
            self.category_maps[column] = {value: i + 1 for i, value in enumerate(sorted(values.unique()))}
        numeric, categorical = self._transform(frame)
        target = torch.as_tensor(y, dtype=torch.float32)
        numeric_count, categorical_count = len(self.numeric_columns), len(self.categorical_columns)
        category_sizes = [len(self.category_maps[c]) + 1 for c in self.categorical_columns]

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.numeric_layers = nn.ModuleList([nn.Linear(2, d_model) for _ in range(numeric_count)])
                self.category_layers = nn.ModuleList([nn.Embedding(size, d_model) for size in category_sizes])
                self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
                self.position = nn.Embedding(numeric_count + categorical_count + 1, d_model)
                layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                                   dropout=0.1, batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
                self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
            def forward(self, num, cat):
                tokens = []
                for j, layer in enumerate(self.numeric_layers):
                    tokens.append(layer(num[:, j, :]).unsqueeze(1))
                for j, layer in enumerate(self.category_layers):
                    tokens.append(layer(cat[:, j]).unsqueeze(1))
                if tokens:
                    body = torch.cat(tokens, dim=1)
                else:
                    body = torch.zeros((num.shape[0], 0, d_model), device=num.device)
                cls = self.cls.expand(num.shape[0], -1, -1)
                hidden = torch.cat([cls, body], dim=1)
                pos = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
                hidden = self.encoder(hidden + self.position(pos))
                return self.head(hidden[:, 0]).squeeze(-1)

        self.model = Network()
        self.model = _fit_binary(self.model, torch, (numeric, categorical), target,
                                 epochs=self.epochs, batch_size=self.batch_size,
                                 learning_rate=self.learning_rate, seed=self.seed)
        return self

    def predict_proba(self, frame):
        if self.model is None:
            raise RuntimeError("fit must be called before predict_proba")
        numeric, categorical = self._transform(frame)
        self.model.eval()
        with self.torch.no_grad():
            return self.torch.sigmoid(self.model(numeric, categorical)).cpu().numpy()
