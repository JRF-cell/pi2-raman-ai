"""Small 1D convolutional network with a scikit-learn interface (fit / predict / predict_proba).

Input: preprocessed spectra on the common axis (n_samples, n_points).
Architecture: 2x average pooling -> 3 x [Conv1d -> BatchNorm -> ReLU -> MaxPool] -> global average
pooling -> linear. Global pooling makes the prediction less sensitive to
small peak shifts than a dense layer on raw positions.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder


class CNN1DClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, epochs: int = 30, lr: float = 2e-3, batch_size: int = 64, channels: int = 16,
                 class_weight: str | None = "balanced", seed: int = 0, shift_aug: int = 3,
                 device: str = "auto"):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.channels = channels
        self.class_weight = class_weight
        self.seed = seed
        self.shift_aug = shift_aug  # random roll of +-shift_aug points during training
        self.device = device  # "auto": CUDA when available, else CPU (Apple mps was slower here)

    def _dev(self):
        import torch
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _net(self, n_classes):
        import torch.nn as nn
        c = self.channels
        return nn.Sequential(
            nn.AvgPool1d(2),  # 2 -> 4 cm-1 per point: Raman bands are wider than this
            nn.Conv1d(1, c, 9, padding=4), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(c, 2 * c, 7, padding=3), nn.BatchNorm1d(2 * c), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(2 * c, 2 * c, 5, padding=2), nn.BatchNorm1d(2 * c), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(2 * c, n_classes),
        )

    def fit(self, X, y):
        import torch
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        yi = self.le_.transform(y)
        dev = self._dev()
        Xt = torch.tensor(np.asarray(X, np.float32)[:, None, :], device=dev)
        yt = torch.tensor(yi, device=dev)
        self.model_ = self._net(len(self.classes_)).to(dev)
        w = None
        if self.class_weight == "balanced":
            cnt = np.bincount(yi, minlength=len(self.classes_)).astype(float)
            w = torch.tensor(len(yi) / (len(cnt) * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        self.model_.train()
        for _ in range(self.epochs):
            perm = torch.tensor(rng.permutation(len(yi)), device=dev)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i: i + self.batch_size]
                if len(b) < 2:
                    continue
                xb = Xt[b]
                if self.shift_aug:
                    xb = torch.roll(xb, int(rng.integers(-self.shift_aug, self.shift_aug + 1)), dims=2)
                opt.zero_grad()
                loss = loss_fn(self.model_(xb), yt[b])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X):
        import torch
        self.model_.eval()
        dev = next(self.model_.parameters()).device
        with torch.no_grad():
            out = self.model_(torch.tensor(np.asarray(X, np.float32)[:, None, :], device=dev))
            return torch.softmax(out, 1).cpu().numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]
