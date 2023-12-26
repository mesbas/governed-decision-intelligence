"""Interpretable risk scorer with per-decision explanations.

Uses standardized logistic regression so each feature's contribution to a
single score is exact (coefficient x standardized value), not approximated.
A scorer must be approved by a named person before a pipeline will use it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@dataclass
class Contribution:
    feature: str
    value: float
    contribution: float  # positive = pushes risk up

    @property
    def direction(self) -> str:
        return "raises risk" if self.contribution > 0 else "lowers risk"


class ExplainableScorer:
    def __init__(self, features: list[str], name: str = "risk-scorer", version: str = "1.0.0"):
        self.features = list(features)
        self.name = name
        self.version = version
        self.approved_by: str | None = None
        self.validation_auc: float | None = None
        self._model: LogisticRegression | None = None

    @property
    def model_id(self) -> str:
        return f"{self.name}@{self.version}"

    def fit(self, df: pd.DataFrame, target: str, validation: pd.DataFrame | None = None) -> "ExplainableScorer":
        X = df[self.features].to_numpy(dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        self.std_ = std
        self._model = LogisticRegression(max_iter=1000).fit((X - self.mean_) / self.std_, df[target].to_numpy())
        self.approved_by = None  # retraining invalidates any prior approval
        if validation is not None:
            self.validation_auc = float(roc_auc_score(validation[target], self.score_frame(validation)))
        return self

    def approve(self, approver: str) -> None:
        if self._model is None:
            raise RuntimeError("cannot approve an untrained model")
        self.approved_by = approver

    def _z(self, inputs: dict) -> np.ndarray:
        x = np.array([float(inputs[f]) for f in self.features])
        return (x - self.mean_) / self.std_

    def score(self, inputs: dict) -> float:
        if self._model is None:
            raise RuntimeError("model not trained")
        return float(self._model.predict_proba(self._z(inputs).reshape(1, -1))[0, 1])

    def score_frame(self, df: pd.DataFrame) -> np.ndarray:
        X = (df[self.features].to_numpy(dtype=float) - self.mean_) / self.std_
        return self._model.predict_proba(X)[:, 1]

    def explain(self, inputs: dict, top_k: int = 3) -> list[Contribution]:
        z = self._z(inputs)
        contribs = self._model.coef_[0] * z
        items = [Contribution(f, float(inputs[f]), float(c)) for f, c in zip(self.features, contribs)]
        return sorted(items, key=lambda c: abs(c.contribution), reverse=True)[:top_k]
