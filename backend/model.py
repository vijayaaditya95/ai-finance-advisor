"""Sklearn wrapper for monthly net forecasting."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MonthlySpendModel:
    def __init__(self) -> None:
        self._pipe: Pipeline | None = None
        self._feature_names: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> None:
        self._feature_names = list(feature_names)
        self._pipe = Pipeline(
            [("scale", StandardScaler()), ("reg", LinearRegression())]
        )
        self._pipe.fit(X, y)

    def predict_next(self, last_row: np.ndarray) -> float:
        if self._pipe is None:
            raise RuntimeError("Model is not fitted")
        return float(self._pipe.predict(last_row.reshape(1, -1))[0])

    def save(self, path: Path) -> None:
        if self._pipe is None:
            raise RuntimeError("Model is not fitted")
        joblib.dump({"pipe": self._pipe, "feature_names": self._feature_names}, path)

    @classmethod
    def load(cls, path: Path) -> "MonthlySpendModel":
        data = joblib.load(path)
        m = cls()
        m._pipe = data["pipe"]
        m._feature_names = list(data["feature_names"])
        return m
