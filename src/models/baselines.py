"""
Simple baseline forecasting models.
"""

from typing import Any

import numpy as np

from src.models.base import ForecastModel


class LastValueModel(ForecastModel):
    """Predicts the last observed value for all future steps."""

    def __init__(self):
        self.last_value = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        if len(y_train) == 0:
            raise ValueError("Training data is empty.")
        self.last_value = y_train[-1]
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.last_value is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return np.full(shape=horizon, fill_value=self.last_value)


class SeasonalNaiveModel(ForecastModel):
    """
    Predicts the value from the previous season.
    For horizon > seasonality, it repeats the last season.
    """

    def __init__(self, seasonality: int = 7):
        self.seasonality = seasonality
        self.last_season = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        if len(y_train) < self.seasonality:
            raise ValueError("Training data must be at least as long as seasonality.")
        self.last_season = y_train[-self.seasonality :]
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.last_season is None:
            raise RuntimeError("Model must be fitted before prediction.")

        predictions = []
        for i in range(horizon):
            predictions.append(self.last_season[i % self.seasonality])
        return np.array(predictions)


class MovingAverageModel(ForecastModel):
    """Predicts the moving average of the last 'window' steps."""

    def __init__(self, window: int = 7):
        self.window = window
        self.avg_value = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        if len(y_train) == 0:
            raise ValueError("Training data is empty.")
        eff_window = min(self.window, len(y_train))
        self.avg_value = np.mean(y_train[-eff_window:])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.avg_value is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return np.full(shape=horizon, fill_value=self.avg_value)
