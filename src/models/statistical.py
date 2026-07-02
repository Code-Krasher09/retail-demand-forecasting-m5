"""
Statistical forecasting models using statsmodels.
"""

from typing import Any

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing

from src.models.base import ForecastModel


class ExponentialSmoothingModel(ForecastModel):
    """Simple Exponential Smoothing (no trend, no seasonality)."""

    def __init__(self, smoothing_level: float = 0.2):
        self.smoothing_level = smoothing_level
        self.model_fit = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        model = SimpleExpSmoothing(y_train, initialization_method="heuristic")
        self.model_fit = model.fit(
            smoothing_level=self.smoothing_level, optimized=False
        )
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.model_fit is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model_fit.forecast(horizon)


class HoltModel(ForecastModel):
    """Holt's Linear Trend Method (trend, no seasonality)."""

    def __init__(self):
        self.model_fit = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        model = Holt(y_train, initialization_method="estimated")
        self.model_fit = model.fit(optimized=True)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.model_fit is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model_fit.forecast(horizon)


class HoltWintersModel(ForecastModel):
    """Holt-Winters Method (trend and seasonality)."""

    def __init__(
        self, seasonal_periods: int = 7, trend: str = "add", seasonal: str = "add"
    ):
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.model_fit = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        model = ExponentialSmoothing(
            y_train,
            seasonal_periods=self.seasonal_periods,
            trend=self.trend,
            seasonal=self.seasonal,
            initialization_method="estimated",
        )
        self.model_fit = model.fit(optimized=True)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.model_fit is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model_fit.forecast(horizon)


class ARIMAModel(ForecastModel):
    """ARIMA model."""

    def __init__(self, order: tuple = (1, 1, 1)):
        self.order = order
        self.model_fit = None

    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        model = ARIMA(y_train, order=self.order)
        self.model_fit = model.fit()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.model_fit is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model_fit.forecast(horizon)
