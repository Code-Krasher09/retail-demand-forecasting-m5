"""
Abstract base class for all forecasting models.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np


class ForecastModel(ABC):
    """Base interface for all forecasting models."""

    @abstractmethod
    def fit(self, y_train: np.ndarray, **kwargs: Any) -> "ForecastModel":
        """
        Fit the model to the training data.

        Args:
            y_train: 1D numpy array of historical target values.
            **kwargs: Additional parameters for fitting.

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict(self, horizon: int) -> np.ndarray:
        """
        Generate forecasts for the specified horizon.

        Args:
            horizon: Number of steps to forecast into the future.

        Returns:
            1D numpy array of predicted values.
        """
        pass

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Evaluate the model predictions against true values.

        Args:
            y_true: Ground truth values.
            y_pred: Predicted values.

        Returns:
            Dictionary of metric names and scores.
        """
        return {
            "mse": float(np.mean((y_true - y_pred) ** 2)),
            "mae": float(np.mean(np.abs(y_true - y_pred))),
        }
