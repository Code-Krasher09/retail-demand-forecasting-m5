"""
Evaluation metrics for demand forecasting.
"""

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error.
    Handles zero division by adding a small epsilon.
    """
    epsilon = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))))


def rmsse(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """
    Root Mean Squared Scaled Error (RMSSE) for a single time series.
    This is the base metric for M5 WRMSSE before hierarchical weighting.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.
        y_train: Historical training values used for scaling.

    Returns:
        RMSSE value.
    """
    numerator = np.mean((y_true - y_pred) ** 2)

    if len(y_train) < 2:
        return float(np.sqrt(numerator))

    denominator = np.mean(np.diff(y_train) ** 2)

    if denominator == 0:
        return float(np.sqrt(numerator))

    return float(np.sqrt(numerator / denominator))
