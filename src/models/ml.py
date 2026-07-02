"""
Machine Learning forecasting models.
"""

from typing import Any, Dict

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.base import ForecastModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LightGBMModel(ForecastModel):
    """Global LightGBM forecasting model."""

    def __init__(self, params: Dict[str, Any] = None):
        self.params = params or {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "verbose": -1,
            "n_estimators": 500,
        }
        self.model = None
        self.features = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        **kwargs: Any,
    ) -> "ForecastModel":
        """Fit model with early stopping if validation set is provided."""
        self.features = X_train.columns.tolist()

        callbacks = []
        if X_val is not None and y_val is not None:
            callbacks.append(lgb.early_stopping(stopping_rounds=50, verbose=True))
            eval_set = [(X_val, y_val)]
        else:
            eval_set = None

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(
            X_train, y_train, eval_set=eval_set, callbacks=callbacks, **kwargs
        )
        return self

    def predict(self, horizon_or_X: Any) -> np.ndarray:
        """
        Predict using the trained model.
        To maintain interface with ForecastModel, if horizon is passed, we raise error.
        We need X_test for ML models.
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")

        if isinstance(horizon_or_X, int):
            raise ValueError(
                "LightGBM requires X_test DataFrame, not an integer horizon."
            )

        X_test = horizon_or_X[self.features]
        return self.model.predict(X_test)
