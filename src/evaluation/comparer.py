"""
Model comparer for generating tables and plots.
"""

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config.settings import config
from src.evaluation.metrics import mae, mape, rmse, rmsse
from src.models.base import ForecastModel
from src.utils.logger import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="paper")


class ModelComparer:
    """Runs multiple models and generates comparison artifacts."""

    def __init__(self, models: Dict[str, ForecastModel]):
        self.models = models
        self.figures_dir = config.paths.figures_dir
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.predictions = {}

    def evaluate_all(self, y_train: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        """
        Fit, predict and evaluate all models.

        Returns:
            DataFrame with metrics per model.
        """
        horizon = len(y_test)
        results = []

        for name, model in self.models.items():
            logger.info(f"Evaluating {name}...")
            try:
                model.fit(y_train)
                y_pred = model.predict(horizon)

                self.predictions[name] = y_pred

                metrics = {
                    "Model": name,
                    "RMSE": rmse(y_test, y_pred),
                    "MAE": mae(y_test, y_pred),
                    "MAPE": mape(y_test, y_pred),
                    "RMSSE": rmsse(y_test, y_pred, y_train),
                }
                results.append(metrics)
            except Exception as e:
                logger.error(f"Error evaluating {name}: {e}")

        self.results_df = pd.DataFrame(results).set_index("Model")
        return self.results_df

    def plot_predictions(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        filename: str = "baseline_comparisons.png",
    ):
        """Plot the predictions against true values."""
        if not self.predictions:
            raise RuntimeError("Must call evaluate_all before plotting.")

        plt.figure(figsize=(14, 7))

        plot_train_len = min(30, len(y_train))
        x_train = np.arange(-plot_train_len, 0)
        plt.plot(
            x_train,
            y_train[-plot_train_len:],
            label="Train (last 30d)",
            color="black",
            linestyle="--",
        )

        x_test = np.arange(len(y_test))
        plt.plot(x_test, y_test, label="True Test", color="black", linewidth=2)

        colors = sns.color_palette("husl", n_colors=len(self.models))

        for idx, (name, y_pred) in enumerate(self.predictions.items()):
            plt.plot(x_test, y_pred, label=name, color=colors[idx])

        plt.title("Forecast Model Comparison")
        plt.xlabel("Days")
        plt.ylabel("Demand")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(self.figures_dir / filename, dpi=300)
        plt.close()
