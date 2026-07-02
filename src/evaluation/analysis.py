"""
Residual analysis for predictions.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config.settings import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="paper")


class ResidualAnalyzer:
    """Computes and plots residuals."""

    def __init__(self, y_true: np.ndarray, y_pred: np.ndarray):
        self.y_true = y_true
        self.y_pred = y_pred
        self.residuals = y_true - y_pred
        self.figures_dir = config.paths.figures_dir
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def plot_histogram(self, filename: str = "residual_histogram.png"):
        logger.info("Plotting residual histogram...")
        plt.figure(figsize=(8, 5))
        sns.histplot(self.residuals, kde=True, bins=50)
        plt.title("Residuals Distribution")
        plt.xlabel("Residual (True - Pred)")
        plt.ylabel("Frequency")
        plt.axvline(0, color="red", linestyle="--")
        plt.tight_layout()
        plt.savefig(self.figures_dir / filename, dpi=300)
        plt.close()

    def plot_actual_vs_predicted(self, filename: str = "actual_vs_predicted.png"):
        logger.info("Plotting actual vs predicted...")
        plt.figure(figsize=(8, 8))
        plt.scatter(self.y_true, self.y_pred, alpha=0.5, s=10)

        min_val = min(np.min(self.y_true), np.min(self.y_pred))
        max_val = max(np.max(self.y_true), np.max(self.y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], "r--")

        plt.title("Actual vs Predicted")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.tight_layout()
        plt.savefig(self.figures_dir / filename, dpi=300)
        plt.close()
