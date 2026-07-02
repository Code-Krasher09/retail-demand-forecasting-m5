"""
Feature Importance and SHAP Analysis.
"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.config.settings import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ImportanceAnalyzer:
    """Analyzes and plots feature importance."""

    def __init__(self, model: lgb.LGBMRegressor, feature_names: list):
        self.model = model
        self.feature_names = feature_names
        self.figures_dir = config.paths.figures_dir
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def plot_gain_importance(self, filename="gain_importance.png"):
        logger.info("Plotting split/gain importance...")
        importance = self.model.booster_.feature_importance(importance_type="gain")
        df = pd.DataFrame({"feature": self.feature_names, "importance": importance})
        df = df.sort_values("importance", ascending=True).tail(20)

        plt.figure(figsize=(10, 8))
        plt.barh(df["feature"], df["importance"])
        plt.title("LightGBM Feature Importance (Gain)")
        plt.xlabel("Gain")
        plt.tight_layout()
        plt.savefig(self.figures_dir / filename, dpi=300)
        plt.close()

    def plot_shap_summary(self, X_sample: pd.DataFrame, filename="shap_summary.png"):
        logger.info("Plotting SHAP summary...")
        explainer = shap.TreeExplainer(self.model)
        if len(X_sample) > 5000:
            X_sample = X_sample.sample(5000, random_state=42)

        shap_values = explainer.shap_values(X_sample)

        plt.figure()
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.tight_layout()
        plt.savefig(self.figures_dir / filename, dpi=300)
        plt.close()
