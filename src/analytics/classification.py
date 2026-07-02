"""
ABC/XYZ classification and profiling.
"""

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SKUClassifier:
    """Handles SKU segmentation logic."""

    @staticmethod
    def abc_classification(df: pd.DataFrame, revenue_col: str = "revenue") -> pd.Series:
        """
        Classifies A (top 80%), B (next 15%), C (bottom 5%) by cumulative revenue.
        """
        logger.info("Performing ABC Classification...")
        sorted_df = df.sort_values(by=revenue_col, ascending=False).copy()

        total_rev = sorted_df[revenue_col].sum()
        if total_rev == 0:
            return pd.Series("C", index=df.index)

        sorted_df["cum_rev"] = sorted_df[revenue_col].cumsum()
        sorted_df["cum_pct"] = sorted_df["cum_rev"] / total_rev

        conditions = [
            (sorted_df["cum_pct"] <= 0.80),
            (sorted_df["cum_pct"] > 0.80) & (sorted_df["cum_pct"] <= 0.95),
            (sorted_df["cum_pct"] > 0.95),
        ]
        choices = ["A", "B", "C"]

        sorted_df["ABC"] = np.select(conditions, choices, default="C")

        return sorted_df["ABC"].loc[df.index]

    @staticmethod
    def xyz_classification(
        df: pd.DataFrame, mean_col: str = "mean_demand", std_col: str = "std_demand"
    ) -> pd.Series:
        """
        Classifies X (CV < 0.5), Y (0.5 <= CV < 1.0), Z (CV >= 1.0).
        """
        logger.info("Performing XYZ Classification...")
        cv = df[std_col] / (df[mean_col] + 1e-8)

        conditions = [(cv < 0.5), (cv >= 0.5) & (cv < 1.0), (cv >= 1.0)]
        choices = ["X", "Y", "Z"]

        return pd.Series(np.select(conditions, choices, default="Z"), index=df.index)

    @staticmethod
    def identify_movers(
        df: pd.DataFrame, mean_col: str = "mean_demand", threshold: float = 1.0
    ) -> pd.Series:
        """Identifies Fast vs Slow movers based on daily unit volume."""
        return np.where(df[mean_col] >= threshold, "Fast Mover", "Slow Mover")
