"""
Inventory optimization metrics.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.utils.logger import get_logger

logger = get_logger(__name__)


class InventoryOptimizer:
    """Calculates Safety Stock, ROP, Carrying Costs, and Risk metrics."""

    def __init__(
        self,
        lead_time_days: int = 7,
        service_level: float = 0.95,
        holding_cost_rate: float = 0.20,
    ):
        self.lt = lead_time_days
        self.sl = service_level
        self.z_score = norm.ppf(service_level)
        self.holding_cost_rate = holding_cost_rate

    def calculate_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates inventory metrics for a DataFrame of items.
        Expects columns:
        - 'mean_demand': Average daily demand
        - 'std_demand': Standard deviation of daily demand
        - 'unit_cost': Cost per unit (or sell_price if cost unknown)
        - 'forecast_error_std': Std dev of forecast residuals (optional, uncertainty)
        """
        logger.info("Calculating inventory optimization metrics...")
        res = df.copy()

        if "forecast_error_std" in res.columns:
            uncertainty = res["forecast_error_std"]
        else:
            uncertainty = res["std_demand"]

        res["safety_stock"] = np.ceil(
            self.z_score * uncertainty * np.sqrt(self.lt)
        ).astype(int)
        res["safety_stock"] = np.maximum(res["safety_stock"], 0)

        res["reorder_point"] = np.ceil(
            (res["mean_demand"] * self.lt) + res["safety_stock"]
        ).astype(int)

        avg_inv = res["safety_stock"] + (res["mean_demand"] * self.lt) / 2
        res["carrying_cost"] = avg_inv * res["unit_cost"] * self.holding_cost_rate

        res["stockout_prob"] = 1.0 - self.sl

        return res
