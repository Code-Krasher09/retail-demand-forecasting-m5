"""
Feature engineering pipeline for demand forecasting.
Generates lags, rolling windows, and integrates calendar/price features.
"""

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Handles feature extraction for the ML pipeline."""

    def __init__(self, data: pd.DataFrame):
        """
        Initializes the engineer with merged data.
        Assumes data is sorted by ['id', 'd'] or similar time index.
        """
        self.data = data

    def generate_all_features(self) -> pd.DataFrame:
        """Runs the entire feature generation pipeline."""
        logger.info("Starting feature engineering...")

        # Ensure data is sorted by id and time to prevent leakage during shifts
        logger.info("Sorting data by id and date...")
        # 'd' is like 'd_1', 'd_2', so sorting by 'date' from calendar is safer,
        # but 'date' is usually datetime. We assume data has 'date' or we can sort by 'wm_yr_wk' etc.
        # Let's assume 'date' exists because it was merged from calendar.
        if "date" in self.data.columns:
            self.data["date"] = pd.to_datetime(self.data["date"])
            self.data = self.data.sort_values(["id", "date"])
        else:
            # Fallback
            self.data = self.data.sort_values(["id", "d"])

        self._generate_lags()
        self._generate_rolling()
        self._generate_calendar_features()
        self._generate_price_features()

        # Drop rows with NaNs introduced by the longest lag/rolling (e.g., 28 + 28 = 56 days)
        logger.info("Dropping initial NaN rows due to lags...")
        self.data.dropna(inplace=True)
        self.data.reset_index(drop=True, inplace=True)

        logger.info("Feature engineering completed.")
        return self.data

    def _generate_lags(self):
        """Generates lag features (7, 14, 28) using groupby to avoid leakage."""
        logger.info("Generating lag features...")
        lags = [7, 14, 28]
        grouped = self.data.groupby("id")["demand"]

        for lag in lags:
            self.data[f"lag_{lag}"] = grouped.shift(lag).astype(np.float32)

    def _generate_rolling(self):
        """
        Generates rolling window features (7, 14, 28) on lag_28.
        We calculate rolling stats on a 28-day lagged feature to ensure
        we can predict a full 28-day horizon directly without recursive forecasting.
        """
        logger.info("Generating rolling features...")
        windows = [7, 14, 28]

        # We must shift by 28 first, then calculate rolling over that shifted series
        # to ensure no leakage for a 28-day direct forecast horizon.
        grouped_lag28 = self.data.groupby("id")["lag_28"]

        for w in windows:
            self.data[f"rolling_mean_{w}"] = grouped_lag28.transform(
                lambda x: x.rolling(w).mean()
            ).astype(np.float32)
            self.data[f"rolling_std_{w}"] = grouped_lag28.transform(
                lambda x: x.rolling(w).std()
            ).astype(np.float32)
            # Median can be slow, let's keep it to 7 and 28 to save time if needed, or all.
            self.data[f"rolling_median_{w}"] = grouped_lag28.transform(
                lambda x: x.rolling(w).median()
            ).astype(np.float32)

    def _generate_calendar_features(self):
        """Transforms calendar events into ML-ready features."""
        logger.info("Processing calendar features...")
        # Weekday, month, year usually exist in calendar.
        # Convert them to int.

        # Label encode event types if they exist
        for col in [
            "event_name_1",
            "event_type_1",
            "event_name_2",
            "event_type_2",
            "weekday",
        ]:
            if col in self.data.columns:
                self.data[col] = (
                    self.data[col].cat.codes
                    if self.data[col].dtype.name == "category"
                    else self.data[col].astype(str).astype("category").cat.codes
                )

        # Ensure wday, month, year are int8/int16
        for col in ["wday", "month", "year"]:
            if col in self.data.columns:
                self.data[col] = self.data[col].astype(np.int16)

    def _generate_price_features(self):
        """Calculates price momentum, discounts, and volatility."""
        logger.info("Generating price features...")
        if "sell_price" not in self.data.columns:
            return

        grouped = self.data.groupby("id")["sell_price"]

        # Price change from last week
        self.data["price_change_w1"] = (self.data["sell_price"] - grouped.shift(7)) / (
            grouped.shift(7) + 1e-8
        )
        self.data["price_change_w1"] = self.data["price_change_w1"].astype(np.float32)

        # Max historical price discount
        max_price = grouped.cummax()
        self.data["discount"] = (max_price - self.data["sell_price"]) / (
            max_price + 1e-8
        )
        self.data["discount"] = self.data["discount"].astype(np.float32)
