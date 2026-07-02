"""
Dataset cleaner and type optimizer.
"""

import numpy as np
import pandas as pd

from src.utils.helpers import timer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class M5DataCleaner:
    """Cleaner and optimizer for the M5 dataset."""

    @staticmethod
    @timer
    def optimize_types_sales(df: pd.DataFrame) -> pd.DataFrame:
        """
        Downcast types in sales dataframe to save memory.
        """
        logger.info("Optimizing types for sales dataframe...")
        # Identify categorical columns
        cat_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        for col in cat_cols:
            if col in df.columns:
                df[col] = df[col].astype("category")

        # Identify demand columns (start with 'd_')
        d_cols = [c for c in df.columns if c.startswith("d_")]
        if d_cols:
            df[d_cols] = df[d_cols].astype(np.int16)

        return df

    @staticmethod
    @timer
    def clean_calendar(df: pd.DataFrame) -> pd.DataFrame:
        """Clean and optimize calendar dataframe."""
        logger.info("Cleaning calendar dataframe...")
        # Fill missing events with "NoEvent"
        df["event_name_1"] = df["event_name_1"].fillna("NoEvent").astype("category")
        df["event_type_1"] = df["event_type_1"].fillna("NoEvent").astype("category")
        df["event_name_2"] = df["event_name_2"].fillna("NoEvent").astype("category")
        df["event_type_2"] = df["event_type_2"].fillna("NoEvent").astype("category")

        # Convert date column to datetime
        df["date"] = pd.to_datetime(df["date"])

        # Optimize int columns
        int_cols = [
            "wm_yr_wk",
            "wday",
            "month",
            "year",
            "snap_CA",
            "snap_TX",
            "snap_WI",
        ]
        for col in int_cols:
            if col in df.columns:
                df[col] = df[col].astype(np.int16)

        return df

    @staticmethod
    @timer
    def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
        """Clean and optimize sell prices dataframe."""
        logger.info("Cleaning prices dataframe...")
        df["store_id"] = df["store_id"].astype("category")
        df["item_id"] = df["item_id"].astype("category")
        df["wm_yr_wk"] = df["wm_yr_wk"].astype(np.int16)
        df["sell_price"] = df["sell_price"].astype(np.float32)

        return df
