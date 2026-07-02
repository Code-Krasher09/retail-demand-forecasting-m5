"""
Dataset merger to create unified long-format dataframe.
"""

import pandas as pd

from src.utils.helpers import timer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class M5DataMerger:
    """Merger for M5 datasets."""

    @staticmethod
    @timer
    def melt_sales(sales: pd.DataFrame) -> pd.DataFrame:
        """Melt wide sales dataframe to long format."""
        logger.info("Melting sales dataframe...")
        id_vars = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

        # Filter to only the columns that actually exist
        id_vars = [c for c in id_vars if c in sales.columns]

        melted = pd.melt(sales, id_vars=id_vars, var_name="d", value_name="demand")
        return melted

    @staticmethod
    @timer
    def merge_all(
        sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Melt sales and merge with calendar and prices.
        """
        # Melt sales
        long_sales = M5DataMerger.melt_sales(sales)

        # Merge with calendar
        logger.info("Merging with calendar...")
        merged = pd.merge(long_sales, calendar, on="d", how="left")

        # Merge with prices
        logger.info("Merging with sell prices...")
        merged = pd.merge(
            merged, prices, on=["store_id", "item_id", "wm_yr_wk"], how="left"
        )

        return merged
