"""
Time Series Cross Validation.
"""

from typing import Tuple

import pandas as pd


class TimeSeriesSplitter:
    """Splits data strictly by time to prevent data leakage."""

    @staticmethod
    def split_by_day(
        data: pd.DataFrame, val_days: int = 28, test_days: int = 28
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Splits the dataframe assuming 'd' dictates the order.
        """
        if "d" in data.columns:
            d_str = data["d"].astype(str)
            data["d_int"] = d_str.str.replace("d_", "").astype(int)
        else:
            raise ValueError("Data must have a 'd' column format like 'd_1'.")

        max_day = data["d_int"].max()

        test_mask = data["d_int"] > (max_day - test_days)
        val_mask = (data["d_int"] <= (max_day - test_days)) & (
            data["d_int"] > (max_day - test_days - val_days)
        )
        train_mask = data["d_int"] <= (max_day - test_days - val_days)

        train = data[train_mask].copy()
        val = data[val_mask].copy()
        test = data[test_mask].copy()

        # We can drop d_int to keep things clean, but it's useful for sorting later.

        return train, val, test
