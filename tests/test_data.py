import numpy as np
import pandas as pd

from src.data.cleaner import M5DataCleaner
from src.data.merger import M5DataMerger


def test_optimize_types_sales():
    df = pd.DataFrame(
        {
            "id": ["item1_store1", "item2_store1"],
            "item_id": ["item1", "item2"],
            "d_1": [10, 0],
            "d_2": [5, 2],
        }
    )

    optimized = M5DataCleaner.optimize_types_sales(df)

    assert optimized["id"].dtype.name == "category"
    assert optimized["d_1"].dtype == np.int16


def test_clean_calendar():
    df = pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30"],
            "wm_yr_wk": [11101, 11101],
            "wday": [1, 2],
            "event_name_1": [np.nan, "SuperBowl"],
            "event_type_1": [np.nan, "Sporting"],
            "event_name_2": [np.nan, np.nan],
            "event_type_2": [np.nan, np.nan],
        }
    )

    cleaned = M5DataCleaner.clean_calendar(df)

    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])
    assert cleaned["wm_yr_wk"].dtype == np.int16
    assert cleaned["event_name_1"].iloc[0] == "NoEvent"


def test_melt_and_merge():
    sales = pd.DataFrame(
        {
            "id": ["item1_store1"],
            "item_id": ["item1"],
            "store_id": ["store1"],
            "d_1": [10],
        }
    )

    calendar = pd.DataFrame({"d": ["d_1"], "date": ["2011-01-29"], "wm_yr_wk": [11101]})

    prices = pd.DataFrame(
        {
            "store_id": ["store1"],
            "item_id": ["item1"],
            "wm_yr_wk": [11101],
            "sell_price": [5.5],
        }
    )

    merged = M5DataMerger.merge_all(sales, calendar, prices)

    assert len(merged) == 1
    assert "demand" in merged.columns
    assert merged["demand"].iloc[0] == 10
    assert merged["sell_price"].iloc[0] == 5.5
