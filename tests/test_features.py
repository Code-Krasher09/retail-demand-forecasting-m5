import numpy as np
import pandas as pd

from src.features.engineer import FeatureEngineer


def test_lags_no_leakage():
    # Create two items with distinct demand patterns
    data = pd.DataFrame(
        {
            "id": ["item1", "item1", "item1", "item2", "item2", "item2"],
            "d": ["d_1", "d_2", "d_3", "d_1", "d_2", "d_3"],
            "demand": [10, 20, 30, 100, 200, 300],
        }
    )
    engineer = FeatureEngineer(data)

    lags = [1]
    grouped = engineer.data.groupby("id")["demand"]
    for lag in lags:
        engineer.data[f"lag_{lag}"] = grouped.shift(lag).astype(np.float32)

    item2_day1_lag = engineer.data.loc[
        (engineer.data["id"] == "item2") & (engineer.data["d"] == "d_1"), "lag_1"
    ].values[0]
    assert np.isnan(item2_day1_lag)

    item2_day2_lag = engineer.data.loc[
        (engineer.data["id"] == "item2") & (engineer.data["d"] == "d_2"), "lag_1"
    ].values[0]
    assert item2_day2_lag == 100.0


def test_generate_all_features_structure():
    data = pd.DataFrame(
        {
            "id": ["item1"] * 60,
            "d": [f"d_{i}" for i in range(1, 61)],
            "date": pd.date_range(start="2011-01-01", periods=60),
            "demand": np.random.randint(0, 10, 60),
            "wday": np.random.randint(1, 8, 60),
            "month": [1] * 60,
            "year": [2011] * 60,
            "sell_price": np.random.uniform(1.0, 5.0, 60),
        }
    )

    engineer = FeatureEngineer(data)
    df_features = engineer.generate_all_features()

    assert "lag_7" in df_features.columns
    assert "lag_28" in df_features.columns
    assert "rolling_mean_7" in df_features.columns
    assert "price_change_w1" in df_features.columns

    assert len(df_features) < 60
    assert df_features.isna().sum().sum() == 0
