import pandas as pd

from src.analytics.classification import SKUClassifier
from src.analytics.inventory import InventoryOptimizer
from src.analytics.recommender import ActionRecommender


def test_inventory_optimizer():
    df = pd.DataFrame(
        {
            "id": ["item1", "item2"],
            "mean_demand": [10.0, 50.0],
            "std_demand": [2.0, 10.0],
            "unit_cost": [5.0, 20.0],
        }
    )

    # Using 95% service level, Z ~ 1.645
    optimizer = InventoryOptimizer(
        lead_time_days=9, service_level=0.95, holding_cost_rate=0.2
    )
    res = optimizer.calculate_metrics(df)

    assert "safety_stock" in res.columns
    assert "reorder_point" in res.columns
    assert "carrying_cost" in res.columns

    # SS for item1 = Z * std * sqrt(LT) = 1.64485 * 2 * 3 = 9.869 -> ceil -> 10
    assert res.loc[0, "safety_stock"] == 10
    # ROP = mean * LT + SS = 10 * 9 + 10 = 100
    assert res.loc[0, "reorder_point"] == 100


def test_abc_classification():
    df = pd.DataFrame({"id": ["A1", "A2", "B1", "C1"], "revenue": [70, 15, 10, 5]})

    res = SKUClassifier.abc_classification(df, "revenue")
    assert res.iloc[0] == "A"
    assert res.iloc[1] == "B"
    assert res.iloc[2] == "B"
    assert res.iloc[3] == "C"


def test_xyz_classification():
    df = pd.DataFrame({"mean_demand": [10, 10, 10], "std_demand": [2, 7, 15]})
    res = SKUClassifier.xyz_classification(df)
    assert res.iloc[0] == "X"
    assert res.iloc[1] == "Y"
    assert res.iloc[2] == "Z"


def test_action_recommender():
    df = pd.DataFrame({"ABC": ["A", "A", "C"], "XYZ": ["X", "Z", "Z"]})
    res = ActionRecommender.generate_recommendations(df)
    assert res.loc[0, "is_high_risk"] == False
    assert res.loc[1, "is_high_risk"] == True
    assert res.loc[2, "is_high_risk"] == False
