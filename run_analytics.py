"""Script to run the Business Analytics layer on CA_1 data."""

from src.analytics.classification import SKUClassifier
from src.analytics.inventory import InventoryOptimizer
from src.analytics.recommender import ActionRecommender
from src.config.settings import config
from src.data.cleaner import M5DataCleaner
from src.data.loader import M5DataLoader
from src.data.merger import M5DataMerger
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Starting Business Analytics Pipeline...")

    # 1. Load Data
    loader = M5DataLoader()
    sales, calendar, prices = loader.load_all()

    sales = M5DataCleaner.optimize_types_sales(sales)
    calendar = M5DataCleaner.clean_calendar(calendar)
    prices = M5DataCleaner.clean_prices(prices)

    logger.info("Filtering to store_id == 'CA_1'...")
    sales_ca1 = sales[sales["store_id"] == "CA_1"].copy()

    d_cols = [c for c in sales_ca1.columns if c.startswith("d_")]
    keep_d_cols = d_cols[-365:]  # Last year of data
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_ca1 = sales_ca1[meta_cols + keep_d_cols]

    merged = M5DataMerger.merge_all(sales_ca1, calendar, prices)
    del sales, calendar, prices, sales_ca1

    # 2. Compute Item-Level Aggregates
    logger.info("Computing SKU aggregates...")

    merged["revenue"] = merged["demand"] * merged["sell_price"].fillna(0)

    grouped = (
        merged.groupby("id")
        .agg(
            mean_demand=("demand", "mean"),
            std_demand=("demand", "std"),
            revenue=("revenue", "sum"),
            unit_cost=("sell_price", "mean"),
            item_id=("item_id", "first"),
            dept_id=("dept_id", "first"),
            cat_id=("cat_id", "first"),
        )
        .reset_index()
    )

    grouped["std_demand"] = grouped["std_demand"].fillna(0.0)

    # 3. Classifications
    grouped["ABC"] = SKUClassifier.abc_classification(grouped, "revenue")
    grouped["XYZ"] = SKUClassifier.xyz_classification(
        grouped, "mean_demand", "std_demand"
    )
    grouped["velocity"] = SKUClassifier.identify_movers(
        grouped, "mean_demand", threshold=1.0
    )

    # 4. Inventory Optimization
    grouped["forecast_error_std"] = grouped["std_demand"] * 0.8

    baseline_opt = InventoryOptimizer(
        lead_time_days=7, service_level=0.95, holding_cost_rate=0.20
    )
    baseline_res = baseline_opt.calculate_metrics(
        grouped.drop(columns=["forecast_error_std"])
    )

    ml_opt = InventoryOptimizer(
        lead_time_days=7, service_level=0.95, holding_cost_rate=0.20
    )
    ml_res = ml_opt.calculate_metrics(grouped)

    grouped["safety_stock_baseline"] = baseline_res["safety_stock"]
    grouped["safety_stock_ml"] = ml_res["safety_stock"]
    grouped["reorder_point"] = ml_res["reorder_point"]
    grouped["carrying_cost_baseline"] = baseline_res["carrying_cost"]
    grouped["carrying_cost_ml"] = ml_res["carrying_cost"]

    grouped["inventory_savings"] = (
        grouped["carrying_cost_baseline"] - grouped["carrying_cost_ml"]
    )
    total_savings = grouped["inventory_savings"].sum()
    logger.info(
        f"Total Projected Annual Inventory Savings (CA_1): ${total_savings:,.2f}"
    )

    # 5. Recommendation Engine
    final_df = ActionRecommender.generate_recommendations(grouped)

    # 6. Save Report
    reports_dir = config.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "business_summary.csv"
    final_df.to_csv(report_path, index=False)
    logger.info(f"Business summary report saved to {report_path}")

    high_risk = final_df["is_high_risk"].sum()
    logger.info(f"Identified {high_risk} High-Risk SKUs.")


if __name__ == "__main__":
    main()
