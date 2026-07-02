"""Script to run Feature Engineering and LightGBM training on a subset (CA_1)."""

from src.data.cleaner import M5DataCleaner
from src.data.loader import M5DataLoader
from src.data.merger import M5DataMerger
from src.evaluation.cross_validation import TimeSeriesSplitter
from src.evaluation.importance import ImportanceAnalyzer
from src.evaluation.metrics import rmse, rmsse
from src.features.engineer import FeatureEngineer
from src.models.ml import LightGBMModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Starting ML Pipeline...")

    # 1. Load Data
    loader = M5DataLoader()
    sales, calendar, prices = loader.load_all()

    sales = M5DataCleaner.optimize_types_sales(sales)
    calendar = M5DataCleaner.clean_calendar(calendar)
    prices = M5DataCleaner.clean_prices(prices)

    # 2. Filter to CA_1 only to avoid OOM
    logger.info("Filtering to store_id == 'CA_1'...")
    sales_ca1 = sales[sales["store_id"] == "CA_1"].copy()

    # Further subset to last 500 days for speed & memory during this demo
    d_cols = [c for c in sales_ca1.columns if c.startswith("d_")]
    keep_d_cols = d_cols[-500:]
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_ca1 = sales_ca1[meta_cols + keep_d_cols]

    merged_data = M5DataMerger.merge_all(sales_ca1, calendar, prices)

    del sales, calendar, prices, sales_ca1

    # 3. Feature Engineering
    engineer = FeatureEngineer(merged_data)
    df = engineer.generate_all_features()

    # 4. Train/Val/Test Split
    logger.info("Splitting data temporally...")
    train, val, test = TimeSeriesSplitter.split_by_day(df, val_days=28, test_days=28)

    features = [
        c
        for c in train.columns
        if c
        not in [
            "id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "date",
            "d",
            "d_int",
            "demand",
        ]
    ]

    X_train, y_train = train[features], train["demand"]
    X_val, y_val = val[features], val["demand"]
    X_test, y_test = test[features], test["demand"]

    # 5. Train LightGBM
    logger.info("Training LightGBM model...")
    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "n_estimators": 300,
        "n_jobs": -1,
        "verbose": -1,
    }
    model = LightGBMModel(params=params)
    model.fit(X_train, y_train, X_val, y_val)

    # 6. Predict & Evaluate
    logger.info("Evaluating predictions on test set...")
    preds = model.predict(X_test)
    test["pred"] = preds

    ca1_true_total = test.groupby("d_int")["demand"].sum().values
    ca1_pred_total = test.groupby("d_int")["pred"].sum().values

    ca1_train_total = train.groupby("d_int")["demand"].sum().values

    r_rmse = rmse(ca1_true_total, ca1_pred_total)
    r_rmsse = rmsse(ca1_true_total, ca1_pred_total, ca1_train_total)

    logger.info(
        f"CA_1 Aggregated ML Performance - RMSE: {r_rmse:.2f}, RMSSE: {r_rmsse:.3f}"
    )

    # 7. Importance Analysis
    analyzer = ImportanceAnalyzer(model.model, features)
    analyzer.plot_gain_importance()

    analyzer.plot_shap_summary(X_val.sample(1000, random_state=42))

    logger.info("ML Pipeline completed successfully.")


if __name__ == "__main__":
    main()
