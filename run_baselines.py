"""Script to run baseline models on a subset of the data (Total aggregated demand)."""

import numpy as np

from src.data.loader import M5DataLoader
from src.evaluation.comparer import ModelComparer
from src.models.baselines import LastValueModel, MovingAverageModel, SeasonalNaiveModel
from src.models.statistical import (
    ARIMAModel,
    ExponentialSmoothingModel,
    HoltModel,
    HoltWintersModel,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Starting Baseline Evaluation...")

    # 1. Load Data
    # For baseline testing, we load sales and aggregate to Total Demand (Level 1)
    loader = M5DataLoader()
    sales = loader.load_sales()

    logger.info("Aggregating sales to total demand...")
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    total_sales = sales[d_cols].sum(axis=0).values.astype(np.float64)

    # 2. Train-Test Split (last 28 days as test, as in M5)
    horizon = 28
    y_train = total_sales[:-horizon]
    y_test = total_sales[-horizon:]

    logger.info(f"Train length: {len(y_train)}, Test length: {len(y_test)}")

    # 3. Instantiate Models
    models = {
        "Last Value": LastValueModel(),
        "Seasonal Naive (s=7)": SeasonalNaiveModel(seasonality=7),
        "Moving Average (w=28)": MovingAverageModel(window=28),
        "Simple Exp Smoothing": ExponentialSmoothingModel(),
        "Holt": HoltModel(),
        "Holt-Winters (s=7)": HoltWintersModel(seasonal_periods=7),
        "ARIMA (1,1,1)": ARIMAModel(order=(1, 1, 1)),
    }

    # 4. Evaluate
    comparer = ModelComparer(models)
    results_df = comparer.evaluate_all(y_train, y_test)

    logger.info("Generating plot...")
    comparer.plot_predictions(y_train, y_test, filename="baseline_comparisons.png")

    logger.info("\nBaseline Results:\n" + results_df.to_string())

    # Save results to csv
    from src.config.settings import config

    config.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(config.paths.reports_dir / "baseline_results.csv")

    logger.info("Baseline evaluation completed.")


if __name__ == "__main__":
    main()
