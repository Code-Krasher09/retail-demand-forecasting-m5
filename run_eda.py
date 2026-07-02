"""Script to run Phase 1 EDA pipeline."""

import gc

from src.data.cleaner import M5DataCleaner
from src.data.loader import M5DataLoader
from src.data.merger import M5DataMerger
from src.eda.analysis import M5Analyzer
from src.eda.visualize import M5Visualizer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Starting EDA Pipeline...")

    # 1. Load Data
    loader = M5DataLoader()
    sales, calendar, prices = loader.load_all()

    # 2. Clean Data
    sales = M5DataCleaner.optimize_types_sales(sales)
    calendar = M5DataCleaner.clean_calendar(calendar)
    prices = M5DataCleaner.clean_prices(prices)

    # 3. Merge Data
    merged_data = M5DataMerger.merge_all(sales, calendar, prices)

    # Free up memory before visualization
    del sales, calendar, prices
    gc.collect()

    # 4. Generate Plots
    logger.info("Generating plots...")
    visualizer = M5Visualizer(merged_data)
    visualizer.generate_all_plots()

    # 5. Extract Statistics
    logger.info("Extracting insights...")
    analyzer = M5Analyzer(merged_data)
    stats = analyzer.extract_summary_statistics()

    logger.info("Summary Statistics:")
    for k, v in stats.items():
        logger.info(f"{k}: {v}")

    logger.info("EDA Pipeline completed successfully.")


if __name__ == "__main__":
    main()
