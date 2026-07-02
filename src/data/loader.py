"""
Dataset loader for Kaggle M5 Forecasting dataset.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config.settings import config
from src.utils.helpers import timer
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class M5DataLoader:
    """Loader for the M5 datasets."""

    raw_path: Path = config.paths.raw_data

    def __post_init__(self):
        """Validate paths exist."""
        if not self.raw_path.exists():
            logger.warning(f"Raw data path does not exist: {self.raw_path}")

    @timer
    def load_sales(self) -> pd.DataFrame:
        """Load the sales training validation dataset."""
        file_path = self.raw_path / "sales_train_validation.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        logger.info("Loading sales_train_validation.csv...")
        return pd.read_csv(file_path, engine="pyarrow")

    @timer
    def load_calendar(self) -> pd.DataFrame:
        """Load the calendar dataset."""
        file_path = self.raw_path / "calendar.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        logger.info("Loading calendar.csv...")
        return pd.read_csv(file_path, engine="pyarrow")

    @timer
    def load_prices(self) -> pd.DataFrame:
        """Load the sell prices dataset."""
        file_path = self.raw_path / "sell_prices.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        logger.info("Loading sell_prices.csv...")
        return pd.read_csv(file_path, engine="pyarrow")

    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load all three primary datasets."""
        sales = self.load_sales()
        calendar = self.load_calendar()
        prices = self.load_prices()
        return sales, calendar, prices
