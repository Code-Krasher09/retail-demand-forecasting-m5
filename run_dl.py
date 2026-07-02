"""Script to run Deep Learning forecasting on CA_1 subset."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.cleaner import M5DataCleaner
from src.data.loader import M5DataLoader
from src.data.merger import M5DataMerger
from src.data.sequence import M5SequenceDataset
from src.evaluation.analysis import ResidualAnalyzer
from src.evaluation.cross_validation import TimeSeriesSplitter
from src.evaluation.metrics import rmse
from src.models.dl import LSTMDemandForecaster
from src.models.trainer import PyTorchTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Starting PyTorch Deep Learning Pipeline...")

    # 1. Load Data
    loader = M5DataLoader()
    sales, calendar, prices = loader.load_all()

    sales = M5DataCleaner.optimize_types_sales(sales)
    calendar = M5DataCleaner.clean_calendar(calendar)
    prices = M5DataCleaner.clean_prices(prices)

    logger.info("Filtering to store_id == 'CA_1'...")
    sales_ca1 = sales[sales["store_id"] == "CA_1"].copy()

    d_cols = [c for c in sales_ca1.columns if c.startswith("d_")]
    keep_d_cols = d_cols[-150:]  # Reduced to 150 days to ensure it runs fast on CPU
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_ca1 = sales_ca1[meta_cols + keep_d_cols]

    merged_data = M5DataMerger.merge_all(sales_ca1, calendar, prices)
    del sales, calendar, prices, sales_ca1

    # Basic Feature Prep
    merged_data["wday"] = merged_data["wday"].astype(float)
    merged_data["sell_price"] = merged_data["sell_price"].fillna(0.0).astype(float)
    merged_data["demand"] = merged_data["demand"].astype(float)

    # Normalize price and wday
    merged_data["sell_price"] = merged_data["sell_price"] / (
        merged_data["sell_price"].max() + 1e-8
    )
    merged_data["wday"] = merged_data["wday"] / 7.0

    features = ["demand", "sell_price", "wday"]

    logger.info("Splitting data temporally...")
    train_df, val_df, test_df = TimeSeriesSplitter.split_by_day(
        merged_data, val_days=28, test_days=28
    )

    # 2. Sequence Datasets
    seq_len = 28
    horizon = 28

    logger.info("Building PyTorch datasets...")
    train_dataset = M5SequenceDataset(
        train_df, features, target="demand", seq_len=seq_len, horizon=horizon
    )

    comb_val_df = pd.concat([train_df.groupby("id").tail(seq_len), val_df])
    val_dataset = M5SequenceDataset(
        comb_val_df, features, target="demand", seq_len=seq_len, horizon=horizon
    )

    comb_test_df = pd.concat([val_df, test_df])
    test_dataset = M5SequenceDataset(
        comb_test_df, features, target="demand", seq_len=seq_len, horizon=horizon
    )

    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    # 3. Model Architecture
    logger.info("Initializing LSTM...")
    model = LSTMDemandForecaster(
        input_size=len(features),
        hidden_size=64,
        num_layers=2,  # Multi-layer
        bidirectional=False,
        dropout=0.1,
        horizon=horizon,
    )

    trainer = PyTorchTrainer(
        model, device="cuda" if torch.cuda.is_available() else "cpu"
    )

    # 4. Train
    trainer.train(
        train_loader, val_loader, epochs=3, lr=1e-3, patience=2, clip_grad=1.0
    )

    # 5. Evaluate on test set
    model.eval()
    all_preds = []
    all_trues = []

    logger.info("Generating test predictions...")
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(trainer.device)
            preds = model(X_batch)
            all_preds.append(preds.cpu().numpy())
            all_trues.append(y_batch.numpy())

    if all_preds:
        y_pred = np.concatenate(all_preds).flatten()
        y_true = np.concatenate(all_trues).flatten()

        r_rmse = rmse(y_true, y_pred)
        logger.info(
            f"Test RMSE on individual item sequences (28-day horizon): {r_rmse:.4f}"
        )

        analyzer = ResidualAnalyzer(y_true, y_pred)
        analyzer.plot_histogram("dl_residual_histogram.png")
        analyzer.plot_actual_vs_predicted("dl_actual_vs_predicted.png")

    logger.info("Deep Learning pipeline completed.")


if __name__ == "__main__":
    main()
