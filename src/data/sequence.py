"""
Sequence dataset generation for Deep Learning models.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.logger import get_logger

logger = get_logger(__name__)


class M5SequenceDataset(Dataset):
    """
    PyTorch Dataset for generating sliding window sequences.
    Groups by item 'id' to prevent sequence bleeding across items.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        features: List[str],
        target: str = "demand",
        seq_len: int = 28,
        horizon: int = 1,
    ):
        """
        Args:
            data: DataFrame sorted by ['id', 'date' or 'd_int'].
            features: List of feature column names.
            target: Name of the target column.
            seq_len: Number of historical time steps.
            horizon: Number of future time steps to predict.
        """
        self.seq_len = seq_len
        self.horizon = horizon
        self.features = features
        self.target = target

        self.inputs = []
        self.targets = []

        self._build_sequences(data)

    def _build_sequences(self, data: pd.DataFrame):
        """Constructs sliding windows."""
        logger.info(
            f"Building sequences of length {self.seq_len} and horizon {self.horizon}..."
        )

        # We must group by id so we don't mix time series
        # To make it fast, we can extract numpy arrays per group
        grouped = data.groupby("id")

        for _, group in grouped:
            # Drop rows with NaNs if any exist in features
            group_vals = group[self.features].values.astype(np.float32)
            target_vals = group[self.target].values.astype(np.float32)

            n = len(group_vals)
            if n < self.seq_len + self.horizon:
                continue

            # Create sliding windows
            for i in range(n - self.seq_len - self.horizon + 1):
                x = group_vals[i : i + self.seq_len]
                y = target_vals[i + self.seq_len : i + self.seq_len + self.horizon]

                # Verify no NaNs in window
                if not (np.isnan(x).any() or np.isnan(y).any()):
                    self.inputs.append(x)
                    self.targets.append(y)

        logger.info(f"Generated {len(self.inputs)} sequences.")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.inputs[idx], dtype=torch.float32)
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return x, y
