"""
Deep Learning models (PyTorch LSTMs).
"""

import torch
import torch.nn as nn


class LSTMDemandForecaster(nn.Module):
    """
    Flexible LSTM architecture for demand forecasting.
    Supports single-layer, multi-layer, bidirectional, and multivariate inputs.
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.1,
        horizon: int = 1,
    ):
        """
        Args:
            input_size: Number of features per time step (1 for univariate, >1 for multivariate).
            hidden_size: Number of hidden units in LSTM.
            num_layers: Number of LSTM layers.
            bidirectional: Whether to use bidirectional LSTM.
            dropout: Dropout probability between LSTM layers (only if num_layers > 1).
            horizon: Number of future time steps to predict.
        """
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        fc_input_size = hidden_size * 2 if bidirectional else hidden_size

        self.fc = nn.Linear(fc_input_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
        Returns:
            Tensor of shape (batch, horizon)
        """
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        return self.fc(last_out)
