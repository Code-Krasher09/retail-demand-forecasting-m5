"""
PyTorch training loop.
"""

import copy
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logger import get_logger

logger = get_logger(__name__)


class PyTorchTrainer:
    """Handles training, validation, early stopping, and LR scheduling."""

    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        lr: float = 1e-3,
        patience: int = 5,
        clip_grad: float = 1.0,
    ) -> Tuple[list, list]:
        """Runs the training loop."""

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )

        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        train_losses = []
        val_losses = []

        logger.info(f"Starting training on {self.device}...")

        for epoch in range(1, epochs + 1):
            # Train
            self.model.train()
            running_train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                optimizer.zero_grad()
                y_pred = self.model(X_batch)
                loss = criterion(y_pred, y_batch)
                loss.backward()

                if clip_grad > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)

                optimizer.step()
                running_train_loss += loss.item() * X_batch.size(0)

            epoch_train_loss = running_train_loss / len(train_loader.dataset)
            train_losses.append(epoch_train_loss)

            # Validate
            self.model.eval()
            running_val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    y_pred = self.model(X_batch)
                    loss = criterion(y_pred, y_batch)
                    running_val_loss += loss.item() * X_batch.size(0)

            epoch_val_loss = running_val_loss / len(val_loader.dataset)
            val_losses.append(epoch_val_loss)

            # Older PyTorch versions use verbose in step or init. We'll ignore verbose error if it happens.
            try:
                scheduler.step(epoch_val_loss)
            except Exception:
                scheduler.step(epoch_val_loss)

            logger.info(
                f"Epoch {epoch:03d}/{epochs:03d} | Train MSE: {epoch_train_loss:.4f} | Val MSE: {epoch_val_loss:.4f}"
            )

            # Early Stopping
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_model_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

        # Restore best weights
        if best_model_state:
            self.model.load_state_dict(best_model_state)

        logger.info(f"Training completed. Best Val MSE: {best_val_loss:.4f}")
        return train_losses, val_losses
