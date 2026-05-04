"""Bayesian LSTM with MC-Dropout uncertainty estimation."""
from __future__ import annotations

import torch
import torch.nn as nn


class BayesianLSTM(nn.Module):
    """LSTM regressor whose final dropout layer stays active at inference time
    to enable MC-Dropout sampling (Gal & Ghahramani, 2016)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))
