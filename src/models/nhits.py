"""Bayesian N-HiTS with MC-Dropout uncertainty.

Adapted from Challu et al., AAAI 2023. The block uses *padded stride-1*
MaxPool over time (so the temporal dimension is preserved), trims back to
``seq_len``, then runs an MLP that emits a backcast (subtracted from the
residual) and a scalar forecast. Stacks go from coarse to fine, halving
the pool kernel each level.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NHITSBlock(nn.Module):
    def __init__(
        self,
        seq_len: int,
        n_features: int,
        pool_kernel: int,
        hidden_size: int,
        dropout_rate: float,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        pad = pool_kernel // 2
        self.pool = nn.MaxPool1d(kernel_size=pool_kernel, stride=1, padding=pad)
        flat_in = seq_len * n_features
        self.mlp = nn.Sequential(
            nn.Linear(flat_in, hidden_size), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout_rate),
        )
        self.backcast_fc = nn.Linear(hidden_size, seq_len * n_features)
        self.forecast_fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor):
        # x: (B, T, F) -> pool over T per feature -> (B, F, T)
        x_p = self.pool(x.permute(0, 2, 1))
        x_p = x_p[:, :, : self.seq_len]
        flat = x_p.permute(0, 2, 1).reshape(x.size(0), -1)
        h = self.mlp(flat)
        backcast = self.backcast_fc(h).reshape(x.size(0), self.seq_len, self.n_features)
        forecast = self.forecast_fc(h)
        return backcast, forecast


class BayesianNHITS(nn.Module):
    """Stack of N-HiTS blocks with MC-Dropout for predictive uncertainty."""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        hidden_size: int = 64,
        dropout_rate: float = 0.2,
        n_stacks: int = 3,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        for s in range(n_stacks):
            exp = n_stacks - 1 - s  # coarse -> fine
            pk = max(1, seq_len // (2 ** exp))
            pk = pk if pk % 2 == 1 else pk + 1  # odd kernel for symmetric padding
            self.blocks.append(NHITSBlock(seq_len, n_features, pk, hidden_size, dropout_rate))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        total_fc = torch.zeros(x.size(0), 1, device=x.device)
        for block in self.blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            total_fc = total_fc + forecast
        return total_fc
