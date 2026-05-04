"""MC-Dropout sampling for Bayesian uncertainty estimation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler


def _enable_dropout(model: nn.Module) -> None:
    """Keep all dropout layers in train mode while leaving everything else in eval."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def mc_predict(
    model: nn.Module,
    X: torch.Tensor,
    scaler_y: MinMaxScaler,
    n_samples: int = 100,
):
    """Run ``n_samples`` stochastic forward passes; return (mean, std) in the
    *original* SOH scale (i.e. after inverse-transforming with ``scaler_y``)."""
    model.eval()
    _enable_dropout(model)
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            preds.append(scaler_y.inverse_transform(model(X).cpu().numpy()))
    arr = np.array(preds).squeeze()
    return arr.mean(axis=0), arr.std(axis=0)
