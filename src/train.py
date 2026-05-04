"""Optuna HPO + final-fit training for BayesianLSTM and BayesianNHITS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import optuna
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    CHECKPOINT_DIR,
    DEVICE,
    NUM_EPOCHS,
    SEQUENCE_LENGTH,
    set_seed,
)
from .data import build_dataset, make_battery_splits
from .models import BayesianLSTM, BayesianNHITS, mc_predict

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Generic loop helpers
# ---------------------------------------------------------------------------

def _to_loader(X: np.ndarray, y: np.ndarray, batch_size: int = 32, shuffle: bool = True):
    return DataLoader(
        TensorDataset(torch.FloatTensor(X).to(DEVICE), torch.FloatTensor(y).to(DEVICE)),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def _train_loop(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    lr: float,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    weight_decay: float = 1e-5,
    verbose: bool = True,
) -> Tuple[list, list]:
    crit = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            crit(model(bx), by).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            train_losses.append(crit(model(X_tr), y_tr).item())
            val_losses.append(crit(model(X_val), y_val).item())
        if verbose:
            print(f"  epoch {epoch + 1:>3}/{epochs} | train {train_losses[-1]:.6f} | val {val_losses[-1]:.6f}")
    return train_losses, val_losses


# ---------------------------------------------------------------------------
# Bayesian LSTM
# ---------------------------------------------------------------------------

def hpo_lstm(X_tr, y_tr, X_val, y_val, scaler_y, n_trials: int = 20, hpo_epochs: int = 50):
    loader = _to_loader(X_tr, y_tr)
    X_val_t = torch.FloatTensor(X_val).to(DEVICE)

    def objective(trial: optuna.Trial) -> float:
        hs = trial.suggest_categorical("hidden_size", [16, 32, 64])
        nl = trial.suggest_int("num_layers", 1, 2)
        dr = trial.suggest_float("dropout_rate", 0.1, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        crit = nn.MSELoss()
        m = BayesianLSTM(X_tr.shape[2], hs, nl, dr).to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        m.train()
        for _ in range(hpo_epochs):
            for bx, by in loader:
                opt.zero_grad()
                crit(m(bx), by).backward()
                opt.step()
        mean_p, _ = mc_predict(m, X_val_t, scaler_y, n_samples=10)
        y_inv = scaler_y.inverse_transform(y_val)
        return float(mean_squared_error(y_inv, mean_p))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_trial.params, study.best_trial.value


def train_lstm(
    X_tr, y_tr, X_val, y_val,
    params: dict,
    epochs: int = NUM_EPOCHS,
):
    print("[lstm] final fit:", params)
    loader = _to_loader(X_tr, y_tr)
    model = BayesianLSTM(
        X_tr.shape[2],
        params["hidden_size"], params["num_layers"], params["dropout_rate"],
    ).to(DEVICE)
    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_val_t = torch.FloatTensor(X_val).to(DEVICE)
    y_val_t = torch.FloatTensor(y_val).to(DEVICE)
    train_losses, val_losses = _train_loop(
        model, loader, epochs, params["lr"], X_tr_t, y_tr_t, X_val_t, y_val_t,
    )
    return model, {"train_loss": train_losses, "val_loss": val_losses}


# ---------------------------------------------------------------------------
# Bayesian N-HiTS
# ---------------------------------------------------------------------------

def hpo_nhits(X_tr, y_tr, X_val, y_val, scaler_y, seq_len: int,
              n_trials: int = 20, hpo_epochs: int = 50):
    loader = _to_loader(X_tr, y_tr)
    X_val_t = torch.FloatTensor(X_val).to(DEVICE)

    def objective(trial: optuna.Trial) -> float:
        hs = trial.suggest_categorical("hidden_size", [32, 64, 128])
        ns = trial.suggest_int("n_stacks", 2, 4)
        dr = trial.suggest_float("dropout_rate", 0.1, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        crit = nn.MSELoss()
        m = BayesianNHITS(seq_len, X_tr.shape[2], hs, dr, ns).to(DEVICE)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        m.train()
        for _ in range(hpo_epochs):
            for bx, by in loader:
                opt.zero_grad()
                crit(m(bx), by).backward()
                opt.step()
        mean_p, _ = mc_predict(m, X_val_t, scaler_y, n_samples=10)
        y_inv = scaler_y.inverse_transform(y_val)
        return float(mean_squared_error(y_inv, mean_p))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_trial.params, study.best_trial.value


def train_nhits(
    X_tr, y_tr, X_val, y_val,
    params: dict,
    seq_len: int = SEQUENCE_LENGTH,
    epochs: int = NUM_EPOCHS,
):
    print("[nhits] final fit:", params)
    loader = _to_loader(X_tr, y_tr)
    model = BayesianNHITS(
        seq_len=seq_len,
        n_features=X_tr.shape[2],
        hidden_size=params["hidden_size"],
        dropout_rate=params["dropout_rate"],
        n_stacks=params["n_stacks"],
    ).to(DEVICE)
    X_tr_t = torch.FloatTensor(X_tr).to(DEVICE)
    y_tr_t = torch.FloatTensor(y_tr).to(DEVICE)
    X_val_t = torch.FloatTensor(X_val).to(DEVICE)
    y_val_t = torch.FloatTensor(y_val).to(DEVICE)
    train_losses, val_losses = _train_loop(
        model, loader, epochs, params["lr"], X_tr_t, y_tr_t, X_val_t, y_val_t,
    )
    return model, {"train_loss": train_losses, "val_loss": val_losses}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def save_checkpoint(model: nn.Module, name: str, params: dict | None = None) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / f"{name}.pt"
    torch.save(model.state_dict(), path)
    if params is not None:
        (CHECKPOINT_DIR / f"{name}.json").write_text(json.dumps(params, indent=2))
    print(f"[save] {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BayesianLSTM / BayesianNHITS on the NASA dataset.")
    parser.add_argument("--model", choices=("lstm", "nhits", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--hpo-epochs", type=int, default=50)
    parser.add_argument("--seq-len", type=int, default=SEQUENCE_LENGTH)
    args = parser.parse_args()

    set_seed()
    df = build_dataset()
    splits = make_battery_splits(df)
    X_tr, y_tr, X_val, y_val = splits.make_temporal_split(seq_len=args.seq_len)
    print(f"[data] train {X_tr.shape}  val {X_val.shape}")

    if args.model in ("lstm", "all"):
        print("[lstm] HPO")
        params, best_mse = hpo_lstm(X_tr, y_tr, X_val, y_val, splits.scaler_y,
                                    n_trials=args.n_trials, hpo_epochs=args.hpo_epochs)
        print(f"[lstm] best params {params} | val MSE {best_mse:.6f}")
        model, _ = train_lstm(X_tr, y_tr, X_val, y_val, params, epochs=args.epochs)
        save_checkpoint(model, "lstm", params)

    if args.model in ("nhits", "all"):
        print("[nhits] HPO")
        params, best_mse = hpo_nhits(X_tr, y_tr, X_val, y_val, splits.scaler_y,
                                     seq_len=args.seq_len,
                                     n_trials=args.n_trials, hpo_epochs=args.hpo_epochs)
        print(f"[nhits] best params {params} | val MSE {best_mse:.6f}")
        model, _ = train_nhits(X_tr, y_tr, X_val, y_val, params,
                               seq_len=args.seq_len, epochs=args.epochs)
        save_checkpoint(model, "nhits", params)


if __name__ == "__main__":
    main()
