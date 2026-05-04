"""Load trained checkpoints, sample MC predictions, score against the test battery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_squared_error

from .config import (
    CHECKPOINT_DIR,
    DEVICE,
    SEQUENCE_LENGTH,
    set_seed,
)
from .data import build_dataset, make_battery_splits
from .evaluate import print_summary
from .models import (
    BayesianLSTM,
    BayesianNHITS,
    ekf_soh,
    mc_predict,
    standard_kalman_filter_soh,
)


def _load_params(name: str, ckpt_dir: Path) -> dict:
    path = ckpt_dir / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing hyperparameters file {path}")
    return json.loads(path.read_text())


def predict_lstm(X_test: torch.Tensor, ckpt_dir: Path, scaler_y, n_samples: int = 100):
    params = _load_params("lstm", ckpt_dir)
    model = BayesianLSTM(
        input_size=X_test.shape[2],
        hidden_size=params["hidden_size"],
        num_layers=params["num_layers"],
        dropout_rate=params["dropout_rate"],
    ).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_dir / "lstm.pt", map_location=DEVICE))
    return mc_predict(model, X_test, scaler_y, n_samples=n_samples)


def predict_nhits(X_test: torch.Tensor, ckpt_dir: Path, scaler_y,
                  seq_len: int, n_samples: int = 100):
    params = _load_params("nhits", ckpt_dir)
    model = BayesianNHITS(
        seq_len=seq_len,
        n_features=X_test.shape[2],
        hidden_size=params["hidden_size"],
        dropout_rate=params["dropout_rate"],
        n_stacks=params["n_stacks"],
    ).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_dir / "nhits.pt", map_location=DEVICE))
    return mc_predict(model, X_test, scaler_y, n_samples=n_samples)


def kalman_baselines(test_df, finetune_df, seq_len: int):
    """Reproduce the notebook's KF/EKF baselines fed by `duration / max_duration`."""
    max_duration = finetune_df["duration"].max()
    proxy = test_df["duration"].values / max_duration
    ekf = ekf_soh(proxy)
    kf = standard_kalman_filter_soh(proxy)
    actual_soh = test_df["Capacity"].values / test_df["Capacity"].values.max()
    cycles = test_df["cycle"].values[seq_len:]
    return {
        "cycles": cycles,
        "actual": actual_soh[seq_len:],
        "ekf": ekf[seq_len:],
        "kf": kf[seq_len:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained models against the test battery and report RMSE.")
    parser.add_argument("--checkpoints", default=str(CHECKPOINT_DIR))
    parser.add_argument("--seq-len", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--mc-samples", type=int, default=100)
    args = parser.parse_args()

    set_seed()
    ckpt_dir = Path(args.checkpoints)
    df = build_dataset()
    splits = make_battery_splits(df)
    X_te, y_te = splits.make_test_sequences(seq_len=args.seq_len)
    X_te_t = torch.FloatTensor(X_te).to(DEVICE)

    baselines = kalman_baselines(splits.test_df, splits.train_df, args.seq_len)
    actual = baselines["actual"]

    rows = {
        "EKF": (np.sqrt(mean_squared_error(actual, baselines["ekf"])), baselines["ekf"]),
        "KF":  (np.sqrt(mean_squared_error(actual, baselines["kf"])),  baselines["kf"]),
    }

    if (ckpt_dir / "lstm.pt").exists():
        mean_p, std_p = predict_lstm(X_te_t, ckpt_dir, splits.scaler_y, args.mc_samples)
        rows["LSTM"] = (np.sqrt(mean_squared_error(actual, mean_p)), mean_p)
    if (ckpt_dir / "nhits.pt").exists():
        mean_p, std_p = predict_nhits(X_te_t, ckpt_dir, splits.scaler_y, args.seq_len, args.mc_samples)
        rows["N-HiTS"] = (np.sqrt(mean_squared_error(actual, mean_p)), mean_p)

    print_summary({name: rmse for name, (rmse, _) in rows.items()})


if __name__ == "__main__":
    main()
