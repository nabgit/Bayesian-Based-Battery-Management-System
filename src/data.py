"""Data loading, feature engineering and by-battery splitting."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .config import (
    AMBIENT_TEMP_C,
    DATA_DIR,
    FEATURE_COLS,
    FINETUNE_BATTERIES,
    METADATA_PATH,
    SEQUENCE_LENGTH,
    TARGET_COL,
    TEST_BATTERIES,
)


def load_metadata(meta_path: str | Path = METADATA_PATH) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)

    def parse_time(val):
        try:
            parts = [float(x) for x in str(val).strip("[]").split()]
            if len(parts) >= 6:
                return pd.Timestamp(
                    year=int(parts[0]), month=int(parts[1]), day=int(parts[2]),
                    hour=int(parts[3]), minute=int(parts[4]), second=int(parts[5]),
                )
        except Exception:
            pass
        return pd.NaT

    meta["start_time"] = meta["start_time"].apply(parse_time)
    d = meta[meta["type"].str.lower() == "discharge"].copy()
    d = d.dropna(subset=["Capacity"])
    d = d.sort_values(["battery_id", "start_time"])
    d["cycle"] = d.groupby("battery_id").cumcount() + 1
    return d


def aggregate_timeseries(filepath: str | Path) -> dict:
    try:
        ts = pd.read_csv(filepath)
    except Exception:
        return {}
    if ts.empty:
        return {}

    t = ts["Time"].values
    I = ts["Current_measured"].values
    V = ts["Voltage_measured"].values

    return {
        "V_mean": float(V.mean()),
        "V_min": float(V.min()),
        "V_std": float(V.std()),
        "I_mean": float(I.mean()),
        "I_min": float(I.min()),
        "T_mean": float(ts["Temperature_measured"].mean()),
        "T_max": float(ts["Temperature_measured"].max()),
        "Vl_mean": float(ts["Voltage_load"].mean()),
        "Il_mean": float(ts["Current_load"].mean()),
        "duration": float(t[-1]) if len(t) else np.nan,
    }


def build_dataset(
    meta_path: str | Path = METADATA_PATH,
    data_dir: str | Path = DATA_DIR,
    ambient_temp: int | None = AMBIENT_TEMP_C,
) -> pd.DataFrame:
    """Aggregate cycles into one row per (battery, cycle), compute SOH per battery,
    optionally filter to a single ambient temperature group."""
    if not Path(meta_path).exists():
        raise FileNotFoundError(
            f"Could not find {meta_path}. Download the cleaned NASA Li-ion dataset "
            "and place it under cleaned_dataset/ (see README → Dataset)."
        )
    df_meta = load_metadata(meta_path)
    rows = []
    for _, row in df_meta.iterrows():
        feats = aggregate_timeseries(os.path.join(data_dir, row["filename"]))
        if not feats:
            continue
        feats.update({
            "battery_id": row["battery_id"],
            "cycle": int(row["cycle"]),
            "Capacity": row["Capacity"],
            "Ambient_Temp": float(row["ambient_temperature"]),
        })
        rows.append(feats)

    df = pd.DataFrame(rows).dropna()
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce").ffill().bfill()
    # SOH per battery normalised by that cell's max capacity (more robust than
    # `Capacity[0]` because some NASA cells have a degenerate first cycle).
    df["SOH"] = df.groupby("battery_id")["Capacity"].transform(lambda x: x / x.max())

    if ambient_temp is not None:
        df = df[df["Ambient_Temp"].round() == ambient_temp].copy()

    print(f"[dataset] {len(df)} cycles | {df['battery_id'].nunique()} batteries"
          + (f" @ {ambient_temp} C" if ambient_temp is not None else ""))
    return df


@dataclass
class BatterySplits:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: list[str]
    target_col: str
    scaler_x: MinMaxScaler
    scaler_y: MinMaxScaler

    def make_temporal_split(
        self,
        seq_len: int = SEQUENCE_LENGTH,
        val_frac: float = 0.2,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Within the training batteries: first (1-val_frac) of the sequence index
        is train, the tail is val. Mirrors the notebook's `a*_make_sequences_temporal`."""
        X_tr, y_tr, X_val, y_val = [], [], [], []
        for _, grp in self.train_df.groupby("battery_id"):
            grp = grp.sort_values("cycle")
            xs = self.scaler_x.transform(grp[self.feature_cols])
            ys = self.scaler_y.transform(grp[[self.target_col]])
            seqs = [(xs[i:i + seq_len], ys[i + seq_len]) for i in range(len(grp) - seq_len)]
            cut = max(1, int(len(seqs) * (1 - val_frac)))
            for i, (sx, sy) in enumerate(seqs):
                (X_tr if i < cut else X_val).append(sx)
                (y_tr if i < cut else y_val).append(sy)
        return np.array(X_tr), np.array(y_tr), np.array(X_val), np.array(y_val)

    def make_test_sequences(
        self, seq_len: int = SEQUENCE_LENGTH,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for _, grp in self.test_df.groupby("battery_id"):
            grp = grp.sort_values("cycle")
            xs = self.scaler_x.transform(grp[self.feature_cols])
            ys = self.scaler_y.transform(grp[[self.target_col]])
            for i in range(len(grp) - seq_len):
                X.append(xs[i:i + seq_len])
                y.append(ys[i + seq_len])
        return np.array(X), np.array(y)


def make_battery_splits(
    df: pd.DataFrame,
    train_batteries: Iterable[str] = FINETUNE_BATTERIES,
    test_batteries: Iterable[str] = TEST_BATTERIES,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
) -> BatterySplits:
    feature_cols = feature_cols or list(FEATURE_COLS)
    train_set = set(train_batteries)
    test_set = set(test_batteries)

    train_df = df[df["battery_id"].isin(train_set)].copy()
    test_df = df[df["battery_id"].isin(test_set)].copy()

    if train_df.empty:
        raise ValueError(f"No training data for batteries {sorted(train_set)}")
    if test_df.empty:
        raise ValueError(f"No test data for batteries {sorted(test_set)}")

    scaler_x = MinMaxScaler().fit(train_df[feature_cols])
    scaler_y = MinMaxScaler().fit(train_df[[target_col]])

    print(f"[split] train: {sorted(train_df['battery_id'].unique())} "
          f"({len(train_df)} cycles) | test: {sorted(test_df['battery_id'].unique())} "
          f"({len(test_df)} cycles)")

    return BatterySplits(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        target_col=target_col,
        scaler_x=scaler_x,
        scaler_y=scaler_y,
    )
