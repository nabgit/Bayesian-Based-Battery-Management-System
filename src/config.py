"""Project-wide configuration constants."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "cleaned_dataset" / "data"
METADATA_PATH = PROJECT_ROOT / "cleaned_dataset" / "metadata.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
SEQUENCE_LENGTH = 10
NUM_EPOCHS = 20

# By-battery experimental setup (room-temperature cells only)
AMBIENT_TEMP_C = 24
TEST_BATTERIES = ("B0018",)
FINETUNE_BATTERIES = ("B0005", "B0006", "B0007")

FEATURE_COLS = ["V_mean", "V_min", "I_mean", "T_max", "duration"]
TARGET_COL = "SOH"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
