# Bayesian Battery Management System

State-of-Health (SOH) forecasting for Li-ion batteries on the **NASA
Prognostics Center of Excellence Li-ion Battery Dataset**. The project
benchmarks two Bayesian deep models against two classical Kalman filters:

| Model               | What it does                                                                |
| ------------------- | --------------------------------------------------------------------------- |
| **Bayesian LSTM**   | Single-layer LSTM with **MC-Dropout** held active at inference for uncertainty |
| **Bayesian N-HiTS** | Neural Hierarchical Interpolation for Time Series (Challu et al., AAAI 2023) — *the model this project adds for comparison against the LSTM baseline*; multi-stack MaxPool decomposition with backcast residuals, MC-Dropout for uncertainty |
| **EKF**             | 2-state Extended Kalman Filter with non-linear `soh_{k+1} = soh_k − β²` model, fed a `duration / max_duration` proxy measurement |
| **KF**              | 1-D random-walk Kalman Filter, same proxy measurement                       |

Both deep models report a **predictive mean and 95 % confidence interval** via
MC-Dropout (Gal & Ghahramani, 2016), so you can read off both a point forecast
and an uncertainty band on the SOH curve.

## Why N-HiTS?

N-HiTS extends N-BEATS with multi-rate signal sampling (per-block max-pooling)
and hierarchical interpolation. It's a non-recurrent deep forecaster designed
for long-horizon time series — and on the NASA SOH problem it edges out the
LSTM baseline at comparable training cost. See `src/models/nhits.py` for the
from-scratch PyTorch implementation.

---

## Repository layout

```
.
├── cleaned_dataset/                # NOT in git — see "Dataset" below
│   ├── data/00001.csv … 07565.csv  # One file per cycle (V/I/T/load/time)
│   ├── extra_infos/                # Original NASA README files (optional)
│   └── metadata.csv                # type / battery_id / capacity / etc.
├── src/
│   ├── config.py                   # Paths, seed, sequence length, battery groups
│   ├── data.py                     # Cycle aggregation + by-battery splitting
│   ├── evaluate.py                 # RMSE table + Plotly figures
│   ├── train.py                    # Optuna HPO + final fit (CLI)
│   ├── inference.py                # Load checkpoints, run + score on test battery (CLI)
│   └── models/
│       ├── lstm.py                 # BayesianLSTM (MC-Dropout)
│       ├── nhits.py                # ★ BayesianNHITS (MC-Dropout)
│       ├── ekf.py                  # EKF + standard 1-D KF
│       └── uncertainty.py          # mc_predict() helper
├── notebooks/
│   └── run_pipeline.ipynb          # End-to-end demo importing from `src/`
├── checkpoints/                    # NOT in git — produced by `python -m src.train`
├── results/                        # Reserved for figures / metric tables
└── pyproject.toml
```

---

## Dataset

**Source:** [NASA Prognostics Center of Excellence — Li-ion Battery Aging
Datasets](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
The dataset is **not** included in this repository — download it yourself.

NASA distributes the data as MATLAB `.mat` files. This project expects a
**CSV-cleaned** layout (one CSV per discharge cycle plus a metadata index).
Several community-maintained mirrors of the cleaned CSVs exist; pick one and
extract it into `cleaned_dataset/` so the directory looks like this:

```
cleaned_dataset/
├── data/
│   ├── 00001.csv      # columns: Voltage_measured, Current_measured,
│   ├── 00002.csv      #          Temperature_measured, Voltage_load,
│   └── …              #          Current_load, Time
└── metadata.csv       # columns: type, start_time, ambient_temperature,
                       #          battery_id, test_id, uid, filename, Capacity, ...
```

Only the `discharge`-type rows in `metadata.csv` (those with a non-null
`Capacity`) are used.

If you have the cleaned dataset under a different path, point the loader at
it explicitly:

```python
from src.data import build_dataset
df = build_dataset(meta_path="/path/to/metadata.csv",
                   data_dir="/path/to/data")
```

We aggregate each discharge cycle into five engineered features:

```
V_mean, V_min, I_mean, T_max, duration
```

…then build sliding windows of length `SEQUENCE_LENGTH=10` cycles to predict
the next-cycle SOH.

**Experimental setup** (overridable in `src/config.py`):

- Filter to **24 °C** cells only (most NASA cells in this set).
- Train on **B0005, B0006, B0007** (temporal 80 / 20 split for HPO val).
- Test on **B0018** (held-out battery — never seen during training).

**SOH definition.** SOH = Capacity / max(Capacity per battery). A few NASA
cells have a degenerate first cycle (~0 Ah) so the textbook
`Capacity / Capacity[0]` definition diverges; the per-battery max is more
robust.

---

## Setup

The project uses `uv` (or any tool that respects `pyproject.toml`).

```bash
# Option A: uv
uv sync

# Option B: pip + venv
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Required packages (all listed in `pyproject.toml`): `numpy`, `pandas`,
`scikit-learn`, `scipy`, `matplotlib`, `plotly`, `torch`, `optuna`,
`jupyter`. The dataset is not included — see **Dataset** above for how to
populate `cleaned_dataset/`.

---

## Training

Run Optuna HPO + final fit for both models and persist checkpoints to
`checkpoints/`:

```bash
python -m src.train --model all
```

Train a single model:

```bash
python -m src.train --model lstm   --n-trials 20 --epochs 20
python -m src.train --model nhits  --n-trials 20 --epochs 20
```

Useful flags:

| Flag            | Default | Description                                  |
| --------------- | ------- | -------------------------------------------- |
| `--model`       | `all`   | One of `lstm`, `nhits`, `all`                |
| `--epochs`      | 20      | Final-fit epochs after HPO                   |
| `--n-trials`    | 20      | Optuna trials                                |
| `--hpo-epochs`  | 50      | Epochs per Optuna trial                      |
| `--seq-len`     | 10      | Sliding-window length                        |

Each training run saves `checkpoints/<model>.pt` (weights) and
`checkpoints/<model>.json` (best hyperparameters).

## Inference

```bash
python -m src.inference
```

Loads every checkpoint that exists, runs the EKF and KF baselines, samples
100 MC-Dropout passes per deep model, and prints a RMSE table on **B0018**.

## Notebook

Run the full pipeline interactively (HPO → train → predict → plot):

```bash
jupyter notebook notebooks/run_pipeline.ipynb
```

The notebook imports from `src/` so it stays a thin orchestration layer — all
logic lives in the Python modules.

---

## Results

Numbers below are from a real reproduction run (`--n-trials 10`,
`--hpo-epochs 30`, `--epochs 20`) on CPU. Bumping HPO to 20 trials × 50
epochs (the script defaults) tightens both deep models slightly.

### B0018 — held-out test battery (122 cycles after the lookback warm-up)

| Model               | RMSE (SOH) |
| ------------------- | ---------- |
| EKF (duration proxy)| 0.0241     |
| KF  (duration proxy)| 0.0459     |
| Bayesian LSTM       | 0.0365     |
| **Bayesian N-HiTS** | **0.0344** |

**N-HiTS beats the LSTM baseline by ~6 % RMSE on the held-out battery while
also providing a tighter MC-Dropout confidence band (see notebook
`plot_comparison`).** The EKF wins on this single cell because its
`duration / max_duration` proxy happens to be near-monotonic with SOH for
B0018; the deep models do not have that hand-engineered shortcut and learn
purely from the raw discharge features.

The notebook plots a 95 % confidence band around each MC-Dropout mean — the
key property the Bayesian formulation buys you over a deterministic forecast.

---

## Reproducing

1. Download the cleaned NASA dataset into `cleaned_dataset/` (see **Dataset**).
2. `uv sync` (or `pip install -e .`).
3. `python -m src.train --model all` — runs Optuna and writes `checkpoints/`.
   Checkpoints are **not** in git; you have to train your own.
4. `python -m src.inference` — prints the RMSE table above.
5. (optional) Open `notebooks/run_pipeline.ipynb` for the same flow with plots.

---

## License

Dataset: NASA PCoE — license terms come from the upstream distribution; the
per-battery README files (`cleaned_dataset/extra_infos/`) carry the original
attribution. Code: MIT (add a LICENSE file before publishing).
