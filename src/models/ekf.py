"""Classical Kalman-filter baselines for SOH tracking."""
from __future__ import annotations

import numpy as np


def ekf_soh(measurements: np.ndarray, initial_soh: float = 1.0) -> np.ndarray:
    """Extended Kalman Filter on the 2-D state ``[soh, beta]`` with a non-linear
    degradation model ``soh_{k+1} = soh_k - beta_k**2``."""
    X = np.array([initial_soh, 0.001])
    P = np.eye(2) * 0.1
    Q = np.array([[1e-5, 0.0], [0.0, 1e-7]])
    R = 1e-2
    estimates = []
    for z in measurements:
        soh, beta = X
        X_pred = np.array([soh - beta ** 2, beta])
        F = np.array([[1.0, -2.0 * beta], [0.0, 1.0]])
        P_pred = F @ P @ F.T + Q
        H = np.array([[1.0, 0.0]])
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        innov = z - (H @ X_pred)[0]
        X = X_pred + (K @ np.array([innov])).flatten()
        P = (np.eye(2) - K @ H) @ P_pred
        estimates.append(X[0])
    return np.array(estimates)


def standard_kalman_filter_soh(
    measurements: np.ndarray,
    process_noise: float = 1e-5,
    measurement_noise: float = 1e-2,
) -> np.ndarray:
    """1-D random-walk Kalman Filter — the simplest possible baseline."""
    n = len(measurements)
    xhat = np.zeros(n)
    P = np.zeros(n)
    xhat[0], P[0] = 1.0, 1.0
    for k in range(1, n):
        Pm = P[k - 1] + process_noise
        K = Pm / (Pm + measurement_noise)
        xhat[k] = xhat[k - 1] + K * (measurements[k] - xhat[k - 1])
        P[k] = (1 - K) * Pm
    return xhat
