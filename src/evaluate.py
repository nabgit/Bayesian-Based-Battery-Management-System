"""Metrics + Plotly figures matching the notebook style."""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def print_summary(rmse_table: Dict[str, float]) -> None:
    width = 36
    print("\n" + "=" * width)
    print(f"{'RMSE on test battery':^{width}}")
    print("=" * width)
    print(f"{'Model':<14} | {'RMSE (SOH)':<14}")
    print("-" * width)
    for name, value in rmse_table.items():
        print(f"{name:<14} | {value:<14.4f}")
    print("=" * width + "\n")


def plot_loss_curves(epochs: Iterable[int], train_losses, val_losses, title: str):
    epochs = list(epochs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_losses, name="Train",
                             line=dict(color="steelblue", width=2)))
    fig.add_trace(go.Scatter(x=epochs, y=val_losses, name="Val",
                             line=dict(color="darkorange", width=2)))
    fig.update_layout(
        title=title, xaxis_title="Epoch", yaxis_title="MSE Loss",
        yaxis_type="log", template="plotly_white",
        width=900, height=450, legend=dict(x=0.01, y=0.99),
    )
    return fig


def plot_soh_prediction(
    cycles, actual, mean_pred, std_pred,
    baseline_ekf=None, baseline_kf=None,
    bnn_label: str = "Bayesian Mean",
    ci_label: str = "95% CI",
    line_color: str = "blue",
    fill_color: str = "rgba(0,0,200,0.15)",
    title: str = "SOH Prediction",
):
    upper = mean_pred + 2 * std_pred
    lower = mean_pred - 2 * std_pred
    cyc = list(cycles)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cyc + cyc[::-1],
        y=list(upper) + list(lower)[::-1],
        fill="toself", fillcolor=fill_color,
        line=dict(color="rgba(0,0,0,0)"),
        name=ci_label, showlegend=True,
    ))
    fig.add_trace(go.Scatter(x=cyc, y=list(actual), name="True SOH",
                             line=dict(color="black", width=2)))
    if baseline_ekf is not None:
        fig.add_trace(go.Scatter(x=cyc, y=list(baseline_ekf), name="EKF",
                                 line=dict(color="purple", width=2, dash="dash"), opacity=0.8))
    if baseline_kf is not None:
        fig.add_trace(go.Scatter(x=cyc, y=list(baseline_kf), name="KF",
                                 line=dict(color="green", width=2, dash="dash"), opacity=0.8))
    fig.add_trace(go.Scatter(x=cyc, y=list(mean_pred), name=bnn_label,
                             line=dict(color=line_color, width=2)))
    fig.add_hline(y=0.7, line=dict(color="red", dash="dot", width=1.5),
                  annotation_text="EOL (70% SOH)", annotation_position="top right")
    fig.update_layout(
        title=title, xaxis_title="Cycle", yaxis_title="State of Health (SOH)",
        template="plotly_white", width=1100, height=550,
        legend=dict(x=0.01, y=0.25),
    )
    return fig


def plot_comparison(
    cycles, actual,
    lstm_mean, lstm_std, nhits_mean, nhits_std,
    baseline_ekf, baseline_kf,
    title: str = "Bayesian LSTM vs N-HiTS",
):
    cyc = list(cycles)
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True,
        subplot_titles=["Bayesian LSTM", "Bayesian N-HiTS"],
    )

    def _add(col, mean_p, std_p, line_color, fill_color, mean_label, ci_label):
        upper = mean_p + 2 * std_p
        lower = mean_p - 2 * std_p
        show = (col == 1)
        fig.add_trace(go.Scatter(
            x=cyc + cyc[::-1], y=list(upper) + list(lower)[::-1],
            fill="toself", fillcolor=fill_color,
            line=dict(color="rgba(0,0,0,0)"),
            name=ci_label, showlegend=True, legendgroup=ci_label,
        ), row=1, col=col)
        fig.add_trace(go.Scatter(x=cyc, y=list(actual),
            name="True SOH", line=dict(color="black", width=2),
            showlegend=show, legendgroup="true"), row=1, col=col)
        fig.add_trace(go.Scatter(x=cyc, y=list(baseline_ekf),
            name="EKF", line=dict(color="purple", width=2, dash="dash"),
            opacity=0.8, showlegend=show, legendgroup="ekf"), row=1, col=col)
        fig.add_trace(go.Scatter(x=cyc, y=list(baseline_kf),
            name="KF", line=dict(color="green", width=2, dash="dash"),
            opacity=0.8, showlegend=show, legendgroup="kf"), row=1, col=col)
        fig.add_trace(go.Scatter(x=cyc, y=list(mean_p),
            name=mean_label, line=dict(color=line_color, width=2),
            showlegend=True, legendgroup=mean_label), row=1, col=col)
        fig.add_hline(y=0.7, line=dict(color="red", dash="dot", width=1.5),
            annotation_text="EOL 70%", annotation_position="top right", row=1, col=col)

    _add(1, lstm_mean, lstm_std, "blue", "rgba(0,0,200,0.15)",
         "Bayesian LSTM Mean", "LSTM 95% CI")
    _add(2, nhits_mean, nhits_std, "crimson", "rgba(220,20,60,0.15)",
         "Bayesian N-HiTS Mean", "N-HiTS 95% CI")
    fig.update_layout(
        title_text=title, title_font_size=16,
        template="plotly_white", width=1400, height=580,
        legend=dict(x=0.01, y=0.25),
    )
    fig.update_xaxes(title_text="Cycle")
    fig.update_yaxes(title_text="State of Health (SOH)", col=1)
    return fig
