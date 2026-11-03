"""Training visualization and model comparison plots."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history: Dict[str, List[float]], output_path: str) -> None:
    """Plot training and validation loss/accuracy curves."""
    required_keys = {"train_loss", "val_loss", "train_acc", "val_acc"}
    missing = required_keys - set(history.keys())
    if missing:
        raise KeyError(f"Missing required keys in history dict: {missing}")

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))

    ax_loss.plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train Loss")
    ax_loss.plot(epochs, history["val_loss"], "r-o", markersize=3, label="Val Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Training & Validation Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_acc.plot(epochs, history["train_acc"], "b-o", markersize=3, label="Train Acc")
    ax_acc.plot(epochs, history["val_acc"], "r-o", markersize=3, label="Val Acc")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Training & Validation Accuracy")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)

    fig.suptitle("Training History", fontsize=14, fontweight="bold")
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training history plot saved to {output_path}")


def plot_model_comparison(
    results: Dict[str, Dict[str, float]], output_path: str
) -> None:
    """Create a grouped bar chart comparing metrics across models."""
    if not results:
        print("No results to plot.")
        return

    model_names = list(results.keys())
    # Gather the union of all metric names across models
    metric_names: List[str] = []
    for metrics in results.values():
        for m in metrics:
            if m not in metric_names:
                metric_names.append(m)

    n_models = len(model_names)
    n_metrics = len(metric_names)
    x = np.arange(n_metrics)
    bar_width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(max(10, n_metrics * 2), 6))

    for i, model in enumerate(model_names):
        values = [results[model].get(m, 0.0) for m in metric_names]
        offset = (i - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, values, bar_width, label=model, alpha=0.85)
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metric_names])
    ax.legend(loc="best")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, min(1.15, ax.get_ylim()[1] * 1.1))

    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Model comparison plot saved to {output_path}")


def plot_tuning_results(results_df: Any, output_path: str) -> None:
    """Visualize hyperparameter tuning results."""
    import pandas as pd  # Local import to keep module-level deps light

    if not isinstance(results_df, pd.DataFrame) or results_df.empty:
        print("No tuning results to plot.")
        return

    param_cols = [c for c in results_df.columns if c.startswith("param_")]
    if not param_cols:
        print("No parameter columns (param_*) found in results DataFrame.")
        return

    score_col = "score" if "score" in results_df.columns else results_df.columns[-1]

    n_params = len(param_cols)
    n_cols = min(n_params, 3)
    n_rows = (n_params + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_params == 1:
        axes = np.array([axes])
    axes = np.atleast_1d(axes).flatten()

    has_method = "method" in results_df.columns
    colors = {"grid": "#1f77b4", "random": "#ff7f0e"}

    for idx, param in enumerate(param_cols):
        ax = axes[idx]
        param_label = param.replace("param_", "")

        if has_method:
            for method, group in results_df.groupby("method"):
                ax.scatter(
                    group[param],
                    group[score_col],
                    label=method,
                    alpha=0.7,
                    color=colors.get(str(method), None),
                    edgecolors="k",
                    linewidths=0.5,
                    s=60,
                )
            ax.legend()
        else:
            ax.scatter(
                results_df[param],
                results_df[score_col],
                alpha=0.7,
                edgecolors="k",
                linewidths=0.5,
                s=60,
            )

        ax.set_xlabel(param_label.replace("_", " ").title())
        ax.set_ylabel("Score")
        ax.set_title(f"{param_label} vs Score")
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for idx in range(n_params, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Hyperparameter Tuning Results", fontsize=14, fontweight="bold")
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Tuning results plot saved to {output_path}")
