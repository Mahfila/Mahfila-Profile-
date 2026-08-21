"""
Visualization utilities for MolDockNet training analysis and result reporting.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Optional

# Consistent style
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
})
COLORS = {"train": "#4C72B0", "val": "#DD8452", "pred": "#55A868", "actual": "#C44E52"}


def plot_training_curves(history: dict, save_path: Optional[str] = None):
    """Plot training & validation loss over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    axes[0].plot(epochs, history["train_loss"], label="Train", color=COLORS["train"], lw=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   color=COLORS["val"],   lw=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()

    # Validation R² over time
    r2_vals = [m["r2"] for m in history["val_metrics"]]
    axes[1].plot(epochs, r2_vals, color=COLORS["pred"], lw=2)
    axes[1].axhline(max(r2_vals), ls="--", color="gray", alpha=0.6,
                    label=f"Best R² = {max(r2_vals):.3f}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("R²")
    axes[1].set_title("Validation R² over Training")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_predicted_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict = None,
    save_path: Optional[str] = None,
):
    """Scatter plot of predicted vs. actual docking scores."""
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_true, y_pred, alpha=0.4, s=15, color=COLORS["pred"], edgecolors="none")

    lims = [min(y_true.min(), y_pred.min()) - 0.5,
            max(y_true.max(), y_pred.max()) + 0.5]
    ax.plot(lims, lims, "k--", lw=1.2, label="y = x")

    if metrics:
        label = (f"R² = {metrics['r2']:.3f}\n"
                 f"RMSE = {metrics['rmse']:.3f}\n"
                 f"Pearson r = {metrics['pearson_r']:.3f}")
        ax.text(0.05, 0.95, label, transform=ax.transAxes, va="top",
                fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    ax.set_xlabel("Actual Docking Score (kcal/mol)")
    ax.set_ylabel("Predicted Docking Score (kcal/mol)")
    ax.set_title("MolDockNet: Predicted vs. Actual")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_score_distribution(y_true: np.ndarray, y_pred: np.ndarray, save_path=None):
    """Overlapping histograms of actual vs predicted score distributions."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y_true, bins=50, alpha=0.6, color=COLORS["actual"], label="Actual", density=True)
    ax.hist(y_pred, bins=50, alpha=0.6, color=COLORS["pred"],   label="Predicted", density=True)
    ax.set_xlabel("Docking Score (kcal/mol)")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution: Actual vs Predicted")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_enrichment_curve(y_true: np.ndarray, y_pred: np.ndarray, save_path=None):
    """
    Plots the enrichment curve (recall of actives vs fraction screened).
    Shows how effectively the model prioritises true actives.
    """
    threshold = np.percentile(y_true, 10)
    actives = (y_true <= threshold).astype(int)

    ranked_idx = np.argsort(y_pred)
    fractions = np.linspace(0, 1, 100)
    recalls = []
    for f in fractions:
        n = max(1, int(f * len(y_true)))
        top_idx = ranked_idx[:n]
        recall = actives[top_idx].sum() / actives.sum() if actives.sum() > 0 else 0
        recalls.append(recall)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fractions * 100, recalls, color=COLORS["pred"], lw=2.5, label="MolDockNet")
    ax.plot([0, 100], [0, 1], "k--", lw=1.2, label="Random")
    ax.fill_between(fractions * 100, recalls, [f for f in fractions], alpha=0.15, color=COLORS["pred"])
    ax.set_xlabel("% Compounds Screened")
    ax.set_ylabel("% Actives Recovered")
    ax.set_title("Virtual Screening Enrichment Curve")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
