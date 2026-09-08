"""
Evaluation Module
Computes metrics and generates comparison reports across models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


def compute_metrics(actual, predicted):
    """Compute RMSE, MAE, and MAPE for predictions."""
    actual = np.array(actual)
    predicted = np.array(predicted)

    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mae = np.mean(np.abs(actual - predicted))

    # MAPE (avoid division by zero)
    nonzero_mask = actual != 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(np.abs((actual[nonzero_mask] - predicted[nonzero_mask])
                              / actual[nonzero_mask])) * 100
    else:
        mape = np.nan

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE (%)": round(mape, 2),
    }


def comparison_table(results_dict):
    """
    Create a comparison DataFrame from a dict of {model_name: metrics_dict}.
    """
    df = pd.DataFrame(results_dict).T
    df.index.name = "Model"
    return df


def save_report(table, path):
    """Save comparison table to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path)
    print(f"Report saved to {path}")


def plot_comparison_bar(table, save_path=None):
    """Bar chart comparing RMSE and MAE across models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    metrics = ["RMSE", "MAE"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    for ax, metric in zip(axes, metrics):
        if metric in table.columns:
            bars = ax.bar(table.index, table[metric],
                         color=colors[:len(table)], edgecolor="white")
            ax.set_title(f"Model Comparison - {metric}", fontsize=14, fontweight="bold")
            ax.set_ylabel(metric)
            ax.tick_params(axis="x", rotation=45)

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                       f"{height:.2f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Comparison plot saved to {save_path}")

    return fig


def plot_predictions(actual, predictions_dict, title="Actual vs Predicted Delays",
                     save_path=None):
    """
    Plot actual vs predicted values for multiple models.
    predictions_dict: {model_name: predicted_values}
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(actual.values if hasattr(actual, "values") else actual,
            label="Actual", color="black", linewidth=2, alpha=0.8)

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
    for i, (name, preds) in enumerate(predictions_dict.items()):
        vals = preds.values if hasattr(preds, "values") else preds
        ax.plot(vals, label=name, color=colors[i % len(colors)],
                linewidth=1.5, alpha=0.7)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Delay (seconds)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Prediction plot saved to {save_path}")

    return fig
