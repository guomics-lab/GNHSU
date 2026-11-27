"""Render the diagnostic plots for the historical training runs."""

from pathlib import Path
from typing import Dict

from matplotlib import pyplot as plt
import numpy as np

from gnhsu.evaluation.age_metrics import regression_metrics


def plot_actual_predicted(run_dir: Path, group: str, scheme: str, y: Dict[str, np.ndarray], p: Dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=150)
    for ax, split in zip(axes, ["train", "val", "test"]):
        yt = np.asarray(y[split], dtype=float)
        yp = np.asarray(p[split], dtype=float)
        ax.scatter(yt, yp, s=10, alpha=0.55)
        lo = float(np.nanmin([yt.min(), yp.min()]))
        hi = float(np.nanmax([yt.max(), yp.max()]))
        ax.plot([lo, hi], [lo, hi], color="crimson", lw=1, ls="--")
        met = regression_metrics(yt, yp)
        ax.set_title(f"{split}: r={met['Pearson']:.3f}, MAE={met['MAE']:.2f}")
        ax.set_xlabel("Chronological age")
        ax.set_ylabel("Predicted age")
        ax.grid(False)
    fig.suptitle(f"{group} | {scheme}")
    fig.tight_layout()
    fig.savefig(run_dir / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)


def plot_actual_pred_and_residual(
    y_train, yhat_train,
    y_val, yhat_val,
    y_test, yhat_test,
    title_prefix: str,
    out_png: str | Path
):
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 8), dpi=150)

    def _scatter_actual_pred(ax, y, yhat, split_name):
        ax.scatter(y, yhat, s=10, alpha=0.6)
        mn = min(np.min(y), np.min(yhat))
        mx = max(np.max(y), np.max(yhat))
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect Prediction")
        ax.set_xlabel("Actual Age (years)")
        ax.set_ylabel("Predicted Age (years)")
        ax.set_title(f"{split_name} Set: Actual vs Predicted")
        ax.legend(loc="upper left")
        ax.grid(False)

    def _scatter_residual(ax, y, yhat, split_name):
        residual = y - yhat
        ax.scatter(yhat, residual, s=10, alpha=0.6, color="#ff7f50")
        ax.axhline(0, color="r", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Predicted Age (years)")
        ax.set_ylabel("Residuals (Actual - Predicted)")
        ax.set_title(f"{split_name} Set: Residual Plot")
        ax.grid(False)

    _scatter_actual_pred(axes[0, 0], y_train, yhat_train, "Training")
    _scatter_actual_pred(axes[0, 1], y_val, yhat_val, "Validation")
    _scatter_actual_pred(axes[0, 2], y_test, yhat_test, "Test")

    _scatter_residual(axes[1, 0], y_train, yhat_train, "Training")
    _scatter_residual(axes[1, 1], y_val, yhat_val, "Validation")
    _scatter_residual(axes[1, 2], y_test, yhat_test, "Test")

    fig.suptitle(title_prefix, fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
