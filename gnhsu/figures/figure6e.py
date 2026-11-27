"""Render the figure6e panels from computed tables."""

from matplotlib import pyplot as plt
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns


matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    }
)
sns.set_theme(style="white", font="Arial")


FIGURE6E_FINAL_ORGAN_ORDER_BOTTOM_TO_TOP = [
    "artery",
    "spleen",
    "kidney",
    "stomach",
    "lung",
    "muscle",
    "adrenalgland",
    "heart",
    "colon",
    "brain",
    "immune",
    "liver",
    "pancreas",
]
DISEASE_COLORS = {
    "dys": "#b23a48",
    "hyp": "#3b6ea8",
    "t2d": "#3d7b5f",
}


def save_group_rate_figure(summary: pd.DataFrame, figure_dir: Path, disease_order, disease_labels, organ_label) -> None:
    organ_order = FIGURE6E_FINAL_ORGAN_ORDER_BOTTOM_TO_TOP
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.25), sharey=True, sharex=True)
    for ax, disease in zip(axes, disease_order):
        dat = summary.loc[summary["baseline_group"].eq(disease)].copy()
        dat["outcome_model"] = pd.Categorical(
            dat["outcome_model"], categories=organ_order, ordered=True
        )
        dat = dat.sort_values("outcome_model")
        y = np.arange(dat.shape[0])
        x = dat["performance_adjusted_z_rate_mean"].to_numpy()
        ci_low = dat["performance_adjusted_z_rate_ci_low"].to_numpy()
        ci_high = dat["performance_adjusted_z_rate_ci_high"].to_numpy()
        ax.errorbar(
            x,
            y,
            xerr=[x - ci_low, ci_high - x],
            fmt="o",
            color=DISEASE_COLORS[disease],
            ecolor=DISEASE_COLORS[disease],
            capsize=2.2,
            markersize=3.0,
            elinewidth=1.05,
            markeredgewidth=0,
        )
        ax.axvline(0, color="#2f2f2f", lw=0.9)
        ax.set_title(
            f"Baseline {disease_labels[disease]}\nn={int(dat['n_positive'].max())}",
            fontsize=10,
            pad=5,
        )
        ax.set_xlabel("Adjusted z age-gap rate", fontsize=9)
        ax.set_xlim(-0.15, 0.34)
        ax.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
        ax.tick_params(axis="x", labelsize=8)
        # Keep only the x=0 reference line requested for the final panel.
        ax.grid(False)
        if ax is axes[0]:
            ax.set_yticks(y)
            ax.set_yticklabels(
                dat["outcome_model"].astype(str).map(organ_label), fontsize=9
            )
            ax.set_ylabel("Organ model", fontsize=10)
        else:
            ax.tick_params(labelleft=False)
    fig.tight_layout(w_pad=0.65)
    figure_dir.mkdir(parents=True, exist_ok=True)
    out_base = figure_dir / "Figure6E"
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(figure_dir / "Figure6E.png", dpi=450, bbox_inches="tight")
    plt.close(fig)
