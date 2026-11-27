"""Render the figure6 panels from computed tables."""

from matplotlib import pyplot as plt
import numpy as np

from gnhsu.evaluation.archived_longitudinal import label
from gnhsu.figures.export import save_pdf_png


def plot_fixed_rates(fixed, organs, path):
    plotted = fixed[fixed.model.isin(organs)].sort_values("fixed_time_beta")
    fig, ax = plt.subplots(figsize=(4.6, 4.5), layout="constrained")
    ax.barh(
        plotted.model_label,
        plotted.fixed_time_beta,
        color=np.where(plotted.fixed_time_beta >= 0, "#ad5457", "#4f74a0"),
    )
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set(
        xlabel="Annual change in z-scored age gap",
        title="Figure 6B  Organ age-gap rates",
    )
    save_pdf_png(fig, path)


def plot_correlations(corr, pairs, labels, path):
    fig, ax = plt.subplots(figsize=(6.3, 5.2), layout="constrained")
    upper = np.triu(np.ones(corr.shape, dtype=bool), 1)
    image = ax.imshow(corr.mask(upper), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    inset = ax.inset_axes([0.58, 0.65, 0.35, 0.27])
    inset.hist(pairs, bins=10, color="#d29d9a")
    inset.set(xlabel="Pearson r", ylabel="Pairs")
    fig.colorbar(image, ax=ax, label="Pearson r")
    ax.set_title("Figure 6C  Correlations of individual age-gap rates")
    save_pdf_png(fig, path)


def plot_interactions(matrix, q, labels, factor_labels, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    limit = float(np.max(np.abs(matrix.to_numpy())))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i, j in np.argwhere(q.to_numpy() < 0.05):
        ax.text(j, i, "*", ha="center", va="center")
    ax.set_xticks(range(len(factor_labels)), factor_labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Figure 6D  Time by baseline factor interactions")
    fig.colorbar(image, ax=ax, label="Interaction coefficient per year")
    save_pdf_png(fig, path)


def plot_disease_rates(clinical, factor_labels, path):
    order = clinical.groupby("organ")["mean"].mean().sort_values().index
    fig, axes = plt.subplots(
        1, 3, sharey=True, figsize=(9.8, 4.6), layout="constrained"
    )
    for ax, disease, name, color in zip(
        axes, ("t2d", "hyp", "dys"), factor_labels, ("#55816b", "#4f74a0", "#ad5457")
    ):
        sub = clinical[clinical.disease.eq(disease)].set_index("organ").loc[order]
        ax.errorbar(
            sub["mean"],
            range(len(sub)),
            xerr=1.96 * sub.se,
            fmt="o",
            color=color,
            ms=3.5,
        )
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_yticks(range(len(sub)), [label(organ) for organ in order])
        ax.set(
            xlabel="Annual z age-gap change",
            title=f"{name}\n(n = {int(sub.n.iloc[0])})",
        )
    fig.suptitle("Figure 6E  Organ age-gap rates by baseline disease")
    save_pdf_png(fig, path)
