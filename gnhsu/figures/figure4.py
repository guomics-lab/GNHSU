"""Render the figure4 panels from computed tables."""

from matplotlib import pyplot as plt
import numpy as np

from gnhsu.datasets.extreme_groups import ORGANS
from gnhsu.figures import body_map
from gnhsu.figures.extreme_ageing import COLORS, NORM, LABELS
from gnhsu.figures.export import save_pdf_png as save


def plot_correlations(corr, conventional, values, path):
    order = list(corr.index)
    fig, (ax, comparator) = plt.subplots(
        1,
        2,
        figsize=(6.9, 5.0),
        gridspec_kw={"width_ratios": [14, 1]},
        layout="constrained",
    )
    image = ax.imshow(
        corr.mask(np.triu(np.ones(corr.shape, dtype=bool), 1)),
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
    )
    names = [LABELS.get(name, "Organismal") for name in order]
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    comparator.imshow(conventional.to_numpy()[:, None], cmap="RdBu_r", vmin=-1, vmax=1)
    comparator.set(yticks=[])
    comparator.set_xticks([0], ["Conventional"], rotation=90)
    inset = ax.inset_axes([0.56, 0.64, 0.37, 0.28])
    inset.hist(values, bins=10, color="#d29d9a")
    inset.axvline(np.median(values), color="#343434", ls=":")
    inset.set(xlabel="Pearson r", ylabel="Pairs")
    ax.set_title("Figure 4B  Organ age-gap correlations in validation")
    fig.colorbar(image, ax=[ax, comparator], label="Pearson r")
    save(fig, path)


def plot_group_means(matrix, path):
    groups = [*ORGANS, "multiorgan"]
    rows = [*ORGANS, "multi_organ"]
    labels = [LABELS[group] for group in groups]
    fig, axes = plt.subplots(2, 1, figsize=(8, 9), sharex=True, layout="constrained")
    for ax, suffix, title in zip(
        axes, ("plus", "minus"), ("Aged group", "Youthful group")
    ):
        ids = [f"{group}_{suffix}" for group in groups]
        image = ax.imshow(
            matrix.loc[rows, ids].T.to_numpy(), cmap=COLORS, norm=NORM, aspect="auto"
        )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylabel(title)
    axes[-1].set_xticks(range(len(labels)), labels, rotation=55, ha="right")
    axes[-1].set_xlabel("Organ age gap")
    fig.colorbar(
        image, ax=axes, label="Mean z-scored age gap", extend="both", shrink=0.84
    )
    fig.suptitle("Figure 4C  Extreme-aging profiles")
    save(fig, path)


def plot_body_maps(matrix, group_counts, body_groups, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.7, 7.8), layout="constrained")
    for ax, organ in zip(axes.ravel(), body_groups):
        key = f"{organ}_plus"
        body_map.draw_body_points_panel(
            ax,
            matrix[key].to_dict(),
            f"{LABELS[organ]} aged",
            int(group_counts.loc[key]),
            COLORS,
            NORM,
        )
    fig.colorbar(
        plt.cm.ScalarMappable(norm=NORM, cmap=COLORS),
        ax=axes,
        label="Mean z-scored age gap",
        extend="both",
        shrink=0.76,
    )
    fig.suptitle("Figure 4D  Organ age gaps in four accelerated groups")
    save(fig, path)
