"""Render Figure 2 and the earlier age-wave checkpoints from analysis tables."""

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from gnhsu.figures.export import save_pdf_png


def plot_visit_ages(samples, visit_ages, phases, out):
    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    series = [visit_ages[samples.phase.eq(phase)] for phase in phases]
    ax.boxplot(series, tick_labels=phases, showfliers=False, widths=0.55)
    rng = np.random.default_rng(2025)
    for i, ages in enumerate(series, start=1):
        ax.scatter(
            i + rng.uniform(-0.16, 0.16, len(ages)),
            ages,
            s=8,
            alpha=0.23,
            color="#315f8d",
        )
    ax.set(
        xlabel="Visit",
        ylabel="Age (years, rounded up)",
        title="Figure 2B  GNHS participants with three visits",
    )
    save_pdf_png(fig, out / "Figure2B.pdf")


def plot_cluster_trajectories(cluster_z, phases, out):
    fig, axes = plt.subplots(
        2, 3, sharex=True, sharey=True, figsize=(7.7, 4.8), layout="constrained"
    )
    for cluster, ax in enumerate(axes.flat, start=1):
        curves = cluster_z[cluster_z.cluster.eq(cluster)][phases]
        ax.plot(range(3), curves.T, color="#d39b53", linewidth=0.45, alpha=0.09)
        ax.plot(range(3), curves.mean(), color="#428158", linewidth=1.7)
        ax.set(
            xticks=range(3),
            xticklabels=phases,
            title=f"Cluster {cluster} (n = {len(curves)})",
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Standardized expression")
    fig.suptitle("Figure 2C  Temporal profiles by archived cluster")
    save_pdf_png(fig, out / "Figure2C_archived_membership.pdf")


def plot_core_proteins(scaled, phases, out):
    fig, ax = plt.subplots(figsize=(4.3, 7.5), layout="constrained")
    image = ax.imshow(scaled[phases], cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set(xticks=range(3), xticklabels=phases, yticklabels=[])
    ax.set_yticks(
        range(len(scaled)),
        scaled.Gene.fillna(pd.Series(scaled.index, index=scaled.index)),
    )
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("Figure 2D  Core age-related proteins")
    fig.colorbar(image, ax=ax, label="Protein z-score")
    save_pdf_png(fig, out / "Figure2D.pdf")


def plot_earlier_wave_counts(counts, ages, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), layout="constrained")
    ax.plot(counts.Age, counts.Num, linewidth=1.7, color="#ab4f4a")
    for age in ages:
        n = int(counts.set_index("Age").loc[age, "Num"])
        ax.scatter([age], [n], color="#862f2c", zorder=2)
        ax.annotate(
            f"{age}: {n}",
            (age, n),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
    ax.set(
        xlabel="Age center (years)",
        ylabel="Proteins with q < 0.05",
        title="Figure 3A  Age-related protein waves",
    )
    ax.margins(y=0.14)
    save_pdf_png(fig, out / "Figure3A.pdf")


def plot_earlier_wave_overlap(overlap, out):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for x, age, color in [(0, 72, "#d88374"), (1, 85, "#80a6cb")]:
        ax.add_patch(
            Circle((x, 0), 0.88, facecolor=color, alpha=0.50, edgecolor="#444444")
        )
        ax.text(x, 0.99, f"Age {age}", ha="center")
    for x, n in zip((-0.42, 0.5, 1.42), overlap.values()):
        ax.text(x, 0, str(n), ha="center", fontsize=14)
    ax.set(
        xlim=(-0.95, 1.95),
        ylim=(-1, 1.2),
        aspect="equal",
        title="Figure 3B  Protein overlap at ages 72 and 85",
    )
    ax.axis("off")
    save_pdf_png(fig, out / "Figure3B.pdf")


def plot_earlier_wave_proteins(plot, ages, out):
    fig, ax = plt.subplots(figsize=(4.5, 6.6), layout="constrained")
    values = plot[[f"age_{age}_coefficient" for age in ages]]
    cmap = LinearSegmentedColormap.from_list(
        "coefficient", ["#3182bd", "#fbfbfb", "#e6ac2f"]
    )
    image = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(2), [f"Age {age}" for age in ages])
    ax.set_yticks(range(len(plot)), plot.gene)
    for j, age in enumerate(ages):
        for i, q in enumerate(plot[f"age_{age}_q"]):
            marker = (
                "****" if q < 0.001 else "***" if q < 0.01 else "**" if q < 0.05 else ""
            )
            if marker:
                ax.text(j, i, marker, ha="center", va="center", fontsize=8)
    ax.set_title("Figure 3C  Top proteins at the two age centers")
    fig.colorbar(image, ax=ax, label="Age-window coefficient", extend="both")
    save_pdf_png(fig, out / "Figure3C.pdf")
