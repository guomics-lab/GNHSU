"""Render the October Figure 3 panels and their permutation supplement."""


import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
import pymupdf



COHORT_COLORS = {"SomaScan plasma": "#359449", "GNHS serum": "#2170a6", "GNHS urine": "#eb791f"}


def finish(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=350)
    plt.close(fig)


def main_panels(out):
    counts = pd.read_csv(out / "figure3_window_counts.tsv", sep="\t", index_col="age")
    membership = pd.read_csv(out / "figure3b_peak_membership.tsv", sep="\t", index_col=0)
    top = pd.read_csv(out / "figure3c_top_proteins.tsv", sep="\t", index_col=0)

    fig, ax = plt.subplots(figsize=(3.15, 2.32), layout="constrained")
    counts["q_lt_0.05"].where(counts["proteins_tested"] > 0).plot(ax=ax, color="black", lw=1.65)
    for wave, color in ((72, "#359449"), (85, "#eb791f")):
        ax.axvline(wave, lw=1.1, color=color)
    ax.set(xlabel="Age (years)", ylabel="Significant proteins (q < 0.05)", title="A", ylim=(-8, 475))
    finish(fig, out, "Figure_3A")

    fig, ax = plt.subplots(figsize=(3.1, 1.95), layout="constrained")
    for x, color, age in ((0.84, "#f06b68", 72), (1.71, "#6793c6", 85)):
        ax.add_patch(Circle((x, 0.73), 0.67, color=color, alpha=0.74, linewidth=0))
        ax.text(x, 1.52, f"Age {age}", ha="center")
    left, right = membership["age_72"], membership["age_85"]
    for x, n in ((0.65, (left & ~right).sum()), (1.27, (left & right).sum()), (1.89, (~left & right).sum())):
        ax.text(x, 0.72, str(n), ha="center", va="center")
    ax.set(xlim=(0, 2.54), ylim=(0, 1.76), aspect="equal", title="B")
    ax.axis("off")
    finish(fig, out, "Figure_3B")

    fig, ax = plt.subplots(figsize=(3.92, 4.75), layout="constrained")
    effect = top[["Age72_coefficient", "Age85_coefficient"]].to_numpy()
    q = top[["Age72_padjust", "Age85_padjust"]].to_numpy()
    cmap = LinearSegmentedColormap.from_list("protein", ["#00a9df", "white", "#e74809"])
    cmap.set_bad("#e6e6e6")
    im = ax.pcolormesh(np.arange(3) - 0.5, np.arange(len(top) + 1) - 0.5,
                       np.ma.masked_invalid(effect), cmap=cmap, vmin=-1, vmax=1)
    ax.set_facecolor("#e6e6e6")
    ax.invert_yaxis()
    for i, j in np.argwhere(q < 0.05):
        label = "****" if q[i, j] < 0.001 else "***" if q[i, j] < 0.01 else "**"
        ax.text(j, i, label, fontsize=8, ha="center", va="center", color="#222222")
    ax.set(xticks=[0, 1], xticklabels=["72", "85"], yticks=range(len(top)),
           yticklabels=[f"{a}_{g}" for a, g in zip(top.index, top["gene"])], title="C")
    ax.xaxis.tick_top()
    ax.yaxis.tick_right()
    ax.tick_params(length=0)
    bar = fig.colorbar(im, ax=ax, location="bottom", shrink=0.66, pad=0.045)
    bar.solids.set_rasterized(False)
    bar.set_label("Protein abundance coefficient")
    finish(fig, out, "Figure_3C")
    return counts


def sensitivity_panels(out):
    main = pd.read_csv(out / "figure3_window_counts.tsv", sep="\t", index_col="age")
    eligible = main["proteins_tested"] > 0
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), layout="constrained", sharex=True)
    plot_a, plot_b, plot_c, plot_d = axes.ravel()
    perm = pd.read_csv(out / "figure3_permutation_counts.tsv", sep="\t", index_col="age")
    plot_a.plot(perm.index[eligible], perm.loc[eligible], color="#aeb8bd", lw=0.35, alpha=0.45)
    plot_a.plot(main.index[eligible], main.loc[eligible, "q_lt_0.05"], color="black", lw=1.5)
    plot_a.set_title("A   Age and sex permutations", loc="left")
    for bucket, color in ((10, "black"), (15, "#2170a6"), (20, "#359449"), (25, "#eb791f")):
        data = main if bucket == 10 else pd.read_csv(
            out / f"figure3_bucket_{bucket}_counts.tsv", sep="\t", index_col="age"
        )
        data["q_lt_0.05"].where(data["proteins_tested"] > 0).plot(ax=plot_b, label=f"{bucket} years", color=color)
    plot_b.set_title("B   Bucket widths", loc="left")
    plot_b.legend(frameon=False, fontsize=8)
    main.loc[eligible, ["q_lt_0.05", "q_lt_0.01", "q_lt_0.001", "q_lt_0.0001"]].rename(
        columns=lambda s: s.replace("q_lt_", "q < ")
    ).plot(ax=plot_c)
    plot_c.set_title("C   FDR thresholds", loc="left")
    plot_c.legend(frameon=False, fontsize=8)
    for label, color in (("female", "#b75783"), ("male", "#2170a6")):
        data = pd.read_csv(out / f"figure3_{label}_window_counts.tsv", sep="\t", index_col="age")
        data["q_lt_0.05"].where(data["proteins_tested"] > 0).plot(ax=plot_d, color=color, label=label.title())
    plot_d.set_title("D   Sex strata", loc="left")
    plot_d.legend(frameon=False, fontsize=8)
    for axis in axes.ravel():
        for wave in (72, 85):
            axis.axvline(wave, ls=":", lw=0.7, color="#777777")
        axis.set_ylabel("Significant proteins")
    for axis in axes[-1]:
        axis.set_xlabel("Age (years)")
    finish(fig, out, "Figure_S4_DESWAN")


def assemble(out):
    panels = {
        "A": (10, 10, 199, 140), "B": (10, 142, 199, 274), "C": (200, 10, 392, 274),
        "D": (10, 282, 392, 433), "E": (400, 10, 674, 433),
        "F": (10, 439, 674, 871),
    }
    with pymupdf.open() as doc:
        page = doc.new_page(width=684, height=880)
        for label, bounds in panels.items():
            with pymupdf.open(out / f"Figure_3{label}.pdf") as panel:
                page.show_pdf_page(pymupdf.Rect(bounds), panel, 0)
        doc.save(out / "Figure_3.pdf", garbage=4, deflate=True)
        page.get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False).save(out / "Figure_3.png")


def plot_cohort_counts(pct, out):
    fig, ax = plt.subplots(figsize=(6.0, 2.42), layout="constrained")
    for label in ("GNHS urine", "GNHS serum", "SomaScan plasma"):
        pct[label].plot(ax=ax, color=COHORT_COLORS[label], label=label, marker=".", ms=2.2, lw=1.35)
    ax.set(xlabel="Age (years)", ylabel="Significant proteins (%)\nq < 0.05", title="D", ylim=(0, 50))
    ax.legend(loc="upper left", frameon=False)
    finish(fig, out, "Figure_3D")


def plot_q_bands(fixed, bands, waves, out):
    fig, ax = plt.subplots(figsize=(5.05, 6.8), layout="constrained")
    cmap = ListedColormap(["#e6e6e6", "#fcece7", "#f6c3b0", "#ef9c78", "#ed7142", "#e74809"])
    im = ax.pcolormesh(np.arange(len(waves) + 1) - 0.5, np.arange(len(fixed) + 1) - 0.5,
                       bands, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 6.5), cmap.N))
    ax.invert_yaxis()
    ax.set(xticks=range(len(waves)), xticklabels=waves, yticks=range(len(fixed)),
           yticklabels=[f"{a}_{g}" for a, g in zip(fixed.index, fixed["gene"])], title="E")
    ax.tick_params(length=0, labelsize=9)
    ax.xaxis.tick_top()
    ax.yaxis.tick_right()
    ax.set_xticks(np.arange(-0.5, 7.5), minor=True)
    ax.set_yticks(np.arange(-0.5, len(fixed) + 0.5), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.45)
    ax.tick_params(which="minor", length=0)
    colors = list(COHORT_COLORS.values())
    for (left, right), color in zip(((-0.5, 2.5), (2.5, 4.5), (4.5, 6.5)), colors):
        ax.hlines(-0.85, left, right, colors=color, linewidth=4, clip_on=False)
    bar = fig.colorbar(im, ax=ax, location="bottom", ticks=range(6), shrink=0.8, pad=0.04)
    bar.set_ticklabels(["≥0.05", "<0.05", "<0.01", "<10⁻³", "<10⁻⁴", "<10⁻⁵"])
    bar.ax.tick_params(labelsize=8)
    bar.set_label("q value")
    finish(fig, out, "Figure_3E")
