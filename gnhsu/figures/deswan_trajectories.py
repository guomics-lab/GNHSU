"""Render the deswan trajectories panels from computed tables."""

from matplotlib import pyplot as plt
from gnhsu.figures.render_manuscript_deswan import COHORT_COLORS, finish


def plot_curves(curves, genes, out, figure_order):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                        "axes.spines.right": False})
    fig, axes = plt.subplots(3, 4, figsize=(9.3, 6.2), sharex=True, layout="constrained")
    for i, (axis, accession) in enumerate(zip(axes.ravel(), figure_order)):
        for label in ("GNHS serum", "GNHS urine", "SomaScan plasma"):
            d = curves.loc[curves["accession"].eq(accession) & curves["cohort"].eq(label)]
            axis.fill_between(d["age"], d["lower"], d["upper"], color=COHORT_COLORS[label], alpha=0.16)
            axis.plot(d["age"], d["fitted"], color=COHORT_COLORS[label], lw=1.25, label=label)
        axis.set_title(f"{accession}_{genes.loc[accession]}", fontsize=9)
        if i % 4 == 0:
            axis.set_ylabel("Normalized intensity")
        if i >= 8:
            axis.set_xlabel("Age (years)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, ncols=3, loc="outside upper center", frameon=False)
    fig.text(0.012, 0.978, "F", size=11, weight="bold", va="top")
    finish(fig, out, "Figure_3F")
