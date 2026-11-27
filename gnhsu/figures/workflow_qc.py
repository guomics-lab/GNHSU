"""Render the pooled QC correlation panel."""

from matplotlib import pyplot as plt


def plot_pooled_correlations(results, qc, path):
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10})
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(6.7, 3.7), layout="constrained"
    )
    for ax, entry in zip(axes, qc):
        label = entry["group"]
        median = entry["median"]
        values = results[label].pearson_r.to_numpy()
        ax.violinplot(values, showextrema=False, positions=[1], widths=0.6)
        ax.boxplot(values, positions=[1], widths=0.12)
        ax.set(xticks=[], ylim=(0, 1.01), title=label)
        ax.text(
            0.5, 0.69, f"Median = {median:.2f}", transform=ax.transAxes, ha="center"
        )
    axes[0].set_ylabel("Pearson correlation")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
