"""Render the extreme ageing panels from computed tables."""

from matplotlib import pyplot as plt
import numpy as np

from gnhsu.datasets.extreme_groups import GROUPS, ORGANS
from gnhsu.figures import body_map
from gnhsu.figures.export import save_pdf_png as save


LABELS = {
    **{name: name.title() for name in ORGANS},
    "adrenalgland": "Adrenal gland",
    "multiorgan": "Multi-organ",
}
COLORS = plt.get_cmap("RdBu_r").copy()
COLORS.set_bad("#dddddd")
NORM = plt.Normalize(-1.5, 1.5)



def draw_heatmap(counts, means, path):
    matrix = means.pivot(index="organ", columns="group_id", values="mean_z_age_gap")
    row_order = ["multi_organ", *ORGANS]
    lookup = counts.set_index("group_id").n_samples
    fig = plt.figure(figsize=(12.6, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 4])
    heat_axes = []
    for col, (suffix, title, color) in enumerate(
        [
            ("plus", "Accelerated aging", "#ad514f"),
            ("minus", "Delayed aging", "#486f9e"),
        ]
    ):
        ids = [f"{group}_{suffix}" for group in GROUPS]
        bar = fig.add_subplot(grid[0, col])
        heat = fig.add_subplot(grid[1, col], sharex=bar)
        bar.bar(np.arange(len(ids)), lookup.loc[ids], color=color)
        bar.set(ylim=(0, lookup.max() * 1.12), ylabel="Samples", title=title)
        bar.tick_params(axis="x", labelbottom=False, bottom=False)
        image = heat.imshow(
            matrix.loc[row_order, ids].to_numpy(), cmap=COLORS, norm=NORM, aspect="auto"
        )
        heat.set_xticks(
            np.arange(len(ids)),
            [LABELS[group] for group in GROUPS],
            rotation=55,
            ha="right",
        )
        heat.set_yticks(
            np.arange(len(row_order)),
            [LABELS[group] for group in GROUPS] if col == 0 else [""] * len(row_order),
        )
        heat.set_xlabel("Extreme-aging group")
        heat_axes.append(heat)
    fig.colorbar(
        image, ax=heat_axes, label="Mean z-scored age gap", extend="both", shrink=0.86
    )
    fig.suptitle("Figure 4C  Organ age gaps in extreme-aging groups")
    save(fig, path)


def draw_body_maps(counts, means, path):
    count = counts.set_index("group_id").n_samples
    matrix = means.pivot(index="organ", columns="group_id", values="mean_z_age_gap")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.35), layout="constrained")
    for ax, name in zip(axes, ["kidney", "brain", "heart", "immune"]):
        key = f"{name}_plus"
        body_map.draw_body_points_panel(
            ax,
            matrix[key].to_dict(),
            f"{LABELS[name]} aged",
            int(count.loc[key]),
            COLORS,
            NORM,
        )
    color = plt.cm.ScalarMappable(norm=NORM, cmap=COLORS)
    fig.colorbar(
        color, ax=axes, label="Mean z-scored age gap", extend="both", shrink=0.76
    )
    fig.suptitle("Figure 4D  Organ age-gap profiles")
    save(fig, path)
