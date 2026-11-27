"""Vector torso and organ positions adapted from the archived body map."""

from matplotlib import pyplot as plt, patches
from matplotlib.path import Path as MplPath
import numpy as np

BODY_DRAW_ORDER = [
    "brain",
    "artery",
    "lung",
    "heart",
    "immune",
    "muscle",
    "liver",
    "adrenalgland",
    "kidney",
    "pancreas",
    "spleen",
    "stomach",
    "colon",
]
BODY_LABELS = {name: name.title() for name in BODY_DRAW_ORDER}
BODY_LABELS["adrenalgland"] = "Adrenal"


BODY_POS = {
    "brain": (0.50, 0.84),
    "organ_nonspecific": (0.26, 0.72),
    "thyroid": (0.50, 0.74),
    "artery": (0.70, 0.62),
    "muscle": (0.18, 0.55),
    "lung": (0.43, 0.62),
    "heart": (0.52, 0.60),
    "immune": (0.74, 0.56),
    "adrenalgland": (0.59, 0.52),
    "liver": (0.39, 0.51),
    "kidney": (0.56, 0.48),
    "spleen": (0.68, 0.43),
    "stomach": (0.52, 0.45),
    "pancreas": (0.43, 0.40),
    "adiposetissue": (0.57, 0.37),
    "colon": (0.48, 0.31),
    "bladder": (0.50, 0.25),
}


BODY_LABEL_OFFSETS = {
    "brain": (0.015, 0.030, "left"),
    "organ_nonspecific": (-0.020, 0.010, "right"),
    "thyroid": (0.020, -0.005, "left"),
    "artery": (0.035, 0.025, "left"),
    "muscle": (-0.020, 0.030, "right"),
    "lung": (-0.015, 0.030, "right"),
    "heart": (0.030, 0.020, "left"),
    "immune": (0.030, 0.005, "left"),
    "adrenalgland": (0.020, 0.025, "left"),
    "liver": (-0.035, 0.020, "right"),
    "kidney": (0.030, 0.000, "left"),
    "spleen": (0.030, 0.000, "left"),
    "stomach": (0.030, -0.010, "left"),
    "pancreas": (-0.025, -0.010, "right"),
    "adiposetissue": (0.025, -0.005, "left"),
    "colon": (0.025, -0.015, "left"),
    "bladder": (0.025, -0.005, "left"),
}


def value_color(value: float, cmap, norm):
    return cmap(np.clip(norm(value), 0, 1))


def add_soft_organ(
    ax: plt.Axes, xy, width, height, angle, color, alpha=0.18, lw=0.45
) -> None:
    ax.add_patch(
        patches.Ellipse(
            xy,
            width,
            height,
            angle=angle,
            facecolor=color,
            edgecolor="#cfcfcf",
            linewidth=lw,
            alpha=alpha,
            zorder=0,
        )
    )


def draw_reference_torso(ax: plt.Axes) -> None:
    def path_patch(
        verts: list[tuple[float, float]],
        codes: list[int],
        facecolor: str,
        edgecolor: str,
        alpha: float,
        linewidth: float,
        zorder: int = 0,
    ) -> None:
        ax.add_patch(
            patches.PathPatch(
                MplPath(verts, codes),
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                linewidth=linewidth,
                capstyle="round",
                joinstyle="round",
                zorder=zorder,
            )
        )

    body_fill = "#dcdcdc"
    body_edge = "#cfcfcf"
    organ_line = "#c7c7c7"
    lung_fill = "#b8d7e8"
    soft_red = "#efb7b7"
    gut_fill = "#d2d2d2"
    ax.add_patch(
        patches.Ellipse(
            (0.5, 0.855),
            0.145,
            0.172,
            facecolor=body_fill,
            edgecolor=body_edge,
            alpha=0.3,
            linewidth=0.55,
            zorder=0,
        )
    )
    ax.add_patch(
        patches.Arc(
            (0.468, 0.878),
            0.08,
            0.07,
            theta1=90,
            theta2=280,
            color="#c9c9c9",
            lw=0.45,
            alpha=0.3,
            zorder=0,
        )
    )
    ax.add_patch(
        patches.Arc(
            (0.53, 0.876),
            0.082,
            0.07,
            theta1=-95,
            theta2=90,
            color="#c9c9c9",
            lw=0.45,
            alpha=0.3,
            zorder=0,
        )
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.47, 0.7),
            0.06,
            0.09,
            boxstyle="round,pad=0.004,rounding_size=0.020",
            facecolor=body_fill,
            edgecolor=body_edge,
            alpha=0.24,
            linewidth=0.48,
            zorder=0,
        )
    )
    torso_verts = [
        (0.35, 0.69),
        (0.395, 0.71),
        (0.455, 0.69),
        (0.5, 0.655),
        (0.545, 0.69),
        (0.605, 0.71),
        (0.65, 0.69),
        (0.62, 0.56),
        (0.6, 0.42),
        (0.575, 0.3),
        (0.548, 0.205),
        (0.52, 0.105),
        (0.5, 0.045),
        (0.48, 0.105),
        (0.452, 0.205),
        (0.425, 0.3),
        (0.4, 0.42),
        (0.38, 0.56),
        (0.35, 0.69),
        (0.35, 0.69),
    ]
    torso_codes = (
        [MplPath.MOVETO]
        + [MplPath.LINETO] * (len(torso_verts) - 2)
        + [MplPath.CLOSEPOLY]
    )
    path_patch(torso_verts, torso_codes, body_fill, body_edge, 0.19, 0.55)
    left_arm_verts = [
        (0.355, 0.66),
        (0.305, 0.635),
        (0.25, 0.56),
        (0.23, 0.455),
        (0.205, 0.335),
        (0.19, 0.21),
        (0.15, 0.1),
        (0.135, 0.058),
        (0.16, 0.045),
        (0.185, 0.095),
        (0.225, 0.205),
        (0.26, 0.345),
        (0.29, 0.5),
        (0.322, 0.595),
        (0.37, 0.64),
        (0.355, 0.66),
    ]
    arm_codes = (
        [MplPath.MOVETO]
        + [MplPath.LINETO] * (len(left_arm_verts) - 2)
        + [MplPath.CLOSEPOLY]
    )
    path_patch(left_arm_verts, arm_codes, body_fill, body_edge, 0.13, 0.52)
    path_patch(
        [(1 - x, y) for x, y in left_arm_verts],
        arm_codes,
        body_fill,
        body_edge,
        0.13,
        0.52,
    )
    ax.plot(
        [0.5, 0.5], [0.705, 0.07], color="#c9d8ee", linewidth=2.0, alpha=0.36, zorder=0
    )
    ax.plot(
        [0.5, 0.468], [0.64, 0.548], color="#c9d8ee", linewidth=1.0, alpha=0.3, zorder=0
    )
    ax.plot(
        [0.5, 0.532], [0.64, 0.548], color="#c9d8ee", linewidth=1.0, alpha=0.3, zorder=0
    )
    for y, width in [(0.585, 0.225), (0.545, 0.255), (0.505, 0.27), (0.465, 0.255)]:
        ax.add_patch(
            patches.Arc(
                (0.5, y),
                width,
                0.12,
                theta1=195,
                theta2=345,
                color=organ_line,
                lw=0.4,
                alpha=0.18,
                zorder=0,
            )
        )
    add_soft_organ(
        ax, (0.438, 0.505), 0.128, 0.212, -10, lung_fill, alpha=0.24, lw=0.38
    )
    add_soft_organ(ax, (0.562, 0.505), 0.128, 0.212, 10, lung_fill, alpha=0.24, lw=0.38)
    add_soft_organ(ax, (0.51, 0.475), 0.105, 0.095, -18, soft_red, alpha=0.25, lw=0.38)
    add_soft_organ(ax, (0.405, 0.365), 0.145, 0.12, -10, soft_red, alpha=0.16, lw=0.34)
    add_soft_organ(ax, (0.557, 0.345), 0.118, 0.16, 14, soft_red, alpha=0.13, lw=0.34)
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.395, 0.245),
            0.21,
            0.155,
            boxstyle="round,pad=0.010,rounding_size=0.050",
            facecolor=soft_red,
            edgecolor="#d6a7a7",
            linewidth=0.36,
            alpha=0.13,
            zorder=0,
        )
    )
    ax.add_patch(
        patches.Arc(
            (0.5, 0.205),
            0.21,
            0.15,
            theta1=200,
            theta2=-20,
            color="#d8aaa8",
            linewidth=2.1,
            alpha=0.18,
            zorder=0,
        )
    )
    for cx, cy, w, h in [
        (0.462, 0.245, 0.06, 0.042),
        (0.51, 0.248, 0.06, 0.044),
        (0.55, 0.222, 0.052, 0.038),
        (0.485, 0.21, 0.07, 0.044),
        (0.528, 0.185, 0.062, 0.04),
        (0.468, 0.174, 0.054, 0.034),
    ]:
        ax.add_patch(
            patches.Ellipse(
                (cx, cy),
                w,
                h,
                facecolor=gut_fill,
                edgecolor="#bfbfbf",
                linewidth=0.36,
                alpha=0.16,
                zorder=0,
            )
        )


def draw_body_points_panel(
    ax: plt.Axes, values: dict[str, float], title: str, n_samples: int, cmap, norm
) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    draw_reference_torso(ax)
    for organ in BODY_DRAW_ORDER:
        x, y = BODY_POS[organ]
        color = value_color(values[organ], cmap, norm)
        ax.scatter(
            [x], [y], s=34, c=[color], edgecolors="#1f1f1f", linewidths=0.5, zorder=5
        )
    for organ in BODY_DRAW_ORDER:
        x, y = BODY_POS[organ]
        dx, dy, ha = BODY_LABEL_OFFSETS[organ]
        ax.text(
            x + dx,
            y + dy,
            BODY_LABELS[organ],
            ha=ha,
            va="center",
            fontsize=6.6,
            color="#111111",
            zorder=6,
        )
    ax.text(0.5, 1.105, title, ha="center", va="top", fontsize=10.5, color="#111111")
    ax.text(
        0.5,
        1.048,
        f"({n_samples} samples)",
        ha="center",
        va="top",
        fontsize=8.4,
        fontstyle="italic",
        color="#111111",
    )
    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(0.025, 1.125)
