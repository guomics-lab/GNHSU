"""Render the figure5 panels from computed tables."""

from matplotlib import pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns

from gnhsu.evaluation.disease_association import (
    DISEASE_LABELS, GROUP_LABELS, GROUP_ORDER, MAIN_15_MODELS, q_stars,
)
from gnhsu.figures.export import save_pdf


mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.grid"] = False

POSITIVE_RED = "#B54B50"
NEGATIVE_BLUE = "#3F6F9F"
ORGAN_PLUS_ORANGE = "#B87333"
ORGAN_MINUS_GREEN = "#3F7556"
EDGE_GREY = "#525252"
PURE_BLACK = "#000000"

DISEASE_MARKER_AREA = 5.8**2 * 3.0
BURDEN_MARKER_AREA = 36.0 * 3.0

sns.set_theme(style="white", font="Arial")


def plot_panels(disease_results, continuous, contrasts, omnibus, out_dir):
    # Stage 6. Plot corrected Figure 5A-C using the latest marker style.
    def beta_colors(values: pd.Series) -> list[str]:
        return [
            POSITIVE_RED if value > 0 else NEGATIVE_BLUE if value < 0 else "#8A8A8A"
            for value in pd.to_numeric(values, errors="coerce")
        ]

    def finalize_axis(ax: plt.Axes) -> None:
        ax.grid(False)
        ax.tick_params(axis="both", colors=PURE_BLACK)
        ax.xaxis.label.set_color(PURE_BLACK)
        ax.yaxis.label.set_color(PURE_BLACK)
        ax.title.set_color(PURE_BLACK)
        for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            tick_label.set_color(PURE_BLACK)
        for spine_name in ["left", "bottom"]:
            ax.spines[spine_name].set_color(PURE_BLACK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def plot_disease_forest(disease: str, filename: str) -> None:
        sub = disease_results[disease_results["disease"].eq(disease)].copy()
        sub["model_order"] = sub["model"].map(
            {m: i for i, m in enumerate(MAIN_15_MODELS)}
        )
        sub = sub.sort_values(
            ["beta_z", "model_order"], ascending=[True, True], na_position="last"
        ).reset_index(drop=True)
        # Increase panel height to keep organ labels readable in manuscript PDFs.
        fig, ax = plt.subplots(figsize=(7.3, 8.4))
        y = np.arange(len(sub))
        ok = sub["status"].eq("OK") & sub["beta_z"].notna()
        if ok.any():
            ok_sub = sub.loc[ok]
            ok_y = y[ok.to_numpy()]
            xerr = np.vstack(
                [
                    ok_sub["beta_z"] - ok_sub["ci_low"],
                    ok_sub["ci_high"] - ok_sub["beta_z"],
                ]
            )
            ax.errorbar(
                ok_sub["beta_z"],
                ok_y,
                xerr=xerr,
                fmt="none",
                ecolor=EDGE_GREY,
                elinewidth=1.2,
                capsize=0,
                zorder=2,
            )
            ax.scatter(
                ok_sub["beta_z"],
                ok_y,
                c=beta_colors(ok_sub["beta_z"]),
                edgecolors=EDGE_GREY,
                linewidths=0.8,
                s=DISEASE_MARKER_AREA,
                zorder=3,
            )
        ax.axvline(0, color=PURE_BLACK, linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["model_label"])
        ax.set_xlabel("Disease coefficient in z-scored age gap")
        ax.set_title(
            f"{DISEASE_LABELS[disease]} - Validation / GNHS",
            fontsize=10.5,
            pad=22,
            color=PURE_BLACK,
        )
        left = float(np.nanmin(sub.loc[ok, "ci_low"]))
        right = float(np.nanmax(sub.loc[ok, "ci_high"]))
        span = right - left
        ax.set_xlim(left, right + span * 0.42)
        ax.set_ylim(-0.75, len(sub) + 0.55)
        q_x = right + span * 0.05
        ax.text(
            q_x,
            len(sub) + 0.2,
            "q value",
            ha="left",
            va="center",
            fontsize=8.8,
            color=PURE_BLACK,
        )
        for pos, row in enumerate(sub.itertuples()):
            q = pd.to_numeric(row.q_value, errors="coerce")
            q_label = f"{q:.2g}" if pd.notna(q) and row.status == "OK" else row.status
            stars = q_stars(q)
            if stars and row.status == "OK":
                q_label = f"{q_label}{stars}"
            ax.text(
                q_x,
                pos,
                q_label,
                ha="left",
                va="center",
                fontsize=8.0,
                color=PURE_BLACK,
            )
        finalize_axis(ax)
        fig.tight_layout()
        save_pdf(fig, out_dir / filename)
        plt.close(fig)

    plot_disease_forest("t2d", "Figure5B.pdf")
    plot_disease_forest("hyp", "Figure5C.pdf")
    plot_disease_forest("dys", "Figure5D.pdf")

    # Stage 7. Plot corrected Figure 5D.
    view = continuous.copy()
    view["label"] = (
        view["disease_label"]
        + " | "
        + view["term"].map(
            {"n_accelerated_groups": "organ +", "n_delayed_groups": "organ -"}
        )
    )
    view["plot_order"] = view["disease"].map({"dys": 0, "hyp": 1, "t2d": 2}) * 2 + view[
        "term"
    ].map({"n_delayed_groups": 0, "n_accelerated_groups": 1})
    view = view.sort_values("plot_order").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    y = np.arange(len(view))
    xerr = np.vstack(
        [view["logOR"] - view["log_ci_low"], view["log_ci_high"] - view["logOR"]]
    )
    colors = view["term"].map(
        {
            "n_accelerated_groups": ORGAN_PLUS_ORANGE,
            "n_delayed_groups": ORGAN_MINUS_GREEN,
        }
    )
    ax.errorbar(
        view["logOR"],
        y,
        xerr=xerr,
        fmt="none",
        ecolor=EDGE_GREY,
        elinewidth=1.0,
        zorder=2,
    )
    ax.scatter(
        view["logOR"],
        y,
        c=colors,
        edgecolor="#333333",
        linewidths=0.8,
        s=BURDEN_MARKER_AREA,
        zorder=3,
    )
    ax.axvline(0, color=PURE_BLACK, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(view["label"], fontsize=8.5)
    ax.set_xlabel("Log odds ratio per additional directional extreme group")
    ax.set_title(
        "Figure 5E  Accelerated and delayed burden",
        fontsize=10.5,
        pad=10,
        color=PURE_BLACK,
    )
    left = float(np.nanmin(view["log_ci_low"]))
    right = float(np.nanmax(view["log_ci_high"]))
    span = max(0.1, right - left)
    ax.set_xlim(left - span * 0.12, right + span * 0.34)
    q_x = right + span * 0.04
    ax.set_ylim(len(view) - 0.55, -0.75)
    ax.text(q_x, -0.48, "q", fontsize=8.5, color=PURE_BLACK)
    for pos, row in enumerate(view.to_dict("records")):
        q_value = pd.to_numeric(row["q_value"], errors="coerce")
        q_label = f"{q_value:.2g}" if pd.notna(q_value) else ""
        stars = q_stars(q_value)
        if stars:
            q_label += stars
        ax.text(q_x, pos, q_label, va="center", fontsize=8.0, color=PURE_BLACK)
    finalize_axis(ax)
    fig.tight_layout()
    fig5d = out_dir / "Figure5E.pdf"
    save_pdf(fig, fig5d)
    plt.close(fig)

    # Stage 8. Plot corrected Figure 5E.
    disease_order = ["t2d", "dys", "hyp"]
    matrix = (
        contrasts.pivot(index="group", columns="disease", values="logOR")
        .reindex(GROUP_ORDER)
        .loc[:, disease_order]
    )
    stars = (
        contrasts.pivot(index="group", columns="disease", values="significance")
        .reindex(GROUP_ORDER)
        .loc[:, disease_order]
        .fillna("")
    )
    omnibus_q = omnibus.set_index("disease")["q_value"].reindex(disease_order)
    plot_matrix = matrix.copy()
    plot_matrix.index = [GROUP_LABELS[g] for g in plot_matrix.index]
    plot_matrix.columns = [DISEASE_LABELS[d] for d in plot_matrix.columns]
    finite_abs = np.abs(plot_matrix.to_numpy(dtype=float))
    finite_abs = finite_abs[np.isfinite(finite_abs)]
    vmax = (
        1.0
        if finite_abs.size == 0
        else max(1.0, min(3.0, float(np.nanpercentile(finite_abs, 95))))
    )
    fig, ax = plt.subplots(figsize=(5.9, 4.9))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e6e6e6")
    sns.heatmap(
        plot_matrix,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=stars.to_numpy(),
        fmt="",
        linewidths=0.4,
        linecolor="#f2f2f2",
        cbar_kws={"label": "Log odds ratio vs Normal", "shrink": 0.75},
    )
    ax.set_title(
        "Figure 5F  Directional group contrasts",
        fontsize=10.5,
        pad=10,
        color=PURE_BLACK,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    tick_labels = [
        f"{DISEASE_LABELS[name]}\nOmnibus q = {omnibus_q[name]:.3g}"
        for name in disease_order
    ]
    ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=7)
    ax.tick_params(axis="x", colors=PURE_BLACK)
    ax.tick_params(axis="y", labelrotation=0, colors=PURE_BLACK)
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_color(PURE_BLACK)
    fig.tight_layout()
    fig5e = out_dir / "Figure5F.pdf"
    save_pdf(fig, fig5e)
    plt.close(fig)
