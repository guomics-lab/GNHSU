import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from gnhsu.common.paths import ROOT
OUTPUT_DIR = ROOT / "results" / "longitudinal"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
from gnhsu.workflows.legacy import run_longitudinal_models as lmm

matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    }
)
sns.set_theme(style="whitegrid", font="Arial")
ORGAN_DISPLAY_LABELS = {
    "adrenalgland": "Adrenal gland",
    "multiorgan_mean": "Multiorgan mean",
    "organ_nonspecific": "Organ nonspecific",
}


def display_organ_label(name):
    text = str(name)
    return ORGAN_DISPLAY_LABELS.get(text, text.replace("_", " ").capitalize())


def correlation_long(rate_wide, method):
    organ_cols = [c for c in rate_wide.columns if c != "Id"]
    rows = []
    for organ_a in organ_cols:
        for organ_b in organ_cols:
            if organ_a == organ_b:
                pair = rate_wide[[organ_a]].dropna()
                corr_value = 1.0 if pair.shape[0] >= 3 else np.nan
            else:
                pair = rate_wide[[organ_a, organ_b]].dropna()
                corr_value = (
                    pair[organ_a].corr(pair[organ_b], method=method)
                    if pair.shape[0] >= 3
                    else np.nan
                )
            rows.append(
                {
                    "organ_a": organ_a,
                    "organ_b": organ_b,
                    "method": method,
                    "n": pair.shape[0],
                    "correlation": corr_value,
                }
            )
    return pd.DataFrame(rows)


def save_adjusted_slope_forest(adjusted):
    dat = adjusted[
        adjusted["metric"].eq("z") & adjusted["rate_variable"].eq("fixed_time_beta")
    ].copy()
    dat = dat.sort_values("performance_adjusted_rate_residual")
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(dat))
    colors = np.where(
        dat["performance_adjusted_rate_residual"] >= 0, "#b23a48", "#3b6ea8"
    )
    ax.barh(y, dat["performance_adjusted_rate_residual"], color=colors, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(dat["outcome_model"].map(display_organ_label))
    ax.set_xlabel("Performance-adjusted z age-gap rate residual")
    ax.set_ylabel("Organ model")
    ax.set_title("Performance-adjusted organ age-gap rate")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "11_lmm_fixed_time_slope_forest_z_performance_adjusted.pdf"
    )
    plt.close(fig)


def save_adjusted_correlation_heatmap(correlation, metric, method):
    matrix = correlation.pivot(index="organ_a", columns="organ_b", values="correlation")
    matrix = matrix.loc[sorted(matrix.index), sorted(matrix.columns)]
    matrix = matrix.rename(index=display_organ_label, columns=display_organ_label)
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(9, 8))
    cbar_label = f"{method} r"
    sns.heatmap(
        matrix,
        mask=mask,
        vmin=-1,
        vmax=1,
        center=0,
        cmap="vlag",
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        linecolor="white",
        square=True,
        cbar_kws={"label": cbar_label, "shrink": 0.72, "pad": 0.02},
        ax=ax,
    )
    ax.set_title(
        f"Performance-adjusted individual organ rate correlation ({metric}, {method})\nadjustment is organ-level column shift; correlations unchanged"
    )
    ax.set_xlabel("Organ")
    ax.set_ylabel("Organ")
    if metric == "z" and method == "pearson":
        off_diagonal = (
            matrix.where(~np.eye(matrix.shape[0], dtype=bool)).stack().dropna()
        )
        inset_ax = fig.add_axes([0.64, 0.61, 0.22, 0.22])
        inset_ax.hist(
            off_diagonal,
            bins=np.linspace(-0.2, 1.0, 13),
            color="#f4a39a",
            edgecolor="#8b8b8b",
            linewidth=0.8,
        )
        inset_ax.set_title("Correlation distribution", fontsize=11, pad=4)
        inset_ax.set_xlabel("Pearson r", fontsize=10, labelpad=1)
        inset_ax.set_ylabel("Count", fontsize=10, labelpad=1)
        inset_ax.set_xlim(-0.2, 1.0)
        inset_ax.tick_params(axis="both", labelsize=9, length=3)
        inset_ax.spines["top"].set_visible(False)
        inset_ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.16, right=0.9, bottom=0.14, top=0.88)
    fig.savefig(
        FIGURE_DIR
        / f"12_lmm_organ_rate_correlation_heatmap_{metric}_performance_adjusted_{method}.pdf"
    )
    plt.close(fig)


def build_adjusted_individual_rates(adjusted):
    output_tables = []
    for metric, label in [("z", "z_main"), ("raw", "raw_sensitivity")]:
        pred = adjusted[
            adjusted["metric"].eq(metric)
            & adjusted["rate_variable"].eq("fixed_time_beta")
        ][
            [
                "outcome_model",
                "predicted_by_performance",
                "performance_adjusted_rate_residual",
            ]
        ].copy()
        pred_map = dict(zip(pred["outcome_model"], pred["predicted_by_performance"]))
        wide = pd.read_csv(
            TABLE_DIR / f"07_lmm_individual_organ_age_gap_rates_{label}_wide.csv"
        )
        adjusted_wide = wide.copy()
        for organ, predicted in pred_map.items():
            if organ in adjusted_wide.columns:
                adjusted_wide[organ] = adjusted_wide[organ] - predicted
        adjusted_wide.to_csv(
            TABLE_DIR
            / f"19_lmm_individual_organ_age_gap_rates_{label}_performance_adjusted_wide.csv",
            index=False,
            encoding="utf-8-sig",
        )
        for method in ["pearson", "spearman"]:
            corr = correlation_long(adjusted_wide, method)
            corr.to_csv(
                TABLE_DIR
                / f"20_lmm_organ_rate_correlation_{label}_performance_adjusted_{method}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            save_adjusted_correlation_heatmap(corr, metric, method)
        output_tables.append(adjusted_wide)
    return output_tables


def compare_original_and_adjusted_correlations():
    rows = []
    for label in ["z_main", "raw_sensitivity"]:
        for method in ["pearson", "spearman"]:
            original = pd.read_csv(
                TABLE_DIR / f"08_lmm_organ_rate_correlation_{label}_{method}.csv"
            )
            adjusted = pd.read_csv(
                TABLE_DIR
                / f"20_lmm_organ_rate_correlation_{label}_performance_adjusted_{method}.csv"
            )
            merged = original.merge(
                adjusted,
                on=["organ_a", "organ_b", "method", "n"],
                suffixes=("_original", "_performance_adjusted"),
            )
            merged["absolute_difference"] = (
                merged["correlation_original"]
                - merged["correlation_performance_adjusted"]
            ).abs()
            rows.append(
                {
                    "analysis": label,
                    "method": method,
                    "n_pairs": merged.shape[0],
                    "max_abs_difference": merged["absolute_difference"].max(),
                    "mean_abs_difference": merged["absolute_difference"].mean(),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(
        TABLE_DIR / "21_lmm_original_vs_performance_adjusted_correlation_check.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return out


def append_readme_note(check):
    return None


def main():
    adjusted = pd.read_csv(TABLE_DIR / "16_lmm_rate_performance_adjusted_residuals.csv")
    save_adjusted_slope_forest(adjusted)
    build_adjusted_individual_rates(adjusted)
    check = compare_original_and_adjusted_correlations()
    append_readme_note(check)
    lmm.write_file_inventory()
    print("Done. Secondary performance-adjusted outputs written.", flush=True)


if __name__ == "__main__":
    main()
