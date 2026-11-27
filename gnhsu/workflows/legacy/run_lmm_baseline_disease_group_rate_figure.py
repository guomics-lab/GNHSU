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
DISEASE_LABELS = {"dys": "DYS", "hyp": "HYP", "t2d": "T2D"}


def display_organ_label(name):
    text = str(name)
    return ORGAN_DISPLAY_LABELS.get(text, text.replace("_", " ").capitalize())


def load_baseline_diseases():
    df, raw_models, organ_models = lmm.load_analysis_data()
    repeated, visits = lmm.prepare_longitudinal_subjects(df)
    baseline, _ = lmm.first_last_records(repeated)
    keep = ["Id", "dys", "hyp", "t2d"]
    baseline = baseline[keep].copy()
    for col in ["dys", "hyp", "t2d"]:
        baseline[col] = pd.to_numeric(baseline[col], errors="coerce")
    return baseline


def summarize_group_rates():
    baseline = load_baseline_diseases()
    adjusted_wide = pd.read_csv(
        TABLE_DIR
        / "19_lmm_individual_organ_age_gap_rates_z_main_performance_adjusted_wide.csv"
    )
    raw_wide = pd.read_csv(
        TABLE_DIR / "07_lmm_individual_organ_age_gap_rates_z_main_wide.csv"
    )
    organ_cols = [c for c in adjusted_wide.columns if c != "Id"]
    merged_adjusted = baseline.merge(adjusted_wide, on="Id", how="inner")
    merged_raw = baseline.merge(raw_wide, on="Id", how="inner")
    rows = []
    for disease in ["dys", "hyp", "t2d"]:
        positive_ids = merged_adjusted.loc[merged_adjusted[disease].eq(1), "Id"]
        for organ in organ_cols:
            adjusted_values = merged_adjusted.loc[
                merged_adjusted["Id"].isin(positive_ids), organ
            ].dropna()
            raw_values = merged_raw.loc[
                merged_raw["Id"].isin(positive_ids), organ
            ].dropna()
            n = adjusted_values.shape[0]
            mean_adjusted = adjusted_values.mean()
            sd_adjusted = adjusted_values.std(ddof=1)
            se_adjusted = sd_adjusted / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                {
                    "baseline_group": disease,
                    "baseline_group_label": DISEASE_LABELS[disease],
                    "outcome_model": organ,
                    "outcome_label": display_organ_label(organ),
                    "n_positive": int(n),
                    "performance_adjusted_z_rate_mean": mean_adjusted,
                    "performance_adjusted_z_rate_sd": sd_adjusted,
                    "performance_adjusted_z_rate_se": se_adjusted,
                    "performance_adjusted_z_rate_ci_low": mean_adjusted
                    - 1.96 * se_adjusted,
                    "performance_adjusted_z_rate_ci_high": mean_adjusted
                    + 1.96 * se_adjusted,
                    "raw_lmm_z_rate_mean": raw_values.mean(),
                    "raw_lmm_z_rate_sd": raw_values.std(ddof=1),
                }
            )
    return pd.DataFrame(rows)


def save_group_rate_figure(summary):
    order_source = summary.loc[summary["baseline_group"].eq("dys")].sort_values(
        "performance_adjusted_z_rate_mean"
    )
    organ_order = order_source["outcome_label"].tolist()
    colors = {"DYS": "#b23a48", "HYP": "#3b6ea8", "T2D": "#3d7b5f"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.5), sharey=True, sharex=True)
    for ax, disease in zip(axes, ["dys", "hyp", "t2d"]):
        dat = summary.loc[summary["baseline_group"].eq(disease)].copy()
        dat["outcome_label"] = pd.Categorical(
            dat["outcome_label"], categories=organ_order, ordered=True
        )
        dat = dat.sort_values("outcome_label")
        y = np.arange(dat.shape[0])
        x = dat["performance_adjusted_z_rate_mean"].to_numpy()
        ci_low = dat["performance_adjusted_z_rate_ci_low"].to_numpy()
        ci_high = dat["performance_adjusted_z_rate_ci_high"].to_numpy()
        label = DISEASE_LABELS[disease]
        ax.errorbar(
            x,
            y,
            xerr=[x - ci_low, ci_high - x],
            fmt="o",
            color=colors[label],
            ecolor=colors[label],
            capsize=2.5,
            markersize=5,
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"Baseline {label}=1")
        ax.set_xlabel("Performance-adjusted z age-gap rate")
        ax.grid(axis="x", alpha=0.25)
        ax.text(
            0.98,
            0.03,
            f"n={int(dat['n_positive'].max())}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
        )
        if ax is axes[0]:
            ax.set_yticks(y)
            ax.set_yticklabels(dat["outcome_label"])
            ax.set_ylabel("Organ model")
        else:
            ax.tick_params(labelleft=False)
    fig.suptitle(
        "Organ z age-gap rate values in baseline disease-positive groups", y=1.02
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "13_lmm_baseline_disease_group_organ_z_rate_values.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    summary = summarize_group_rates()
    summary.to_csv(
        TABLE_DIR / "18_lmm_baseline_disease_group_organ_z_rate_values.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_group_rate_figure(summary)
    lmm.write_file_inventory()
    print("Done. Baseline disease group organ z-rate figure written.", flush=True)


if __name__ == "__main__":
    main()
