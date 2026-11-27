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
REPORT_DIR = OUTPUT_DIR / "reports"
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


def random_time_slope(fit, subject_id):
    """Extract the participant-specific random time slope from a fitted MixedLM."""
    if fit is None:
        return np.nan
    try:
        random_effect = fit.random_effects.get(subject_id)
        if random_effect is None:
            random_effect = fit.random_effects.get(str(subject_id))
        if random_effect is None:
            return np.nan
        if "time_since_baseline_years" in random_effect.index:
            return float(random_effect["time_since_baseline_years"])
        for name in random_effect.index:
            if "time" in str(name):
                return float(random_effect[name])
        return np.nan
    except Exception:
        return np.nan


def build_lmm_input():
    df, raw_models, organ_models = lmm.load_analysis_data()
    repeated, visits = lmm.prepare_longitudinal_subjects(df)
    baseline, _ = lmm.first_last_records(repeated)
    baseline_covariates = lmm.build_baseline_covariates(
        baseline, visits, raw_models, organ_models
    )
    longitudinal = lmm.build_lmm_dataset(
        repeated, baseline_covariates, raw_models, organ_models
    )
    return (longitudinal, organ_models)


def estimate_individual_organ_rates(longitudinal, organ_models, metric):
    """Fit one LMM per organ and return fixed + random time slope per participant."""
    rows = []
    fit_rows = []
    for organ in organ_models:
        print(f"Fitting {metric} organ rate: {organ}", flush=True)
        y_col = f"{metric}_{organ}"
        baseline_col = f"baseline_{metric}_{organ}"
        dat = longitudinal.rename(columns={baseline_col: "baseline_age_gap"}).copy()
        fit, status, message, model_dat = lmm.run_mixedlm(
            dat, y_col, include_factor=False
        )
        fixed_time = lmm.extract_param(fit, "time_since_baseline_years")["beta"]
        fit_rows.append(
            {
                "metric": metric,
                "outcome_model": organ,
                "n_rows": model_dat.shape[0],
                "n_ids": model_dat["Id"].nunique() if "Id" in model_dat else 0,
                "status": status,
                "fixed_time_beta": fixed_time,
                "fixed_time_se": lmm.extract_param(fit, "time_since_baseline_years")[
                    "se"
                ],
                "fixed_time_p": lmm.extract_param(fit, "time_since_baseline_years")[
                    "p"
                ],
                "random_slope_variance": lmm.random_slope_variance(fit),
                "warning_or_error": message,
            }
        )
        for subject_id in sorted(model_dat["Id"].unique()):
            random_slope = random_time_slope(fit, subject_id)
            rows.append(
                {
                    "Id": subject_id,
                    "metric": metric,
                    "outcome_model": organ,
                    "fixed_time_beta": fixed_time,
                    "random_time_slope": random_slope,
                    "individual_lmm_rate": fixed_time + random_slope
                    if pd.notna(fixed_time) and pd.notna(random_slope)
                    else np.nan,
                    "fit_status": status,
                }
            )
    rate_long = pd.DataFrame(rows)
    fit_summary = pd.DataFrame(fit_rows)
    rate_wide = rate_long.pivot(
        index="Id", columns="outcome_model", values="individual_lmm_rate"
    ).reset_index()
    return (rate_long, rate_wide, fit_summary)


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


def save_correlation_heatmap(correlation, metric, method):
    matrix = correlation.pivot(index="organ_a", columns="organ_b", values="correlation")
    matrix = matrix.loc[sorted(matrix.index), sorted(matrix.columns)]
    matrix = matrix.rename(index=display_organ_label, columns=display_organ_label)
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        matrix,
        vmin=-1,
        vmax=1,
        center=0,
        cmap="vlag",
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        linecolor="white",
        square=True,
        cbar_kws={"label": f"{method} r"},
        ax=ax,
    )
    ax.set_title(
        f"LMM-estimated individual organ age-gap rate correlation ({metric}, {method})"
    )
    ax.set_xlabel("Organ")
    ax.set_ylabel("Organ")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"07_lmm_organ_rate_correlation_heatmap_{metric}_{method}.pdf"
    )
    plt.close(fig)


def append_readme_note():
    return None


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    longitudinal, organ_models = build_lmm_input()
    all_fit_summaries = []
    for metric, label in [("z", "z_main"), ("raw", "raw_sensitivity")]:
        rate_long, rate_wide, fit_summary = estimate_individual_organ_rates(
            longitudinal, organ_models, metric
        )
        all_fit_summaries.append(fit_summary)
        rate_long.to_csv(
            TABLE_DIR / f"07_lmm_individual_organ_age_gap_rates_{label}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        rate_wide.to_csv(
            TABLE_DIR / f"07_lmm_individual_organ_age_gap_rates_{label}_wide.csv",
            index=False,
            encoding="utf-8-sig",
        )
        for method in ["pearson", "spearman"]:
            corr = correlation_long(rate_wide, method)
            corr.to_csv(
                TABLE_DIR / f"08_lmm_organ_rate_correlation_{label}_{method}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            save_correlation_heatmap(corr, metric, method)
    fit_summary_all = pd.concat(all_fit_summaries, ignore_index=True)
    fit_summary_all.to_csv(
        TABLE_DIR / "13_lmm_organ_rate_fit_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    append_readme_note()
    lmm.write_file_inventory()
    print(f"Done. Organ rate correlations written to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
