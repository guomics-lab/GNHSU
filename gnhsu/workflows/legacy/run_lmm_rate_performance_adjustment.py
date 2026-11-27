import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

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


def fit_performance_adjustment(metric_df, rate_col):
    """Regress organ-level rate on validation Pearson and MAE, then return residuals."""
    dat = (
        metric_df[["outcome_model", rate_col, "val_Pearson", "val_MAE"]].dropna().copy()
    )
    x = sm.add_constant(dat[["val_Pearson", "val_MAE"]], has_constant="add")
    y = dat[rate_col].astype(float)
    model = sm.OLS(y, x).fit()
    dat["predicted_by_performance"] = model.predict(x)
    dat["performance_adjusted_rate_residual"] = model.resid
    dat["raw_rate_rank"] = dat[rate_col].rank(ascending=False, method="min").astype(int)
    dat["adjusted_rate_rank"] = (
        dat["performance_adjusted_rate_residual"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    dat["rank_shift_adjusted_minus_raw"] = (
        dat["adjusted_rate_rank"] - dat["raw_rate_rank"]
    )
    return (dat, model)


def collect_model_summary(model, metric, rate_col):
    rows = []
    for term in model.params.index:
        rows.append(
            {
                "metric": metric,
                "rate_variable": rate_col,
                "term": term,
                "beta": model.params.get(term, np.nan),
                "se": model.bse.get(term, np.nan),
                "t": model.tvalues.get(term, np.nan),
                "p": model.pvalues.get(term, np.nan),
                "r_squared": model.rsquared,
                "adj_r_squared": model.rsquared_adj,
                "n_organs": int(model.nobs),
            }
        )
    return rows


def save_rank_plot(adjusted, metric, rate_col):
    dat = adjusted.sort_values("performance_adjusted_rate_residual").copy()
    y = np.arange(len(dat))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(dat[rate_col], y, label="Raw LMM rate beta", color="#3b6ea8", s=35)
    ax.scatter(
        dat["performance_adjusted_rate_residual"],
        y,
        label="Performance-adjusted residual",
        color="#b24c3d",
        s=35,
    )
    for _, row in dat.iterrows():
        yi = list(dat["outcome_model"]).index(row["outcome_model"])
        ax.plot(
            [row[rate_col], row["performance_adjusted_rate_residual"]],
            [yi, yi],
            color="#cccccc",
            lw=0.8,
            zorder=1,
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(dat["outcome_model"].map(display_organ_label))
    ax.set_xlabel("Rate beta / performance-adjusted residual")
    ax.set_ylabel("Organ")
    ax.set_title(f"Raw vs performance-adjusted organ age-gap rate ({metric})")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"09_lmm_rate_performance_adjusted_rank_{metric}_{rate_col}.pdf"
    )
    plt.close(fig)


def save_model_fit_plot(adjusted, metric, rate_col, model):
    dat = adjusted.copy()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.regplot(
        data=dat,
        x="predicted_by_performance",
        y=rate_col,
        ci=None,
        scatter_kws={"s": 42, "alpha": 0.85},
        ax=ax,
    )
    for _, row in dat.iterrows():
        ax.text(
            row["predicted_by_performance"],
            row[rate_col],
            display_organ_label(row["outcome_model"]),
            fontsize=7,
        )
    ax.axline((0, 0), slope=1, color="black", lw=0.8, linestyle="--")
    ax.set_xlabel("Rate predicted by val_Pearson + val_MAE")
    ax.set_ylabel("Observed LMM rate beta")
    ax.set_title(f"Performance model fit ({metric}); R2={model.rsquared:.3f}")
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"10_lmm_rate_predicted_by_performance_{metric}_{rate_col}.pdf"
    )
    plt.close(fig)


def append_readme_note(model_summary, adjusted):
    return None


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    analysis = pd.read_csv(TABLE_DIR / "14_lmm_rate_offset_vs_model_performance.csv")
    adjusted_tables = []
    summary_rows = []
    for metric, metric_df in analysis.groupby("metric"):
        for rate_col in ["fixed_time_beta", "mean_individual_lmm_rate"]:
            adjusted, model = fit_performance_adjustment(metric_df, rate_col)
            adjusted["metric"] = metric
            adjusted["rate_variable"] = rate_col
            adjusted_tables.append(adjusted)
            summary_rows.extend(collect_model_summary(model, metric, rate_col))
            save_rank_plot(adjusted, metric, rate_col)
            save_model_fit_plot(adjusted, metric, rate_col, model)
    adjusted_all = pd.concat(adjusted_tables, ignore_index=True)
    adjusted_all.to_csv(
        TABLE_DIR / "16_lmm_rate_performance_adjusted_residuals.csv",
        index=False,
        encoding="utf-8-sig",
    )
    model_summary = pd.DataFrame(summary_rows)
    model_summary.to_csv(
        TABLE_DIR / "17_lmm_rate_performance_adjustment_model_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    append_readme_note(model_summary, adjusted_all)
    lmm.write_file_inventory()
    print("Done. Performance-adjusted organ rate analysis written.", flush=True)


if __name__ == "__main__":
    main()
