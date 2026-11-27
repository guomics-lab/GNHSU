import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from gnhsu.common.paths import ROOT
OUTPUT_DIR = ROOT / "results" / "longitudinal"
PROJECT_ROOT = ROOT
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
from gnhsu.workflows.legacy import run_longitudinal_models as lmm

PERFORMANCE_FILE = ROOT / "results" / "scientific" / "performance_wide.csv"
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


def correlation_test(x, y, method):
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if data.shape[0] < 4:
        return (np.nan, np.nan, data.shape[0])
    if method == "pearson":
        r, p = stats.pearsonr(data["x"], data["y"])
    else:
        r, p = stats.spearmanr(data["x"], data["y"])
    return (float(r), float(p), int(data.shape[0]))


def build_analysis_table():
    fit = pd.read_csv(TABLE_DIR / "13_lmm_organ_rate_fit_summary.csv")
    perf = pd.read_csv(PERFORMANCE_FILE)
    perf = perf.rename(columns={"Organ": "outcome_model"})
    organ_rate_tables = []
    for metric, label in [("z", "z_main"), ("raw", "raw_sensitivity")]:
        wide_path = (
            TABLE_DIR / f"07_lmm_individual_organ_age_gap_rates_{label}_wide.csv"
        )
        wide = pd.read_csv(wide_path)
        organ_cols = [c for c in wide.columns if c != "Id"]
        mean_rate = (
            wide[organ_cols]
            .mean(axis=0)
            .rename("mean_individual_lmm_rate")
            .reset_index()
        )
        mean_rate = mean_rate.rename(columns={"index": "outcome_model"})
        sd_rate = (
            wide[organ_cols].std(axis=0).rename("sd_individual_lmm_rate").reset_index()
        )
        sd_rate = sd_rate.rename(columns={"index": "outcome_model"})
        tmp = (
            fit.loc[fit["metric"].eq(metric)]
            .merge(mean_rate, on="outcome_model", how="left")
            .merge(sd_rate, on="outcome_model", how="left")
        )
        tmp["abs_fixed_time_beta"] = tmp["fixed_time_beta"].abs()
        tmp["abs_mean_individual_lmm_rate"] = tmp["mean_individual_lmm_rate"].abs()
        organ_rate_tables.append(tmp)
    organ_rate = pd.concat(organ_rate_tables, ignore_index=True)
    keep_perf_cols = [
        "outcome_model",
        "val_Pearson",
        "val_MAE",
        "val_R2",
        "test_Pearson",
        "test_MAE",
        "test_R2",
        "n_val",
        "n_test",
    ]
    return organ_rate.merge(perf[keep_perf_cols], on="outcome_model", how="left")


def run_tests(analysis):
    rate_vars = [
        "fixed_time_beta",
        "mean_individual_lmm_rate",
        "abs_fixed_time_beta",
        "abs_mean_individual_lmm_rate",
    ]
    performance_vars = ["val_Pearson", "val_MAE", "test_Pearson", "test_MAE"]
    rows = []
    for metric, metric_df in analysis.groupby("metric"):
        for rate_var in rate_vars:
            for performance_var in performance_vars:
                for method in ["pearson", "spearman"]:
                    r, p, n = correlation_test(
                        metric_df[rate_var], metric_df[performance_var], method
                    )
                    rows.append(
                        {
                            "metric": metric,
                            "rate_variable": rate_var,
                            "performance_variable": performance_var,
                            "method": method,
                            "n_organs": n,
                            "r": r,
                            "p": p,
                        }
                    )
    out = pd.DataFrame(rows)
    out["q_all"] = lmm.bh_fdr(out["p"])
    out["q_by_metric_ratevar"] = np.nan
    for _, idx in out.groupby(["metric", "rate_variable"]).groups.items():
        out.loc[idx, "q_by_metric_ratevar"] = lmm.bh_fdr(out.loc[idx, "p"])
    return out


def save_scatter_grid(analysis):
    z = analysis.loc[analysis["metric"].eq("z")].copy()
    pairs = [
        ("val_Pearson", "fixed_time_beta"),
        ("val_MAE", "fixed_time_beta"),
        ("val_Pearson", "abs_fixed_time_beta"),
        ("val_MAE", "abs_fixed_time_beta"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (x_col, y_col) in zip(axes.ravel(), pairs):
        sns.regplot(
            data=z,
            x=x_col,
            y=y_col,
            ax=ax,
            ci=None,
            scatter_kws={"s": 38, "alpha": 0.8},
        )
        r, p, n = correlation_test(z[x_col], z[y_col], "pearson")
        ax.set_title(f"{y_col} vs {x_col}\nr={r:.2f}, p={p:.3g}, n={n}")
        for _, row in z.iterrows():
            ax.text(
                row[x_col],
                row[y_col],
                display_organ_label(row["outcome_model"]),
                fontsize=6,
                alpha=0.75,
            )
    fig.suptitle("LMM z age-gap rate offset vs organ model performance", y=1.02)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "08_lmm_rate_offset_vs_model_performance_z_main.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def append_readme_note(test_table):
    return None


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    analysis = build_analysis_table()
    analysis.to_csv(
        TABLE_DIR / "14_lmm_rate_offset_vs_model_performance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    tests = run_tests(analysis)
    tests.to_csv(
        TABLE_DIR / "15_lmm_rate_offset_vs_model_performance_tests.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_scatter_grid(analysis)
    append_readme_note(tests)
    lmm.write_file_inventory()
    print("Done. Rate-performance correlation analysis written.", flush=True)


if __name__ == "__main__":
    main()
