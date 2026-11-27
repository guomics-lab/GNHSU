import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm


from gnhsu.common.paths import ROOT
PACKAGE_ROOT = ROOT
OUTPUT_DIR = PACKAGE_ROOT / "results" / "longitudinal"
SOURCE_OUTPUT_DIR = OUTPUT_DIR
PROJECT_ROOT = PACKAGE_ROOT
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
for directory in [TABLE_DIR, FIGURE_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
CLINICAL_FILE = PACKAGE_ROOT / "results" / "scientific" / "clinical_canonical.csv"

BASELINE_FACTORS = [
    "BMI",
    "Glu",
    "HDL",
    "TC",
    "TG",
    "dys",
    "hyp",
    "t2d",
]

EXCLUDED_MODELS = {"bladder", "adiposetissue", "thyroid"}
NON_ORGAN_MODELS = {"conventional", "organ_nonspecific"}
MIN_VISITS = 2
MIN_FOLLOWUP_YEARS = 0.25
MIN_MODEL_ROWS = 80
MIN_MODEL_IDS = 30
MAXITER = 40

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


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def bh_fdr(p_values):
    values = pd.Series(p_values, dtype="float64")
    out = pd.Series(np.nan, index=values.index, dtype="float64")
    valid = values.dropna()
    if valid.empty:
        return out
    ordered = valid.sort_values()
    n = len(ordered)
    ranks = np.arange(1, n + 1)
    adjusted = ordered.to_numpy() * n / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out.loc[ordered.index] = adjusted
    return out


def load_analysis_data():
    df = pd.read_csv(CLINICAL_FILE, low_memory=False)
    df = df.loc[df["split"].eq("val")].copy()
    if "section4_role" in df.columns:
        df = df.loc[df["section4_role"].eq("main_analysis")].copy()

    raw_cols = [c for c in df.columns if c.startswith("raw_")]
    raw_models = [c.replace("raw_", "") for c in raw_cols]
    raw_models = [
        m for m in raw_models if m not in EXCLUDED_MODELS and f"z_{m}" in df.columns
    ]
    organ_models = [m for m in raw_models if m not in NON_ORGAN_MODELS]

    df["Age"] = safe_numeric(df["Age"])
    df["Id"] = df["Id"].astype(str)
    df["collectiondate_parsed"] = pd.to_datetime(
        df.get("collectiondate"), errors="coerce"
    )
    if "sex" not in df.columns:
        if "Gender" in df.columns:
            df["sex"] = safe_numeric(df["Gender"])
        else:
            df["sex"] = np.nan
    else:
        df["sex"] = safe_numeric(df["sex"])
        if df["sex"].notna().sum() == 0 and "Gender" in df.columns:
            df["sex"] = safe_numeric(df["Gender"])

    for model in raw_models:
        df[f"raw_{model}"] = safe_numeric(df[f"raw_{model}"])
        df[f"z_{model}"] = safe_numeric(df[f"z_{model}"])
    for factor in BASELINE_FACTORS:
        if factor in df.columns:
            df[factor] = safe_numeric(df[factor])

    return df, raw_models, organ_models


def prepare_longitudinal_subjects(df):
    sort_cols = ["Id", "Age", "collectiondate_parsed", "sid1"]
    available_sort_cols = [c for c in sort_cols if c in df.columns]
    repeated = df.dropna(subset=["Id", "Age"]).sort_values(available_sort_cols).copy()
    visits = (
        repeated.groupby("Id", dropna=True)
        .agg(
            n_visits=("Age", "size"),
            baseline_age=("Age", "min"),
            max_age=("Age", "max"),
        )
        .reset_index()
    )
    visits["followup_years"] = visits["max_age"] - visits["baseline_age"]
    visits = visits[
        (visits["n_visits"] >= MIN_VISITS)
        & (visits["followup_years"] >= MIN_FOLLOWUP_YEARS)
    ].copy()
    repeated = repeated[repeated["Id"].isin(visits["Id"])].copy()
    repeated = repeated.merge(
        visits[["Id", "n_visits", "baseline_age", "followup_years"]], on="Id"
    )
    repeated["time_since_baseline_years"] = repeated["Age"] - repeated["baseline_age"]
    return repeated, visits


def first_last_records(repeated):
    sort_cols = ["Id", "Age", "collectiondate_parsed", "sid1"]
    available_sort_cols = [c for c in sort_cols if c in repeated.columns]
    ordered = repeated.sort_values(available_sort_cols)
    baseline = ordered.groupby("Id", as_index=False).first()
    last = ordered.groupby("Id", as_index=False).last()
    return baseline, last


def build_baseline_covariates(baseline, visits, raw_models, organ_models):
    base = baseline.merge(
        visits[["Id", "n_visits", "baseline_age", "followup_years"]],
        on="Id",
        suffixes=("", "_visit"),
    )
    if "baseline_age_visit" in base.columns:
        base["baseline_age"] = base["baseline_age_visit"]
    base["sex"] = safe_numeric(base.get("sex"))
    for factor in BASELINE_FACTORS:
        if factor in base.columns:
            base[f"baseline_factor__{factor}"] = safe_numeric(base[factor])
        else:
            base[f"baseline_factor__{factor}"] = np.nan
    for model in raw_models:
        base[f"baseline_raw_{model}"] = safe_numeric(base.get(f"raw_{model}"))
        base[f"baseline_z_{model}"] = safe_numeric(base.get(f"z_{model}"))
    base["baseline_raw_multiorgan_mean"] = base[
        [f"baseline_raw_{m}" for m in organ_models]
    ].mean(axis=1, skipna=True)
    base["baseline_z_multiorgan_mean"] = base[
        [f"baseline_z_{m}" for m in organ_models]
    ].mean(axis=1, skipna=True)
    keep_cols = (
        ["Id", "baseline_age", "sex", "n_visits", "followup_years"]
        + [f"baseline_factor__{f}" for f in BASELINE_FACTORS]
        + [f"baseline_raw_{m}" for m in raw_models]
        + [f"baseline_z_{m}" for m in raw_models]
        + ["baseline_raw_multiorgan_mean", "baseline_z_multiorgan_mean"]
    )
    return base[keep_cols].copy()


def factor_transform(series):
    x = safe_numeric(series)
    valid = x.dropna()
    unique = set(valid.unique())
    if valid.empty:
        return x, "empty"
    if unique.issubset({0, 1}):
        return x, "binary_0_1"
    sd = valid.std(ddof=0)
    if not sd or np.isnan(sd):
        return pd.Series(np.nan, index=x.index), "constant"
    return (x - valid.mean()) / sd, "z_score"


def build_lmm_dataset(repeated, baseline_covariates, raw_models, organ_models):
    longitudinal = repeated.merge(
        baseline_covariates, on="Id", suffixes=("", "_baseline")
    )
    longitudinal["raw_multiorgan_mean"] = longitudinal[
        [f"raw_{m}" for m in organ_models]
    ].mean(axis=1, skipna=True)
    longitudinal["z_multiorgan_mean"] = longitudinal[
        [f"z_{m}" for m in organ_models]
    ].mean(axis=1, skipna=True)
    return longitudinal


def collect_fit_message(recorded_warnings):
    messages = []
    for item in recorded_warnings:
        message = str(item.message)
        if message and message not in messages:
            messages.append(message)
    return " | ".join(messages)[:1000]


def run_mixedlm(dat, y_col, include_factor=True):
    base_cols = [
        "time_since_baseline_years",
        "baseline_age",
        "sex",
        "baseline_age_gap",
        "n_visits",
    ]
    if include_factor:
        exog_cols = [
            "time_since_baseline_years",
            "factor_value",
            "time_factor",
        ] + base_cols[1:]
    else:
        exog_cols = base_cols

    model_dat = dat[["Id", y_col] + exog_cols].dropna().copy()
    if model_dat.shape[0] < MIN_MODEL_ROWS or model_dat["Id"].nunique() < MIN_MODEL_IDS:
        return None, "failed", "insufficient complete cases", model_dat

    y = model_dat[y_col].astype(float)
    exog = sm.add_constant(model_dat[exog_cols].astype(float), has_constant="add")
    groups = model_dat["Id"]

    attempts = []
    for status, re_cols in [
        ("random_intercept_slope", ["time_since_baseline_years"]),
        ("random_intercept_only", None),
    ]:
        try:
            if re_cols is None:
                model = sm.MixedLM(y, exog, groups=groups)
            else:
                exog_re = sm.add_constant(
                    model_dat[re_cols].astype(float), has_constant="add"
                )
                model = sm.MixedLM(y, exog, groups=groups, exog_re=exog_re)
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                fit = model.fit(
                    reml=False, method="powell", maxiter=MAXITER, disp=False
                )
            warn_text = collect_fit_message(recorded)
            if getattr(fit, "converged", False):
                return fit, status, warn_text, model_dat
            attempts.append(f"{status}: not converged; {warn_text}")
        except Exception as exc:
            attempts.append(f"{status}: {type(exc).__name__}: {str(exc)[:500]}")

    return None, "failed", " || ".join(attempts)[:1500], model_dat


def extract_param(fit, param_name):
    if fit is None or param_name not in fit.params.index:
        return {"beta": np.nan, "se": np.nan, "z": np.nan, "p": np.nan}
    return {
        "beta": fit.params.get(param_name, np.nan),
        "se": fit.bse.get(param_name, np.nan),
        "z": fit.tvalues.get(param_name, np.nan),
        "p": fit.pvalues.get(param_name, np.nan),
    }


def random_slope_variance(fit):
    try:
        cov_re = fit.cov_re
        if cov_re is None or cov_re.empty:
            return np.nan
        if "time_since_baseline_years" in cov_re.index:
            return cov_re.loc["time_since_baseline_years", "time_since_baseline_years"]
        if cov_re.shape[0] > 1:
            return cov_re.iloc[1, 1]
        return np.nan
    except Exception:
        return np.nan


def fixed_time_slope_summary(longitudinal, outcomes):
    rows = []
    for metric in ["z", "raw"]:
        for outcome in outcomes:
            y_col = f"{metric}_{outcome}"
            baseline_col = f"baseline_{metric}_{outcome}"
            dat = longitudinal.rename(columns={baseline_col: "baseline_age_gap"}).copy()
            if y_col not in dat.columns or "baseline_age_gap" not in dat.columns:
                rows.append(
                    {
                        "metric": metric,
                        "outcome_model": outcome,
                        "status": "failed",
                        "error_message": "missing outcome or baseline age gap column",
                    }
                )
                continue
            fit, status, message, model_dat = run_mixedlm(
                dat, y_col, include_factor=False
            )
            time_param = extract_param(fit, "time_since_baseline_years")
            rows.append(
                {
                    "metric": metric,
                    "outcome_model": outcome,
                    "n_rows": model_dat.shape[0],
                    "n_ids": model_dat["Id"].nunique() if "Id" in model_dat else 0,
                    "status": status,
                    "fixed_time_beta": time_param["beta"],
                    "fixed_time_se": time_param["se"],
                    "fixed_time_z": time_param["z"],
                    "fixed_time_p": time_param["p"],
                    "aic": getattr(fit, "aic", np.nan) if fit is not None else np.nan,
                    "bic": getattr(fit, "bic", np.nan) if fit is not None else np.nan,
                    "random_slope_variance": random_slope_variance(fit),
                    "warning_or_error": message,
                }
            )
    out = pd.DataFrame(rows)
    out["fdr_all"] = bh_fdr(out["fixed_time_p"])
    return out


def interaction_results(longitudinal, outcomes, metric):
    rows = []
    for outcome in outcomes:
        print(f"Fitting {metric}: {outcome}", flush=True)
        y_col = f"{metric}_{outcome}"
        baseline_col = f"baseline_{metric}_{outcome}"
        if (
            y_col not in longitudinal.columns
            or baseline_col not in longitudinal.columns
        ):
            for factor in BASELINE_FACTORS:
                rows.append(
                    {
                        "metric": metric,
                        "outcome_model": outcome,
                        "baseline_factor": factor,
                        "status": "failed",
                        "warning_or_error": "missing outcome or baseline age gap column",
                    }
                )
            continue
        base_dat = longitudinal.rename(
            columns={baseline_col: "baseline_age_gap"}
        ).copy()
        for factor in BASELINE_FACTORS:
            factor_col = f"baseline_factor__{factor}"
            transformed, factor_scale = factor_transform(base_dat.get(factor_col))
            dat = base_dat.copy()
            dat["factor_value"] = transformed
            dat["time_factor"] = dat["time_since_baseline_years"] * dat["factor_value"]
            complete = dat[
                [
                    "Id",
                    y_col,
                    "time_since_baseline_years",
                    "factor_value",
                    "time_factor",
                    "baseline_age",
                    "sex",
                    "baseline_age_gap",
                    "n_visits",
                ]
            ].dropna()
            if complete["factor_value"].nunique() < 2:
                rows.append(
                    {
                        "metric": metric,
                        "outcome_model": outcome,
                        "baseline_factor": factor,
                        "factor_scale": factor_scale,
                        "n_rows": complete.shape[0],
                        "n_ids": complete["Id"].nunique() if "Id" in complete else 0,
                        "status": "failed",
                        "warning_or_error": "factor has fewer than two complete-case values",
                    }
                )
                continue
            fit, status, message, model_dat = run_mixedlm(
                dat, y_col, include_factor=True
            )
            time_param = extract_param(fit, "time_since_baseline_years")
            factor_param = extract_param(fit, "factor_value")
            interaction_param = extract_param(fit, "time_factor")
            rows.append(
                {
                    "metric": metric,
                    "outcome_model": outcome,
                    "baseline_factor": factor,
                    "factor_scale": factor_scale,
                    "n_rows": model_dat.shape[0],
                    "n_ids": model_dat["Id"].nunique() if "Id" in model_dat else 0,
                    "status": status,
                    "time_beta": time_param["beta"],
                    "time_se": time_param["se"],
                    "time_p": time_param["p"],
                    "factor_beta": factor_param["beta"],
                    "factor_se": factor_param["se"],
                    "factor_p": factor_param["p"],
                    "time_factor_beta": interaction_param["beta"],
                    "time_factor_se": interaction_param["se"],
                    "time_factor_z": interaction_param["z"],
                    "time_factor_p": interaction_param["p"],
                    "aic": getattr(fit, "aic", np.nan) if fit is not None else np.nan,
                    "bic": getattr(fit, "bic", np.nan) if fit is not None else np.nan,
                    "random_slope_variance": random_slope_variance(fit),
                    "warning_or_error": message,
                }
            )
    out = pd.DataFrame(rows)
    expected_cols = [
        "time_beta",
        "time_se",
        "time_p",
        "factor_beta",
        "factor_se",
        "factor_p",
        "time_factor_beta",
        "time_factor_se",
        "time_factor_z",
        "time_factor_p",
    ]
    for col in expected_cols:
        if col not in out.columns:
            out[col] = np.nan
    out["fdr_all"] = bh_fdr(out["time_factor_p"])
    out["fdr_by_outcome"] = np.nan
    for outcome, index in out.groupby("outcome_model").groups.items():
        out.loc[index, "fdr_by_outcome"] = bh_fdr(out.loc[index, "time_factor_p"])
    out["fdr_by_factor"] = np.nan
    for factor, index in out.groupby("baseline_factor").groups.items():
        out.loc[index, "fdr_by_factor"] = bh_fdr(out.loc[index, "time_factor_p"])
    out["q_main"] = out["fdr_by_outcome"]
    out["significant_q_main"] = out["q_main"] < 0.05
    return out


def dataset_overview(visits, longitudinal, raw_models, organ_models):
    visit_counts = visits["n_visits"].value_counts().to_dict()
    rows = [
        {"item": "repeated_individuals", "value": int(visits.shape[0])},
        {"item": "longitudinal_rows", "value": int(longitudinal.shape[0])},
        {"item": "two_timepoint_individuals", "value": int(visit_counts.get(2, 0))},
        {"item": "three_timepoint_individuals", "value": int(visit_counts.get(3, 0))},
        {
            "item": "available_prediction_models_after_global_exclusion",
            "value": len(raw_models),
        },
        {"item": "retained_organ_models", "value": len(organ_models)},
        {"item": "analyzed_lmm_outcomes", "value": len(organ_models) + 1},
        {"item": "baseline_factors", "value": len(BASELINE_FACTORS)},
        {"item": "excluded_models", "value": ",".join(sorted(EXCLUDED_MODELS))},
        {
            "item": "excluded_from_lmm_time_factor_analysis",
            "value": "conventional,organ_nonspecific",
        },
        {"item": "source_file", "value": str(CLINICAL_FILE)},
    ]
    return pd.DataFrame(rows)


def make_z_raw_comparison(z_results, raw_results):
    z_keep = z_results[
        [
            "outcome_model",
            "baseline_factor",
            "factor_scale",
            "n_rows",
            "n_ids",
            "status",
            "time_factor_beta",
            "time_factor_se",
            "time_factor_p",
            "fdr_all",
            "fdr_by_outcome",
            "fdr_by_factor",
        ]
    ].rename(
        columns={
            "status": "status_z",
            "time_factor_beta": "beta_z",
            "time_factor_se": "se_z",
            "time_factor_p": "p_z",
            "fdr_all": "fdr_all_z",
            "fdr_by_outcome": "fdr_by_outcome_z",
            "fdr_by_factor": "fdr_by_factor_z",
            "n_rows": "n_rows_z",
            "n_ids": "n_ids_z",
        }
    )
    raw_keep = raw_results[
        [
            "outcome_model",
            "baseline_factor",
            "n_rows",
            "n_ids",
            "status",
            "time_factor_beta",
            "time_factor_se",
            "time_factor_p",
            "fdr_all",
            "fdr_by_outcome",
            "fdr_by_factor",
        ]
    ].rename(
        columns={
            "status": "status_raw",
            "time_factor_beta": "beta_raw",
            "time_factor_se": "se_raw",
            "time_factor_p": "p_raw",
            "fdr_all": "fdr_all_raw",
            "fdr_by_outcome": "fdr_by_outcome_raw",
            "fdr_by_factor": "fdr_by_factor_raw",
            "n_rows": "n_rows_raw",
            "n_ids": "n_ids_raw",
        }
    )
    merged = z_keep.merge(
        raw_keep, on=["outcome_model", "baseline_factor"], how="outer"
    )
    merged["same_beta_direction"] = np.sign(merged["beta_z"]) == np.sign(
        merged["beta_raw"]
    )
    return merged


def make_two_stage_comparison(z_results, raw_results):
    valid_pairs = raw_results[["outcome_model", "baseline_factor"]].drop_duplicates()
    old_path = (
        SOURCE_OUTPUT_DIR
        / "tables"
        / "06_baseline_factor_associations_raw_rate_val.csv"
    )
    if not old_path.exists():
        return pd.DataFrame({"warning": [f"missing two-stage result: {old_path}"]})
    old = pd.read_csv(old_path)
    factor_col = "factor" if "factor" in old.columns else "baseline_factor"
    model_col = "model" if "model" in old.columns else "outcome_model"
    old_keep = old.rename(
        columns={factor_col: "baseline_factor", model_col: "outcome_model"}
    )
    old_cols = ["outcome_model", "baseline_factor"]
    for col in ["beta", "se", "p", "p_value", "fdr", "fdr_all"]:
        if col in old_keep.columns:
            old_cols.append(col)
    old_keep = old_keep[old_cols].copy()
    rename_map = {
        "beta": "beta_two_stage_raw",
        "se": "se_two_stage_raw",
        "p": "p_two_stage_raw",
        "p_value": "p_two_stage_raw",
        "fdr": "fdr_two_stage_raw",
        "fdr_all": "fdr_two_stage_raw",
    }
    old_keep = old_keep.rename(columns=rename_map)
    old_keep = old_keep.loc[:, ~old_keep.columns.duplicated()]
    old_keep = valid_pairs.merge(
        old_keep, on=["outcome_model", "baseline_factor"], how="left"
    )

    raw_keep = raw_results[
        [
            "outcome_model",
            "baseline_factor",
            "time_factor_beta",
            "time_factor_se",
            "time_factor_p",
            "fdr_all",
            "status",
        ]
    ].rename(
        columns={
            "time_factor_beta": "beta_lmm_raw",
            "time_factor_se": "se_lmm_raw",
            "time_factor_p": "p_lmm_raw",
            "fdr_all": "fdr_lmm_raw",
            "status": "status_lmm_raw",
        }
    )
    z_keep = z_results[
        [
            "outcome_model",
            "baseline_factor",
            "time_factor_beta",
            "time_factor_se",
            "time_factor_p",
            "fdr_all",
            "status",
        ]
    ].rename(
        columns={
            "time_factor_beta": "beta_lmm_z",
            "time_factor_se": "se_lmm_z",
            "time_factor_p": "p_lmm_z",
            "fdr_all": "fdr_lmm_z",
            "status": "status_lmm_z",
        }
    )
    return (
        valid_pairs.merge(old_keep, on=["outcome_model", "baseline_factor"], how="left")
        .merge(raw_keep, on=["outcome_model", "baseline_factor"], how="left")
        .merge(z_keep, on=["outcome_model", "baseline_factor"], how="left")
    )


def save_fixed_slope_forest(fixed_summary):
    dat = fixed_summary[
        (fixed_summary["metric"] == "z") & fixed_summary["fixed_time_beta"].notna()
    ].copy()
    dat = dat.sort_values("fixed_time_beta")
    if dat.empty:
        return
    dat["ci_low"] = dat["fixed_time_beta"] - 1.96 * dat["fixed_time_se"]
    dat["ci_high"] = dat["fixed_time_beta"] + 1.96 * dat["fixed_time_se"]
    fig, ax = plt.subplots(figsize=(8, max(5, 0.35 * len(dat) + 1)))
    y = np.arange(len(dat))
    ax.errorbar(
        dat["fixed_time_beta"],
        y,
        xerr=[
            dat["fixed_time_beta"] - dat["ci_low"],
            dat["ci_high"] - dat["fixed_time_beta"],
        ],
        fmt="o",
        color="#2f5d8c",
        ecolor="#8aa9c5",
        capsize=2,
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(dat["outcome_model"].map(display_organ_label))
    ax.set_xlabel("Fixed time beta per year (z age gap)")
    ax.set_ylabel("Outcome model")
    ax.set_title("LMM fixed time slope: z age gap")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_lmm_fixed_time_slope_forest_z_main.pdf")
    plt.close(fig)


def save_heatmap(z_results):
    dat = z_results.pivot(
        index="baseline_factor", columns="outcome_model", values="time_factor_beta"
    )
    if dat.empty:
        return
    q_dat = z_results.pivot(
        index="baseline_factor", columns="outcome_model", values="fdr_by_outcome"
    )
    dat = dat.rename(columns=display_organ_label)
    q_dat = q_dat.rename(columns=display_organ_label)
    annotations = q_dat.copy().astype(object)
    for row in annotations.index:
        for col in annotations.columns:
            q_value = q_dat.loc[row, col]
            annotations.loc[row, col] = (
                f"q={q_value:.3f}" if pd.notna(q_value) and q_value < 0.05 else ""
            )
    fig, ax = plt.subplots(
        figsize=(
            max(10, 0.55 * len(dat.columns) + 3),
            max(7, 0.32 * len(dat.index) + 2),
        )
    )
    sns.heatmap(
        dat,
        center=0,
        cmap="RdBu_r",
        linewidths=0.2,
        linecolor="white",
        annot=annotations,
        fmt="",
        annot_kws={"fontsize": 6},
        cbar=True,
        cbar_kws={
            "label": "time x factor beta (z age-gap rate per year)",
            "shrink": 0.82,
            "pad": 0.02,
        },
        ax=ax,
    )
    ax.set_title(
        "LMM time x baseline factor beta (z age gap); label = q_by_outcome < 0.05"
    )
    ax.set_xlabel("Outcome model")
    ax.set_ylabel("Baseline factor")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_lmm_factor_interaction_heatmap_z_main.pdf")
    plt.close(fig)


def save_top_forest(z_results):
    dat = z_results[z_results["time_factor_beta"].notna()].copy()
    if dat.empty:
        return
    dat = dat.sort_values("time_factor_p", na_position="last").head(30)
    dat["label"] = (
        dat["outcome_model"].map(display_organ_label) + " x " + dat["baseline_factor"]
    )
    dat = dat.sort_values("time_factor_beta")
    dat["ci_low"] = dat["time_factor_beta"] - 1.96 * dat["time_factor_se"]
    dat["ci_high"] = dat["time_factor_beta"] + 1.96 * dat["time_factor_se"]
    fig, ax = plt.subplots(figsize=(9, max(6, 0.28 * len(dat) + 1)))
    y = np.arange(len(dat))
    colors = np.where(dat["fdr_by_outcome"] < 0.05, "#b23a48", "#6f6f6f")
    ax.errorbar(
        dat["time_factor_beta"],
        y,
        xerr=[
            dat["time_factor_beta"] - dat["ci_low"],
            dat["ci_high"] - dat["time_factor_beta"],
        ],
        fmt="none",
        ecolor="#c79a9a",
        capsize=2,
    )
    ax.scatter(
        dat["time_factor_beta"],
        y,
        s=28,
        c=colors,
        zorder=3,
    )
    for idx, (_, row) in enumerate(dat.iterrows()):
        if pd.notna(row["fdr_by_outcome"]):
            ax.text(
                row["ci_high"] + 0.01,
                idx,
                f"q={row['fdr_by_outcome']:.3f}",
                va="center",
                fontsize=7,
                color="#b23a48" if row["fdr_by_outcome"] < 0.05 else "#555555",
            )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(dat["label"])
    ax.set_xlabel("time x factor beta per year (z age gap)")
    ax.set_ylabel("Outcome x factor")
    ax.set_title("Top LMM interactions; q = FDR within each outcome model")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "03_lmm_top_interactions_forest_z_main.pdf")
    plt.close(fig)


def save_beta_scatter(comparison, x_col, y_col, output_name, title, x_label, y_label):
    dat = comparison[[x_col, y_col]].dropna().copy()
    if dat.empty:
        return
    corr = dat[x_col].corr(dat[y_col]) if dat.shape[0] > 2 else np.nan
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(dat[x_col], dat[y_col], s=20, alpha=0.65, color="#3d6b55")
    limits = [
        np.nanmin([dat[x_col].min(), dat[y_col].min()]),
        np.nanmax([dat[x_col].max(), dat[y_col].max()]),
    ]
    if all(np.isfinite(limits)) and limits[0] != limits[1]:
        ax.plot(limits, limits, color="black", lw=0.8, linestyle="--")
    ax.axhline(0, color="grey", lw=0.6)
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(
        f"{title}\nr = {corr:.3f}, n = {dat.shape[0]}" if np.isfinite(corr) else title
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / output_name)
    plt.close(fig)


def save_fit_status_summary(z_results, raw_results, fixed_summary):
    interaction_status = pd.concat(
        [z_results[["metric", "status"]], raw_results[["metric", "status"]]],
        ignore_index=True,
    )
    fixed_status = fixed_summary[["metric", "status"]].assign(
        metric=lambda d: d["metric"] + "_fixed"
    )
    dat = pd.concat([interaction_status, fixed_status], ignore_index=True)
    counts = dat.groupby(["metric", "status"]).size().reset_index(name="n")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=counts, x="metric", y="n", hue="status", ax=ax)
    ax.set_xlabel("Analysis")
    ax.set_ylabel("Number of fits")
    ax.set_title("LMM fit status summary")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "06_lmm_fit_status_summary.pdf")
    plt.close(fig)


def write_readme(
    overview, fixed_summary, z_results, raw_results, comparison, two_stage_comparison
):
    readme_path = OUTPUT_DIR / "README.md"
    if readme_path.exists():
        current_text = readme_path.read_text(encoding="utf-8", errors="ignore")
        if "Longitudinal mixed-model age-gap rate analysis" in current_text:
            return
    overview_map = dict(zip(overview["item"], overview["value"]))
    fallback_count = int(
        pd.concat([z_results["status"], raw_results["status"], fixed_summary["status"]])
        .ne("random_intercept_slope")
        .sum()
    )
    top_z = (
        z_results.dropna(subset=["time_factor_p"]).sort_values("time_factor_p").head(10)
    )
    top_lines = []
    for _, row in top_z.iterrows():
        top_lines.append(
            f"- {row['outcome_model']} x {row['baseline_factor']}: "
            f"beta={row['time_factor_beta']:.4g}, p={row['time_factor_p']:.3g}, "
            f"FDR(all)={row['fdr_all']:.3g}, status={row['status']}"
        )
    top_text = (
        "\n".join(top_lines) if top_lines else "- No valid z-main interaction fits."
    )

    readme = f"""# LMM age-gap rate analysis, validation participants with 2+ timepoints

## 1. Analysis purpose

This folder contains an independent linear mixed model (LMM) update for age-gap rate analysis. It does not overwrite the original two-stage results in the parent folder.

The key methodological change is that age-gap rate is not precomputed as an individual slope and then entered into another model. In this LMM analysis, age-gap rate is estimated inside the longitudinal model as the fixed `time_since_baseline_years` parameter or as the `time_since_baseline_years x baseline_factor` interaction parameter.

## 2. Input data

- Source clinical/age-gap file: `{CLINICAL_FILE}`
- Repeated individuals: {overview_map.get('repeated_individuals')}
- Longitudinal rows: {overview_map.get('longitudinal_rows')}
- Individuals with 2 timepoints: {overview_map.get('two_timepoint_individuals')}
- Individuals with 3 timepoints: {overview_map.get('three_timepoint_individuals')}
- Excluded prediction models: adiposetissue, bladder, thyroid
- Baseline factors: {', '.join(BASELINE_FACTORS)}

## 3. Model logic

Primary outcome metric is z age gap. Raw age gap is reported as a sensitivity analysis.

For each outcome model and each baseline factor, the primary LMM is:

```text
z_age_gap_it ~ time_it
             + baseline_factor_i
             + time_it:baseline_factor_i
             + baseline_age_i
             + sex_i
             + baseline_z_age_gap_i
             + n_visits_i
             + (1 + time_it | Id)
```

The sensitivity LMM replaces z age gap with raw age gap and baseline z age gap with baseline raw age gap.

Continuous baseline factors are z-scored before fitting, so their interaction beta means the per-year age-gap-rate difference per 1 SD higher factor. Binary 0/1 factors remain 0/1, so their interaction beta means the per-year age-gap-rate difference between exposed and unexposed groups.

`multiorgan_mean` is computed at each visit as the row-level mean of organ-specific z or raw age gaps, then analyzed using the same LMM framework.

## 4. Fit policy

The preferred model uses random intercept plus random time slope for each participant. If that model fails or does not converge, the script falls back to a random-intercept-only model. If both fail, the table keeps the row with `status = failed` and records the error.

Non-preferred or failed fits recorded across fixed slope and interaction analyses: {fallback_count}

## 5. Output tables

- `tables/00_lmm_dataset_overview.csv`: sample size, row count, factor count, retained/excluded model information.
- `tables/01_lmm_fixed_time_slope_summary.csv`: overall fixed time slope for each outcome. This estimates the average annual age-gap change.
- `tables/02_lmm_factor_time_interactions_z_main.csv`: main z-age-gap interaction results. Core columns are `time_factor_beta`, `time_factor_se`, `time_factor_p`, `fdr_all`, `fdr_by_outcome`, and `fdr_by_factor`.
- `tables/03_lmm_factor_time_interactions_raw_sensitivity.csv`: raw-age-gap sensitivity results with separately calculated FDR.
- `tables/04_lmm_z_vs_raw_interaction_comparison.csv`: z-main and raw-sensitivity beta comparison.
- `tables/05_lmm_vs_two_stage_comparison.csv`: comparison between LMM interaction beta and the parent-folder two-stage raw-rate association beta.
- `tables/06_lmm_failed_or_fallback_models.csv`: failed or fallback models and warning messages.

## 6. Output figures

- `figures/01_lmm_fixed_time_slope_forest_z_main.pdf`: overall annual z-age-gap change by outcome.
- `figures/02_lmm_factor_interaction_heatmap_z_main.pdf`: heatmap of `time x factor` beta from the z-main analysis.
- `figures/03_lmm_top_interactions_forest_z_main.pdf`: top z-main interactions ranked by nominal p value.
- `figures/04_lmm_z_vs_raw_beta_scatter.pdf`: consistency of interaction beta between z-main and raw sensitivity analyses.
- `figures/05_lmm_vs_two_stage_beta_scatter.pdf`: comparison of raw LMM interaction beta with original two-stage raw-rate association beta.
- `figures/06_lmm_fit_status_summary.pdf`: counts of preferred, fallback, and failed fits.

All PDFs are saved with Arial and `pdf.fonttype = 42`, so text should remain selectable/editable in vector-aware PDF software.

## 7. Main result interpretation

In `02_lmm_factor_time_interactions_z_main.csv`, a positive `time_factor_beta` means that a higher baseline factor is associated with a faster yearly increase in z age gap. A negative beta means the factor is associated with a slower yearly increase or more negative annual change. The p value and FDR columns test whether this baseline factor modifies age-gap rate over time.

Top z-main nominal interactions:

{top_text}

## 8. Reproducibility

Run:

```powershell
python -m gnhsu.workflows.legacy.run_longitudinal_models
```
"""
    readme_path.write_text(readme, encoding="utf-8")


def write_file_inventory():
    rows = []
    for subdir in [TABLE_DIR, FIGURE_DIR, REPORT_DIR]:
        for path in sorted(subdir.glob("*")):
            if path.is_file():
                rows.append(
                    {
                        "relative_path": str(path.relative_to(OUTPUT_DIR)),
                        "size_bytes": path.stat().st_size,
                        "modified_time": pd.Timestamp.fromtimestamp(
                            path.stat().st_mtime
                        ).isoformat(),
                    }
                )
    pd.DataFrame(rows).to_csv(
        REPORT_DIR / "file_inventory.csv", index=False, encoding="utf-8-sig"
    )


def main():
    df, raw_models, organ_models = load_analysis_data()
    outcomes = organ_models + ["multiorgan_mean"]
    repeated, visits = prepare_longitudinal_subjects(df)
    baseline, _ = first_last_records(repeated)
    baseline_covariates = build_baseline_covariates(
        baseline, visits, raw_models, organ_models
    )
    longitudinal = build_lmm_dataset(
        repeated, baseline_covariates, raw_models, organ_models
    )

    overview = dataset_overview(visits, longitudinal, raw_models, organ_models)
    overview.to_csv(
        TABLE_DIR / "00_lmm_dataset_overview.csv", index=False, encoding="utf-8-sig"
    )

    fixed_summary = fixed_time_slope_summary(longitudinal, outcomes)
    fixed_summary.to_csv(
        TABLE_DIR / "01_lmm_fixed_time_slope_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    z_results = interaction_results(longitudinal, outcomes, "z")
    z_results.to_csv(
        TABLE_DIR / "02_lmm_factor_time_interactions_z_main.csv",
        index=False,
        encoding="utf-8-sig",
    )

    raw_results = interaction_results(longitudinal, outcomes, "raw")
    raw_results.to_csv(
        TABLE_DIR / "03_lmm_factor_time_interactions_raw_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison = make_z_raw_comparison(z_results, raw_results)
    comparison.to_csv(
        TABLE_DIR / "04_lmm_z_vs_raw_interaction_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    two_stage_comparison = make_two_stage_comparison(z_results, raw_results)
    two_stage_comparison.to_csv(
        TABLE_DIR / "05_lmm_vs_two_stage_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    failed_or_fallback = pd.concat(
        [
            fixed_summary.assign(analysis="fixed_time_slope"),
            z_results.assign(analysis="z_main_interaction"),
            raw_results.assign(analysis="raw_sensitivity_interaction"),
        ],
        ignore_index=True,
        sort=False,
    )
    failed_or_fallback = failed_or_fallback[
        failed_or_fallback["status"] != "random_intercept_slope"
    ].copy()
    failed_or_fallback.to_csv(
        TABLE_DIR / "06_lmm_failed_or_fallback_models.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_fixed_slope_forest(fixed_summary)
    save_heatmap(z_results)
    save_top_forest(z_results)
    save_beta_scatter(
        comparison,
        "beta_raw",
        "beta_z",
        "04_lmm_z_vs_raw_beta_scatter.pdf",
        "LMM z-main vs raw sensitivity beta",
        "Raw age-gap interaction beta",
        "Z age-gap interaction beta",
    )
    if {"beta_two_stage_raw", "beta_lmm_raw"}.issubset(two_stage_comparison.columns):
        save_beta_scatter(
            two_stage_comparison,
            "beta_two_stage_raw",
            "beta_lmm_raw",
            "05_lmm_vs_two_stage_beta_scatter.pdf",
            "Two-stage raw-rate vs LMM raw beta",
            "Two-stage raw-rate beta",
            "LMM raw interaction beta",
        )
    save_fit_status_summary(z_results, raw_results, fixed_summary)
    write_readme(
        overview,
        fixed_summary,
        z_results,
        raw_results,
        comparison,
        two_stage_comparison,
    )
    write_file_inventory()

    print(f"Done. Results written to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
