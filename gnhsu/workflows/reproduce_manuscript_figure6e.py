#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import warnings
from threadpoolctl import threadpool_limits
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import statsmodels.api as sm


# Stage 1: Resolve paths inside the delivered bundle.
from gnhsu.common.paths import ROOT
from gnhsu.figures.figure6e import save_group_rate_figure
OUT = ROOT / "manuscript_261010/figure6E_adjusted"

ORGANS_13 = [
    "adrenalgland",
    "artery",
    "brain",
    "colon",
    "heart",
    "immune",
    "kidney",
    "liver",
    "lung",
    "muscle",
    "pancreas",
    "spleen",
    "stomach",
]
DISEASE_ORDER = ["t2d", "hyp", "dys"]
DISEASE_LABELS = {
    "dys": "dyslipidemia",
    "hyp": "hypertension",
    "t2d": "type 2 diabetes",
}
ORGAN_DISPLAY_LABELS = {
    "adrenalgland": "Adrenal gland",
}
MIN_VISITS = 2
MIN_FOLLOWUP_YEARS = 0.25
MIN_MODEL_ROWS = 80
MIN_MODEL_IDS = 30
MAXITER = 40

def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def display_organ_label(name: str) -> str:
    text = str(name)
    return ORGAN_DISPLAY_LABELS.get(text, text.replace("_", " ").capitalize())


def load_updated_validation_main() -> pd.DataFrame:
    df = pd.read_csv(
        SOURCE_TABLE_DIR / "section4_clinical_agegap.csv", low_memory=False
    )
    df = df.loc[df["split"].eq("val")].copy()
    if "section4_role" in df.columns:
        df = df.loc[df["section4_role"].eq("main_analysis")].copy()

    df["Age"] = safe_numeric(df["Age"])
    df["Id"] = df["Id"].astype(str)
    df["collectiondate_parsed"] = pd.to_datetime(
        df.get("collectiondate"), errors="coerce"
    )
    if "sex" in df.columns:
        df["sex"] = safe_numeric(df["sex"])
    else:
        df["sex"] = safe_numeric(df.get("Gender"))
    if df["sex"].notna().sum() == 0 and "Gender" in df.columns:
        df["sex"] = safe_numeric(df["Gender"])

    for disease in DISEASE_ORDER:
        df[disease] = safe_numeric(df[disease])
    for organ in ORGANS_13:
        df[f"z_{organ}"] = safe_numeric(df[f"z_{organ}"])
        df[f"raw_{organ}"] = safe_numeric(df[f"raw_{organ}"])
    return df


def prepare_longitudinal_subjects(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sort_cols = ["Id", "Age", "collectiondate_parsed", "sid1"]
    repeated = (
        df.dropna(subset=["Id", "Age"])
        .sort_values([c for c in sort_cols if c in df.columns])
        .copy()
    )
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


def first_records(repeated: pd.DataFrame) -> pd.DataFrame:
    sort_cols = ["Id", "Age", "collectiondate_parsed", "sid1"]
    ordered = repeated.sort_values([c for c in sort_cols if c in repeated.columns])
    return ordered.groupby("Id", as_index=False).first()


def build_lmm_dataset(repeated: pd.DataFrame) -> pd.DataFrame:
    baseline = first_records(repeated)
    keep = ["Id", "sex", "n_visits", "baseline_age", "followup_years", *DISEASE_ORDER]
    base = baseline[keep].copy()
    for organ in ORGANS_13:
        base[f"baseline_z_{organ}"] = baseline[f"z_{organ}"]
    return repeated.merge(
        base,
        on=["Id", "n_visits", "baseline_age", "followup_years"],
        suffixes=("", "_baseline"),
    )


def collect_fit_message(recorded_warnings: list[warnings.WarningMessage]) -> str:
    messages: list[str] = []
    for item in recorded_warnings:
        message = str(item.message)
        if message and message not in messages:
            messages.append(message)
    return " | ".join(messages)[:1000]


def run_mixedlm(
    dat: pd.DataFrame, y_col: str, baseline_col: str
) -> tuple[object | None, str, str, pd.DataFrame]:
    exog_cols = [
        "time_since_baseline_years",
        "baseline_age",
        "sex",
        baseline_col,
        "n_visits",
    ]
    model_dat = dat[["Id", y_col, *exog_cols]].dropna().copy()
    if model_dat.shape[0] < MIN_MODEL_ROWS or model_dat["Id"].nunique() < MIN_MODEL_IDS:
        return None, "failed", "insufficient complete cases", model_dat

    y = model_dat[y_col].astype(float)
    exog = sm.add_constant(model_dat[exog_cols].astype(float), has_constant="add")
    groups = model_dat["Id"]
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
            warning_text = collect_fit_message(recorded)
            if getattr(fit, "converged", False):
                return fit, status, warning_text, model_dat
        except Exception as exc:
            last_message = f"{status}: {type(exc).__name__}: {exc}"
    try:
        model = sm.MixedLM(y, exog, groups=groups)
        fit = model.fit(reml=False, method="lbfgs", maxiter=MAXITER, disp=False)
        return fit, "fallback_lbfgs_random_intercept", "", model_dat
    except Exception as exc:
        return (
            None,
            "failed",
            f"{last_message}; fallback: {type(exc).__name__}: {exc}",
            model_dat,
        )


def fixed_time_slope_summary(longitudinal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for organ in ORGANS_13:
        y_col = f"z_{organ}"
        baseline_col = f"baseline_z_{organ}"
        fit, status, message, model_dat = run_mixedlm(longitudinal, y_col, baseline_col)
        if fit is None or "time_since_baseline_years" not in getattr(fit, "params", {}):
            beta = se = p_value = np.nan
        else:
            beta = float(fit.params["time_since_baseline_years"])
            se = float(fit.bse["time_since_baseline_years"])
            p_value = float(fit.pvalues["time_since_baseline_years"])
        rows.append(
            {
                "metric": "z",
                "outcome_model": organ,
                "n_rows": int(model_dat.shape[0]),
                "n_ids": int(model_dat["Id"].nunique()) if "Id" in model_dat else 0,
                "status": status,
                "fixed_time_beta": beta,
                "fixed_time_se": se,
                "fixed_time_p": p_value,
                "warning_or_error": message,
            }
        )
    return pd.DataFrame(rows)


def individual_rate_wide(longitudinal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for organ in ORGANS_13:
        y_col = f"z_{organ}"
        for id_value, sub in (
            longitudinal[["Id", "time_since_baseline_years", y_col]]
            .dropna()
            .groupby("Id")
        ):
            if (
                len(sub) < 2
                or sub["time_since_baseline_years"].max() < MIN_FOLLOWUP_YEARS
            ):
                continue
            slope, intercept = np.polyfit(
                sub["time_since_baseline_years"], sub[y_col], deg=1
            )
            rows.append(
                {
                    "Id": id_value,
                    "outcome_model": organ,
                    "individual_rate": float(slope),
                    "intercept": float(intercept),
                }
            )
    long = pd.DataFrame(rows)
    wide = long.pivot(
        index="Id", columns="outcome_model", values="individual_rate"
    ).reset_index()
    return wide


def performance_predicted_beta(fixed_summary: pd.DataFrame) -> pd.DataFrame:
    perf = pd.read_csv(SOURCE_RATE_TABLE_DIR / "rate_performance_adjusted.csv")
    keep = ["model", "val_Pearson", "val_MAE", "val_R2"]
    perf = perf[keep].rename(columns={"model": "outcome_model"})
    dat = fixed_summary.merge(perf, on="outcome_model", how="left").dropna(
        subset=["fixed_time_beta", "val_Pearson", "val_MAE"]
    )
    x = sm.add_constant(
        dat[["val_Pearson", "val_MAE"]].astype(float), has_constant="add"
    )
    y = dat["fixed_time_beta"].astype(float)
    model = sm.OLS(y, x).fit()
    dat["predicted_by_performance"] = model.predict(x)
    dat["performance_adjusted_rate_residual"] = model.resid
    dat["performance_model_r_squared"] = float(model.rsquared)
    return dat


def build_adjusted_wide(
    individual_wide: pd.DataFrame, predicted: pd.DataFrame
) -> pd.DataFrame:
    adjusted = individual_wide.copy()
    pred_map = dict(
        zip(predicted["outcome_model"], predicted["predicted_by_performance"])
    )
    for organ, value in pred_map.items():
        if organ in adjusted.columns:
            adjusted[organ] = safe_numeric(adjusted[organ]) - float(value)
    return adjusted


def summarize_group_rates(
    baseline: pd.DataFrame, adjusted_wide: pd.DataFrame, raw_wide: pd.DataFrame
) -> pd.DataFrame:
    merged_adjusted = baseline[["Id", *DISEASE_ORDER]].merge(
        adjusted_wide, on="Id", how="inner"
    )
    merged_raw = baseline[["Id", *DISEASE_ORDER]].merge(raw_wide, on="Id", how="inner")
    rows = []
    for disease in DISEASE_ORDER:
        positive_ids = merged_adjusted.loc[merged_adjusted[disease].eq(1), "Id"]
        for organ in ORGANS_13:
            adjusted_values = safe_numeric(
                merged_adjusted.loc[merged_adjusted["Id"].isin(positive_ids), organ]
            ).dropna()
            raw_values = safe_numeric(
                merged_raw.loc[merged_raw["Id"].isin(positive_ids), organ]
            ).dropna()
            n = int(adjusted_values.shape[0])
            mean_adjusted = float(adjusted_values.mean()) if n else np.nan
            sd_adjusted = float(adjusted_values.std(ddof=1)) if n > 1 else np.nan
            se_adjusted = sd_adjusted / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                {
                    "baseline_group": disease,
                    "baseline_group_label": DISEASE_LABELS[disease],
                    "outcome_model": organ,
                    "outcome_label": display_organ_label(organ),
                    "n_positive": n,
                    "performance_adjusted_z_rate_mean": mean_adjusted,
                    "performance_adjusted_z_rate_sd": sd_adjusted,
                    "performance_adjusted_z_rate_se": se_adjusted,
                    "performance_adjusted_z_rate_ci_low": mean_adjusted
                    - 1.96 * se_adjusted,
                    "performance_adjusted_z_rate_ci_high": mean_adjusted
                    + 1.96 * se_adjusted,
                    "raw_lmm_z_rate_mean": float(raw_values.mean())
                    if raw_values.shape[0]
                    else np.nan,
                    "raw_lmm_z_rate_sd": float(raw_values.std(ddof=1))
                    if raw_values.shape[0] > 1
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    global SOURCE_TABLE_DIR, SOURCE_RATE_TABLE_DIR, TABLE_DIR, FIGURE_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source = args.source_root.resolve()
    SOURCE_TABLE_DIR = (
        source / "data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820/00_inputs"
    )
    SOURCE_RATE_TABLE_DIR = (
        source
        / "figures/14age_model/Figure6_split_dfref/ckd_retained_rate_20260901/03_age_gap_rate/tables"
    )
    TABLE_DIR = OUT / "tables"
    FIGURE_DIR = OUT / "figures"
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_updated_validation_main()
    repeated, visits = prepare_longitudinal_subjects(df)
    longitudinal = build_lmm_dataset(repeated)
    baseline = first_records(repeated)
    individual_wide = individual_rate_wide(longitudinal)
    with threadpool_limits(limits=1):
        fixed_summary = fixed_time_slope_summary(longitudinal)
    predicted = performance_predicted_beta(fixed_summary)
    adjusted_wide = build_adjusted_wide(individual_wide, predicted)
    summary = summarize_group_rates(baseline, adjusted_wide, individual_wide)

    fixed_summary.to_csv(
        TABLE_DIR / "figure6e_original_style_split_dfref_fixed_time_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predicted.to_csv(
        TABLE_DIR / "figure6e_original_style_split_dfref_performance_adjustment.csv",
        index=False,
        encoding="utf-8-sig",
    )
    individual_wide.to_csv(
        TABLE_DIR / "figure6e_original_style_split_dfref_individual_z_rates_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    adjusted_wide.to_csv(
        TABLE_DIR / "figure6e_original_style_split_dfref_performance_adjusted_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        TABLE_DIR / "figure6e_original_style_split_dfref_organ_values.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        [
            {
                "item": "val_main_analysis_individuals_before_2plus_filter",
                "value": int(df["Id"].nunique()),
            },
            {
                "item": "val_main_analysis_rows_before_2plus_filter",
                "value": int(df.shape[0]),
            },
            {"item": "lmm_repeated_individuals", "value": int(visits.shape[0])},
            {"item": "lmm_longitudinal_rows", "value": int(repeated.shape[0])},
            {
                "item": "dys_positive",
                "value": int(
                    summary.loc[summary["baseline_group"].eq("dys"), "n_positive"].max()
                ),
            },
            {
                "item": "hyp_positive",
                "value": int(
                    summary.loc[summary["baseline_group"].eq("hyp"), "n_positive"].max()
                ),
            },
            {
                "item": "t2d_positive",
                "value": int(
                    summary.loc[summary["baseline_group"].eq("t2d"), "n_positive"].max()
                ),
            },
        ]
    ).to_csv(
        TABLE_DIR / "figure6e_original_style_split_dfref_sample_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_group_rate_figure(summary, FIGURE_DIR, DISEASE_ORDER, DISEASE_LABELS, display_organ_label)
    reference = pd.read_csv(
        source
        / "data/14age_model/manuscript_panel_tables/figure6e_original_style_split_dfref_organ_values.csv"
    )
    keys = ["baseline_group", "outcome_model"]
    values = [
        "n_positive",
        "raw_lmm_z_rate_mean",
        "performance_adjusted_z_rate_mean",
        "performance_adjusted_z_rate_ci_low",
        "performance_adjusted_z_rate_ci_high",
    ]
    a = summary.set_index(keys, verify_integrity=True).sort_index()[values]
    b = reference.set_index(keys, verify_integrity=True).sort_index()[values]
    if not a.index.equals(b.index):
        raise ValueError("Disease and organ combinations differ from the reference")
    result = {
        "rows": len(a),
        "max_absolute_differences": (a - b).abs().max().to_dict(),
        "fixed_fit_statuses": fixed_summary["status"].value_counts().to_dict(),
    }
    (OUT / "RUN_AUDIT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
