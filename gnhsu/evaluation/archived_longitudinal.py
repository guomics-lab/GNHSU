"""Longitudinal analysis functions from the split-wise disease-free workflow."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

DIRS = {}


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


MAIN_MODELS = ["conventional", "organ_nonspecific", *ORGANS_13]


BASELINE_FACTORS = ["BMI", "Glu", "HDL", "TC", "TG", "t2d", "dys", "hyp"]


MODEL_LABELS = {
    "conventional": "Conventional",
    "organ_nonspecific": "Organismal",
    "adiposetissue": "Adipose",
    "adrenalgland": "Adrenal",
    "artery": "Artery",
    "bladder": "Bladder",
    "brain": "Brain",
    "colon": "Colon",
    "heart": "Heart",
    "immune": "Immune",
    "kidney": "Kidney",
    "liver": "Liver",
    "lung": "Lung",
    "muscle": "Muscle",
    "pancreas": "Pancreas",
    "spleen": "Spleen",
    "stomach": "Stomach",
    "thyroid": "Thyroid",
    "multi_organ": "Multi-organ",
    "multiorgan": "Multi-organ",
}


def label(name: str) -> str:
    return MODEL_LABELS.get(str(name), str(name).replace("_", " ").title())


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def prepare_longitudinal(main: pd.DataFrame) -> pd.DataFrame:
    df = main.copy()
    df["collectiondate_parsed"] = pd.to_datetime(
        df.get("collectiondate"), errors="coerce"
    )
    df["sex"] = safe_numeric(df.get("sex", df.get("Gender")))
    if df["sex"].notna().sum() == 0 and "Gender" in df.columns:
        df["sex"] = safe_numeric(df["Gender"])
    sort_cols = ["Id", "collectiondate_parsed", "Age", "sid1"]
    df = df.sort_values([c for c in sort_cols if c in df.columns]).copy()
    pieces = []
    for _, sub in df.groupby("Id", sort=False):
        sub = sub.copy()
        if len(sub) < 2:
            continue
        if sub["collectiondate_parsed"].notna().all():
            t = (
                sub["collectiondate_parsed"] - sub["collectiondate_parsed"].iloc[0]
            ).dt.days / 365.25
        else:
            t = safe_numeric(sub["Age"]) - safe_numeric(sub["Age"]).iloc[0]
        sub["time_since_baseline_years"] = safe_numeric(t)
        if sub["time_since_baseline_years"].max() < 0.25:
            continue
        baseline = sub.iloc[0]
        sub["baseline_age"] = baseline["Age"]
        sub["baseline_sex"] = baseline["sex"]
        for factor in BASELINE_FACTORS:
            if factor in sub.columns:
                sub[f"baseline_{factor}"] = baseline[factor]
        for model in MAIN_MODELS:
            sub[f"baseline_z_{model}"] = baseline.get(f"z_{model}", np.nan)
            sub[f"baseline_raw_{model}"] = baseline.get(f"raw_{model}", np.nan)
        pieces.append(sub)
    if not pieces:
        return pd.DataFrame()
    out = pd.concat(pieces, ignore_index=True)
    save_csv(out, DIRS["rate_tables"] / "lmm_longitudinal_input.csv")
    return out


def fit_mixed_or_cluster(
    dat: pd.DataFrame, y_col: str, x_cols: list[str], term: str
) -> dict[str, object]:
    out = {
        "status": "NOT_FIT",
        "method": "",
        "fit_error": "",
        "beta": np.nan,
        "se": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "p_value": np.nan,
        "n": 0,
        "n_ids": 0,
    }
    work = dat.dropna(subset=[y_col, *x_cols, "Id"]).copy()
    out["n"] = len(work)
    out["n_ids"] = int(work["Id"].nunique()) if len(work) else 0
    if (
        len(work) < 80
        or work["Id"].nunique() < 30
        or work[term].nunique(dropna=True) < 2
    ):
        out["status"] = "INSUFFICIENT_DATA"
        return out
    y = safe_numeric(work[y_col])
    x = sm.add_constant(
        work[x_cols].apply(pd.to_numeric, errors="coerce"), has_constant="add"
    )
    try:
        model = sm.MixedLM(y, x, groups=work["Id"])
        result = model.fit(reml=False, method="lbfgs", maxiter=80, disp=False)
        ci = result.conf_int().loc[term]
        out.update(
            {
                "status": "OK",
                "method": "MixedLM_random_intercept",
                "beta": float(result.params[term]),
                "se": float(result.bse[term]),
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "p_value": float(result.pvalues[term]),
            }
        )
        return out
    except Exception as exc:
        out["fit_error"] = f"MixedLM failed: {type(exc).__name__}: {exc}"
    try:
        result = sm.OLS(y, x, missing="drop").fit(
            cov_type="cluster", cov_kwds={"groups": work["Id"]}
        )
        ci = result.conf_int().loc[term]
        out.update(
            {
                "status": "OK_FALLBACK",
                "method": "OLS_cluster_by_Id",
                "beta": float(result.params[term]),
                "se": float(result.bse[term]),
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "p_value": float(result.pvalues[term]),
            }
        )
    except Exception as exc:
        out["status"] = "FIT_ERROR"
        out["fit_error"] += f"; OLS fallback failed: {type(exc).__name__}: {exc}"
    return out


def individual_rates(longitudinal: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    for model in MAIN_MODELS:
        y_col = f"{metric}_{model}"
        for id_value, sub in (
            longitudinal[["Id", "time_since_baseline_years", y_col]]
            .dropna()
            .groupby("Id")
        ):
            if len(sub) < 2 or sub["time_since_baseline_years"].max() < 0.25:
                continue
            slope, intercept = np.polyfit(
                sub["time_since_baseline_years"], sub[y_col], deg=1
            )
            rows.append(
                {
                    "metric": metric,
                    "model": model,
                    "model_label": label(model),
                    "Id": id_value,
                    "n_visits": len(sub),
                    "followup_years": float(sub["time_since_baseline_years"].max()),
                    "individual_rate": float(slope),
                    "intercept": float(intercept),
                }
            )
    out = pd.DataFrame(rows)
    save_csv(out, DIRS["rate_tables"] / f"individual_{metric}_agegap_rates_long.csv")
    if not out.empty:
        wide = out.pivot(
            index="Id", columns="model", values="individual_rate"
        ).reset_index()
        save_csv(
            wide, DIRS["rate_tables"] / f"individual_{metric}_agegap_rates_wide.csv"
        )
    return out


def fixed_time_slopes(longitudinal: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    for model in MAIN_MODELS:
        y_col = f"{metric}_{model}"
        baseline_col = f"baseline_{metric}_{model}"
        dat = longitudinal.copy()
        fit = fit_mixed_or_cluster(
            dat,
            y_col,
            ["time_since_baseline_years", "baseline_age", "baseline_sex", baseline_col],
            "time_since_baseline_years",
        )
        rows.append(
            {
                "metric": metric,
                "model": model,
                "model_label": label(model),
                "fixed_time_beta": fit["beta"],
                "se": fit["se"],
                "ci_low": fit["ci_low"],
                "ci_high": fit["ci_high"],
                "p_value": fit["p_value"],
                "n": fit["n"],
                "n_ids": fit["n_ids"],
                "status": fit["status"],
                "method": fit["method"],
                "fit_error": fit["fit_error"],
            }
        )
    out = pd.DataFrame(rows)
    ok = out["p_value"].notna()
    out["q_value"] = np.nan
    if ok.any():
        out.loc[ok, "q_value"] = multipletests(out.loc[ok, "p_value"], method="fdr_bh")[
            1
        ]
    save_csv(out, DIRS["rate_tables"] / f"lmm_fixed_time_slope_{metric}.csv")
    return out


def rate_interactions(longitudinal: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    dat = longitudinal.copy()
    for factor in BASELINE_FACTORS:
        col = f"baseline_{factor}"
        if col not in dat.columns:
            continue
        dat[col] = safe_numeric(dat[col])
        if factor in ["BMI", "Glu", "HDL", "TC", "TG"]:
            mean = dat[col].mean()
            sd = dat[col].std(ddof=0)
            dat[f"{col}_scaled"] = (
                (dat[col] - mean) / sd if sd and np.isfinite(sd) else np.nan
            )
            use_col = f"{col}_scaled"
            factor_scale = "per_1sd"
        else:
            use_col = col
            factor_scale = "binary_baseline"
        dat[f"time_x_{factor}"] = dat["time_since_baseline_years"] * dat[use_col]
        for model in MAIN_MODELS:
            y_col = f"{metric}_{model}"
            baseline_col = f"baseline_{metric}_{model}"
            fit = fit_mixed_or_cluster(
                dat,
                y_col,
                [
                    "time_since_baseline_years",
                    use_col,
                    f"time_x_{factor}",
                    "baseline_age",
                    "baseline_sex",
                    baseline_col,
                ],
                f"time_x_{factor}",
            )
            rows.append(
                {
                    "metric": metric,
                    "baseline_factor": factor,
                    "factor_scale": factor_scale,
                    "model": model,
                    "model_label": label(model),
                    "interaction_beta": fit["beta"],
                    "se": fit["se"],
                    "ci_low": fit["ci_low"],
                    "ci_high": fit["ci_high"],
                    "p_value": fit["p_value"],
                    "n": fit["n"],
                    "n_ids": fit["n_ids"],
                    "status": fit["status"],
                    "method": fit["method"],
                    "fit_error": fit["fit_error"],
                }
            )
    out = pd.DataFrame(rows)
    ok = out["p_value"].notna()
    out["q_value"] = np.nan
    if ok.any():
        out.loc[ok, "q_value"] = multipletests(out.loc[ok, "p_value"], method="fdr_bh")[
            1
        ]
    target_dir = DIRS["rate_disease_tables"] if metric == "z" else DIRS["rate_tables"]
    save_csv(out, target_dir / f"lmm_baseline_factor_time_interactions_{metric}.csv")
    return out
