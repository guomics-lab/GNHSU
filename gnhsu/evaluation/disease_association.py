"""Fit the clustered OLS and logistic models used by Figure 5."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests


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
MAIN_15_MODELS = ["conventional", "organ_nonspecific", *ORGANS_13]
DISEASES = ["t2d", "dys", "hyp"]

MODEL_LABELS = {
    "conventional": "Conventional",
    "organ_nonspecific": "Organismal",
    "adrenalgland": "Adrenal gland",
    "artery": "Artery",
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
}
DISEASE_LABELS = {
    "t2d": "Type 2 diabetes",
    "dys": "Dyslipidemia",
    "hyp": "Hypertension",
}
GROUP_LABELS = {
    "Accelerated_single": "Single organ +",
    "Accelerated_multiorgan": "Multiorgan +",
    "Delayed_single": "Single organ -",
    "Delayed_multiorgan": "Multiorgan -",
    "Mixed_direction": "Ambiguous",
}
GROUP_ORDER = list(GROUP_LABELS)

def q_stars(q_value: float) -> str:
    if pd.isna(q_value):
        return ""
    if q_value < 0.01:
        return " **"
    if q_value < 0.05:
        return " *"
    return ""


def fit_ols_cluster(
    work: pd.DataFrame, y_col: str, x_cols: list[str], term: str
) -> dict[str, object]:
    row = {
        "status": "NOT_FIT",
        "fit_error": "",
        "beta": np.nan,
        "se": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "p_value": np.nan,
    }
    dat = work.dropna(subset=[y_col, *x_cols, "Id"]).copy()
    if len(dat) < 20 or dat["Id"].nunique() < 2 or dat[term].nunique(dropna=True) < 2:
        row["status"] = "INSUFFICIENT_DATA"
        return row
    y = pd.to_numeric(dat[y_col], errors="coerce")
    x = sm.add_constant(
        dat[x_cols].apply(pd.to_numeric, errors="coerce"), has_constant="add"
    )
    try:
        result = sm.OLS(y, x, missing="drop").fit(
            cov_type="cluster", cov_kwds={"groups": dat["Id"]}
        )
        ci = result.conf_int().loc[term]
        row.update(
            {
                "status": "OK",
                "beta": float(result.params[term]),
                "se": float(result.bse[term]),
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "p_value": float(result.pvalues[term]),
            }
        )
    except Exception as exc:
        row["status"] = "FIT_ERROR"
        row["fit_error"] = f"{type(exc).__name__}: {exc}"
    return row


def fit_glm_cluster(work: pd.DataFrame, y_col: str, x_cols: list[str]) -> object:
    y = pd.to_numeric(work[y_col], errors="coerce").astype(float)
    x = sm.add_constant(
        work[x_cols].apply(pd.to_numeric, errors="coerce").astype(float),
        has_constant="add",
    )
    return sm.GLM(y, x, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": work["Id"]}
    )


def fill_glm_result(
    result: dict[str, object], fit: object, term: str
) -> dict[str, object]:
    beta = float(fit.params[term])
    se = float(fit.bse[term])
    ci_low = beta - 1.96 * se
    ci_high = beta + 1.96 * se
    p_value = float(fit.pvalues[term])
    result.update(
        {
            "logOR": beta,
            "OR": math.exp(beta),
            "se": se,
            "ci_low": math.exp(ci_low),
            "ci_high": math.exp(ci_high),
            "log_ci_low": ci_low,
            "log_ci_high": ci_high,
            "p_value": p_value,
            "status": "OK",
            "fit_error": "",
        }
    )
    return result


def analyze(main, status):
    # Stage 3. Figure 5A-C age-gap disease associations.
    rows = []
    for disease in DISEASES:
        for model in MAIN_15_MODELS:
            y_col = f"z_{model}"
            work = main[[y_col, disease, "Age", "Gender", "Id"]].dropna().copy()
            work = work[work[disease].isin([0, 1])]
            fit = fit_ols_cluster(work, y_col, [disease, "Age", "Gender"], disease)
            rows.append(
                {
                    "analysis_group": "validation_gnhs_ckd_not_excluded",
                    "disease": disease,
                    "disease_label": DISEASE_LABELS[disease],
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "outcome": y_col,
                    "formula": f"{y_col} ~ {disease} + Age + Gender",
                    "n_samples": len(work),
                    "n_ids": int(work["Id"].nunique()) if len(work) else 0,
                    "n_case": int(work[disease].sum()) if len(work) else 0,
                    "n_control": int(len(work) - work[disease].sum())
                    if len(work)
                    else 0,
                    "beta_z": fit["beta"],
                    "se": fit["se"],
                    "ci_low": fit["ci_low"],
                    "ci_high": fit["ci_high"],
                    "p_value": fit["p_value"],
                    "status": fit["status"],
                    "fit_error": fit["fit_error"],
                }
            )

    disease_results = pd.DataFrame(rows)
    disease_results["q_value"] = np.nan
    for _, idx in disease_results.groupby("disease").groups.items():
        ok_p = disease_results.loc[idx, "p_value"].fillna(1.0)
        disease_results.loc[idx, "q_value"] = multipletests(ok_p, method="fdr_bh")[1]
    disease_results["significance"] = disease_results["q_value"].map(q_stars)

    # Stage 4. Figure 5D-E directional burden associations.
    design = main.merge(
        status[["split", "sid1", "positive_extreme_count", "negative_extreme_count"]],
        on=["split", "sid1"],
        how="inner",
        validate="one_to_one",
    )
    design["n_accelerated_groups"] = design["positive_extreme_count"]
    design["n_delayed_groups"] = design["negative_extreme_count"]
    design["directional_group"] = "Normal"
    design.loc[
        (design["n_accelerated_groups"] == 1) & (design["n_delayed_groups"] == 0),
        "directional_group",
    ] = "Accelerated_single"
    design.loc[
        (design["n_accelerated_groups"] >= 2) & (design["n_delayed_groups"] == 0),
        "directional_group",
    ] = "Accelerated_multiorgan"
    design.loc[
        (design["n_delayed_groups"] == 1) & (design["n_accelerated_groups"] == 0),
        "directional_group",
    ] = "Delayed_single"
    design.loc[
        (design["n_delayed_groups"] >= 2) & (design["n_accelerated_groups"] == 0),
        "directional_group",
    ] = "Delayed_multiorgan"
    design.loc[
        (design["n_accelerated_groups"] > 0) & (design["n_delayed_groups"] > 0),
        "directional_group",
    ] = "Mixed_direction"

    continuous_rows = []
    terms = ["n_accelerated_groups", "n_delayed_groups"]
    for disease in DISEASES:
        fit_df = design[[disease, *terms, "Age", "Gender", "Id"]].dropna().copy()
        fit_df = fit_df[fit_df[disease].isin([0, 1])]
        n = len(fit_df)
        n_case = int(fit_df[disease].sum()) if n else 0
        n_control = int(n - n_case)
        try:
            fit = fit_glm_cluster(fit_df, disease, [*terms, "Age", "Gender"])
            for term in terms:
                result = {
                    "analysis": "main_A_directional_continuous_burden",
                    "disease": disease,
                    "disease_label": DISEASE_LABELS[disease],
                    "term": term,
                    "n": n,
                    "n_ids": int(fit_df["Id"].nunique()) if n else 0,
                    "n_case": n_case,
                    "n_control": n_control,
                    "formula": f"{disease} ~ n_accelerated_groups + n_delayed_groups + Age + Gender",
                }
                continuous_rows.append(fill_glm_result(result, fit, term))
        except Exception as exc:
            for term in terms:
                continuous_rows.append(
                    {
                        "analysis": "main_A_directional_continuous_burden",
                        "disease": disease,
                        "disease_label": DISEASE_LABELS[disease],
                        "term": term,
                        "n": n,
                        "n_ids": int(fit_df["Id"].nunique()) if n else 0,
                        "n_case": n_case,
                        "n_control": n_control,
                        "formula": f"{disease} ~ n_accelerated_groups + n_delayed_groups + Age + Gender",
                        "status": "FIT_ERROR",
                        "fit_error": f"{type(exc).__name__}: {exc}",
                    }
                )

    continuous = pd.DataFrame(continuous_rows)
    continuous["q_value"] = multipletests(
        continuous["p_value"].fillna(1.0), method="fdr_bh"
    )[1]
    continuous["significance"] = continuous["q_value"].map(q_stars)

    contrast_rows = []
    omnibus_rows = []
    for disease in DISEASES:
        fit_df = (
            design[[disease, "directional_group", "Age", "Gender", "Id"]]
            .dropna()
            .copy()
        )
        fit_df = fit_df[fit_df[disease].isin([0, 1])]
        for group in GROUP_ORDER:
            fit_df[f"group_{group}"] = (
                fit_df["directional_group"].eq(group).astype(float)
            )
        dummy_cols = [f"group_{group}" for group in GROUP_ORDER]
        n = len(fit_df)
        n_case = int(fit_df[disease].sum()) if n else 0
        n_control = int(n - n_case)
        try:
            fit = fit_glm_cluster(fit_df, disease, [*dummy_cols, "Age", "Gender"])
            for group, col in zip(GROUP_ORDER, dummy_cols):
                in_group = fit_df["directional_group"].eq(group)
                result = {
                    "analysis": "main_B_directional_burden_group_contrast",
                    "disease": disease,
                    "disease_label": DISEASE_LABELS[disease],
                    "group": group,
                    "group_label": GROUP_LABELS[group],
                    "n": n,
                    "n_ids": int(fit_df["Id"].nunique()) if n else 0,
                    "n_case": n_case,
                    "n_control": n_control,
                    "n_group": int(in_group.sum()),
                    "n_group_case": int((in_group & fit_df[disease].eq(1)).sum()),
                    "n_group_control": int((in_group & fit_df[disease].eq(0)).sum()),
                    "n_reference": int(fit_df["directional_group"].eq("Normal").sum()),
                    "formula": f"{disease} ~ C(directional_group, reference=Normal) + Age + Gender",
                }
                contrast_rows.append(fill_glm_result(result, fit, col))
            param_names = list(fit.params.index)
            r = np.zeros((len(dummy_cols), len(param_names)))
            for row_i, col in enumerate(dummy_cols):
                r[row_i, param_names.index(col)] = 1.0
            wald = fit.wald_test(r, scalar=True)
            wald_stat = float(np.asarray(wald.statistic).ravel()[0])
            omnibus_rows.append(
                {
                    "analysis": "main_B_directional_burden_group_omnibus",
                    "disease": disease,
                    "disease_label": DISEASE_LABELS[disease],
                    "n": n,
                    "n_ids": int(fit_df["Id"].nunique()) if n else 0,
                    "n_case": n_case,
                    "n_control": n_control,
                    "df": len(dummy_cols),
                    "wald_chi2": wald_stat,
                    "p_value": float(chi2.sf(wald_stat, len(dummy_cols))),
                    "status": "OK",
                    "fit_error": "",
                }
            )
        except Exception as exc:
            for group in GROUP_ORDER:
                contrast_rows.append(
                    {
                        "analysis": "main_B_directional_burden_group_contrast",
                        "disease": disease,
                        "disease_label": DISEASE_LABELS[disease],
                        "group": group,
                        "group_label": GROUP_LABELS[group],
                        "n": n,
                        "n_ids": int(fit_df["Id"].nunique()) if n else 0,
                        "n_case": n_case,
                        "n_control": n_control,
                        "status": "FIT_ERROR",
                        "fit_error": f"{type(exc).__name__}: {exc}",
                    }
                )
            omnibus_rows.append(
                {
                    "analysis": "main_B_directional_burden_group_omnibus",
                    "disease": disease,
                    "disease_label": DISEASE_LABELS[disease],
                    "n": n,
                    "n_ids": int(fit_df["Id"].nunique()) if n else 0,
                    "n_case": n_case,
                    "n_control": n_control,
                    "df": len(GROUP_ORDER),
                    "p_value": np.nan,
                    "status": "FIT_ERROR",
                    "fit_error": f"{type(exc).__name__}: {exc}",
                }
            )

    contrasts = pd.DataFrame(contrast_rows)
    contrasts["q_value"] = multipletests(
        contrasts["p_value"].fillna(1.0), method="fdr_bh"
    )[1]
    contrasts["significance"] = contrasts["q_value"].map(q_stars)
    omnibus = pd.DataFrame(omnibus_rows)
    omnibus["q_value"] = multipletests(omnibus["p_value"].fillna(1.0), method="fdr_bh")[
        1
    ]
    omnibus["significance"] = omnibus["q_value"].map(q_stars)
    return disease_results, design, continuous, contrasts, omnibus
