from __future__ import annotations
import re
from typing import Any
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

THRESHOLD = 2.0
DISEASES = ["t2d", "dys", "hyp"]
DISEASE_LABELS = {
    "t2d": "Type 2 diabetes",
    "dys": "Dyslipidemia",
    "hyp": "Hypertension",
}
REFERENCE_GROUP = "Normal"
DIRECTIONAL_GROUPS = [
    "Accelerated_single",
    "Accelerated_multiorgan",
    "Delayed_single",
    "Delayed_multiorgan",
    "Mixed_direction",
]
DIRECTIONAL_GROUP_ORDER = [REFERENCE_GROUP, *DIRECTIONAL_GROUPS]
EXCLUDED_MODELS = {"adiposetissue", "bladder", "thyroid"}
ALL_MODELS = [
    "conventional",
    "organ_nonspecific",
    "adiposetissue",
    "adrenalgland",
    "artery",
    "bladder",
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
    "thyroid",
]
MODEL_GROUPS = [
    ("Conventional_organismal", ["z_conventional", "z_organ_nonspecific"]),
    ("Adrenal", ["z_adrenalgland"]),
    ("Artery", ["z_artery"]),
    ("Brain", ["z_brain"]),
    ("Colon", ["z_colon"]),
    ("Heart", ["z_heart"]),
    ("Immune", ["z_immune"]),
    ("Kidney", ["z_kidney"]),
    ("Liver", ["z_liver"]),
    ("Lung", ["z_lung"]),
    ("Muscle", ["z_muscle"]),
    ("Pancreas", ["z_pancreas"]),
    ("Spleen", ["z_spleen"]),
    ("Stomach", ["z_stomach"]),
]


def q_stars(q: float) -> str:
    if pd.isna(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def clean_dummy_name(value: str) -> str:
    return "grp_" + re.sub("[^0-9A-Za-z_]+", "_", value)


def direction_summary(row: pd.Series) -> dict[str, object]:
    accelerated_groups: list[str] = []
    delayed_groups: list[str] = []
    accelerated_cols: list[str] = []
    delayed_cols: list[str] = []
    for group, cols in MODEL_GROUPS:
        has_accelerated = False
        has_delayed = False
        for col in cols:
            value = pd.to_numeric(row.get(col), errors="coerce")
            if pd.isna(value):
                continue
            value = float(value)
            if value >= THRESHOLD:
                has_accelerated = True
                accelerated_cols.append(col)
            if value <= -THRESHOLD:
                has_delayed = True
                delayed_cols.append(col)
        if has_accelerated:
            accelerated_groups.append(group)
        if has_delayed:
            delayed_groups.append(group)
    n_acc = len(accelerated_groups)
    n_del = len(delayed_groups)
    if n_acc == 0 and n_del == 0:
        burden_group = REFERENCE_GROUP
    elif n_acc > 0 and n_del > 0:
        burden_group = "Mixed_direction"
    elif n_acc == 1:
        burden_group = "Accelerated_single"
    elif n_acc > 1:
        burden_group = "Accelerated_multiorgan"
    elif n_del == 1:
        burden_group = "Delayed_single"
    else:
        burden_group = "Delayed_multiorgan"
    return {
        "n_accelerated_groups": n_acc,
        "n_delayed_groups": n_del,
        "signed_extreme_burden": n_acc - n_del,
        "absolute_directional_burden": n_acc + n_del,
        "has_mixed_direction": int(n_acc > 0 and n_del > 0),
        "directional_burden_group": burden_group,
        "directional_extreme_category": directional_category(
            accelerated_groups, delayed_groups
        ),
        "accelerated_groups": ";".join(accelerated_groups),
        "delayed_groups": ";".join(delayed_groups),
        "accelerated_model_cols": ";".join(accelerated_cols),
        "delayed_model_cols": ";".join(delayed_cols),
    }


def directional_category(
    accelerated_groups: list[str], delayed_groups: list[str]
) -> str:
    n_acc = len(accelerated_groups)
    n_del = len(delayed_groups)
    if n_acc == 0 and n_del == 0:
        return REFERENCE_GROUP
    if n_acc > 0 and n_del > 0:
        return "Ambiguous"
    if n_acc == 1:
        return f"{accelerated_groups[0]}+"
    if n_acc > 1 and n_acc <= 4:
        return "Multiorgan2to4+"
    if n_acc > 4 and n_acc <= 7:
        return "Multiorgan5to7+"
    if n_acc >= 8:
        return "Multiorgan8+"
    if n_del == 1:
        return f"{delayed_groups[0]}-"
    if n_del > 1 and n_del <= 4:
        return "Multiorgan2to4-"
    if n_del > 4 and n_del <= 7:
        return "Multiorgan5to7-"
    return "Multiorgan8-"


def complete_fit_df(
    design: pd.DataFrame, disease: str, cols: list[str]
) -> pd.DataFrame:
    fit_df = design.dropna(subset=[disease, "Age", "Gender", "Id", *cols]).copy()
    fit_df = fit_df[fit_df[disease].isin([0, 1])].copy()
    return fit_df


def fit_glm_cluster(fit_df: pd.DataFrame, disease: str, predictors: list[str]) -> Any:
    x = fit_df[predictors].astype(float)
    x = sm.add_constant(x, has_constant="add")
    y = fit_df[disease].astype(float)
    return sm.GLM(y, x, family=sm.families.Binomial()).fit(
        maxiter=100, cov_type="cluster", cov_kwds={"groups": fit_df["Id"]}
    )


def base_result(
    analysis: str,
    disease: str,
    term: str,
    n: int,
    n_ids: int,
    n_case: int,
    n_control: int,
    formula: str,
    status: str = "OK",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "analysis": analysis,
        "analysis_group": "validation_gnhs",
        "display_group": "Validation / GNHS",
        "split": "val",
        "cohort_for_extreme": "GNHS",
        "disease": disease,
        "disease_label": DISEASE_LABELS[disease],
        "term": term,
        "reference": REFERENCE_GROUP,
        "formula": formula,
        "covariance": "cluster_robust_by_Id",
        "n": int(n),
        "n_ids": int(n_ids),
        "n_case": int(n_case),
        "n_control": int(n_control),
        "logOR": np.nan,
        "OR": np.nan,
        "se": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "z": np.nan,
        "p_value": np.nan,
        "q_value": np.nan,
        "q_all_15": np.nan,
        "q_within_disease": np.nan,
        "significance": "",
        "status": status,
        "notes": notes,
    }


def fill_coef(result: dict[str, Any], fit: Any, predictor: str) -> dict[str, Any]:
    if predictor not in fit.params.index:
        result["status"] = "MISSING_COEFFICIENT"
        result["notes"] = f"{predictor} not in fitted model"
        return result
    beta = float(fit.params[predictor])
    se = float(fit.bse[predictor])
    if not np.isfinite(beta) or not np.isfinite(se) or se <= 0:
        result["status"] = "NOT_ESTIMABLE"
        result["notes"] = f"invalid beta/se: beta={beta}, se={se}"
        return result
    z_value = beta / se
    p_value = float(2 * norm.sf(abs(z_value)))
    result.update(
        {
            "logOR": beta,
            "OR": float(np.exp(beta)) if beta < 700 else np.inf,
            "se": se,
            "ci_low": beta - 1.96 * se,
            "ci_high": beta + 1.96 * se,
            "z": z_value,
            "p_value": p_value,
        }
    )
    return result


def run_main_a(design: pd.DataFrame) -> pd.DataFrame:
    terms = ["n_accelerated_groups", "n_delayed_groups"]
    formula = " + ".join([*terms, "Age", "Gender"])
    rows = []
    for disease in DISEASES:
        fit_df = complete_fit_df(design, disease, terms)
        n = len(fit_df)
        n_case = int(fit_df[disease].sum()) if n else 0
        n_control = int(n - n_case)
        if n < 20 or fit_df[disease].nunique() < 2:
            for term in terms:
                rows.append(
                    base_result(
                        "main_A_directional_continuous_burden",
                        disease,
                        term,
                        n,
                        fit_df["Id"].nunique() if n else 0,
                        n_case,
                        n_control,
                        f"{disease} ~ {formula}",
                        "INSUFFICIENT_DATA",
                    )
                )
            continue
        try:
            fit = fit_glm_cluster(fit_df, disease, [*terms, "Age", "Gender"])
            for term in terms:
                result = base_result(
                    "main_A_directional_continuous_burden",
                    disease,
                    term,
                    n,
                    fit_df["Id"].nunique(),
                    n_case,
                    n_control,
                    f"{disease} ~ {formula}",
                )
                rows.append(fill_coef(result, fit, term))
        except Exception as exc:
            for term in terms:
                rows.append(
                    base_result(
                        "main_A_directional_continuous_burden",
                        disease,
                        term,
                        n,
                        fit_df["Id"].nunique(),
                        n_case,
                        n_control,
                        f"{disease} ~ {formula}",
                        "NOT_FIT",
                        repr(exc),
                    )
                )
    results = pd.DataFrame(rows)
    results["q_value"] = multipletests(results["p_value"].fillna(1.0), method="fdr_bh")[
        1
    ]
    results["significance"] = results["q_value"].map(q_stars)
    return results


def run_main_b(design: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dummy_cols = {group: clean_dummy_name(group) for group in DIRECTIONAL_GROUPS}
    contrast_rows = []
    omnibus_rows = []
    for disease in DISEASES:
        fit_df = complete_fit_df(design, disease, ["directional_burden_group"]).copy()
        for group, col in dummy_cols.items():
            fit_df[col] = fit_df["directional_burden_group"].eq(group).astype(float)
        predictors = [*dummy_cols.values(), "Age", "Gender"]
        formula = f"{disease} ~ C(directional_burden_group, reference={REFERENCE_GROUP}) + Age + Gender"
        n = len(fit_df)
        n_ids = int(fit_df["Id"].nunique()) if n else 0
        n_case = int(fit_df[disease].sum()) if n else 0
        n_control = int(n - n_case)
        if n < 20 or fit_df[disease].nunique() < 2:
            for group in DIRECTIONAL_GROUPS:
                contrast_rows.append(
                    base_result(
                        "main_B_directional_burden_group_contrast",
                        disease,
                        group,
                        n,
                        n_ids,
                        n_case,
                        n_control,
                        formula,
                        "INSUFFICIENT_DATA",
                    )
                )
            continue
        try:
            fit = fit_glm_cluster(fit_df, disease, predictors)
            for group, col in dummy_cols.items():
                in_group = fit_df["directional_burden_group"].eq(group)
                result = base_result(
                    "main_B_directional_burden_group_contrast",
                    disease,
                    group,
                    n,
                    n_ids,
                    n_case,
                    n_control,
                    formula,
                )
                result["n_group"] = int(in_group.sum())
                result["n_group_case"] = int((in_group & fit_df[disease].eq(1)).sum())
                result["n_group_control"] = int(
                    (in_group & fit_df[disease].eq(0)).sum()
                )
                result["n_reference"] = int(
                    fit_df["directional_burden_group"].eq(REFERENCE_GROUP).sum()
                )
                result = fill_coef(result, fit, col)
                if (
                    int(result["n_group"]) < 5
                    or min(int(result["n_group_case"]), int(result["n_group_control"]))
                    < 5
                ):
                    result["status"] = "SMALL_N"
                    result[
                        "notes"
                    ] = "group n < 5 or disease cell < 5; coefficient retained"
                contrast_rows.append(result)
            param_names = list(fit.params.index)
            r = np.zeros((len(dummy_cols), len(param_names)))
            for row_i, col in enumerate(dummy_cols.values()):
                if col in param_names:
                    r[row_i, param_names.index(col)] = 1.0
            wald = fit.wald_test(r, scalar=True)
            wald_stat = float(np.asarray(wald.statistic).ravel()[0])
            p_value = float(chi2.sf(wald_stat, len(dummy_cols)))
            omnibus_rows.append(
                {
                    "analysis": "main_B_directional_burden_group_omnibus",
                    "disease": disease,
                    "n": n,
                    "n_ids": n_ids,
                    "n_case": n_case,
                    "n_control": n_control,
                    "df": len(dummy_cols),
                    "wald_chi2": wald_stat,
                    "p_value": p_value,
                    "q_value": np.nan,
                    "status": "OK",
                    "notes": "joint Wald test of directional burden-group contrasts vs Normal",
                }
            )
        except Exception as exc:
            for group in DIRECTIONAL_GROUPS:
                contrast_rows.append(
                    base_result(
                        "main_B_directional_burden_group_contrast",
                        disease,
                        group,
                        n,
                        n_ids,
                        n_case,
                        n_control,
                        formula,
                        "NOT_FIT",
                        repr(exc),
                    )
                )
            omnibus_rows.append(
                {
                    "analysis": "main_B_directional_burden_group_omnibus",
                    "disease": disease,
                    "n": n,
                    "n_ids": n_ids,
                    "n_case": n_case,
                    "n_control": n_control,
                    "df": len(dummy_cols),
                    "wald_chi2": np.nan,
                    "p_value": np.nan,
                    "q_value": np.nan,
                    "status": "NOT_FIT",
                    "notes": repr(exc),
                }
            )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["q_all_15"] = multipletests(
        contrasts["p_value"].fillna(1.0), method="fdr_bh"
    )[1]
    contrasts["q_value"] = contrasts["q_all_15"]
    contrasts["q_within_disease"] = np.nan
    for _, idx in contrasts.groupby("disease").groups.items():
        contrasts.loc[idx, "q_within_disease"] = multipletests(
            contrasts.loc[idx, "p_value"].fillna(1.0), method="fdr_bh"
        )[1]
    contrasts["significance"] = contrasts["q_all_15"].map(q_stars)
    omnibus = pd.DataFrame(omnibus_rows)
    omnibus["q_value"] = multipletests(omnibus["p_value"].fillna(1.0), method="fdr_bh")[
        1
    ]
    omnibus["significance"] = omnibus["q_value"].map(q_stars)
    return (contrasts, omnibus)
