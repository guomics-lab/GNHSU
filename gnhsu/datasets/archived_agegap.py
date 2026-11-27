"""Split-specific reference, LOWESS and standardization routines."""

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


META_COLS = ["split", "cohort_for_extreme", "sid1", "Gender", "Age"]


DISEASE_COLS = ["t2d", "hyp", "dys"]


ORGAN_COLS = [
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


def build_reference_flags(
    predicted: pd.DataFrame, section4: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    disease_table = section4[["sid1", "Id", "phase", *DISEASE_COLS]].copy()
    for col in DISEASE_COLS:
        disease_table[col] = pd.to_numeric(disease_table[col], errors="coerce").fillna(
            0
        )
    disease_table["Id"] = disease_table["Id"].astype(str)
    disease_table["any_disease_sample"] = (
        disease_table[DISEASE_COLS].eq(1).any(axis=1).astype(int)
    )

    id_disease = disease_table.groupby("Id", as_index=False)["any_disease_sample"].max()
    id_disease = id_disease.rename(
        columns={"any_disease_sample": "any_disease_across_timepoints"}
    )

    flags = predicted[META_COLS].merge(
        section4[["sid1", "Id", "phase", *DISEASE_COLS]],
        on="sid1",
        how="left",
        suffixes=("", "_section4"),
    )
    flags["Id"] = flags["Id"].astype(str)
    flags = flags.merge(id_disease, on="Id", how="left")
    flags["any_disease_across_timepoints"] = (
        flags["any_disease_across_timepoints"].fillna(1).astype(int)
    )
    flags["is_split_disease_free_reference"] = (
        flags["any_disease_across_timepoints"].eq(0).astype(int)
    )

    reference_samples = flags.loc[flags["is_split_disease_free_reference"].eq(1)].copy()
    split_ref = reference_samples.groupby("split")["sid1"].size()
    too_small = split_ref[split_ref < 30]
    if not too_small.empty:
        raise ValueError(
            f"Too few disease-free reference samples for LOESS: {too_small.to_dict()}"
        )
    return flags, reference_samples


def build_expected_matrix(
    predicted: pd.DataFrame, flags: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected = predicted[META_COLS].copy()
    fit_rows = []

    for organ in ORGAN_COLS:
        expected[organ] = np.nan
        for split in ["train", "val", "test"]:
            split_mask = flags["split"].eq(split).to_numpy()
            reference_mask = (
                split_mask & flags["is_split_disease_free_reference"].eq(1).to_numpy()
            )
            ref_age = predicted.loc[reference_mask, "Age"].to_numpy(float)
            ref_pred = predicted.loc[reference_mask, organ].to_numpy(float)
            finite = np.isfinite(ref_age) & np.isfinite(ref_pred)
            ref_age = ref_age[finite]
            ref_pred = ref_pred[finite]
            if len(ref_age) < 30:
                raise ValueError(
                    f"Too few finite reference values for {organ}/{split}: {len(ref_age)}"
                )

            fit = lowess(
                endog=ref_pred, exog=ref_age, frac=0.5, it=0, return_sorted=True
            )
            split_age = predicted.loc[split_mask, "Age"].to_numpy(float)
            expected_values = np.interp(split_age, fit[:, 0], fit[:, 1])
            expected.loc[split_mask, organ] = expected_values

            outside_low = int((split_age < fit[:, 0].min()).sum())
            outside_high = int((split_age > fit[:, 0].max()).sum())
            split_flags = flags.loc[split_mask].copy()
            fit_rows.append(
                {
                    "Organ": organ,
                    "split": split,
                    "cohort_for_extreme": str(
                        split_flags["cohort_for_extreme"].iloc[0]
                    ),
                    "reference_definition": "split-specific disease-free individuals across all timepoints",
                    "reference_samples": int(len(ref_age)),
                    "reference_ids": int(flags.loc[reference_mask, "Id"].nunique()),
                    "reference_age_min": float(np.min(ref_age)),
                    "reference_age_max": float(np.max(ref_age)),
                    "split_age_min": float(np.nanmin(split_age)),
                    "split_age_max": float(np.nanmax(split_age)),
                    "n_split_samples_below_reference_age_range": outside_low,
                    "n_split_samples_above_reference_age_range": outside_high,
                    "loess_frac": 0.5,
                    "loess_it": 0,
                    "expected_mean_split_samples": float(np.nanmean(expected_values)),
                }
            )

    fit_summary = pd.DataFrame(fit_rows)
    return expected, fit_summary


def build_age_gap_matrix(
    predicted: pd.DataFrame, expected: pd.DataFrame
) -> pd.DataFrame:
    if not predicted["sid1"].equals(expected["sid1"]):
        raise ValueError("Predicted and expected matrices are not sid1-aligned")
    age_gap = predicted[META_COLS].copy()
    for organ in ORGAN_COLS:
        age_gap[organ] = predicted[organ] - expected[organ]
    return age_gap


def build_zscore_matrix(
    age_gap: pd.DataFrame, flags: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = age_gap[META_COLS].copy()
    parameter_rows = []

    for organ in ORGAN_COLS:
        z[organ] = np.nan
        for split in ["train", "val", "test"]:
            split_mask = flags["split"].eq(split).to_numpy()
            reference_mask = (
                split_mask & flags["is_split_disease_free_reference"].eq(1).to_numpy()
            )
            ref_values = pd.to_numeric(
                age_gap.loc[reference_mask, organ], errors="coerce"
            ).dropna()
            mean = float(ref_values.mean())
            sd = float(ref_values.std(ddof=0))
            if not np.isfinite(sd) or sd == 0:
                raise ValueError(f"Invalid reference SD for {organ}/{split}: {sd}")
            z.loc[split_mask, organ] = (age_gap.loc[split_mask, organ] - mean) / sd
            parameter_rows.append(
                {
                    "Organ": organ,
                    "split": split,
                    "cohort_for_extreme": str(
                        flags.loc[split_mask, "cohort_for_extreme"].iloc[0]
                    ),
                    "reference_definition": "split-specific disease-free samples",
                    "reference_samples": int(ref_values.shape[0]),
                    "reference_ids": int(flags.loc[reference_mask, "Id"].nunique()),
                    "mean": mean,
                    "std_ddof0": sd,
                    "mean_after_z_in_reference": float(
                        z.loc[reference_mask, organ].mean()
                    ),
                    "std_ddof0_after_z_in_reference": float(
                        z.loc[reference_mask, organ].std(ddof=0)
                    ),
                }
            )
    return z, pd.DataFrame(parameter_rows)
