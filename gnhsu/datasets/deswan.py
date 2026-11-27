"""Read and format the participant matrices used by DE-SWAN."""

import warnings

import numpy as np
import pandas as pd

from gnhsu.common.integrity import sha256


COHORTS = {"NL": (39, ("F4", "F3", "F2")), "FH": (37, ("F2", "F0"))}


def workbook(path):
    return pd.read_excel(path, index_col=0, engine="calamine")


def select_participants(source, cohort):
    _, visits = COHORTS[cohort]
    groups = []
    seen = set()
    for visit in visits:
        selected = source.loc[
            source["Followup"].eq(visit) & ~source["ID"].isin(seen)
        ]
        groups.append(selected)
        seen.update(selected["ID"])
    if cohort == "FH":
        groups.reverse()
    result = pd.concat(groups)
    if result["ID"].isna().any() or not result["ID"].is_unique or not result.index.is_unique:
        raise ValueError(f"{cohort}: expected a single indexed sample per participant")
    return result


def standardized(matrix):
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return (matrix - np.nanmean(matrix, axis=0)) / np.nanstd(matrix, axis=0, ddof=1)


def serum_input(inputs):
    source = inputs / "20251208_GNHS_discovery_cohort.csv"
    archived = inputs / "20251208_GNHS_discovery_cohort_individual.xlsx"
    matrix = pd.read_csv(source, index_col=0, float_precision="round_trip")
    matrix["Followup"] = matrix.index.str.extract(r"(baseline|F2|F3)", expand=False)
    matrix["ID"] = matrix.index.str.replace(r"baseline|F2|F3", "", regex=True)
    groups, seen = [], set()
    for visit in ("baseline", "F2", "F3"):
        one = matrix.loc[matrix["Followup"].eq(visit) & ~matrix["ID"].isin(seen)]
        groups.append(one)
        seen.update(one["ID"])
    chosen = pd.concat(groups)
    ref = workbook(archived)
    chosen.index.name = None
    if not chosen.index.equals(ref.index) or not chosen.columns.equals(ref.columns):
        raise ValueError("Serum participant or input column order differs from the archived matrix")
    pd.testing.assert_frame_equal(
        chosen.iloc[:, :440], ref.iloc[:, :440], check_dtype=False, atol=1e-9, rtol=1e-12
    )
    if chosen["ID"].duplicated().any():
        raise ValueError("Repeated serum participant")
    return chosen, {
        "source_sha256": sha256(source), "selected_input_sha256": sha256(archived),
        "source_visits": len(matrix), "participants": len(chosen),
        "visits_selected": chosen["Followup"].value_counts().to_dict(),
    }


def as_long(label, values, age, accessions):
    normalized = standardized(values.to_numpy(dtype=float))
    matrix = pd.DataFrame(normalized, columns=accessions)
    matrix["age"] = np.ceil(age.to_numpy(dtype=float))
    long = matrix.melt(id_vars="age", var_name="accession", value_name="abundance")
    long["cohort"] = label
    return long
