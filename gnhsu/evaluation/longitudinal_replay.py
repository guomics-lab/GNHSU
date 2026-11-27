"""Refit the archived October longitudinal models."""

import warnings

import pandas as pd
from threadpoolctl import threadpool_limits

from gnhsu.evaluation import archived_longitudinal as archived


def calculate(source):
    input_path = (
        source
        / "data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820/00_inputs/section4_clinical_agegap.csv"
    )
    data = pd.read_csv(input_path, dtype={"sid1": str, "Id": str}, low_memory=False)
    main = data.loc[
        data.split.eq("val")
        & data.cohort_for_extreme.eq("GNHS")
        & data.section4_role.eq("main_analysis")
    ]
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        longitudinal = archived.prepare_longitudinal(main)
        print(f"Longitudinal analysis: {len(longitudinal)} records.", flush=True)
        individual = archived.individual_rates(longitudinal, "z")
        fixed = archived.fixed_time_slopes(longitudinal, "z")
        print("Fitting time by baseline factor interactions.", flush=True)
        interactions = archived.rate_interactions(longitudinal, "z")
    return (
        input_path,
        longitudinal,
        individual,
        fixed,
        interactions,
        sorted({str(w.message) for w in caught}),
    )
