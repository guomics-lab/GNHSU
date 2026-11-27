"""Validate cross-cohort DE-SWAN counts, q-value bands and enrichment inputs."""

import numpy as np
import pandas as pd

from gnhsu.common.integrity import sha256
from gnhsu.datasets.deswan import workbook
from gnhsu.evaluation.reproduce_manuscript_deswan import window_counts


WAVES = (34, 60, 78, 61, 68, 72, 85)


def cross_cohort(out, archive, soma, labels):
    urine = pd.read_csv(out / "figure3_deswan_statistics.tsv.gz", sep="\t", index_col="accession")
    serum = workbook(archive / "results" / "GNHSdiscover_zscore_DESWAN_slide1_10buckets_20260108.xlsx")
    original = pd.read_excel(archive / "results" / "4datasets_deswan_padjustNum_compare_20260108.xlsx",
                             index_col="Age", engine="calamine")
    xls = pd.ExcelFile(soma, engine="calamine")
    aptamers = xls.parse("ST1 Nomenclature 2,925 proteins", header=2)
    published = xls.parse("ST13 DE-SWAN - # aging proteins", header=None).iloc[7:, :2]
    published.columns = ["age", "SomaScan plasma"]
    published["age"] = published["age"].str.extract(r"(\d+)", expand=False).astype(int)
    published = published.set_index("age")["SomaScan plasma"].astype(int)
    derived = {"SomaScan plasma": published}
    for label, table in (("GNHS serum", serum), ("GNHS urine", urine)):
        counts = window_counts(table)
        derived[label] = counts.loc[counts["proteins_tested"] > 0, "q_lt_0.05"]
    curves = pd.DataFrame(derived).sort_index().rename_axis("age")
    totals = {"SomaScan plasma": len(aptamers), "GNHS serum": len(serum), "GNHS urine": len(urine)}
    for label, column in zip(("SomaScan plasma", "GNHS serum", "GNHS urine"), ("Blood", "GNHS", "NL")):
        expected = original[column].dropna()
        observed = curves[label].dropna()
        if set(expected.index) != set(observed.index) or not np.array_equal(observed.reindex(expected.index), expected):
            raise ValueError(f"Rebuilt Figure 3D count curve differs from the archive: {label}")
    pct = curves.divide(pd.Series(totals), axis=1) * 100
    pct.to_csv(out / "figure3d_percentages.tsv", sep="\t")
    curves.to_csv(out / "figure3d_counts.tsv", sep="\t")

    fixed = pd.read_csv(labels, sep="\t", index_col="accession", dtype={"submitted_bands": str})
    frozen_path = archive / "results" / "3datasets_compare_proteins_20260112.xlsx"
    frozen = workbook(frozen_path)
    plasma_q = xls.parse("ST14 DE-SWAN - 3 main waves", header=2).merge(
        aptamers[["ID", "UniProt"]], left_on="variable", right_on="ID", validate="one_to_one"
    )
    # The archived comparison selected the first ST14 assay when a UniProt accession repeated.
    q = plasma_q.drop_duplicates("UniProt").set_index("UniProt")[
        [f"qvalue.{w}" for w in WAVES[:3]]
    ].reindex(frozen.index)
    q = q.join(serum[[f"Age{w}_padjust" for w in WAVES[3:5]]])
    q = q.join(urine[[f"Age{w}_padjust" for w in WAVES[5:]]])
    q.columns = [f"{dataset}_{age}" for dataset, age in zip(
        ["SomaScan"] * 3 + ["GNHS_serum"] * 2 + ["GNHS_urine"] * 2, WAVES)]
    stored_columns = [f"{dataset}_{age}" for dataset, age in zip(
        ["SomaScan"] * 3 + ["GNHSS"] * 2 + ["GNHSU"] * 2, WAVES)]
    frozen = frozen[stored_columns].set_axis(q.columns, axis=1)
    if not np.allclose(q, frozen, rtol=0, atol=1e-8, equal_nan=True):
        raise ValueError("Reconstructed cross-cohort q values differ from the archived workbook")
    eligible = (q < 0.05).any(axis=1)
    if not q.index[eligible].equals(fixed.index):
        raise ValueError("Archived significant rows differ from the submitted Figure 3E")
    maximum_q_delta = float(np.nanmax(np.abs(q - frozen)))
    bands = sum(q.loc[fixed.index].lt(t).astype(int) for t in (0.05, 0.01, 0.001, 0.0001, 0.00001))
    compare = bands.eq(np.asarray([list(map(int, item)) for item in fixed["submitted_bands"]]))
    if not compare.to_numpy().all():
        mismatch = [(bands.index[i], bands.columns[j]) for i, j in np.argwhere(~compare.to_numpy())]
        raise ValueError(f"Rebuilt Figure 3E bands differ from the submitted artwork: {mismatch}")
    q = frozen.loc[fixed.index].copy()
    q.index.name = "accession"
    bands.index.name = "accession"
    q.insert(0, "gene", fixed["gene"])
    q.to_csv(out / "figure3e_q_values.tsv", sep="\t")
    bands.to_csv(out / "figure3e_q_bands.tsv", sep="\t")

    report = {
        "plasma_supplement_sha256": sha256(soma),
        "figure3d_normalization_denominators": totals,
        "figure3d_cohort_age_centers": curves.count().to_dict(),
        "figure3d_archived_count_mismatches": 0,
        "figure3e_rows": len(fixed),
        "figure3e_heatmap_bins_compared": int(compare.size),
        "figure3e_heatmap_bin_mismatches": 0,
        "figure3e_frozen_workbook_sha256": sha256(frozen_path),
        "figure3e_frozen_workbook_proteins": len(frozen),
        "figure3e_maximum_replay_q_difference": maximum_q_delta,
        "figure3e_plasma_duplicate_aptamer_rule": "First ST14 assay per UniProt accession, verified against the archived workbook",
    }
    return report, pct, fixed, bands


def supplement_checks(out, archive, counts):
    results = archive / "results"
    bucket = pd.read_excel(results / "NLzscore_DESWAN_slide1_4windows_padjust0.05Num.xlsx",
                           engine="calamine")
    bucket["Age"] = bucket["Age"].str.extract(r"(\d+)", expand=False).astype(int)
    bucket = bucket.set_index("Age")
    thresholds = pd.read_excel(results / "NLzscore_DESWAN_slide1_10buckets_4padjustNum_20260108.xlsx",
                               engine="calamine")
    thresholds["Age"] = thresholds["Age"].str.extract(r"(\d+)", expand=False).astype(int)
    thresholds = thresholds.set_index("Age")
    for width in (10, 15, 20, 25):
        data = counts if width == 10 else pd.read_csv(out / f"figure3_bucket_{width}_counts.tsv",
                                                      sep="\t", index_col="age")
        pd.testing.assert_series_equal(
            bucket[f"NL window={width}y"], data["q_lt_0.05"].reindex(bucket.index),
            check_names=False, check_index_type=False, check_dtype=False,
        )
    for threshold, label in ((0.05, "0.05"), (0.01, "0.01"), (0.001, "0.001"), (0.0001, "1e-04")):
        pd.testing.assert_series_equal(
            thresholds[f"padjust{label}"], counts[f"q_lt_{threshold:g}"].reindex(thresholds.index),
            check_names=False, check_index_type=False, check_dtype=False,
        )
    primary = pd.read_csv(out / "figure3_deswan_statistics.tsv.gz", sep="\t", index_col="accession")
    ipa = {}
    for age in (72, 85):
        path = next(archive.glob(f"*age{age}*/*.xlsx"))
        expected = workbook(path)
        observed = primary.loc[expected.index, expected.columns].copy()
        q_column = f"Age{age}_padjust"
        ipa_fill = observed[q_column].isna() if age == 85 else pd.Series(False, index=observed.index)
        observed.loc[ipa_fill, q_column] = 1.0
        if not np.allclose(observed, expected, rtol=0, atol=1e-8, equal_nan=True):
            raise ValueError(f"IPA input differs from the replay at age {age}")
        ipa[age] = {
            "input_sha256": sha256(path), "protein_rows": len(expected),
            "significant_proteins": int((expected[f"Age{age}_padjust"] < 0.05).sum()),
            "unestimable_q_values_encoded_as_one_in_ipa_export": int(ipa_fill.sum()),
        }
    outcome = {
        "bucket_counts_validated": int(bucket.size),
        "threshold_counts_validated": int(thresholds.size),
        "ipa_input_comparisons": ipa,
    }
    perm_path = out / "figure3_permutation_counts.tsv"
    if perm_path.exists():
        perm = pd.read_csv(perm_path, sep="\t", index_col="age")
        outcome["permutations_at_or_above_observed_count"] = {
            age: int((perm.loc[age] >= counts.at[age, "q_lt_0.05"]).sum()) for age in (72, 85)
        }
    return outcome
