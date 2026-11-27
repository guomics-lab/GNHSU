"""Cross-check the remaining October figure annotations against their source tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from gnhsu.evaluation.archived_longitudinal import ORGANS_13


from gnhsu.common.paths import ROOT
OUT = ROOT / "manuscript_261010"
TABLES = Path("data/14age_model/manuscript_panel_tables")
CHECKPOINT = Path("data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820")


def xlsx(path, **options):
    return pd.read_excel(path, engine="calamine", **options)


def verify_markers():
    archive = OUT / "figure1/archive"
    provenance = pd.read_csv(archive / "PROVENANCE.csv")
    for row in provenance.itertuples():
        with (archive / row.name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row.sha256:
                raise ValueError(f"Source checksum differs for {row.name}")
    ranks = xlsx(archive / "relative abundance_log10.xlsx", index_col=0)
    replay = pd.read_csv(OUT / "figure1/Figure1C_rank_checkpoint.csv").set_index("protein_accession")
    pd.testing.assert_index_equal(ranks.index, replay.index, check_names=False)
    ranks_diff = np.abs(ranks["pros_median"] - replay["median_log10_abundance"])
    assert ranks_diff.max() < 1e-10
    source = xlsx(archive / "urinary_biomarker.xlsx")
    chosen = source.loc[source["protein"].isin(ranks.index), "protein"].head(20)
    selected = ranks.loc[chosen].rename_axis("accession").reset_index()
    selected.to_csv(OUT / "figure1/Figure1C_verified_markers.tsv", sep="\t", index=False)
    return {"ranked_proteins": len(ranks), "rank_median_max_difference": float(ranks_diff.max()),
            "marker_workbook_rows": len(source), "matched_marker_rows": int(source.protein.isin(ranks.index).sum()),
            "highlighted_symbols": selected["Gene"].to_list()}


def s3_and_s6(source):
    lmm = source / "figures/ratio_based_zzz/lmm"
    discovery = xlsx(lmm / "NL_zscore_lmm.xlsx", index_col=0)
    collected = {}
    for label, coeff, candidate in (
        ("age", "Age", "FHzscore_NLagePadjust0.05_lmm_result.xlsx"),
        ("sex", "Gendermale", "FHzscore_NLsexPadjust0.05_lmm_result.xlsx"),
    ):
        p_adjust = f"{coeff}_Padjust"
        beta = f"{coeff}_coeff"
        discovered = discovery.loc[discovery[p_adjust].lt(0.05)]
        validated = xlsx(lmm / candidate, index_col=0).join(
            discovered[[beta]], how="left", rsuffix="_discovery"
        )
        agree = validated.loc[validated[p_adjust].lt(0.05) & validated[beta].mul(validated[f"{beta}_discovery"]).gt(0)]
        collected[label] = {"discovery_tests": len(discovery), "discovery_q_lt_005": len(discovered),
                            "validation_rows": len(validated), "validation_q_lt_005": int(validated[p_adjust].lt(0.05).sum()),
                            "validated_same_direction": len(agree), "positive": int(agree[beta].gt(0).sum()),
                            "negative": int(agree[beta].lt(0).sum()),
                            "validated_coefficient_correlation": float(agree[beta].corr(agree[f"{beta}_discovery"]))}
        if label == "age":
            age_validated = agree.index
        else:
            collected["age_validated_and_sex_discovery"] = len(age_validated.intersection(discovered.index))
            collected["both_replicated"] = len(age_validated.intersection(agree.index))
    data = xlsx(source / "data/replicate_qc/workflowStable/GNHSU_protein_Globallabel.xlsx")
    score = data["Gobal.label.score.(GLS)"]
    calculated_bins = np.select([score.le(1), score.le(2), score.le(3)], ["1", "1-2", "2-3"], default="3")
    assert np.array_equal(calculated_bins, data["score_group"].astype(str))
    keep = data.loc[data["Global.label"].notna() & data["Global.label"].ne("common")
                    & ~data["Global.label"].str.contains(".", regex=False, na=False)]
    cross = keep.groupby(["Global.label", "score_group"]).size().rename("source_rows")
    cross.to_csv(OUT / "S6_GLS_counts.tsv", sep="\t")
    return collected, {"matched_rows": len(data), "matched_unique_accessions": int(data["uniprot"].nunique()),
                       "plotted_rows": len(keep), "plotted_unique_accessions": int(keep["uniprot"].nunique()),
                       "labels": int(keep["Global.label"].nunique()),
                       "counts_by_archived_bin_label": keep["score_group"].value_counts().to_dict(),
                       "common_rows": int(data["Global.label"].eq("common").sum()),
                       "multi_label_rows": int(data["Global.label"].str.contains(".", regex=False, na=False).sum())}


def sample_checks(source):
    checkpoint = source / CHECKPOINT
    key = ["split", "sid1"]
    z = pd.read_csv(checkpoint / "00_inputs/z_age_gap.csv", dtype={"sid1": str})
    samples = pd.read_csv(checkpoint / "00_inputs/section4_clinical_agegap.csv",
                          dtype={"Id": str, "sid1": str},
                          usecols=[*key, "Id", "Age", "collectiondate", "section4_role", "cohort_for_extreme"])
    # The stored extreme status is restricted to the thirteen organ-specific z scores.
    status = pd.read_csv(checkpoint / "01_age_gap/tables/sample_extreme_status.csv", dtype={"sid1": str})
    joint = z.merge(status[[*key, "positive_extreme_count", "negative_extreme_count", "extreme_class"]],
                    on=key, validate="one_to_one")
    positive = joint[ORGANS_13].ge(2).sum(axis=1)
    negative = joint[ORGANS_13].le(-2).sum(axis=1)
    assert positive.equals(joint["positive_extreme_count"])
    assert negative.equals(joint["negative_extreme_count"])
    table = pd.crosstab(joint["split"], joint["extreme_class"])
    archived = pd.read_csv(source / TABLES / "figure_s10_extreme_class_counts.csv")
    for row in archived.itertuples():
        assert table.loc[row.split, row.extreme_class] == row.n
    corr = {}
    names = [*ORGANS_13, "organ_nonspecific"]
    for split, frame in joint.groupby("split"):
        matrix = frame[names].corr().to_numpy()
        pairwise = matrix[np.tril_indices(len(names), -1)]
        corr[split] = {"n_pairs": len(pairwise), "mean": float(pairwise.mean()), "median": float(np.median(pairwise))}
    ownership = samples.loc[samples["section4_role"].eq("main_analysis"), [*key, "Id"]].drop_duplicates()
    members = pd.read_csv(OUT / "figure4/group_membership.csv", dtype={"sid1": str})
    mapping = members.merge(ownership, on=key, validate="many_to_one")
    body = mapping.loc[mapping["group_id"].isin(["brain_plus", "liver_plus", "kidney_plus", "heart_plus"])]
    body_counts = body.groupby("group_id").agg(samples=("sid1", "size"), people=("Id", "nunique"))
    main = samples.loc[samples["split"].eq("val") & samples["section4_role"].eq("main_analysis")
                       & samples["cohort_for_extreme"].eq("GNHS")]
    followup = main.groupby("Id")["Age"].agg(visits="size", first="min", last="max")
    dates = main.assign(date=pd.to_datetime(main["collectiondate"], errors="coerce")).groupby("Id")["date"].agg(
        first="min", last="max", complete_dates="count"
    )
    age_delta = followup["last"] - followup["first"]
    date_delta = (dates["last"] - dates["first"]).dt.days / 365.25
    years = date_delta.where(dates["complete_dates"].eq(followup["visits"]), age_delta)
    included = followup["visits"].ge(2) & years.ge(0.25)
    assert included.equals(followup["visits"].ge(2) & age_delta.ge(0.25))
    followup, years, age_delta = followup.loc[included], years.loc[included], age_delta.loc[included]
    return {"figure4_correlation": corr, "figure4d_group_counts": body_counts.to_dict(orient="index"),
            "s10_samples_verified": len(joint), "s10_counts": table.to_dict(orient="index"),
            "s10_boundary_samples_with_abs_z_exactly_2": int(joint[ORGANS_13].abs().eq(2).any(axis=1).sum()),
            "s12_followup": {"people": len(followup), "samples": int(followup["visits"].sum()),
                             "visits": followup["visits"].value_counts().to_dict(),
                             "time_min": float(years.min()), "time_median": float(years.median()),
                             "time_max": float(years.max()), "age_difference_median": float(age_delta.median()),
                             "age_difference_min": float(age_delta.min()), "age_difference_max": float(age_delta.max())}}


def figure5_multiplicity():
    out = {}
    for name in ("continuous_burden", "group_contrast", "group_omnibus"):
        path = OUT / "figure5/tables" / f"section4_2_{name}_results.csv"
        d = pd.read_csv(path)
        delta = np.abs(false_discovery_control(d["p_value"]) - d["q_value"]).max()
        assert delta < 1e-12
        out[name] = {"family_n": len(d), "q_max_difference": float(delta)}
    return out


def s7_importance(source, legacy):
    name = "final_15_age_model_original_pdf_visible_feature_weights_20260904.csv"
    visible = pd.read_csv(source / TABLES / name)
    found = []
    for model, rows in visible.groupby("model_stem"):
        candidates = list((legacy / ("all" if model == "conventional" else model) / "protein_gender").glob(
            "*/feature_importances.csv"
        ))
        if len(candidates) != 1:
            raise ValueError(f"Expected one archived protein-plus-sex model for {model}")
        p = candidates[0]
        rank = pd.read_csv(p).sort_values("mean_increase_mse", ascending=False)
        rows = rows.sort_values("rank_in_original_pdf_descending")
        displayed = rows["feature"].str.split("_").str[0]
        top = rank.head(len(displayed))
        assert displayed.to_list() == top["feature"].to_list()
        delta = np.abs(top["mean_increase_mse"].to_numpy()
                       - rows["weight_mean_increase_mse_recovered_from_pdf"].to_numpy()).max()
        assert delta < 1e-6
        with p.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        found.append({"model": model, "estimator": p.parent.name, "features_in_csv": len(rank),
                      "features_visible": len(displayed), "maximum_displayed_weight_difference": float(delta),
                      "legacy_relative_path": p.relative_to(legacy).as_posix(), "sha256": checksum})
    return found


def s8_legacy_predictions(source, legacy, models):
    checkpoint = source / CHECKPOINT
    age = pd.read_csv(checkpoint / "00_inputs/z_age_gap.csv", usecols=["split", "sid1", "Age"],
                      dtype={"sid1": str})
    results = []
    for model in models:
        folders = {}
        for variant in ("protein", "protein_gender"):
            root = legacy / ("all" if model == "conventional" else model) / variant
            options = [p.parent for p in root.glob("*/predictions_NL_sample_final.csv")]
            if len(options) != 1:
                raise ValueError(f"Expected one archived prediction folder for {model} and {variant}")
            folders[variant] = options[0]
        for split, suffix in (("val", "NL_sample_final"), ("test", "FH_sample_final")):
            expected = age.loc[age["split"].eq(split), ["sid1", "Age"]]
            for variant, folder in folders.items():
                predictions = pd.read_csv(folder / f"predictions_{suffix}.csv", dtype={"sid1": str})
                id_source = "archived sid1"
                if predictions["sid1"].to_list() == list(map(str, range(len(predictions)))):
                    features = pd.read_csv(folder / f"X_pred_{suffix}_imputed.csv")
                    inputs = pd.read_csv(legacy.parent / "data_20260423" / f"{suffix}.csv",
                                         usecols=["sid1", *features.columns], dtype={"sid1": str})
                    medians = json.loads((folder / "medians.json").read_text(encoding="utf-8"))
                    independently_imputed = inputs[features.columns].fillna(medians)
                    np.testing.assert_allclose(features.to_numpy(float), independently_imputed.to_numpy(float),
                                               rtol=1e-12, atol=1e-12, equal_nan=True)
                    predictions["sid1"] = inputs["sid1"]
                    id_source = "row numbers resolved by verified archived imputed features"
                selected = expected.merge(predictions[["sid1", "y_pred"]], on="sid1", validate="one_to_one")
                assert len(selected) == len(expected)
                results.append({"model": model, "split": split, "variant": variant,
                                "estimator": folder.name, "n_samples": len(selected), "id_source": id_source,
                                "pearson_r": float(selected["Age"].corr(selected["y_pred"])),
                                "mae_years": float(selected["Age"].sub(selected["y_pred"]).abs().mean())})
    pd.DataFrame(results).to_csv(OUT / "S8_legacy_branch_diagnostic.tsv", sep="\t", index=False)
    return {"status": "Archive diagnostic for the original single-model branch",
            "model_variant_split_checks": len(results),
            "same_estimator_across_inputs": int(sum(
                group["estimator"].nunique() == 1 for _, group in pd.DataFrame(results).groupby("model")
            ))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    parser.add_argument("--legacy-root", type=Path, default=ROOT.parent.parent / "eval_260428/model_260429")
    args = parser.parse_args()
    s3, s6 = s3_and_s6(args.source_root)
    s7 = s7_importance(args.source_root, args.legacy_root)
    report = {"figure1c": verify_markers(), "s3": s3, "s6": s6, "sample_checks": sample_checks(args.source_root),
              "figure5_burden_adjustment_families": figure5_multiplicity(),
              "s7_archived_importance": s7,
              "s8_legacy_predictions": s8_legacy_predictions(args.source_root, args.legacy_root,
                                                              [r["model"] for r in s7])}
    (OUT / "REMAINING_FIGURES_VERIFICATION.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
