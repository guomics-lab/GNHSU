"""Verify multiplicity and sample-level tests for the October manuscript audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal, mannwhitneyu

from gnhsu.evaluation.archived_longitudinal import ORGANS_13


from gnhsu.common.paths import ROOT
CLINICAL = Path("data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820/00_inputs/section4_clinical_agegap.csv")
TABLES = Path("data/14age_model/manuscript_panel_tables")
RATES = Path("figures/14age_model/Figure6_split_dfref/ckd_retained_rate_20260901")
# Stars transcribed from the October 10 Figure 6D PDF, page 6.
STARS = {("adrenalgland", "t2d"), ("artery", "Glu"), ("kidney", "HDL"),
         ("kidney", "BMI"), ("liver", "hyp"), ("pancreas", "TG"), ("stomach", "Glu")}


def figure5(tables):
    data = pd.read_csv(tables / "section4_1_disease_agegap_results.csv")
    q_within = data.groupby("disease")["p_value"].transform(false_discovery_control)
    q_pooled = false_discovery_control(data["p_value"])
    assert np.allclose(q_within, data["q_value"], rtol=0, atol=1e-12)
    return {
        "family_sizes": data.groupby("disease").size().to_dict(),
        "within_disease_max_abs_difference": float(np.abs(q_within - data["q_value"]).max()),
        "pooled_max_abs_difference": float(np.abs(q_pooled - data["q_value"]).max()),
        "within_disease_significant_counts": data.assign(significant=q_within.lt(0.05)).groupby(
            "disease"
        )["significant"].sum().to_dict(),
    }


def figure6(tables, rates):
    fixed = pd.read_csv(rates / "03_age_gap_rate/tables/rate_performance_adjusted.csv")
    raw = pd.read_csv(rates / "04_rate_disease/tables/lmm_baseline_factor_time_interactions_z.csv")
    display = pd.read_csv(tables / "figure6d_healthy_loess_baseline_factor_rate_interactions_13organs_no_multi_organ.csv")
    keys = ["model", "baseline_factor"]
    shown = display.set_index(keys).sort_index()
    selected = raw.set_index(keys).loc[shown.index]
    pd.testing.assert_frame_equal(shown[["p_value", "q_value"]], selected[["p_value", "q_value"]])
    q = false_discovery_control(raw["p_value"])
    assert np.allclose(q, raw["q_value"], rtol=0, atol=1e-12)
    stars = set(shown.index[shown["q_value"].lt(0.05)])
    assert stars == STARS
    within_organ = shown.groupby(level="model")["p_value"].transform(false_discovery_control)
    fixed_replay_path = ROOT / "manuscript_261010/figure6/RUN_AUDIT.json"
    adjusted_replay_path = ROOT / "manuscript_261010/figure6E_adjusted/RUN_AUDIT.json"
    return {
        "figure6b_archived_visible_methods": fixed["method"].value_counts().to_dict(),
        "figure6b_fixed_order": fixed.sort_values("fixed_time_beta", ascending=False)["model"].to_list(),
        "figure6b_residual_order": fixed.sort_values("performance_adjusted_rate_residual", ascending=False)["model"].to_list(),
        "figure6b_immune_fixed_and_residual": fixed.set_index("model").loc[
            "immune", ["fixed_time_beta", "performance_adjusted_rate_residual"]
        ].to_dict(),
        "figure6d_archived_family_size": len(raw),
        "figure6d_archived_displayed_cells": len(shown),
        "figure6d_archived_all_methods": raw["method"].value_counts().to_dict(),
        "figure6d_archived_displayed_methods": selected["method"].value_counts().to_dict(),
        "figure6d_pooled_bh_max_abs_difference": float(np.abs(q - raw["q_value"]).max()),
        "figure6d_archived_pooled_star_cells": sorted(stars),
        "figure6d_extra_stars_from_within_organ_bh": sorted(set(shown.index[within_organ.lt(0.05)]) - stars),
        "figure6bcd_replay": json.loads(fixed_replay_path.read_text(encoding="utf-8")),
        "figure6e_replay": json.loads(adjusted_replay_path.read_text(encoding="utf-8")),
    }


def supplement11(source, tables):
    stem = "figure_s11_clinical_marker_complete"
    plotted = pd.read_csv(tables / f"{stem}_plot_data_20260902.csv", dtype={"sid1": str, "Id": str})
    stats = pd.read_csv(tables / f"{stem}_stats_20260902.csv").set_index("panel")
    z_columns = [f"z_{model}" for model in ["organ_nonspecific", *ORGANS_13]]
    columns = ["sid1", "Id", "split", "cohort_for_extreme", "section4_role", *z_columns, *stats.marker.unique()]
    clinical = pd.read_csv(source / CLINICAL, usecols=columns, dtype={"sid1": str, "Id": str})
    eligible = clinical.loc[
        clinical["split"].eq("val") & clinical["cohort_for_extreme"].eq("GNHS")
        & clinical["section4_role"].eq("main_analysis")
    ].set_index("sid1", verify_integrity=True)
    normal = eligible[z_columns].abs().lt(2).all(axis=1)
    p_columns = ["kruskal_p", "minus_vs_normal_p", "plus_vs_normal_p", "minus_vs_plus_p"]
    report = {}
    for panel, row in stats.iterrows():
        z = eligible[f"z_{row.model}"]
        actual = plotted.loc[plotted["panel"].eq(panel)].set_index("sid1", verify_integrity=True)
        group_values = []
        for label, mask in (("minus", z.le(-2)), ("normal", normal), ("plus", z.ge(2))):
            expected = eligible.loc[mask, ["Id", row.marker]].sort_index()
            stored = actual.loc[actual["extreme_group_key"].eq(label), ["Id", "clinical_value"]].sort_index()
            pd.testing.assert_frame_equal(expected.rename(columns={row.marker: "clinical_value"}), stored,
                                          check_exact=False, rtol=0, atol=1e-12)
            group_values.append(expected[row.marker].dropna())
        p = [float(kruskal(*group_values).pvalue)]
        p.extend(float(mannwhitneyu(group_values[i], group_values[j], alternative="two-sided", method="auto").pvalue)
                 for i, j in ((0, 1), (2, 1), (0, 2)))
        delta = float(np.max(np.abs(p - row[p_columns].to_numpy(float))))
        assert delta < 1e-12
        observed = actual.dropna(subset=["clinical_value"])
        report[panel] = {
            "model": row.model, "marker": row.marker,
            "samples": len(observed), "participants": int(observed["Id"].nunique()),
            "participants_in_multiple_groups": int(observed.groupby("Id")["extreme_group_key"].nunique().gt(1).sum()),
            "p_values": dict(zip(p_columns, p)), "max_absolute_p_difference": delta,
            "medians_minus_normal_plus": [float(g.median()) for g in group_values],
        }
    return {"version": "20260902", "panels": len(report), "plot_rows": len(plotted), "comparisons": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    tables = args.source_root / TABLES
    result = {"figure5": figure5(tables), "figure6": figure6(tables, args.source_root / RATES),
              "supplement11": supplement11(args.source_root, tables)}
    out = ROOT / "manuscript_261010/METHODS_RECHECK_NUMERICAL.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified Figure 5 and 6 multiplicity and {result['supplement11']['panels']} Supplementary Figure 11 panels.")


if __name__ == "__main__":
    main()
