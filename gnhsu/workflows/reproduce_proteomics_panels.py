"""Recompute Figure 2B-D and archive-only Figure 3 diagnostics."""

import argparse
import json
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha
import re
import warnings

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from statsmodels.stats.multitest import multipletests

from gnhsu.common.paths import ROOT
from gnhsu.figures.proteomics_checkpoints import (
    plot_visit_ages,
    plot_cluster_trajectories,
    plot_core_proteins,
    plot_earlier_wave_counts,
    plot_earlier_wave_overlap,
    plot_earlier_wave_proteins,
)
OUT = ROOT / "upstream_reproduction/proteomics_panels"
PHASES = ["F2", "F3", "F4"]
AGE_CENTERS = [72, 85]


def bh(values):
    result = np.full(len(values), np.nan)
    keep = np.isfinite(values)
    if keep.any():
        result[keep] = multipletests(np.asarray(values)[keep], method="fdr_bh")[1]
    return result


def longitudinal_checkpoint(trajectory, anova, reference, protein_list):
    original = pd.read_excel(reference, index_col=0)
    existing = pd.read_excel(anova, index_col=0)
    selected = pd.read_excel(protein_list, index_col=0)
    columns = {"Id", "Gender", "Age", "phase", *existing.index}
    samples = pd.read_excel(trajectory, usecols=lambda name: name in columns)
    baseline = samples.loc[samples.phase.eq("F2"), ["Id", "Gender"]]
    if len(baseline) != 238 or baseline.Id.duplicated().any():
        raise ValueError("The three-visit subset differs from the recorded protocol")
    counts = samples.groupby(["Id", "phase"]).size().unstack(fill_value=0)
    np.testing.assert_array_equal(counts[PHASES], np.ones((238, 3), dtype=int))

    visit_ages = np.ceil(samples.Age)
    age_summary = (
        samples.assign(age_ceiling=visit_ages)
        .groupby("phase")
        .age_ceiling.agg(
            n="size",
            minimum="min",
            q1=lambda x: x.quantile(0.25),
            median="median",
            q3=lambda x: x.quantile(0.75),
            maximum="max",
        )
    )
    age_summary.to_csv(OUT / "Figure2B_age_summary.csv")
    plot_visit_ages(samples, visit_ages, PHASES, OUT)

    abundance = samples[list(existing.index)].apply(pd.to_numeric, errors="raise")
    cluster_means = abundance.groupby(samples.phase).mean().T.reindex(columns=PHASES)
    cluster_means = cluster_means.T.fillna(cluster_means.mean(axis=1)).T
    cluster_z = cluster_means.sub(cluster_means.mean(axis=1), axis=0).div(
        cluster_means.std(axis=1, ddof=1), axis=0
    )
    cluster_z = cluster_z.assign(cluster=existing.protein_cluster)
    cluster_z.to_csv(
        OUT / "Figure2C_archived_membership_trajectories.csv", index_label="accession"
    )
    plot_cluster_trajectories(cluster_z, PHASES, OUT)

    phases = [abundance.loc[samples.phase.eq(phase)].to_numpy() for phase in PHASES]
    with warnings.catch_warnings(record=True) as anova_warnings:
        p = f_oneway(*phases, axis=0, nan_policy="omit").pvalue
    # R drops unused phase levels after omitting missing abundances.
    for col in np.flatnonzero(~np.isfinite(p)):
        observed = [phase[np.isfinite(phase[:, col]), col] for phase in phases]
        observed = [values for values in observed if len(values)]
        if len(observed) >= 2 and sum(map(len, observed)) > len(observed):
            p[col] = f_oneway(*observed).pvalue
    audit = pd.DataFrame(
        {
            "cluster": existing.protein_cluster,
            "p_recomputed": p,
            "p_archived": existing.Pvalue,
            "q_archived": existing.FDR,
        }
    )
    audit["q_recomputed"] = audit.groupby("cluster").p_recomputed.transform(bh)
    audit.to_csv(OUT / "Figure2D_anova_check.csv")
    in_lmm = selected.index[selected.sig.notna()]
    verified = audit.index[audit.q_recomputed.lt(0.05) & audit.index.isin(in_lmm)]
    preserved = audit.index[audit.q_archived.lt(0.05) & audit.index.isin(in_lmm)]

    means = (
        abundance[list(original.index)]
        .groupby(samples.phase)
        .mean()
        .T.reindex(columns=PHASES)
    )
    np.testing.assert_allclose(
        means.to_numpy(),
        original[PHASES].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )
    scaled = means.sub(means.mean(axis=1), axis=0).div(
        means.std(axis=1, ddof=1), axis=0
    )
    scaled.insert(0, "Gene", original.Gene)
    scaled.to_csv(OUT / "Figure2D_heatmap.csv")
    plot_core_proteins(scaled, PHASES, OUT)

    return {
        "three_visit_participants": len(baseline),
        "visits": len(samples),
        "gender_1_by_phase": {
            phase: int(samples.loc[samples.phase.eq(phase), "Gender"].eq(1).sum())
            for phase in PHASES
        },
        "within_participant_gender_conflicts": int(
            samples.groupby("Id").Gender.nunique(dropna=False).gt(1).sum()
        ),
        "baseline_gender_1_percent": float(baseline.Gender.eq(1).mean() * 100),
        "legend_percent": 41.1,
        "anova_p_max_abs_error": float(
            (audit.p_recomputed - audit.p_archived).abs().max()
        ),
        "anova_q_max_abs_error": float(
            (audit.q_recomputed - audit.q_archived).abs().max()
        ),
        "anova_vectorized_warnings": sorted(
            {str(item.message) for item in anova_warnings}
        ),
        "recomputed_anova_selection_matches_26_row_reference": set(verified)
        == set(original.index),
        "archived_anova_selection_matches_26_row_reference": set(preserved)
        == set(original.index),
        "core_protein_means_max_abs_error": float(
            np.max(np.abs(means.to_numpy() - original[PHASES].to_numpy()))
        ),
        "core_proteins": len(scaled),
        "mfuzz_training_replayed": False,
        "archived_cluster_sizes": {
            str(k): int(v)
            for k, v in existing.protein_cluster.value_counts().sort_index().items()
        },
        "LMM_63_direction_counts": {
            "positive_both": int(
                (
                    selected.loc[in_lmm, "NL_coefficients"].gt(0)
                    & selected.loc[in_lmm, "FH_coefficients"].gt(0)
                ).sum()
            ),
            "negative_both": int(
                (
                    selected.loc[in_lmm, "NL_coefficients"].lt(0)
                    & selected.loc[in_lmm, "FH_coefficients"].lt(0)
                ).sum()
            ),
        },
    }


def deswan_checkpoint(statistics, count_reference, gene_labels):
    stats = pd.read_excel(statistics, index_col=0)
    label_data = pd.read_excel(gene_labels)
    labels = {}
    counts = []
    max_q_diff = 0.0
    for col in stats:
        match = re.fullmatch(r"Age(\d+)_padjust", col)
        if match is None:
            continue
        age = int(match[1])
        q = stats[col].to_numpy(float)
        calculated = bh(stats[f"Age{age}_pvalue"].to_numpy(float))
        np.testing.assert_allclose(
            calculated, q, atol=1e-12, rtol=1e-12, equal_nan=True
        )
        max_q_diff = max(max_q_diff, float(np.nanmax(np.abs(calculated - q))))
        counts.append({"Age": age, "Num": int(np.count_nonzero(q < 0.05))})
        if col in label_data:
            mapped = label_data[[col, "Genes"]].dropna()
            labels.update(mapped.itertuples(index=False, name=None))
    counts = pd.DataFrame(counts).sort_values("Age").reset_index(drop=True)
    reference = (
        pd.read_excel(count_reference)[["Age", "Num"]]
        .sort_values("Age")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(counts[["Age", "Num"]], reference, check_dtype=False)
    counts.to_csv(OUT / "Figure3A_age_counts.csv", index=False)
    plot_earlier_wave_counts(counts, AGE_CENTERS, OUT)

    at_72, at_85 = [
        set(stats.index[stats[f"Age{age}_padjust"].lt(0.05)]) for age in AGE_CENTERS
    ]
    overlap = {
        "72 only": len(at_72 - at_85),
        "Both": len(at_72 & at_85),
        "85 only": len(at_85 - at_72),
    }
    pd.DataFrame(
        [
            {"accession": p, "age_72": p in at_72, "age_85": p in at_85}
            for p in sorted(at_72 | at_85)
        ]
    ).to_csv(OUT / "Figure3B_peak_membership.csv", index=False)
    plot_earlier_wave_overlap(overlap, OUT)

    top = {}
    for age in AGE_CENTERS:
        significant = stats.loc[
            stats[f"Age{age}_padjust"].lt(0.05), f"Age{age}_coefficient"
        ]
        top[age] = (
            significant.abs()
            .sort_values(ascending=False, kind="stable")
            .head(10)
            .index.tolist()
        )
    rows = list(dict.fromkeys(top[72] + top[85]))
    plot = pd.DataFrame(index=rows)
    plot["gene"] = [labels.get(p, p) for p in rows]
    for age in AGE_CENTERS:
        plot[f"age_{age}_coefficient"] = stats.loc[rows, f"Age{age}_coefficient"]
        plot[f"age_{age}_q"] = stats.loc[rows, f"Age{age}_padjust"]
        plot[f"age_{age}_top10"] = plot.index.isin(top[age])
    plot.to_csv(OUT / "Figure3C_peak_proteins.csv", index_label="accession")
    plot_earlier_wave_proteins(plot, AGE_CENTERS, OUT)

    return {
        "age_centers_checked": len(counts),
        "BH_recalculation_max_abs_error": max_q_diff,
        "peak_counts": {"72": len(at_72), "85": len(at_85)},
        "overlap": overlap,
        "top_protein_union_count": len(plot),
        "DEswan_regression_replayed": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    parser.add_argument(
        "--section", choices=["all", "longitudinal", "deswan"], default="all"
    )
    args = parser.parse_args()
    source = args.source_root.resolve()
    ratio = source / "figures/ratio_based_zzz"
    visits = ratio / "NL_longitudinal"
    waves = ratio / "DESWAN"
    inputs = [
        visits / "GNHSU_NL_longitudinal_trajectory_analysis_matirx_20251128.xlsx",
        visits / "GNHSU_NL_longitudinal_mfuzzCluster_anovaRes.xlsx",
        visits
        / "GNHSU_NL_longitudinal_mfuzzCluster_anovaRes_cluster_NLlmmAge_heatmap20260522.xlsx",
        source / "data/10age_sex_linear/NLzscore_AgePadjust0.05_FH_lmm_Age_coeff.xlsx",
        waves / "NLzscore_DESWAN_slide1_10buckets.xlsx",
        waves / "NLzscore_DESWAN_slide1_10buckets_padjustNum.xlsx",
        waves / "NLzscore_DESWAN_slide1_10buckets_padjust0.05_Proteins.xlsx",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10})
    for name, files, run in [
        ("longitudinal", inputs[:4], longitudinal_checkpoint),
        ("deswan", inputs[4:], deswan_checkpoint),
    ]:
        if args.section not in ("all", name):
            continue
        result = {"inputs": {p.relative_to(source).as_posix(): sha(p) for p in files}}
        result["checks"] = run(*files)
        (OUT / f"{name}_audit.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result["checks"]), flush=True)


if __name__ == "__main__":
    main()
