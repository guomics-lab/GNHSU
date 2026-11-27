"""Replay the October Figure 6 longitudinal fits and compare archived results."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from gnhsu.evaluation import archived_longitudinal as archived

from gnhsu.common.paths import ROOT
from gnhsu.evaluation.longitudinal_replay import calculate
from gnhsu.figures.figure6 import (
    plot_correlations, plot_disease_rates, plot_fixed_rates, plot_interactions,
)
OUT = ROOT / "manuscript_261010/figure6"
ORGANS = archived.ORGANS_13
FACTORS = ["t2d", "hyp", "dys", "TG", "TC", "HDL", "Glu", "BMI"]
FACTOR_LABELS = [
    "Type 2 diabetes",
    "Hypertension",
    "Dyslipidemia",
    "TG",
    "TC",
    "HDL-C",
    "Glucose",
    "BMI",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source = args.source_root.resolve()
    figure_dir = OUT / "figures"
    tables = OUT / "tables"
    for directory in [tables, OUT / "figures"]:
        directory.mkdir(parents=True, exist_ok=True)
    archived.DIRS = {"rate_tables": tables, "rate_disease_tables": tables}
    (
        input_path,
        longitudinal,
        individual,
        fixed,
        interactions,
        warnings_found,
    ) = calculate(source)
    chronological = longitudinal.sort_values(["Id", "time_since_baseline_years"])
    baseline = chronological.groupby("Id").first()
    followup = chronological.groupby("Id").time_since_baseline_years.max()
    summary = {
        "inputs": {
            input_path.relative_to(source)
            .as_posix(): hashlib.sha256(input_path.read_bytes())
            .hexdigest()
        },
        "participants": len(baseline),
        "observations": len(longitudinal),
        "followup_median": float(followup.median()),
        "baseline_group_counts": {
            name: int(baseline[f"baseline_{name}"].eq(1).sum())
            for name in ("t2d", "hyp", "dys")
        },
        "warnings": warnings_found,
    }
    ref = source / "data/14age_model/manuscript_panel_tables"
    archive = (
        source
        / "figures/14age_model/Figure6_split_dfref/ckd_retained_rate_20260901/03_age_gap_rate/tables"
    )
    references = [
        (
            fixed,
            pd.read_csv(archive / "lmm_fixed_time_slope_z.csv"),
            ["model"],
            ["fixed_time_beta", "p_value", "q_value"],
            "fixed",
        ),
        (
            interactions[interactions.model.isin(ORGANS)],
            pd.read_csv(
                ref
                / "figure6d_healthy_loess_baseline_factor_rate_interactions_13organs_no_multi_organ.csv"
            ),
            ["model", "baseline_factor"],
            ["interaction_beta", "p_value", "q_value"],
            "interaction",
        ),
    ]
    for new, old, keys, columns, label in references:
        before = old.set_index(keys, verify_integrity=True).sort_index()
        after = new.set_index(keys, verify_integrity=True).sort_index()
        if not before.index.equals(after.index):
            raise ValueError(f"Reference keys differ for {label}")
        summary[f"{label}_max_absolute_differences"] = (
            (after[columns] - before[columns]).abs().max().to_dict()
        )
        summary[f"{label}_fit_methods"] = after.method.value_counts().to_dict()

    rates = individual.pivot(index="Id", columns="model", values="individual_rate")
    corr = rates[ORGANS].corr()
    comparison = pd.read_csv(
        ref / "figure6c_organ_rate_correlation_z_organ_specific_matrix.csv", index_col=0
    ).loc[ORGANS, ORGANS]
    summary["correlation_max_error"] = float(
        np.max(np.abs((corr - comparison).to_numpy()))
    )
    corr.to_csv(tables / "figure6C_correlations.csv")
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})

    labels = [archived.label(organ) for organ in ORGANS]
    plot_fixed_rates(fixed, ORGANS, figure_dir / "Figure6B.pdf")

    pairs = corr.to_numpy()[np.tril_indices(len(ORGANS), -1)]
    plot_correlations(corr, pairs, labels, figure_dir / "Figure6C.pdf")
    summary["rate_correlation_range"] = [float(pairs.min()), float(pairs.max())]
    summary["rate_correlation_mean"] = float(pairs.mean())

    organ_interactions = interactions[interactions.model.isin(ORGANS)].copy()
    organ_interactions["q_within_organ"] = organ_interactions.groupby(
        "model"
    ).p_value.transform(lambda p: multipletests(p.fillna(1), method="fdr_bh")[1])
    organ_interactions.to_csv(
        tables / "figure6D_interactions_two_q_families.csv", index=False
    )
    matrix = organ_interactions.pivot(
        index="model", columns="baseline_factor", values="interaction_beta"
    ).loc[ORGANS, FACTORS]
    q = organ_interactions.pivot(
        index="model", columns="baseline_factor", values="q_value"
    ).loc[ORGANS, FACTORS]
    plot_interactions(matrix, q, labels, FACTOR_LABELS, figure_dir / "Figure6D.pdf")

    archived_e = pd.read_csv(
        ref / "figure6e_original_style_split_dfref_organ_values.csv"
    )
    records = []
    for row in archived_e.itertuples(index=False):
        values = rates.loc[
            baseline.index[baseline[f"baseline_{row.baseline_group}"].eq(1)],
            row.outcome_model,
        ]
        records.append(
            {
                "disease": row.baseline_group,
                "organ": row.outcome_model,
                "n": len(values),
                "mean": values.mean(),
                "se": values.std(ddof=1) / np.sqrt(len(values)),
                "archived_mean": row.raw_lmm_z_rate_mean,
            }
        )
    clinical = pd.DataFrame(records)
    clinical["ci_low"] = clinical["mean"] - 1.96 * clinical.se
    clinical["ci_high"] = clinical["mean"] + 1.96 * clinical.se
    summary["figure6E_unadjusted_mean_max_error"] = float(
        (clinical["mean"] - clinical.archived_mean).abs().max()
    )
    clinical.to_csv(tables / "figure6E_disease_means.csv", index=False)
    plot_disease_rates(clinical, FACTOR_LABELS, figure_dir / "Figure6E.pdf")
    (OUT / "RUN_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "warnings"}, indent=2))


if __name__ == "__main__":
    main()
