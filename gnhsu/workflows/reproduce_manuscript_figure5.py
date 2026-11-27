# -*- coding: utf-8 -*-
"""Rebuild Figure 5 without excluding CKD-positive participants.

CKD is not analyzed as an endpoint, but CKD-positive individuals remain in the
validation/GNHS/main_analysis cohort. The script uses the split-wise
disease-free reference LOWESS z age-gap data and writes corrected Figure 5
tables plus manuscript-facing PDFs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd


def numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


from gnhsu.common.paths import ROOT
from gnhsu.evaluation.disease_association import DISEASES, MAIN_15_MODELS, analyze
from gnhsu.figures.figure5 import plot_panels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source = args.source_root.resolve() / "data/14age_model"
    checkpoint = source / "AGE_GAP_FINAL_SPLIT_DFREF_20260820"
    INPUT_TABLE = checkpoint / "00_inputs/section4_clinical_agegap.csv"
    STATUS_TABLE = checkpoint / "01_age_gap/tables/sample_extreme_status.csv"
    output = ROOT / "manuscript_261010/figure5"
    PANEL_TABLE_DIR = output / "tables"
    FIG5_DIR = output / "figures"
    section4 = pd.read_csv(INPUT_TABLE, low_memory=False)
    needed_numeric = [
        "Age",
        "Gender",
        "CKD",
        *DISEASES,
        *[f"z_{m}" for m in MAIN_15_MODELS],
    ]
    section4 = numeric(section4, needed_numeric)
    main = section4[
        section4["split"].eq("val")
        & section4["cohort_for_extreme"].eq("GNHS")
        & section4["section4_role"].eq("main_analysis")
    ].copy()
    main["Id"] = main["Id"].astype(str)

    status = pd.read_csv(STATUS_TABLE, low_memory=False)
    status = numeric(status, ["positive_extreme_count", "negative_extreme_count"])

    disease_results, design, continuous, contrasts, omnibus = analyze(main, status)

    # Stage 5. Save corrected tables in the figure package.
    for out_dir in [PANEL_TABLE_DIR]:
        save_csv(disease_results, out_dir / "section4_1_disease_agegap_results.csv")
        save_csv(design, out_dir / "section4_2_directional_burden_design.csv")
        save_csv(continuous, out_dir / "section4_2_continuous_burden_results.csv")
        save_csv(contrasts, out_dir / "section4_2_group_contrast_results.csv")
        save_csv(omnibus, out_dir / "section4_2_group_omnibus_results.csv")

    plot_panels(disease_results, continuous, contrasts, omnibus, FIG5_DIR)

    comparisons = [
        (
            "section4_1_disease_agegap_results.csv",
            ["disease", "model"],
            ["beta_z", "p_value", "q_value"],
        ),
        (
            "section4_2_continuous_burden_results.csv",
            ["disease", "term"],
            ["OR", "ci_low", "ci_high", "p_value", "q_value"],
        ),
        (
            "section4_2_group_contrast_results.csv",
            ["disease", "group"],
            ["OR", "ci_low", "ci_high", "p_value", "q_value"],
        ),
        (
            "section4_2_group_omnibus_results.csv",
            ["disease"],
            ["wald_chi2", "p_value", "q_value"],
        ),
    ]
    checks = []
    for name, keys, cols in comparisons:
        old = (
            pd.read_csv(source / "manuscript_panel_tables" / name)
            .set_index(keys, verify_integrity=True)
            .sort_index()
        )
        new = (
            pd.read_csv(PANEL_TABLE_DIR / name)
            .set_index(keys, verify_integrity=True)
            .sort_index()
        )
        if not old.index.equals(new.index):
            raise ValueError(f"Comparison rows differ for {name}")
        diffs = (old[cols] - new[cols]).abs()
        np.testing.assert_allclose(new[cols], old[cols], atol=1e-10, rtol=0)
        checks.append(
            {
                "file": name,
                "rows": len(old),
                "max_absolute_difference": float(diffs.max().max()),
            }
        )
    t2d = contrasts.loc[
        contrasts.disease.eq("t2d") & contrasts.group.eq("Accelerated_multiorgan")
    ].iloc[0]
    summary = {
        "manuscript_version": "261010",
        "analysis_checkpoint": "split-wise disease-free LOWESS",
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [INPUT_TABLE, STATUS_TABLE]
        },
        "checks": checks,
        "Figure5F_t2d_multiorgan": {
            name: float(t2d[name])
            for name in ["OR", "ci_low", "ci_high", "p_value", "q_value"]
        },
        "Figure5BCD_fdr_family": "within each disease",
        "Figure5F_omnibus": "cluster-robust Wald",
        "used_reconstructed_three_source_predictions": False,
    }
    (output / "RUN_AUDIT.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
