"""Export October Figure 4B-D using the verified archived age-gap branch."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from gnhsu.common.paths import ROOT
from gnhsu.datasets.extreme_groups import summarize
from gnhsu.figures.figure4 import plot_correlations, plot_group_means, plot_body_maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    inputs = args.source_root.resolve() / "data/14age_model/manuscript_panel_tables"
    out = ROOT / "manuscript_261010/figure4"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
    source_z = pd.read_csv(
        ROOT / "manuscript_261010/agegap/z_age_gap_recomputed.csv", dtype={"sid1": str}
    )
    validation = source_z[source_z.split.eq("val")]
    reference = pd.read_csv(inputs / "figure4b_main_correlation_val.csv", index_col=0)
    order = reference.index.tolist()
    corr = validation[order].corr()
    np.testing.assert_allclose(corr, reference.loc[order, order], atol=1e-10, rtol=0)
    corr.to_csv(out / "Figure4B_correlation.csv")
    values = corr.to_numpy()[np.tril_indices(len(order), -1)]
    full_reference = pd.read_csv(
        inputs / "figure4b_full_correlation_val.csv", index_col=0
    )
    conventional = (
        validation[[*order, "conventional"]].corr().loc[order, "conventional"]
    )
    np.testing.assert_allclose(
        conventional, full_reference.loc[order, "conventional"], atol=1e-10, rtol=0
    )
    conventional.to_csv(out / "Figure4B_conventional_comparison.csv")
    plot_correlations(corr, conventional, values, out / "Figure4B.pdf")

    counts, means, membership = summarize(validation)
    counts.to_csv(out / "group_counts.csv", index=False)
    means.to_csv(out / "group_means.csv", index=False)
    membership.to_csv(out / "group_membership.csv", index=False)
    matrix = means.pivot(index="organ", columns="group_id", values="mean_z_age_gap")
    plot_group_means(matrix, out / "Figure4C.pdf")

    group_counts = counts.set_index("group_id").n_samples
    body_groups = ["brain", "liver", "kidney", "heart"]
    plot_body_maps(matrix, group_counts, body_groups, out / "Figure4D.pdf")
    audit = {
        "validation_samples": len(validation),
        "correlation_median": float(np.median(values)),
        "correlation_pairs": len(values),
        "correlation_max_error": float(
            (corr - reference.loc[order, order]).abs().max().max()
        ),
        "body_group_counts": {
            organ: int(group_counts.loc[f"{organ}_plus"]) for organ in body_groups
        },
    }
    (out / "RUN_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
