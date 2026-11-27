"""Assemble the October Figure 3 panels, source workbook and evaluation report."""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
import pandas as pd

from gnhsu.evaluation.deswan_cross_cohort import WAVES, cross_cohort, supplement_checks
from gnhsu.evaluation.reproduce_manuscript_deswan import OUT
from gnhsu.figures.render_manuscript_deswan import (
    assemble, main_panels, plot_cohort_counts, plot_q_bands, sensitivity_panels,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--archive", type=Path, default=OUT / "archive")
    parser.add_argument("--soma", type=Path, default=OUT / "archive" / "Lehallier_2019_ST1_ST13_ST14.xlsx")
    args = parser.parse_args()
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                        "axes.spines.right": False, "font.family": "DejaVu Sans"})
    out = args.output
    counts = main_panels(out)
    report, percentages, labels, bands = cross_cohort(
        out, args.archive, args.soma, OUT / "submitted_figure3e_reference.tsv"
    )
    plot_cohort_counts(percentages, out)
    plot_q_bands(labels, bands, WAVES, out)
    report["supplementary_checks"] = supplement_checks(out, args.archive, counts)
    tables = {
        "3A age counts": "figure3_window_counts.tsv",
        "3B overlap": "figure3b_peak_membership.tsv",
        "3C top proteins": "figure3c_top_proteins.tsv",
        "3D counts": "figure3d_counts.tsv",
        "3D percentages": "figure3d_percentages.tsv",
        "3E q values": "figure3e_q_values.tsv",
        "3E color bins": "figure3e_q_bands.tsv",
    }
    with pd.ExcelWriter(out / "Figure_3A_to_3E_source_data.xlsx", engine="xlsxwriter") as writer:
        for sheet, file in tables.items():
            pd.read_csv(out / file, sep="\t").to_excel(writer, sheet_name=sheet, index=False)
    if (out / "figure3_permutation_counts.tsv").exists():
        sensitivity_panels(out)
    if (out / "Figure_3F.pdf").exists() and (out / "FIGURE3F_REPLAY.json").exists():
        assemble(out)
    (out / "FIGURE3_CROSS_COHORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
