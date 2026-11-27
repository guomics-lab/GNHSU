"""Replay the serum DE-SWAN fit and the twelve October Figure 3F trajectories."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pymupdf

from gnhsu.evaluation.reproduce_manuscript_deswan import (
    OUT, compare_statistics, scan_table,
)
from gnhsu.common.integrity import sha256
from gnhsu.common.paths import ROOT
from gnhsu.datasets.deswan import as_long, select_participants, serum_input, standardized, workbook
from gnhsu.figures.deswan_trajectories import plot_curves


FIGURE_ORDER = (
    "P08697", "P02748", "P04004", "P36955", "O14791", "P02765",
    "P17936", "P00742", "P14151", "P48740", "P00734", "P00747",
)
ARCHIVE_COLORS = {
    "GNHS serum": (31, 119, 180), "GNHS urine": (255, 127, 14),
    "SomaScan plasma": (44, 160, 44),
}


def archived_geometry(z, gene):
    name = next(p for p in z.namelist() if p.endswith(f"/{gene}.pdf"))
    with pymupdf.open(stream=z.read(name), filetype="pdf") as doc:
        paths = doc[0].get_drawings()
    for label, rgb in ARCHIVE_COLORS.items():
        fit, ribbon = [
            d for kind, key, size in (("s", "color", 79), ("f", "fill", 160))
            for d in paths if d["type"] == kind and d[key] is not None
            and len(d["items"]) == size
            and np.max(np.abs(np.asarray(d[key]) * 255 - rgb)) < 2
        ]
        yield label, [
            np.asarray([list(p["items"][0][1]), *[list(item[2]) for item in p["items"]]])
            for p in (fit, ribbon)
        ]


def compare_plot_paths(curve, geometry):
    line, ribbon = geometry
    age = curve["age"].to_numpy()
    fit = curve["fitted"].to_numpy()
    slope_x, offset_x = np.polyfit(age, line[:, 0], 1)
    slope_y, offset_y = np.polyfit(fit, line[:, 1], 1)
    x_err = np.abs(age * slope_x + offset_x - line[:, 0]).max()
    y_err = np.abs(fit * slope_y + offset_y - line[:, 1]).max()
    high = np.asarray([min(ribbon[np.abs(ribbon[:, 0] - x) < 0.02, 1]) for x in line[:, 0]])
    low = np.asarray([max(ribbon[np.abs(ribbon[:, 0] - x) < 0.02, 1]) for x in line[:, 0]])
    ci_err = max(np.abs(curve["upper"] * slope_y + offset_y - high).max(),
                 np.abs(curve["lower"] * slope_y + offset_y - low).max())
    return float(max(x_err, y_err)), float(ci_err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    inputs = args.archive / "inputs"
    results = args.archive / "results"
    serum, provenance = serum_input(inputs)
    serum_protein = serum.iloc[:, :438].copy()
    serum_protein.columns = serum_protein.columns.str.split("_", n=1).str[0]
    if not serum_protein.columns.is_unique:
        raise ValueError("Serum protein accessions must be unique")
    age = np.ceil(serum["age"].to_numpy()).astype(int)
    aligned = scan_table(standardized(serum_protein.to_numpy()), age, range(age.min(), age.max() + 1),
                         serum_protein.columns, 10, serum["sex"].to_numpy())
    serum_archive = results / "GNHSdiscover_zscore_DESWAN_slide1_10buckets_20260108.xlsx"
    comparison = compare_statistics(aligned, workbook(serum_archive))
    aligned.to_csv(args.output / "gnhs_serum_deswan_statistics.tsv.gz", sep="\t",
                   compression={"method": "gzip", "mtime": 0})
    urine = select_participants(workbook(args.source_root / "data" / "ratio_based_zzz" /
        "GNHSU_NL_unique_sample_analysis_matirx_20251112.xlsx"), "NL")
    plasma_input = inputs / "2020_41591_2019_673_MOESM3_ESM_st16.xlsx"
    plasma = pd.read_excel(plasma_input, engine="calamine")
    genes = pd.read_csv(OUT / "submitted_figure3e_reference.tsv", sep="\t", index_col="accession")["gene"]
    needed = list(FIGURE_ORDER)
    detail = pd.concat([
        as_long("GNHS serum", serum_protein[needed], serum["age"], needed),
        as_long("GNHS urine", urine[needed], urine["Age"], needed),
        as_long("SomaScan plasma", plasma[genes.loc[needed].to_list()], plasma["Age"], needed),
    ], ignore_index=True)
    with tempfile.TemporaryDirectory(prefix="deswan_", dir=args.archive) as folder:
        matrix_file = Path(folder) / "input.csv"
        result_file = Path(folder) / "curves.csv"
        detail.to_csv(matrix_file, index=False)
        r_env = dict(os.environ, LC_ALL="C")
        version = subprocess.check_output(
            [args.rscript, "--version"], text=True, stderr=subprocess.STDOUT, env=r_env
        )
        subprocess.run([args.rscript, "--vanilla", str(ROOT / "gnhsu/evaluation/deswan_loess.R"),
                        str(matrix_file), str(result_file)], check=True, env=r_env)
        curves = pd.read_csv(result_file)
    archived_pdf_zip = results / "3datasets_compare_proteins_20260108.zip"
    checks = []
    with ZipFile(archived_pdf_zip) as z:
        for accession in FIGURE_ORDER:
            for cohort, geometry in archived_geometry(z, genes.loc[accession]):
                subset = curves.loc[curves["accession"].eq(accession) & curves["cohort"].eq(cohort)]
                line, ribbon = compare_plot_paths(subset, geometry)
                checks.append({"accession": accession, "cohort": cohort, "max_line_error_pt": line,
                               "max_ribbon_error_pt": ribbon})
    check = pd.DataFrame(checks)
    check.to_csv(args.output / "figure3f_archived_path_comparison.tsv", index=False, sep="\t")
    if check[["max_line_error_pt", "max_ribbon_error_pt"]].to_numpy().max() > 0.015:
        raise ValueError("Figure 3F path differs from the archived PDF beyond its recorded precision")
    curves.to_csv(args.output / "figure3f_loess_curves.tsv", sep="\t", index=False)
    plot_curves(curves, genes, args.output, FIGURE_ORDER)
    report = {
        "serum_input": provenance, "serum_deswan_comparison": comparison,
        "plasma_input_sha256": sha256(plasma_input), "plasma_participants": len(plasma),
        "archived_plot_zip_sha256": sha256(archived_pdf_zip), "r_version": version.strip(),
        "panels": len(FIGURE_ORDER), "curve_and_interval_checks": len(check),
        "curve_vertices_per_cohort": 80,
        "maximum_line_error_pt": float(check["max_line_error_pt"].max()),
        "maximum_ribbon_error_pt": float(check["max_ribbon_error_pt"].max()),
    }
    (args.output / "FIGURE3F_REPLAY.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

