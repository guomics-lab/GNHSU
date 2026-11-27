"""Recompute replicate QC and the cohort heatmaps from bundled workbooks."""

import argparse
import importlib.metadata
import json
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from gnhsu.workflows.qc import generate_combined_replicate_correlation as correlation
from gnhsu.workflows.qc import generate_combined_replicate_cv as cv
from gnhsu.workflows.qc import heatmap_dual_cohort as heatmap


from gnhsu.common.paths import ROOT


def sheet_values(reference, result, sheet, keys):
    old = (
        pd.read_excel(reference, sheet_name=sheet)
        .set_index(keys, verify_integrity=True)
        .sort_index()
    )
    new = (
        pd.read_excel(result, sheet_name=sheet)
        .set_index(keys, verify_integrity=True)
        .sort_index()
    )
    if not old.index.equals(new.index) or not old.columns.equals(new.columns):
        raise ValueError(f"Workbook keys or columns do not match: {sheet}")
    differences = []
    for col in old:
        lhs, rhs = old[col], new[col]
        if pd.api.types.is_numeric_dtype(lhs) and pd.api.types.is_numeric_dtype(rhs):
            np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12, equal_nan=True)
            differences.append(float((lhs - rhs).abs().fillna(0).max()))
        elif not lhs.equals(rhs):
            raise ValueError(f"Workbook metadata differ: {sheet}/{col}")
    return {
        "sheet": sheet,
        "rows": len(old),
        "max_absolute_difference": max(differences, default=0),
    }


def run_replicates(source, out):
    data = source / "data/replicate_qc"
    reference = data / "workflowStable"
    correlation.MATRIX_FILE = cv.MATRIX_FILE = (
        data / "mat_2390pros5077samples_20250926.xlsx"
    )
    correlation.SAMPLEINFO_FILE = data / "sampleinfo_identifyNum.xlsx"
    correlation.COR_TABLE = cv.PAIR_FILE = (
        out / "combined_replicate_correlation_values.xlsx"
    )
    correlation.BIOREP_PDF = out / "biorep_correlation.pdf"
    correlation.TECHREP_PDF = out / "techrep_correlation.pdf"
    cv.CV_WORKBOOK = out / "combined_replicate_cv_values.xlsx"
    cv.BIOREP_PDF = out / "biorep_cv_261007.pdf"
    cv.TECHREP_PDF = out / "techrep_cv_261007.pdf"
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    correlation.main()
    cv.main()
    audit = [
        sheet_values(
            reference / correlation.COR_TABLE.name, correlation.COR_TABLE, sheet, keys
        )
        for sheet, keys in [
            ("biorep", ["Cohort", "SampleID", "Var1", "Var2"]),
            ("techrep", ["Cohort", "SampleID", "Var1", "Var2"]),
            ("summary", ["replicate_type"]),
        ]
    ]
    audit.append(
        sheet_values(
            reference / cv.CV_WORKBOOK.name,
            cv.CV_WORKBOOK,
            "summary",
            ["replicate_type", "Cohort"],
        )
    )
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    parser.add_argument("--section", choices=["replicates", "heatmap"], required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    out = ROOT / "upstream_reproduction" / args.section
    out.mkdir(parents=True, exist_ok=True)
    if args.section == "replicates":
        checks = run_replicates(source, out)
        inputs = [correlation.MATRIX_FILE, correlation.SAMPLEINFO_FILE]
    else:
        heatmap.DATA_DIR = source / "data/10age_sex_linear"
        heatmap.OUTPUT_DIR = out
        heatmap.main()
        inputs = sorted(heatmap.DATA_DIR.glob("*.xlsx"))
        checks = [
            {"table": p.name, "rows": len(pd.read_csv(p))}
            for p in sorted(out.glob("*_matrix.csv"))
        ]
    result = {
        "section": args.section,
        "inputs": {p.relative_to(source).as_posix(): sha(p) for p in inputs},
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "matplotlib",
                "openpyxl",
                "xlsxwriter",
            )
        },
        "checks": checks,
        "outputs": {
            p.name: sha(p)
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "RUN_AUDIT.json"
        },
    }
    (out / "RUN_AUDIT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
