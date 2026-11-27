"""Recalculate the two pooled QC correlations and the abundance rank checkpoint."""

import argparse
import json
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from gnhsu.common.paths import ROOT
from gnhsu.figures.workflow_qc import plot_pooled_correlations
OUT = ROOT / "manuscript_261010/figure1"


def correlations(matrix, ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid pooled QC identifiers")
    corr = matrix.loc[:, ids].corr().to_numpy()
    rows, cols = np.tril_indices(len(ids), -1)
    return pd.DataFrame(
        {
            "run_a": np.asarray(ids)[rows],
            "run_b": np.asarray(ids)[cols],
            "pearson_r": corr[rows, cols],
        }
    ).dropna()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source = args.source_root.resolve()
    metadata_path = source / "data/replicate_qc/sampleinfo_identifyNum.xlsx"
    raw_path = source / "data/replicate_qc/mat_2390pros5077samples_20250926.xlsx"
    corrected_path = source / "data/ratio_based_zzz/data_plate_corrected.csv"
    metadata = pd.read_excel(metadata_path)
    is_ms = metadata.filename.astype(str).str.contains("pool", regex=False)
    ms = metadata.loc[is_ms, "sid2"].astype(str).tolist()
    workflow = metadata.loc[~is_ms & metadata.pool.notna(), "sid2"].astype(str).tolist()
    print("Reading the raw abundance workbook.", flush=True)
    raw = pd.read_excel(raw_path, index_col=0)
    corrected_header = pd.read_csv(corrected_path, nrows=0).columns
    corrected_ids = [sid for sid in workflow if sid in corrected_header]
    corrected = pd.read_csv(corrected_path, usecols=corrected_ids)
    workflow = [sid for sid in workflow if sid in raw.columns]
    results = {
        "Workflow QC": correlations(raw, workflow),
        "MS QC": correlations(raw, ms),
    }
    post_correction = correlations(corrected, corrected_ids)
    OUT.mkdir(parents=True, exist_ok=True)
    published = {"Workflow QC": 0.98, "MS QC": 0.99}
    qc = []
    for (label, table), runs in zip(results.items(), (len(workflow), len(ms))):
        values = table.pearson_r.to_numpy()
        median = float(np.median(values))
        qc.append(
            {
                "group": label,
                "runs": runs,
                "pairs": len(table),
                "median": median,
                "figure_median": published[label],
                "matches_at_two_decimals": round(median, 2) == published[label],
            }
        )
        table.to_csv(
            OUT / f"{label.lower().replace(' ', '_')}_correlations.csv", index=False
        )
    plot_pooled_correlations(results, qc, OUT / "Figure1B_checkpoint.pdf")

    with np.errstate(divide="ignore", invalid="ignore"):
        medians = np.nanmedian(np.log10(raw.to_numpy(float)), axis=1)
    if not np.isfinite(medians).all():
        raise ValueError("Unexpected non-finite ranked abundance")
    rank = pd.DataFrame(
        {"protein_accession": raw.index, "median_log10_abundance": medians}
    ).sort_values("median_log10_abundance", ascending=False, kind="stable")
    rank.insert(0, "rank", np.arange(1, len(rank) + 1))
    rank.to_csv(OUT / "Figure1C_rank_checkpoint.csv", index=False)
    output = {
        "inputs": {
            p.relative_to(source).as_posix(): sha(p)
            for p in [metadata_path, raw_path, corrected_path]
        },
        "QC": qc,
        "ranked_proteins": len(rank),
        "marker_annotation_source_available": False,
        "post_correction_workflow_QC_diagnostic": {
            "runs": len(corrected_ids),
            "median": float(post_correction.pearson_r.median()),
        },
        "data_scope": "Pre-correction QC and protein ranks from the raw abundance workbook",
    }
    (OUT / "RUN_AUDIT.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
