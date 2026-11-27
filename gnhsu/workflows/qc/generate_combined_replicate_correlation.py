
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Stage: Resolve package-local inputs and outputs.
from gnhsu.common.paths import ROOT as PACKAGE_ROOT
PROJECT_DIR = PACKAGE_ROOT / "data" / "replicate_qc"
DATA_DIR = PROJECT_DIR / "workflowStable"
OUTPUT_DIR = PACKAGE_ROOT / "figures" / "workflowStable"
MATRIX_FILE = PROJECT_DIR / "mat_2390pros5077samples_20250926.xlsx"
SAMPLEINFO_FILE = PROJECT_DIR / "sampleinfo_identifyNum.xlsx"

BIOREP_PDF = OUTPUT_DIR / "biorep_correlation.pdf"
TECHREP_PDF = OUTPUT_DIR / "techrep_correlation.pdf"
COR_TABLE = DATA_DIR / "combined_replicate_correlation_values.xlsx"


def prepare_sampleinfo(matrix_columns):
    # Stage: Apply the same sample metadata corrections used in the R workflow
    sampleinfo = pd.read_excel(SAMPLEINFO_FILE)
    sampleinfo.loc[sampleinfo["age"] == 0, "delete"] = "delete"

    b61_rows = sampleinfo["sid2"].isin(["b61_29", "b61_29rep", "b61_31"])
    sampleinfo.loc[b61_rows, "SampleID"] = "F2FH1868"
    sampleinfo.loc[b61_rows, "Id"] = "FH1868"
    sampleinfo.loc[b61_rows, "phase"] = "F2FH"
    sampleinfo.loc[b61_rows, "sex"] = 0
    sampleinfo.loc[b61_rows, "age"] = 67

    sampleinfo = sampleinfo[sampleinfo["delete"].isna()].copy()
    sampleinfo = sampleinfo[sampleinfo["sid2"].isin(matrix_columns)].copy()
    return sampleinfo


def get_replicate_pairs(sampleinfo, cohort_name, replicate_type):
    # Stage: Build biological or technical replicate pairs inside one cohort
    cohort = sampleinfo[
        sampleinfo["Id"].astype(str).str.contains(cohort_name, case=False, na=False)
    ].copy()
    pairs = []

    if replicate_type == "biorep":
        group_column = "SampleID"
        grouped = cohort.groupby(group_column, dropna=True)
        for group_id, group_data in grouped:
            group_data = group_data[
                ~group_data["sid2"]
                .astype(str)
                .str.contains("rep", case=False, na=False)
            ]
            sid_list = group_data["sid2"].dropna().astype(str).tolist()
            if len(sid_list) > 1:
                for i in range(len(sid_list)):
                    for j in range(i):
                        pairs.append(
                            (
                                cohort_name.upper(),
                                str(group_id),
                                sid_list[i],
                                sid_list[j],
                            )
                        )

    if replicate_type == "techrep":
        group_column = "sid1"
        grouped = cohort.groupby(group_column, dropna=True)
        for group_id, group_data in grouped:
            sid_list = group_data["sid2"].dropna().astype(str).tolist()
            if len(sid_list) > 1:
                for i in range(len(sid_list)):
                    for j in range(i):
                        pairs.append(
                            (
                                cohort_name.upper(),
                                str(group_id),
                                sid_list[i],
                                sid_list[j],
                            )
                        )

    return pairs


def pearson_pair(matrix, sid_a, sid_b):
    # Stage: Match R cor(..., use = "pairwise.complete.obs") for one sample pair
    values_a = matrix[sid_a].to_numpy(dtype=float)
    values_b = matrix[sid_b].to_numpy(dtype=float)
    keep = np.isfinite(values_a) & np.isfinite(values_b)
    if keep.sum() < 2:
        return np.nan
    return float(np.corrcoef(values_a[keep], values_b[keep])[0, 1])


def calculate_correlations(matrix, pairs, replicate_type):
    rows = []
    for cohort, group_id, sid_a, sid_b in pairs:
        rows.append(
            {
                "replicate_type": replicate_type,
                "Cohort": cohort,
                "SampleID": group_id,
                "Var1": sid_a,
                "Var2": sid_b,
                "value": pearson_pair(matrix, sid_a, sid_b),
            }
        )
    return pd.DataFrame(rows)


def draw_violin_pdf(correlation_table, type1, output_pdf):
    values = correlation_table["value"].dropna().to_numpy(float)
    within_axis = values[(values >= 0) & (values <= 1)]
    label = {"biorep": "Biological replicates", "techrep": "Technical replicates"}[
        type1
    ]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.violinplot(within_axis, showextrema=False, positions=[1], widths=0.6)
    ax.boxplot(within_axis, widths=0.10, positions=[1])
    ax.set(ylim=(0, 1), xlim=(0.45, 1.65), xticks=[], ylabel="Pearson r", title=label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.97,
        0.08,
        f"Median = {np.median(values):.5f}",
        transform=ax.transAxes,
        ha="right",
    )
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    # Stage: Read only the matrix columns needed for replicate correlations
    matrix_header = pd.read_excel(MATRIX_FILE, nrows=0).columns.tolist()
    matrix_columns = set(matrix_header[1:])
    sampleinfo = prepare_sampleinfo(matrix_columns)

    biorep_pairs = get_replicate_pairs(
        sampleinfo, "FH", "biorep"
    ) + get_replicate_pairs(sampleinfo, "NL", "biorep")
    techrep_pairs = get_replicate_pairs(
        sampleinfo, "FH", "techrep"
    ) + get_replicate_pairs(sampleinfo, "NL", "techrep")
    needed_sids = sorted(
        {sid for pair in biorep_pairs + techrep_pairs for sid in pair[2:4]}
    )

    matrix = pd.read_excel(MATRIX_FILE, usecols=[matrix_header[0]] + needed_sids)
    matrix = matrix.set_index(matrix_header[0])

    biorep_cor = calculate_correlations(matrix, biorep_pairs, "biorep")
    techrep_cor = calculate_correlations(matrix, techrep_pairs, "techrep")

    with pd.ExcelWriter(COR_TABLE, engine="openpyxl") as writer:
        biorep_cor.to_excel(writer, sheet_name="biorep", index=False)
        techrep_cor.to_excel(writer, sheet_name="techrep", index=False)
        summary = pd.DataFrame(
            [
                [
                    "biorep",
                    len(biorep_cor),
                    biorep_cor["value"].median(),
                    (biorep_cor["value"] < 0.8).sum(),
                ],
                [
                    "techrep",
                    len(techrep_cor),
                    techrep_cor["value"].median(),
                    (techrep_cor["value"] < 0.8).sum(),
                ],
            ],
            columns=["replicate_type", "pair_count", "median_cor", "cor_lt_0.8_count"],
        )
        summary.to_excel(writer, sheet_name="summary", index=False)

    draw_violin_pdf(biorep_cor, "biorep", BIOREP_PDF)
    draw_violin_pdf(techrep_cor, "techrep", TECHREP_PDF)

    print(f"biorep_pairs={len(biorep_cor)} median={biorep_cor['value'].median():.5f}")
    print(
        f"techrep_pairs={len(techrep_cor)} median={techrep_cor['value'].median():.5f}"
    )
    print(f"saved={BIOREP_PDF}")
    print(f"saved={TECHREP_PDF}")
    print(f"saved={COR_TABLE}")


if __name__ == "__main__":
    main()
