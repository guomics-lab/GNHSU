from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xlsxwriter


# Stage 1: Resolve package-local inputs and outputs.
from gnhsu.common.paths import ROOT as PACKAGE_ROOT
PROJECT_DIR = PACKAGE_ROOT / "data" / "replicate_qc"
DATA_DIR = PROJECT_DIR / "workflowStable"
OUTPUT_DIR = PACKAGE_ROOT / "figures" / "workflowStable"
MATRIX_FILE = PROJECT_DIR / "mat_2390pros5077samples_20250926.xlsx"
PAIR_FILE = DATA_DIR / "combined_replicate_correlation_values.xlsx"

CV_WORKBOOK = DATA_DIR / "combined_replicate_cv_values.xlsx"
BIOREP_PDF = OUTPUT_DIR / "biorep_cv_261007.pdf"
TECHREP_PDF = OUTPUT_DIR / "techrep_cv_261007.pdf"

EXPECTED_PAIR_COUNTS = {"biorep": 286, "techrep": 350}
EXPECTED_COHORT_COUNTS = {
    "biorep": {"FH": 25, "NL": 261},
    "techrep": {"FH": 42, "NL": 308},
}

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "Arial"


def load_pair_tables() -> dict[str, pd.DataFrame]:
    # Stage 2: Reuse the exact FH and NL replicate pairs from the correlation analysis.
    pair_tables = {
        replicate_type: pd.read_excel(PAIR_FILE, sheet_name=replicate_type)
        for replicate_type in ("biorep", "techrep")
    }

    required_columns = {"Cohort", "SampleID", "Var1", "Var2"}
    for replicate_type, table in pair_tables.items():
        missing_columns = required_columns.difference(table.columns)
        if missing_columns:
            raise ValueError(
                f"{replicate_type} pair table is missing columns: {sorted(missing_columns)}"
            )

        table["Cohort"] = table["Cohort"].astype(str).str.upper()
        table["Var1"] = table["Var1"].astype(str)
        table["Var2"] = table["Var2"].astype(str)

        if len(table) != EXPECTED_PAIR_COUNTS[replicate_type]:
            raise ValueError(
                f"Unexpected {replicate_type} pair count: {len(table)}; "
                f"expected {EXPECTED_PAIR_COUNTS[replicate_type]}"
            )

        observed_cohorts = table["Cohort"].value_counts().to_dict()
        if observed_cohorts != EXPECTED_COHORT_COUNTS[replicate_type]:
            raise ValueError(
                f"Unexpected {replicate_type} cohort counts: {observed_cohorts}; "
                f"expected {EXPECTED_COHORT_COUNTS[replicate_type]}"
            )

    return pair_tables


def load_required_abundance_columns(
    pair_tables: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    # Stage 3: Read raw, untransformed abundance columns for the selected replicate samples.
    matrix_header = pd.read_excel(MATRIX_FILE, nrows=0).columns.tolist()
    protein_column = matrix_header[0]
    available_samples = set(matrix_header[1:])

    required_samples = sorted(
        {
            sample_id
            for table in pair_tables.values()
            for sample_id in pd.concat([table["Var1"], table["Var2"]]).astype(str)
        }
    )
    missing_samples = sorted(set(required_samples).difference(available_samples))
    if missing_samples:
        raise ValueError(
            f"Replicate samples missing from abundance matrix: {missing_samples}"
        )

    matrix = pd.read_excel(MATRIX_FILE, usecols=[protein_column, *required_samples])
    matrix = matrix.set_index(protein_column)
    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    return matrix


def calculate_pair_cv(
    matrix: pd.DataFrame,
    pair_table: pd.DataFrame,
) -> tuple[list[dict], list[np.ndarray], list[dict]]:
    # Stage 4: Calculate per-protein CV using R-compatible sample SD divided by mean.
    pair_outputs = []
    cv_arrays = []
    pair_qc_rows = []
    protein_ids = matrix.index.astype(str).to_numpy()

    for pair in pair_table.itertuples(index=False):
        abundance_a = matrix[pair.Var1].to_numpy(dtype=float)
        abundance_b = matrix[pair.Var2].to_numpy(dtype=float)
        both_finite = np.isfinite(abundance_a) & np.isfinite(abundance_b)

        pair_mean = np.full(len(matrix), np.nan, dtype=float)
        pair_sd = np.full(len(matrix), np.nan, dtype=float)
        pair_cv = np.full(len(matrix), np.nan, dtype=float)

        pair_mean[both_finite] = (
            abundance_a[both_finite] + abundance_b[both_finite]
        ) / 2.0
        pair_sd[both_finite] = np.abs(
            abundance_a[both_finite] - abundance_b[both_finite]
        ) / np.sqrt(2.0)

        nonzero_mean = both_finite & (pair_mean != 0)
        pair_cv[nonzero_mean] = pair_sd[nonzero_mean] / pair_mean[nonzero_mean]
        valid_cv = nonzero_mean & np.isfinite(pair_cv)

        valid_indices = np.flatnonzero(valid_cv)
        valid_values = pair_cv[valid_cv]
        cv_arrays.append(valid_values)
        pair_outputs.append(
            {
                "Cohort": str(pair.Cohort),
                "SampleID": str(pair.SampleID),
                "Var1": str(pair.Var1),
                "Var2": str(pair.Var2),
                "protein_ids": protein_ids[valid_indices],
                "cv_values": valid_values,
            }
        )
        pair_qc_rows.append(
            {
                "Cohort": str(pair.Cohort),
                "SampleID": str(pair.SampleID),
                "Var1": str(pair.Var1),
                "Var2": str(pair.Var2),
                "protein_count": int(len(matrix)),
                "valid_cv_count": int(valid_cv.sum()),
                "missing_value_count": int((~both_finite).sum()),
                "zero_mean_count": int((both_finite & (pair_mean == 0)).sum()),
                "nonfinite_result_count": int(
                    (nonzero_mean & ~np.isfinite(pair_cv)).sum()
                ),
            }
        )

    return pair_outputs, cv_arrays, pair_qc_rows


def summarize_cv(
    replicate_type: str,
    pair_table: pd.DataFrame,
    cv_arrays: list[np.ndarray],
    pair_qc_rows: list[dict],
) -> list[dict]:
    # Stage 5: Summarize pooled and cohort-specific CV distributions.
    qc = pd.DataFrame(pair_qc_rows)
    summaries = []

    for cohort in ["Combined", "FH", "NL"]:
        if cohort == "Combined":
            selected_pair_indices = np.arange(len(pair_table))
            selected_qc = qc
        else:
            selected_pair_indices = np.flatnonzero(
                pair_table["Cohort"].to_numpy() == cohort
            )
            selected_qc = qc.loc[qc["Cohort"].eq(cohort)]

        selected_arrays = [cv_arrays[index] for index in selected_pair_indices]
        values = (
            np.concatenate(selected_arrays)
            if selected_arrays
            else np.array([], dtype=float)
        )
        summaries.append(
            {
                "replicate_type": replicate_type,
                "Cohort": cohort,
                "pair_count": int(len(selected_pair_indices)),
                "protein_count": int(selected_qc["protein_count"].max()),
                "possible_cv_count": int(selected_qc["protein_count"].sum()),
                "valid_cv_count": int(selected_qc["valid_cv_count"].sum()),
                "missing_value_count": int(selected_qc["missing_value_count"].sum()),
                "zero_mean_count": int(selected_qc["zero_mean_count"].sum()),
                "nonfinite_result_count": int(
                    selected_qc["nonfinite_result_count"].sum()
                ),
                "median_cv": float(np.median(values)),
                "q1_cv": float(np.quantile(values, 0.25)),
                "q3_cv": float(np.quantile(values, 0.75)),
                "min_cv": float(np.min(values)),
                "max_cv": float(np.max(values)),
            }
        )

    return summaries


def write_cv_workbook(
    result_tables: dict[str, list[dict]],
    summary_rows: list[dict],
) -> None:
    # Stage 6: Stream detailed CV values into a three-sheet workbook.
    workbook = xlsxwriter.Workbook(CV_WORKBOOK, {"constant_memory": True})
    header_format = workbook.add_format(
        {"bold": True, "bg_color": "#D9EAF7", "border": 1}
    )
    decimal_format = workbook.add_format({"num_format": "0.000000"})

    detail_headers = ["Cohort", "SampleID", "Var1", "Var2", "protein_id", "cv"]
    for replicate_type in ("biorep", "techrep"):
        worksheet = workbook.add_worksheet(replicate_type)
        worksheet.write_row(0, 0, detail_headers, header_format)
        worksheet.freeze_panes(1, 0)
        worksheet.set_column("A:A", 10)
        worksheet.set_column("B:E", 18)
        worksheet.set_column("F:F", 14, decimal_format)

        excel_row = 1
        for pair_output in result_tables[replicate_type]:
            metadata = [
                pair_output["Cohort"],
                pair_output["SampleID"],
                pair_output["Var1"],
                pair_output["Var2"],
            ]
            for protein_id, cv_value in zip(
                pair_output["protein_ids"], pair_output["cv_values"]
            ):
                worksheet.write_row(
                    excel_row, 0, [*metadata, str(protein_id), float(cv_value)]
                )
                excel_row += 1

        if excel_row > 1_048_576:
            raise ValueError(
                f"{replicate_type} sheet exceeds the Excel row limit: {excel_row}"
            )
        worksheet.autofilter(0, 0, excel_row - 1, len(detail_headers) - 1)

    summary = pd.DataFrame(summary_rows)
    summary_sheet = workbook.add_worksheet("summary")
    summary_sheet.write_row(0, 0, summary.columns.tolist(), header_format)
    for row_index, row_values in enumerate(
        summary.itertuples(index=False, name=None), start=1
    ):
        summary_sheet.write_row(row_index, 0, list(row_values))
    summary_sheet.freeze_panes(1, 0)
    summary_sheet.autofilter(0, 0, len(summary), len(summary.columns) - 1)
    summary_sheet.set_column(0, len(summary.columns) - 1, 20)

    workbook.close()


def draw_cv_violin(values: np.ndarray, replicate_type: str, output_pdf: Path) -> None:
    # Stage 7: Draw the violin and boxplot using the original workflow's visual grammar.
    median_value = float(np.median(values))
    fig, ax = plt.subplots(figsize=(4, 4))

    violin = ax.violinplot(
        [values],
        positions=[1],
        widths=0.82,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        points=160,
        bw_method="scott",
    )
    for body in violin["bodies"]:
        body.set_facecolor("white")
        body.set_edgecolor("black")
        body.set_linewidth(1.0)
        body.set_alpha(1.0)

    ax.boxplot(
        [values],
        positions=[1],
        widths=0.08,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.0},
        whiskerprops={"color": "black", "linewidth": 1.0},
        capprops={"color": "black", "linewidth": 1.0},
        medianprops={"color": "black", "linewidth": 1.2},
    )

    ax.text(
        1.0,
        median_value,
        f"Median={median_value:.5f}",
        ha="center",
        va="bottom",
        fontsize=15,
    )
    ax.set_title(replicate_type, fontsize=15, pad=8)
    ax.set_xticks([1], ["cv"])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    ax.tick_params(axis="both", colors="black", labelsize=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")
    fig.tight_layout()
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # Stage 8: Run calculation, export, plotting, and internal consistency checks.
    pair_tables = load_pair_tables()
    matrix = load_required_abundance_columns(pair_tables)

    result_tables = {}
    pooled_values = {}
    summary_rows = []

    for replicate_type in ("biorep", "techrep"):
        pair_outputs, cv_arrays, pair_qc_rows = calculate_pair_cv(
            matrix, pair_tables[replicate_type]
        )
        result_tables[replicate_type] = pair_outputs
        pooled_values[replicate_type] = np.concatenate(cv_arrays)
        summary_rows.extend(
            summarize_cv(
                replicate_type, pair_tables[replicate_type], cv_arrays, pair_qc_rows
            )
        )

    write_cv_workbook(result_tables, summary_rows)
    draw_cv_violin(pooled_values["biorep"], "biorep", BIOREP_PDF)
    draw_cv_violin(pooled_values["techrep"], "techrep", TECHREP_PDF)

    summary = pd.DataFrame(summary_rows)
    combined = summary.loc[summary["Cohort"].eq("Combined")]
    for row in combined.itertuples(index=False):
        print(
            f"{row.replicate_type}: pairs={row.pair_count}, valid_cv={row.valid_cv_count}, "
            f"median={row.median_cv:.5f}, q1={row.q1_cv:.5f}, q3={row.q3_cv:.5f}"
        )
    print(f"saved={CV_WORKBOOK}")
    print(f"saved={BIOREP_PDF}")
    print(f"saved={TECHREP_PDF}")


if __name__ == "__main__":
    main()
