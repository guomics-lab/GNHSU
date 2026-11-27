#!/usr/bin/env python3
"""
GNHSU Dual-Cohort Heatmap Generator

Generate heatmaps showing NL and FH cohorts side by side for comparison.
- Heatmap 1: LMM method, 63 age-related proteins
- Heatmap 2: Overlap method, count determined from the supplied workbook

Layout: Dendrogram | NL (5 cols) | FH (5 cols) | Gene names

Date: 2025-12-31
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42  # TrueType font, editable text in PDF

# ============================================================
# Parameters
# ============================================================

DENDRO_WIDTH_RATIO = 0.3
DENDRO_COMPRESS = 3.0

AGE_BINS = [40, 50, 60, 70, 80, 90]
AGE_LABELS = ["40-50", "50-60", "60-70", "70-80", "80-90"]

# ============================================================
# Paths
# ============================================================

from gnhsu.common.paths import ROOT as PACKAGE_ROOT
DATA_DIR = PACKAGE_ROOT / "data" / "10age_sex_linear"
OUTPUT_DIR = PACKAGE_ROOT / "figures" / "10age_sex_linear" / "unique_samples"


# ============================================================
# Data Processing
# ============================================================


def prepare_single_cohort_data(df, protein_ids, protein_to_gene):
    """Prepare heatmap data for a single cohort."""
    available = [p for p in protein_ids if p in df.columns]

    df = df.copy()
    df["AgeGroup"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)

    group_counts = df["AgeGroup"].value_counts().sort_index()
    group_info = {str(grp): int(cnt) for grp, cnt in group_counts.items()}

    grouped = df.groupby("AgeGroup", observed=False)[available].mean()
    heatmap_data = grouped.T

    # Replace row names with gene names
    heatmap_data.index = [protein_to_gene.get(p, p) for p in heatmap_data.index]

    return heatmap_data, group_info


def prepare_dual_cohort_data(
    df_nl, df_fh, protein_df, protein_col="Unnamed: 0", gene_col="Gene"
):
    """
    Prepare dual-cohort heatmap data.

    Returns:
    - combined_data: DataFrame (genes x 10 age_groups), Z-score normalized
    - nl_info: dict {age_group: sample_count} for NL
    - fh_info: dict {age_group: sample_count} for FH
    """
    protein_ids = protein_df[protein_col].tolist()
    protein_to_gene = dict(zip(protein_df[protein_col], protein_df[gene_col]))

    # Process each cohort
    nl_data, nl_info = prepare_single_cohort_data(df_nl, protein_ids, protein_to_gene)
    fh_data, fh_info = prepare_single_cohort_data(df_fh, protein_ids, protein_to_gene)

    print(f"  NL proteins available: {len(nl_data)}/{len(protein_ids)}")
    print(f"  FH proteins available: {len(fh_data)}/{len(protein_ids)}")

    # Find common genes
    common_genes = nl_data.index.intersection(fh_data.index)
    print(f"  Common proteins: {len(common_genes)}")

    nl_data = nl_data.loc[common_genes]
    fh_data = fh_data.loc[common_genes]

    # Rename columns with cohort prefix
    nl_data.columns = [f"NL_{col}" for col in nl_data.columns]
    fh_data.columns = [f"FH_{col}" for col in fh_data.columns]

    # Combine data
    combined_data = pd.concat([nl_data, fh_data], axis=1)

    # Handle missing values (e.g., FH 40-50 has n=0)
    combined_data = combined_data.fillna(combined_data.mean(axis=1))

    # Z-score normalization (row-wise, across all 10 columns)
    combined_zscore = combined_data.apply(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else x * 0, axis=1
    )

    # Clip to +/- 2
    combined_zscore = combined_zscore.clip(-2, 2)

    # Handle any remaining NaN
    combined_zscore = combined_zscore.fillna(0)

    return combined_zscore, nl_info, fh_info


# ============================================================
# Plotting
# ============================================================


def plot_dual_cohort_heatmap(data, nl_info, fh_info, title, output_prefix):
    """
    Plot dual-cohort heatmap.

    Parameters:
    - data: DataFrame (genes x 10 columns: NL_40-50...NL_80-90, FH_40-50...FH_80-90)
    - nl_info, fh_info: dict {age_group: sample_count}
    - title: Figure title
    - output_prefix: Output filename prefix
    """
    n_genes = len(data)
    n_cols = len(data.columns)  # 10

    # Row clustering
    try:
        row_linkage = linkage(data.values, method="ward", metric="euclidean")
        row_order = leaves_list(row_linkage)
        data_ordered = data.iloc[row_order, :]

        if DENDRO_COMPRESS > 0:
            row_linkage_plot = row_linkage.copy()
            distances = row_linkage_plot[:, 2]
            transformed = np.log1p(distances * DENDRO_COMPRESS)
            max_dist = transformed.max()
            transformed = np.where(
                transformed > max_dist * 0.8,
                max_dist * 0.8 + (transformed - max_dist * 0.8) * 0.3,
                transformed,
            )
            row_linkage_plot[:, 2] = transformed
        else:
            row_linkage_plot = row_linkage

        do_dendrogram = True
    except Exception as e:
        print(f"  Clustering failed: {e}")
        data_ordered = data
        row_linkage_plot = None
        do_dendrogram = False

    # Figure size (wider for dual cohort)
    fig_height = n_genes * 0.3
    fig_width = 14

    fig = plt.figure(figsize=(fig_width, fig_height))

    if do_dendrogram:
        gs = GridSpec(
            1, 2, width_ratios=[DENDRO_WIDTH_RATIO, 1], wspace=0.02, figure=fig
        )
        ax_dendro = fig.add_subplot(gs[0])
        ax_heatmap = fig.add_subplot(gs[1])
    else:
        ax_heatmap = fig.add_subplot(111)
        ax_dendro = None

    # Draw dendrogram
    if do_dendrogram and ax_dendro is not None:
        dendrogram(
            row_linkage_plot,
            orientation="left",
            ax=ax_dendro,
            no_labels=True,
            color_threshold=0,
            above_threshold_color="#333333",
        )
        ax_dendro.set_xticks([])
        ax_dendro.set_yticks([])
        for spine in ax_dendro.spines.values():
            spine.set_visible(False)
        ax_dendro.set_ylim(n_genes * 10, 0)

    # Draw heatmap (pcolormesh for vector graphics)
    x_edges = np.arange(n_cols + 1) - 0.5
    y_edges = np.arange(n_genes + 1) - 0.5
    im = ax_heatmap.pcolormesh(
        x_edges,
        y_edges,
        data_ordered.values,
        cmap="RdBu_r",
        vmin=-2,
        vmax=2,
        edgecolors="none",
        linewidth=0,
    )
    ax_heatmap.set_xlim(-0.5, n_cols - 0.5)
    ax_heatmap.set_ylim(n_genes - 0.5, -0.5)

    # Separator line between NL and FH
    ax_heatmap.axvline(x=4.5, color="white", linewidth=2)

    # X-axis labels: "40-50\n(n=29)" format
    col_labels = []
    for i, age in enumerate(AGE_LABELS):
        nl_n = nl_info.get(age, 0)
        fh_n = fh_info.get(age, 0)
        col_labels.append(f"{age}\n(n={nl_n})")
    for i, age in enumerate(AGE_LABELS):
        fh_n = fh_info.get(age, 0)
        col_labels.append(f"{age}\n(n={fh_n})")

    ax_heatmap.set_xticks(range(n_cols))
    ax_heatmap.set_xticklabels(col_labels, fontsize=9)
    ax_heatmap.tick_params(
        axis="x", bottom=False, top=True, labelbottom=False, labeltop=True
    )

    # Cohort labels above the heatmap
    ax_heatmap.text(
        2,
        -2.5,
        f"NL (n={sum(nl_info.values())})",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )
    ax_heatmap.text(
        7,
        -2.5,
        f"FH (n={sum(fh_info.values())})",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

    # Y-axis labels (right side)
    ax_heatmap.set_yticks(range(n_genes))
    ax_heatmap.yaxis.tick_right()
    ax_heatmap.set_yticklabels(data_ordered.index, fontsize=8)
    ax_heatmap.tick_params(
        axis="y", left=False, right=True, labelleft=False, labelright=True
    )

    # Colorbar
    cbar = fig.colorbar(im, ax=ax_heatmap, shrink=0.3, aspect=20, pad=0.12)
    cbar.set_label("Z-score", fontsize=10)
    cbar.set_ticks([-2, -1, 0, 1, 2])

    # Title
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save
    for ext in ["pdf", "png"]:
        output_path = OUTPUT_DIR / f"{output_prefix}.{ext}"
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {output_path}")

    data_ordered.to_csv(OUTPUT_DIR / f"{output_prefix}_matrix.csv")
    pd.DataFrame({"NL": nl_info, "FH": fh_info}).to_csv(
        OUTPUT_DIR / f"{output_prefix}_sample_counts.csv"
    )

    plt.close()


# ============================================================
# Main
# ============================================================


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("GNHSU Dual-Cohort Heatmap Generator")
    print("=" * 60)

    # Load data
    print("\n[1] Loading data...")
    nl_file = (
        DATA_DIR
        / "GNHSU_NL_unique_sample_analysis_matrix_withClinicalTraits_20251211.xlsx"
    )
    fh_file = (
        DATA_DIR
        / "GNHSU_FH_unique_sample_analysis_matrix_withClinicalTraits_20251211.xlsx"
    )

    df_nl = pd.read_excel(nl_file)
    df_fh = pd.read_excel(fh_file)
    print(f"  NL samples: {len(df_nl)}")
    print(f"  FH samples: {len(df_fh)}")

    # Heatmap 1: LMM 63 proteins
    print("\n[2] Loading heatmap 1 protein list (LMM 63)...")
    lmm_file = DATA_DIR / "NLzscore_AgePadjust0.05_FH_lmm_Age_coeff.xlsx"
    lmm_df = pd.read_excel(lmm_file)
    proteins_63 = lmm_df[lmm_df["sig"].notna()].copy()
    print(f"  Proteins: {len(proteins_63)}")

    print("\n[3] Loading the overlap protein list...")
    overlap_file = DATA_DIR / "NL_FH_AgePadjust0.05_coeff.xlsx"
    overlap_df = pd.read_excel(overlap_file)
    overlap_proteins = overlap_df[overlap_df["sig"].notna()].copy()
    print(f"  Proteins: {len(overlap_proteins)}")

    # Generate heatmap 1
    print("\n[4] Generating heatmap 1 (LMM 63 proteins)...")
    data_63, nl_info_63, fh_info_63 = prepare_dual_cohort_data(
        df_nl.copy(), df_fh.copy(), proteins_63
    )
    print(f"  Data shape: {data_63.shape}")
    print(f"  NL group sizes: {nl_info_63}")
    print(f"  FH group sizes: {fh_info_63}")
    plot_dual_cohort_heatmap(
        data_63,
        nl_info_63,
        fh_info_63,
        title="Age-related Proteins by Age Group (LMM Method)\n63 Significant Proteins",
        output_prefix="heatmap1_LMM_63proteins_dual",
    )

    # Generate heatmap 2
    print("\n[5] Generating the overlap heatmap...")
    overlap, nl_info, fh_info = prepare_dual_cohort_data(
        df_nl.copy(), df_fh.copy(), overlap_proteins
    )
    print(f"  Data shape: {overlap.shape}")
    plot_dual_cohort_heatmap(
        overlap,
        nl_info,
        fh_info,
        title=f"Age-related proteins by age group (overlap method)\n{len(overlap)} proteins",
        output_prefix=f"heatmap2_overlap_{len(overlap)}proteins_dual",
    )

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
