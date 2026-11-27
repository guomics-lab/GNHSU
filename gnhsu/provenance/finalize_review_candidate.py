"""Assemble panel provenance, render review sheets and audit the revision."""

from gnhsu.common.integrity import sha256 as sha
import ast, importlib.metadata, json, shutil
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gnhsu.common.paths import ROOT


def main():
    figures = ROOT / "figures/reconstructed_main"
    tables = ROOT / "results/longitudinal/tables"
    source_fig = ROOT / "results/longitudinal/figures"
    mapping = {
        "Figure6B": (
            "11_lmm_fixed_time_slope_forest_z_performance_adjusted.pdf",
            "16_lmm_rate_performance_adjusted_residuals.csv",
            "gnhsu/workflows/legacy/run_lmm_performance_adjusted_secondary_outputs.py",
        ),
        "Figure6C": (
            "07_lmm_organ_rate_correlation_heatmap_z_pearson.pdf",
            "08_lmm_organ_rate_correlation_z_main_pearson.csv",
            "gnhsu/workflows/legacy/run_lmm_organ_rate_correlation.py",
        ),
        "Figure6E": (
            "13_lmm_baseline_disease_group_organ_z_rate_values.pdf",
            "18_lmm_baseline_disease_group_organ_z_rate_values.csv",
            "gnhsu/workflows/legacy/run_lmm_baseline_disease_group_rate_figure.py",
        ),
    }
    for panel, (name, _, _) in mapping.items():
        shutil.copy2(source_fig / name, figures / (panel + ".pdf"))
    d = pd.read_csv(tables / "02_lmm_factor_time_interactions_z_main.csv")
    d = d[(d.metric == "z") & (d.outcome_model != "multiorgan_mean")]
    factors = ["t2d", "hyp", "dys", "TG", "TC", "HDL", "Glu", "BMI"]
    organs = sorted(d.outcome_model.unique())
    m = d.pivot(
        index="outcome_model", columns="baseline_factor", values="time_factor_beta"
    ).reindex(index=organs, columns=factors)
    q = d.pivot(
        index="outcome_model", columns="baseline_factor", values="q_main"
    ).reindex(index=organs, columns=factors)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    lim = float(np.nanmax(abs(m.to_numpy())))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    labels = {
        "adrenalgland": "Adrenal gland",
        "Glu": "Glucose",
        "t2d": "Type 2 diabetes",
        "hyp": "Hypertension",
        "dys": "Dyslipidemia",
    }
    ax.set_yticks(range(len(organs)), [labels.get(x, x.title()) for x in organs])
    ax.set_xticks(
        range(8), [labels.get(x, x) for x in factors], rotation=35, ha="right"
    )
    for i in range(len(organs)):
        for j in range(8):
            if np.isfinite(q.iloc[i, j]) and q.iloc[i, j] < 0.05:
                ax.text(
                    j,
                    i,
                    f"*\nq={q.iloc[i,j]:.2g}",
                    ha="center",
                    va="center",
                    fontsize=6,
                )
    ax.set_title("Figure 6D  Time by baseline-factor interactions")
    fig.colorbar(im, ax=ax, label="Interaction coefficient (z age gap per year)")
    fig.tight_layout()
    for suffix in ["pdf", "svg", "png"]:
        fig.savefig(figures / ("Figure6D." + suffix), bbox_inches="tight", dpi=300)
    plt.close(fig)
    models = json.loads((ROOT / "models/MODEL_REGISTRY.json").read_text())["models"]
    manifest = []
    thumbs = []
    font_rows = []
    for p in sorted(figures.glob("*.pdf")):
        panel = p.stem
        if panel in mapping:
            _, table, script = mapping[panel]
            table_path = tables / table
        elif panel == "Figure6D":
            table_path = tables / "02_lmm_factor_time_interactions_z_main.csv"
            script = "gnhsu/provenance/finalize_review_candidate.py"
        elif panel.startswith("Figure5"):
            script = "gnhsu/workflows/legacy/reproduce_scientific_results.py"
            table_path = (
                ROOT
                / "results/scientific"
                / (
                    "figure5_ABC_disease_results.csv"
                    if panel[-1] in "ABC"
                    else "figure5D_continuous_burden.csv"
                    if panel[-1] == "D"
                    else "figure5E_group_contrasts.csv"
                )
            )
        elif panel.startswith("Figure4B"):
            script = "gnhsu/workflows/legacy/reproduce_scientific_results.py"
            table_path = (
                ROOT
                / "results/scientific"
                / ("figure4B_correlations_" + panel.split("_")[-1] + ".csv")
            )
        else:
            script = "gnhsu/workflows/legacy/reproduce_scientific_results.py"
            table_path = ROOT / "results/scientific/longitudinal_subject_structure.csv"
        doc = pymupdf.open(p)
        for pi, page in enumerate(doc):
            for font in page.get_fonts(full=True):
                xref, ext, kind, name, *_ = font
                font_rows.append(
                    {
                        "path": p.relative_to(ROOT).as_posix(),
                        "page": pi + 1,
                        "font": name,
                        "type": kind,
                        "font_program_present": bool(doc.extract_font(xref)[3])
                        if xref
                        else False,
                    }
                )
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(1.1, 1.1), alpha=False)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        im.thumbnail((780, 520))
        tile = Image.new("RGB", (800, 570), "white")
        tile.paste(im, ((800 - im.width) // 2, 35))
        ImageDraw.Draw(tile).text((10, 8), panel, fill="black")
        thumbs.append(tile)
        manifest.append(
            {
                "panel": panel,
                "figure_path": p.relative_to(ROOT).as_posix(),
                "figure_sha256": sha(p),
                "source_table": table_path.relative_to(ROOT).as_posix(),
                "source_table_sha256": sha(table_path),
                "script": script,
                "script_sha256": sha(ROOT / script),
                "model_registry_sha256": sha(ROOT / "models/MODEL_REGISTRY.json"),
                "prediction_branch": "three_source_stack/protein_gender",
                "review_status": "numeric_reconstruction_candidate; unresolved conventional binary component",
            }
        )
    pd.DataFrame(manifest).to_csv(ROOT / "audit/FIGURE_PROVENANCE.csv", index=False)
    pd.DataFrame(font_rows).to_csv(ROOT / "audit/REVISED_FIGURE_FONTS.csv", index=False)
    preview = ROOT / "audit/visual_review"
    preview.mkdir(exist_ok=True)
    for j in range(0, len(thumbs), 6):
        sheet = Image.new("RGB", (1600, 1710), "#eeeeee")
        for k, tile in enumerate(thumbs[j : j + 6]):
            sheet.paste(tile, (800 * (k % 2), 570 * (k // 2)))
        sheet.save(preview / f"main_panels_{j//6+1}.png")
    code = []
    for p in sorted((ROOT / "gnhsu").rglob("*.py")):
        text = p.read_text(encoding="utf-8-sig")
        ast.parse(text)
        code.append(
            {
                "path": p.relative_to(ROOT).as_posix(),
                "sha256": sha(p),
                "syntax": "pass",
                "Chinese_characters": sum("\u3400" <= c <= "\u9fff" for c in text),
            }
        )
    pd.DataFrame(code).to_csv(ROOT / "audit/DELIVERED_CODE_AUDIT.csv", index=False)
    versions = []
    for name in [
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "xgboost",
        "lightgbm",
        "catboost",
        "statsmodels",
        "scipy",
        "matplotlib",
        "seaborn",
        "pymupdf",
        "Pillow",
    ]:
        versions.append(name + "==" + importlib.metadata.version(name))
    (ROOT / "requirements-reproduction.txt").write_text(
        "\n".join(versions) + "\n", encoding="utf-8"
    )
    table = pd.read_csv(ROOT / "results/model/prediction_audit.csv")
    failed = table[(table.component == "final") & (table.status == "fail")]
    audit = {
        "registered_models": len(models),
        "frozen_prediction_mode": json.loads(
            (ROOT / "results/frozen/REPRODUCTION_AUDIT.json").read_text()
        )["status"],
        "binary_final_comparisons": int((table.component == "final").sum()),
        "binary_failed_final_comparisons": failed[
            ["organ", "split", "max_abs_difference"]
        ].to_dict("records"),
        "reconstructed_main_pdfs": len(manifest),
        "delivered_python_sources": len(code),
        "code_Chinese_characters": sum(r["Chinese_characters"] for r in code),
        "unembedded_font_resources": sum(
            not r["font_program_present"] for r in font_rows
        ),
        "type3_font_resources": sum(r["type"] == "Type3" for r in font_rows),
        "all_original_figures_reproduced": False,
        "status": "REVIEW_CANDIDATE_NOT_SUBMISSION_CLEARED",
        "open_items": [
            "Conventional strict XGBoost component binary is not matched.",
            "Approve pooled-45-test BH wording needed to reproduce the July legend q-values.",
            "Complete Figure 1-3, Figure 4C-D and supplementary-panel reproduction/visual review.",
            "Full journal-specific author instructions and current manuscript remain unavailable.",
        ],
    }
    regenerated = ROOT / "retraining_20261126/binary_model/REPRODUCTION_AUDIT.json"
    if regenerated.exists():
        audit["regenerated_branch_binary_audit"] = json.loads(regenerated.read_text())
        audit["regenerated_branch_training_audit"] = json.loads(
            (ROOT / "retraining_20261126/RETRAINING_AUDIT.json").read_text()
        )
        audit["regenerated_branch_is_historical_recovery"] = False
        audit["regenerated_branch_report"] = "retraining_20261126/README.md"
    reconstruction = ROOT / "historical_reconstruction/RECONSTRUCTION_VERIFICATION.json"
    if reconstruction.exists():
        audit["historical_reconstruction"] = json.loads(reconstruction.read_text())
        audit["preferred_age_model_branch"] = "reconstructed"
        audit["open_items"][0] = "The original Conventional file remains unavailable. Its refit reproduces the historical predictions."
    (ROOT / "audit/REVISION_STATUS.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
