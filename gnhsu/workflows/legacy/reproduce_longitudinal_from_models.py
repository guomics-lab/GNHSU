"""Run the longitudinal models using the reconstructed ensemble predictions."""

import importlib
import shutil

from threadpoolctl import threadpool_limits

from gnhsu.workflows.legacy import run_longitudinal_models as longitudinal

from gnhsu.common.paths import ROOT
BRANCH = ROOT / "historical_reconstruction"
OUT = BRANCH / "longitudinal"


def configure_paths(module):
    module.OUTPUT_DIR = OUT
    module.TABLE_DIR = OUT / "tables"
    module.FIGURE_DIR = OUT / "figures"
    module.REPORT_DIR = OUT / "reports"


def main():
    longitudinal.CLINICAL_FILE = BRANCH / "scientific/clinical_canonical.csv"
    configure_paths(longitudinal)
    for path in (
        longitudinal.TABLE_DIR,
        longitudinal.FIGURE_DIR,
        longitudinal.REPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        longitudinal.main()
        for name in [
            "run_lmm_organ_rate_correlation",
            "run_lmm_rate_vs_model_performance",
            "run_lmm_rate_performance_adjustment",
            "run_lmm_performance_adjusted_secondary_outputs",
            "run_lmm_baseline_disease_group_rate_figure",
        ]:
            print(f"Running {name}", flush=True)
            module = importlib.import_module(f"{__package__}.{name}")
            configure_paths(module)
            if name == "run_lmm_rate_vs_model_performance":
                module.PERFORMANCE_FILE = BRANCH / "scientific/performance_wide.csv"
            module.main()
    figures = {
        "Figure6B": "11_lmm_fixed_time_slope_forest_z_performance_adjusted.pdf",
        "Figure6C": "07_lmm_organ_rate_correlation_heatmap_z_pearson.pdf",
        "Figure6D": "02_lmm_factor_interaction_heatmap_z_main.pdf",
        "Figure6E": "13_lmm_baseline_disease_group_organ_z_rate_values.pdf",
    }
    panel_dir = OUT / "panel_candidates"
    panel_dir.mkdir(exist_ok=True)
    for panel, filename in figures.items():
        shutil.copy2(OUT / "figures" / filename, panel_dir / f"{panel}.pdf")


if __name__ == "__main__":
    main()
