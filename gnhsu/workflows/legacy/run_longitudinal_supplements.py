"""Reproduce individual LMM rates, correlations and performance adjustment."""
import importlib


def main():
    for name in [
        "run_lmm_organ_rate_correlation",
        "run_lmm_rate_vs_model_performance",
        "run_lmm_rate_performance_adjustment",
        "run_lmm_performance_adjusted_secondary_outputs",
        "run_lmm_baseline_disease_group_rate_figure",
    ]:
        print("Running " + name, flush=True)
        importlib.import_module(f"{__package__}.{name}").main()


if __name__ == "__main__":
    main()
