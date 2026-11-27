"""Compare refitted optimized-stack predictions with the historical source."""

import argparse
import json
from pathlib import Path

import pandas as pd


from gnhsu.common.paths import ROOT
SPLITS = ("predictions_train.csv", "predictions_NL_sample_final.csv",
          "predictions_FH_sample_final.csv")


def load_scores(path):
    return pd.read_csv(path, dtype={"sid1": str}).set_index("sid1", verify_integrity=True)["y_pred"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for model in sorted((args.output / "models").glob("*/protein_gender/stacked_ensemble")):
        group = model.parents[1].name
        organ = {"all": "conventional", "non_specific": "organ_nonspecific"}.get(group, group)
        expected = (ROOT / "models/three_source_stack" / organ / "protein_gender/sources"
                    / "stats260629_optimized_model/stacked_ensemble")
        for name in SPLITS:
            actual, reference = load_scores(model / name), load_scores(expected / name)
            if set(actual.index) != set(reference.index):
                raise ValueError(f"Different sample identifiers for {group}/{name}.")
            delta = float((actual - reference.reindex(actual.index)).abs().max())
            rows.append({"group": group, "split": name, "n": len(actual),
                         "max_abs_difference_years": delta, "within_1e_5_years": delta <= 1e-5})
    if not rows:
        raise ValueError("No runs were produced by the optimized training script.")
    result = {"checks": rows, "passing": sum(row["within_1e_5_years"] for row in rows)}
    (args.output / "OPTIMIZED_REPLAY.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Optimized training: {result['passing']} of {len(rows)} predictions agree.", flush=True)
    if result["passing"] != len(rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
