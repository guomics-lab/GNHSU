"""Verify the historical protein-only binaries underlying the October figures."""

import argparse
import json
from pathlib import Path

from gnhsu.datasets.model_inputs import SPLIT_NAMES, read_replay_splits
from gnhsu.common.integrity import check_model_inputs

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


CHECKPOINT = "data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820/00_inputs/age_gap_long.csv"


def model_for(folder):
    binaries = sorted(folder.glob("model.*"))
    if len(binaries) != 1:
        raise ValueError("Expected one archived estimator in the registered model folder.")
    binary, = binaries
    if binary.suffix == ".cbm":
        from catboost import CatBoostRegressor

        model = CatBoostRegressor()
        model.load_model(str(binary))
        return model, model.feature_names_
    if binary.suffix == ".pkl":
        model = joblib.load(binary)
        return model, getattr(model, "feature_names_in_", None)
    raise ValueError("Unsupported archival estimator format.")


def check_model(group, folder, inputs, expected):
    model, model_cols = model_for(folder)
    medians = json.loads((folder / "medians.json").read_text(encoding="utf-8"))
    cols = list(medians)
    if model_cols is not None and list(model_cols) != list(map(str, range(len(cols)))):
        if set(model_cols) != set(cols):
            raise ValueError(f"Invalid recorded feature list for {group}.")
        cols = list(model_cols)

    checks = []
    for split, name in SPLIT_NAMES.items():
        data = inputs[split]
        target = expected.loc[expected.split.eq(split)].set_index("sid1", verify_integrity=True)
        if set(data.sid1) != set(target.index):
            raise ValueError(f"Mismatch in the sample identifiers for {group}/{split}.")
        matrix = data[cols].apply(pd.to_numeric, errors="coerce").fillna(medians).fillna(0.0)
        if split != "train":
            archived = pd.read_csv(folder / f"X_pred_{name}_imputed.csv")
            np.testing.assert_allclose(matrix[archived.columns], archived, rtol=1e-12, atol=1e-12)
        prediction = np.asarray(model.predict(matrix), dtype=float).ravel()
        if not np.isfinite(prediction).all():
            raise ValueError(f"Non-finite predictions for {group}/{split}.")
        frozen = target.loc[data.sid1, "predicted_age"].to_numpy(float)
        delta = float(np.abs(prediction - frozen).max())
        checks.append({"group": group, "split": split, "samples": len(frozen),
                       "max_abs_difference_years": delta, "within_1e_5_years": delta <= 1e-5})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_model_inputs()
    reference = pd.read_csv(
        args.source_root / CHECKPOINT, usecols=["split", "sid1", "Organ", "predicted_age"],
        dtype={"sid1": str},
    )
    inputs = read_replay_splits()
    checks = []
    with threadpool_limits(limits=1):
        for group, expected in reference.groupby("Organ"):
            name = "all" if group == "conventional" else group
            folders = list((args.legacy_root / name / "protein").glob("*/predictions_train.csv"))
            if len(folders) != 1:
                raise ValueError(f"Expected one registered model for {group}.")
            group_checks = check_model(group, folders[0].parent, inputs, expected)
            checks.extend(group_checks)
            print(f"{group}: {max(row['max_abs_difference_years'] for row in group_checks):.9g}", flush=True)
    if not checks:
        raise ValueError("The historical source contains no organ results.")
    audit = {
        "checks": checks, "passing": sum(row["within_1e_5_years"] for row in checks),
        "compared_predictions": sum(row["samples"] for row in checks),
        "maximum_difference_years": max(row["max_abs_difference_years"] for row in checks),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Protein-only binary output: {audit['passing']} of {len(checks)} splits agree.", flush=True)
    if audit["passing"] != len(checks):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
