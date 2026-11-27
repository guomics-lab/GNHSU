"""Verify the archived prediction and LOWESS lineage used in the October manuscript."""

import argparse
import json
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha

import numpy as np
import pandas as pd

from gnhsu.datasets import archived_agegap as calibration

from gnhsu.common.paths import ROOT
OUT = ROOT / "manuscript_261010/agegap"


def metrics(frame):
    return float(frame[["Age", "predicted_age"]].corr().iloc[0, 1]), float(
        (frame.Age - frame.predicted_age).abs().mean()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source = (
        args.source_root.resolve()
        / "data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820/00_inputs"
    )
    inputs = [
        source / "age_gap_long.csv",
        source / "section4_clinical_agegap.csv",
        source / "z_age_gap.csv",
        ROOT / "data/reference/legacy_plot_predictions.csv",
    ]
    archived_long = pd.read_csv(inputs[0], dtype={"sid1": str})
    clinical = pd.read_csv(inputs[1], dtype={"sid1": str, "Id": str}, low_memory=False)
    archived_z = pd.read_csv(inputs[2], dtype={"sid1": str})
    legacy = pd.read_csv(inputs[3], dtype={"sid1": str})
    legacy = legacy[legacy.group.eq("protein")].copy()
    model_inputs = ROOT / "data/model_inputs"
    for split, filename in [
        ("val", "NL_sample_final.csv"),
        ("test", "FH_sample_final.csv"),
    ]:
        ids = pd.read_csv(
            model_inputs / filename, usecols=["sid1"], dtype={"sid1": str}
        ).sid1
        for _, index in legacy[legacy.split.eq(split)].groupby("Organ").groups.items():
            if legacy.loc[index, "sid1"].str.fullmatch(r"\d+").all():
                if len(index) != len(ids):
                    raise ValueError(f"Cannot restore {split} sample identifiers")
                legacy.loc[index, "sid1"] = ids.to_numpy()
    keys = ["split", "sid1", "Organ"]
    check = archived_long.merge(
        legacy[keys + ["y_pred"]], on=keys, validate="one_to_one"
    )
    if len(check) != len(archived_long):
        raise ValueError(
            "Legacy predictions do not cover every archived prediction key"
        )
    max_legacy = float((check.predicted_age - check.y_pred).abs().max())
    np.testing.assert_allclose(check.predicted_age, check.y_pred, atol=1e-10, rtol=0)

    meta = calibration.META_COLS
    ordered = archived_z[meta]
    pivot = check.pivot(
        index=["split", "sid1"], columns="Organ", values="y_pred"
    ).reset_index()
    predicted = ordered.merge(pivot, on=["split", "sid1"], validate="one_to_one")
    flags, refs = calibration.build_reference_flags(predicted, clinical)
    expected, _ = calibration.build_expected_matrix(predicted, flags)
    raw = calibration.build_age_gap_matrix(predicted, expected)
    z, _ = calibration.build_zscore_matrix(raw, flags)
    cols = calibration.ORGAN_COLS
    np.testing.assert_allclose(
        z[cols], archived_z[cols], atol=1e-10, rtol=0, equal_nan=True
    )
    OUT.mkdir(parents=True, exist_ok=True)
    z.to_csv(OUT / "z_age_gap_recomputed.csv", index=False)

    final = pd.read_csv(
        ROOT / "historical_reconstruction/scientific/performance_verified.csv"
    ).set_index(["organ", "split"])
    rows = []
    for (organ, split), frame in archived_long.groupby(["Organ", "split"]):
        if (organ, split) not in final.index:
            continue
        r, mae = metrics(frame)
        reported = final.loc[(organ, split)]
        rows.append(
            {
                "organ": organ,
                "split": split,
                "legacy_r": r,
                "legacy_MAE": mae,
                "three_source_r": reported.r,
                "three_source_MAE": reported.MAE,
                "r_difference": r - reported.r,
                "MAE_difference": mae - reported.MAE,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "MODEL_BRANCH_COMPARISON.csv", index=False)
    result = {
        "checkpoint_lineage": "legacy plot_260506 protein-only predictions, split-wise disease-free LOWESS and z scoring",
        "inputs_sha256": {p.name: sha(p) for p in inputs},
        "predictions_matched": len(check),
        "maximum_legacy_prediction_difference_years": max_legacy,
        "maximum_z_difference": float((z[cols] - archived_z[cols]).abs().max().max()),
        "reference_samples_by_split": refs.groupby("split").size().to_dict(),
        "samples_and_people_by_split": clinical.groupby("split")
        .agg(samples=("sid1", "size"), people=("Id", "nunique"))
        .to_dict("index"),
        "final_three_source_is_checkpoint_prediction_branch": False,
    }
    (OUT / "RUN_AUDIT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
