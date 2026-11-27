"""Refit the selected legacy estimators and audit them against frozen outputs."""

import argparse
import json
from pathlib import Path

from gnhsu.common.paths import ROOT
from gnhsu.datasets.model_inputs import read_replay_splits
from gnhsu.common.integrity import check_model_inputs, sha256 as sha

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits



def legacy_design(entry, frames):
    binary = ROOT / entry["legacy_binary"]
    if sha(binary) != entry["legacy_binary_sha256"]:
        raise ValueError("Legacy model checksum differs from the registry.")
    cols = entry["legacy_features"]
    medians = json.loads(binary.with_name("medians.json").read_text())
    if binary.suffix == ".cbm":
        from catboost import CatBoostRegressor

        saved = CatBoostRegressor()
        saved.load_model(str(binary))
        names = saved.feature_names_
        if names == [str(i) for i in range(len(cols))]:
            names = None
        params = saved.get_params()
        if not params:
            raise ValueError("Saved CatBoost model has no constructor parameters.")
        options = {**params, "task_type": "CPU", "thread_count": 1,
                   "allow_writing_files": False, "verbose": False}
        model = CatBoostRegressor(**options)
    else:
        saved = joblib.load(binary)
        names = getattr(saved, "feature_names_in_", None)
        model = clone(saved)
        settings = model.get_params()
        if "n_jobs" in settings:
            model.set_params(n_jobs=1)
        if settings.get("device") and settings["device"] != "cpu":
            model.set_params(device="cpu")
    if names is not None:
        if set(names) != set(cols):
            raise ValueError("Model feature order cannot be inferred from the registry.")
        cols = list(names)
    matrices = {
        split: frame[cols].apply(pd.to_numeric, errors="coerce").fillna(medians).fillna(0.0)
        for split, frame in frames.items()
    }
    return model, matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--organs", nargs="+")
    args = parser.parse_args()
    check_model_inputs()
    registry = json.loads((ROOT / "models/MODEL_REGISTRY.json").read_text())
    frames = read_replay_splits()
    report = []
    with threadpool_limits(limits=1):
        for entry in registry["models"]:
            organ = entry["organ"]
            if args.organs and organ not in args.organs:
                continue
            try:
                estimator, design = legacy_design(entry, frames)
                frozen = pd.read_csv(
                    ROOT / "models/three_source_stack" / organ / "protein_gender/sources"
                    / "source_predictions/plot260506_predictions.csv",
                    dtype={"sid1": str},
                )
                estimator.fit(design["train"], frames["train"]["Age"].to_numpy())
                for split, frame in frames.items():
                    reference = frozen.loc[frozen.split.eq(split)].set_index("sid1", verify_integrity=True)
                    target = reference.loc[frame.sid1, "y_pred"].to_numpy(float)
                    difference = float(np.max(np.abs(estimator.predict(design[split]) - target)))
                    report.append({"organ": organ, "split": split, "n": len(target),
                                   "max_abs_difference_years": difference,
                                   "within_1e_5_years": difference <= 1e-5})
                print(f"{organ}: {max(row['max_abs_difference_years'] for row in report[-3:]):.8g}",
                      flush=True)
            except (TypeError, ValueError, RuntimeError) as error:
                report.append({"organ": organ, "reason": str(error), "within_1e_5_years": False})
                print(f"{organ}: {error}", flush=True)
    if not report:
        raise ValueError("No registered organs matched the request.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
