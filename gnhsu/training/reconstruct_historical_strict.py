"""Reconstruct the missing Conventional model from matching, hashed sibling artifacts."""

import json
import os
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "4"

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
import sklearn
import xgboost

from gnhsu.common.paths import ROOT
from gnhsu.datasets.model_inputs import replay_split_paths
OUT = ROOT / "historical_reconstruction"
PACKAGE = OUT / "source_evidence"
SELECTED = "xgb_d2_lr03"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(PACKAGE / "model_inventory.csv")
    siblings = inventory[
        inventory.organ.isin(["artery", "brain", "liver", "organ_nonspecific"])
        & inventory.feature_group.eq("protein_gender")
        & inventory.selected_model.eq(SELECTED)
    ]
    if len(siblings) != 4:
        raise ValueError("Expected four sibling models in the historical inventory")
    records = []
    sibling_parameters = []
    for row in siblings.itertuples(index=False):
        path = PACKAGE / row.relative_path
        if sha(path) != row.sha256:
            raise ValueError(f"Model integrity mismatch: {row.organ}")
        payload = joblib.load(path)
        model = payload["model"]
        if (
            type(model) is not xgboost.XGBRegressor
            or payload["selected_model"] != SELECTED
        ):
            raise ValueError(f"Wrong model type or label: {row.organ}")
        params = model.get_params()
        params["missing"] = "NaN" if np.isnan(params["missing"]) else params["missing"]
        sibling_parameters.append(params)
        records.append(
            {
                "organ": row.organ,
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": row.sha256,
                "n_features": row.n_features,
            }
        )
    if not all(params == sibling_parameters[0] for params in sibling_parameters):
        raise ValueError("Sibling model parameters disagree")

    registry = json.loads((ROOT / "models/MODEL_REGISTRY.json").read_text())
    entry = next(x for x in registry["models"] if x["organ"] == "conventional")
    features = entry["legacy_features"]
    groups_path = PACKAGE / "protein_groups.json"
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    if list(groups["all"]) + ["Gender"] != features or len(features) != 2391:
        raise ValueError(
            "Conventional feature order differs from the historical group definition"
        )
    files = replay_split_paths()
    frames = {
        split: pd.read_csv(path, dtype={"sid1": str}) for split, path in files.items()
    }
    reference = (
        ROOT
        / "models/three_source_stack/conventional/protein_gender/sources/source_predictions/current_strict_predictions.csv"
    )
    params = sibling_parameters[0].copy()
    spec = {
        "parameter_source": records,
        "parameters": params.copy(),
        "training_code_sha256": sha(Path(__file__)),
        "input_hashes": {split: sha(path) for split, path in files.items()},
        "protein_group_sha256": sha(groups_path),
        "frozen_reference_sha256": sha(reference),
        "features": features,
        "imputation": "training median",
        "versions": {
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "used_disease_outcomes_in_fit_or_selection": False,
    }
    (OUT / "TRAINING_SPEC.json").write_text(
        json.dumps(spec, indent=2), encoding="utf-8"
    )
    params["missing"] = np.nan
    train = frames["train"]
    imputer = SimpleImputer(strategy="median")
    train_matrix = imputer.fit_transform(train[features])
    print(
        f"Fitting {SELECTED} with {train_matrix.shape[0]} rows and {train_matrix.shape[1]} columns.",
        flush=True,
    )
    model = xgboost.XGBRegressor(**params).fit(train_matrix, train.Age.to_numpy(float))
    old = pd.read_csv(reference, dtype={"sid1": str})
    if set(old.selected_model) != {SELECTED}:
        raise ValueError("Reference contains an unexpected model label")
    rows, preds = [], []
    for split, frame in frames.items():
        prior = old[old.split.eq(split)].set_index("sid1", verify_integrity=True)
        if set(frame.sid1) != set(prior.index) or frame.sid1.duplicated().any():
            raise ValueError(f"Reference IDs differ for {split}")
        expected = prior.loc[frame.sid1, "y_pred"].to_numpy(float)
        prediction = model.predict(imputer.transform(frame[features])).astype(float)
        diff = np.abs(prediction - expected)
        result = {
            "split": split,
            "rows": len(frame),
            "maximum_absolute_error_years": float(diff.max()),
            "mean_absolute_error_years": float(diff.mean()),
            "exact_rows": int(np.count_nonzero(diff == 0)),
        }
        print(json.dumps(result), flush=True)
        rows.append(result)
        preds.append(
            frame[["sid1", "Gender", "Age"]]
            .rename(columns={"Age": "y_true"})
            .assign(y_pred=prediction, split=split, selected_model=SELECTED)
        )
    pd.concat(preds).to_csv(OUT / "component_predictions.csv", index=False)
    matched = all(row["maximum_absolute_error_years"] <= 1e-5 for row in rows)
    audit = {
        "prediction_match_within_1e_5_years": matched,
        "split_comparisons": rows,
        "original_binary_recovered": False,
        "training_spec_sha256": sha(OUT / "TRAINING_SPEC.json"),
    }
    if matched:
        model_path = OUT / "selected_model.joblib"
        joblib.dump(
            {
                "model": model,
                "imputer": imputer,
                "selected_model": SELECTED,
                "features": features,
            },
            model_path,
        )
        model.get_booster().save_model(OUT / "booster.ubj")
        repeated = clone(model).fit(train_matrix, train.Age.to_numpy(float))
        loaded = joblib.load(model_path)
        checks = []
        for split, frame in frames.items():
            matrix = imputer.transform(frame[features])
            prediction = model.predict(matrix)
            checks.append(
                {
                    "split": split,
                    "refit_max_error": float(
                        np.max(np.abs(prediction - repeated.predict(matrix)))
                    ),
                    "reload_max_error": float(
                        np.max(
                            np.abs(
                                prediction
                                - loaded["model"].predict(
                                    loaded["imputer"].transform(frame[features])
                                )
                            )
                        )
                    ),
                }
            )
        if any(
            row["refit_max_error"] != 0 or row["reload_max_error"] != 0
            for row in checks
        ):
            raise RuntimeError("Refit or reload produced different predictions")
        audit.update(
            {
                "model_sha256": sha(model_path),
                "native_booster_sha256": sha(OUT / "booster.ubj"),
                "repeatability": checks,
            }
        )
        entry["current_strict_override"] = {
            "model_path": model_path.relative_to(ROOT).as_posix(),
            "model_sha256": audit["model_sha256"],
            "reference_predictions": reference.relative_to(ROOT).as_posix(),
            "selected_model": SELECTED,
            "origin": "refit from four matching sibling estimator specifications",
            "original_binary_recovered": False,
            "historical_prediction_match_tolerance_years": 1e-5,
        }
        registry["branch"] = "historical_reconstruction"
        (OUT / "MODEL_REGISTRY_RECONSTRUCTED.json").write_text(
            json.dumps(registry, indent=2), encoding="utf-8"
        )
    (OUT / "RECONSTRUCTION_AUDIT.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
