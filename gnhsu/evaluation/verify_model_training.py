"""Replay the strict component fits and the historical validation weight search."""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone

from gnhsu.common.paths import ROOT
from gnhsu.datasets.model_inputs import read_replay_splits
from gnhsu.common.integrity import check_model_inputs, sha256 as sha

BRANCH = ROOT / "historical_reconstruction"
OUT = BRANCH / "training_verification"
SOURCES = ("plot260506", "stats260629_optimized", "current_strict")
INPUTS = ROOT / "data/model_inputs"


def reference_predictions(group, name):
    path = group / "sources/source_predictions" / f"{name}_predictions.csv"
    data = pd.read_csv(path, dtype={"sid1": str})
    return data.set_index(["split", "sid1"], verify_integrity=True)


def weight_search(age, predictions):
    best = None
    for a in np.linspace(0, 1, 21):
        for b in np.linspace(0, 1 - a, int(round((1 - a) * 20)) + 1):
            c = 1.0 - a - b
            if c < -1e-9:
                continue
            values = a * predictions[0] + b * predictions[1] + c * predictions[2]
            score = (
                np.nan_to_num(pearsonr(age, values)[0], nan=-9.0)
                if np.std(values)
                else -9.0,
                -np.mean(np.abs(age - values)),
            )
            if best is None or score > best[0]:
                best = (score, (float(a), float(b), float(c)))
    return best[1]


def audit_weights(group, descriptor, validation_ids):
    ids = pd.MultiIndex.from_arrays(
        [["val"] * len(validation_ids), validation_ids], names=["split", "sid1"]
    )
    sources = [reference_predictions(group, name).reindex(ids) for name in SOURCES]
    pred = np.stack([source.y_pred.to_numpy(float) for source in sources])
    observed = (
        sources[0]
        .y_true.combine_first(sources[1].y_true)
        .combine_first(sources[2].y_true)
        .to_numpy(float)
    )
    keep = np.isfinite(observed) & np.isfinite(pred).all(axis=0)
    if (
        keep.sum() != descriptor["selection"]["validation_sample_count"]
        or not keep.any()
    ):
        raise ValueError(
            "Validation intersection differs from the recorded weight selection"
        )
    fitted = weight_search(observed[keep], pred[:, keep])
    recorded = [descriptor["weights"]["w_" + name] for name in SOURCES]
    return {
        "organ": descriptor["organ"],
        "n_validation": int(keep.sum()),
        "recorded": recorded,
        "recomputed": fitted,
        "matches": bool(np.allclose(recorded, fitted, atol=1e-12, rtol=0)),
    }


def audit_strict_fit(group, entry, data):
    override = entry.get("current_strict_override")
    if override:
        path = ROOT / override["model_path"]
        if sha(path) != override["model_sha256"]:
            raise ValueError("Reconstructed strict model checksum mismatch")
    else:
        path = group / "sources/current_strict_model/selected_model.joblib"
    payload = joblib.load(path)
    cols = payload["features"]
    imputer = clone(payload["imputer"])
    train = data["train"]
    model = clone(payload["model"])
    model.fit(imputer.fit_transform(train[cols]), train.Age.to_numpy(float))
    reference = reference_predictions(group, "current_strict")
    audit = []
    for split, frame in data.items():
        ids = pd.MultiIndex.from_arrays(
            [[split] * len(frame), frame.sid1], names=["split", "sid1"]
        )
        expected = reference.reindex(ids).y_pred.to_numpy(float)
        actual = np.asarray(
            model.predict(imputer.transform(frame[cols])), float
        ).ravel()
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError("Missing reference or refitted strict prediction")
        error = float(np.max(np.abs(actual - expected)))
        audit.append(
            {
                "organ": entry["organ"],
                "split": split,
                "model": payload["selected_model"],
                "n": len(frame),
                "max_abs_difference_years": error,
                "within_1e_5_years": error <= 1e-5,
            }
        )
    return audit


def main():
    check_model_inputs()
    OUT.mkdir(exist_ok=True)
    registry = json.loads((BRANCH / "MODEL_REGISTRY_RECONSTRUCTED.json").read_text())
    data = read_replay_splits()
    validation_ids = pd.read_csv(
        INPUTS / "NL_val.csv", usecols=["sid1"], dtype={"sid1": str}
    ).sid1
    weights, fits = [], []
    for entry in registry["models"]:
        organ = entry["organ"]
        group = ROOT / "models/three_source_stack" / organ / "protein_gender"
        descriptor = json.loads((group / "ensemble_model.json").read_text())
        weights.append(audit_weights(group, descriptor, validation_ids))
        print(f"{organ} validation weights: {weights[-1]['matches']}", flush=True)
        if descriptor["weights"]["w_current_strict"] > 1e-12:
            fits.extend(audit_strict_fit(group, entry, data))
            print(
                f"{organ} strict refit: {max(row['max_abs_difference_years'] for row in fits[-3:]):.9g} years",
                flush=True,
            )
    pd.DataFrame(fits).to_csv(OUT / "STRICT_REFIT_COMPARISONS.csv", index=False)
    result = {
        "weight_search": weights,
        "weight_matches": sum(row["matches"] for row in weights),
        "strict_refit_comparisons": len(fits),
        "strict_refit_passes": sum(row["within_1e_5_years"] for row in fits),
        "weight_search_inputs": "frozen source predictions and original NL_val IDs",
        "base_model_selection_replayed": False,
    }
    (OUT / "TRAINING_VERIFICATION.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: val for key, val in result.items() if key != "weight_search"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
