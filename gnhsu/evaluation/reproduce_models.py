"""Verify tracked inputs and reproduce the final manuscript model predictions.

Frozen-source arithmetic and binary inference are explicit, separate modes.
Binary mode loads only the locally registered, SHA-256-verified historical files.
"""
from __future__ import annotations
import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse, importlib.metadata, json, sys, traceback, warnings
from pathlib import Path

from gnhsu.common.integrity import check_model_inputs, sha256 as sha
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gnhsu.common.paths import ROOT
from gnhsu.datasets.model_inputs import read_replay_splits
from gnhsu.historical.infer_three_source_stack import predict_current_strict, predict_stats260629


def legacy_predict(entry, data):
    binary = ROOT / entry["legacy_binary"]
    if sha(binary) != entry["legacy_binary_sha256"]:
        raise RuntimeError("Legacy binary checksum mismatch")
    cols = entry["legacy_features"]
    if len(cols) != len(set(cols)) or set(cols) - set(data):
        raise ValueError("Invalid or unavailable legacy features")
    med = json.loads((binary.parent / "medians.json").read_text())
    X = data[cols].apply(pd.to_numeric, errors="coerce").fillna(med).fillna(0.0)
    if binary.suffix == ".cbm":
        from catboost import CatBoostRegressor

        model = CatBoostRegressor()
        model.load_model(str(binary))
    else:
        model = joblib.load(binary)
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        if set(names) != set(cols):
            raise ValueError("Model and registered input feature sets differ")
        X = X[list(names)]
    return np.asarray(model.predict(X), float).ravel()


def source_values(path, ids):
    frame = pd.read_csv(path, dtype={"sid1": str})
    if frame.sid1.duplicated().any():
        raise ValueError("Frozen source has duplicate identifiers")
    values = ids.map(frame.set_index("sid1").y_pred)
    if values.isna().any():
        raise ValueError("Unmapped sample in frozen source")
    return values.to_numpy(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "model"], required=True)
    parser.add_argument("--organs", nargs="+")
    parser.add_argument('--branch', choices=['historical','regenerated','reconstructed'], default='historical')
    args = parser.parse_args()
    warning_records = []

    def record_warning(message, category, filename, lineno, file=None, line=None):
        value = {
            "category": category.__name__,
            "message": str(message),
            "file": Path(filename).name,
            "line": lineno,
        }
        if value not in warning_records:
            warning_records.append(value)

    warnings.showwarning = record_warning
    verified = check_model_inputs()
    registry_path=ROOT/'models/MODEL_REGISTRY.json'
    reference_path=ROOT/'data/reference/three_source_predictions.csv'
    if args.branch=='regenerated':
        registry_path=ROOT/'retraining_20261126/MODEL_REGISTRY_REGENERATED.json'
        reference_path=ROOT/'retraining_20261126/regenerated_final15_predictions.csv'
    elif args.branch == 'reconstructed':
        registry_path = ROOT / 'historical_reconstruction/MODEL_REGISTRY_RECONSTRUCTED.json'
    entries = json.loads(registry_path.read_text())["models"]
    if args.organs:
        entries = [e for e in entries if e["organ"] in args.organs]
    reference = pd.read_csv(
        reference_path, dtype={"sid1": str}
    )
    inputs = read_replay_splits()
    results = []
    audit = []
    errors = []
    for e in entries:
        organ = e["organ"]
        model_dir = ROOT / "models/three_source_stack" / organ / "protein_gender"
        descriptor = json.loads((model_dir / "ensemble_model.json").read_text())
        weights = descriptor["weights"]
        try:
            for split, data in inputs.items():
                target = reference[
                    (reference.Organ == organ)
                    & (reference.group == "protein_gender")
                    & (reference.split == split)
                ].set_index("sid1")
                if set(target.index) != set(data.sid1):
                    raise ValueError("Reference and input sample sets differ")
                expected = target.loc[data.sid1].y_pred.to_numpy(float)
                component = {}
                for name, key in [
                    ("plot260506", "w_plot260506"),
                    ("stats260629_optimized", "w_stats260629_optimized"),
                    ("current_strict", "w_current_strict"),
                ]:
                    saved = source_values(
                        model_dir
                        / "sources/source_predictions"
                        / f"{name}_predictions.csv",
                        data.sid1,
                    )
                    override=e.get('current_strict_override') if name=='current_strict' else None
                    if override:
                        override_path=(ROOT/override['model_path']).resolve()
                        if not override_path.is_relative_to(ROOT) or sha(override_path)!=override['model_sha256']:
                            raise RuntimeError('Strict-model override integrity check failed')
                        saved=source_values(ROOT/override['reference_predictions'],data.sid1)
                    if args.mode == "frozen":
                        values = saved
                    elif float(weights[key]) == 0:
                        values = np.zeros(len(data))
                    else:
                        with threadpool_limits(limits=1):
                            if name == "plot260506":
                                values = legacy_predict(e, data)
                            elif name == "stats260629_optimized":
                                values = predict_stats260629(model_dir, data)
                            elif override:
                                bundle=joblib.load(override_path)
                                X=data[bundle['features']].apply(pd.to_numeric,errors='coerce')
                                values=np.asarray(bundle['model'].predict(bundle['imputer'].transform(X)),float).ravel()
                            else:
                                values = predict_current_strict(model_dir, data)
                    if not np.isfinite(values).all():
                        raise ValueError("Non-finite model prediction")
                    component[name] = values
                    active = float(weights[key]) != 0
                    component_delta = (
                        float(np.max(np.abs(values - saved)))
                        if active or args.mode == "frozen"
                        else None
                    )
                    audit.append(
                        {
                            "organ": organ,
                            "split": split,
                            "component": name,
                            "weight": weights[key],
                            "status": ("pass" if component_delta <= 1e-5 else "fail")
                            if component_delta is not None
                            else "inactive_not_loaded",
                            "max_abs_difference": component_delta,
                        }
                    )
                final = sum(
                    float(weights[key]) * component[name]
                    for name, key in [
                        ("plot260506", "w_plot260506"),
                        ("stats260629_optimized", "w_stats260629_optimized"),
                        ("current_strict", "w_current_strict"),
                    ]
                )
                delta = float(np.max(np.abs(final - expected)))
                audit.append(
                    {
                        "organ": organ,
                        "split": split,
                        "component": "final",
                        "weight": 1.0,
                        "status": "pass" if delta <= 1e-5 else "fail",
                        "max_abs_difference": delta,
                    }
                )
                results.append(
                    pd.DataFrame(
                        {
                            "sid1": data.sid1,
                            "y_true": data.Age,
                            "y_pred": final,
                            "Gender": data.Gender,
                            "Organ": organ,
                            "group": "protein_gender",
                            "split": split,
                        }
                    )
                )
                print(
                    f"{args.mode} {organ}/{split}: max_abs_difference={delta:.12g}",
                    flush=True,
                )
        except Exception as exc:
            errors.append(
                {
                    "organ": organ,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"FAILED {organ}: {exc!r}", flush=True)
    dest = ROOT / "results" / args.mode
    if args.branch=='regenerated':dest=ROOT/'retraining_20261126'/('binary_'+args.mode)
    elif args.branch == 'reconstructed':
        dest = ROOT / 'historical_reconstruction' / ('binary_' + args.mode)
    dest.mkdir(parents=True, exist_ok=True)
    if results:
        pd.concat(results, ignore_index=True).to_csv(
            dest / "reproduced_predictions.csv", index=False
        )
    pd.DataFrame(audit).to_csv(dest / "prediction_audit.csv", index=False)
    final_rows = [r for r in audit if r["component"] == "final"]
    summary = {
        "mode": args.mode,
        'prediction_branch':args.branch,
        'model_registry_sha256':sha(registry_path),
        "input_files_verified": verified,
        "expected_final_comparisons": len(entries) * 3,
        "completed_final_comparisons": len(final_rows),
        "passing_final_comparisons": sum(r["status"] == "pass" for r in final_rows),
        "errors": errors,
        "warnings": warning_records,
        "tolerance": 1e-5,
        "exact_float_equality_claimed": False,
        "status": "pass"
        if len(final_rows) == len(entries) * 3
        and all(r["status"] == "pass" for r in final_rows)
        and not errors
        else "incomplete_or_failed",
        "packages": {
            name: importlib.metadata.version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "joblib",
                "xgboost",
                "lightgbm",
                "catboost",
                "statsmodels",
            ]
        },
    }
    (dest / "REPRODUCTION_AUDIT.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    if summary["status"] != "pass":
        sys.exit(2)


if __name__ == "__main__":
    main()
