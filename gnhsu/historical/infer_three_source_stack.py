# -*- coding: utf-8 -*-
"""Package-local historical stack helpers.

The manuscript driver in reproduce_models.py verifies file hashes and performs
recovered legacy-model inference explicitly. This helper's standalone CLI retains
its historical frozen legacy-source behavior and is not a full binary check.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = PACKAGE_ROOT / "models" / "three_source_stack"

warnings.filterwarnings(
    "ignore",
    message="X has feature names, but StandardScaler was fitted without feature names",
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def as_numeric_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = sorted(set(features) - set(df.columns))
    if missing:
        raise ValueError(f"Required protein/covariate columns are absent: {missing}")
    return df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")


def predict_current_strict(model_dir: Path, data: pd.DataFrame) -> np.ndarray:
    payload = joblib.load(
        model_dir / "sources" / "current_strict_model" / "selected_model.joblib"
    )
    features = payload["features"]
    X = as_numeric_matrix(data, features)
    X_imp = payload["imputer"].transform(X)
    return np.asarray(payload["model"].predict(X_imp), dtype=float)


def load_selected_features(path: Path) -> list[str]:
    value = load_json(path)
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, dict):
        for key in ["features", "selected_features", "feature_names"]:
            if key in value:
                return [str(v) for v in value[key]]
    raise ValueError(f"Cannot parse selected features from {path}")


def load_feature_columns(path: Path) -> list[str]:
    value = load_json(path)
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, dict):
        for key in ["raw_columns", "features", "selected_features", "feature_names"]:
            if key in value:
                return [str(v) for v in value[key]]
    raise ValueError(f"Cannot parse feature columns from {path}")


def predict_one_stats_base(
    model_path: Path, data: pd.DataFrame, imputer, feature_columns: list[str]
) -> np.ndarray:
    stem = model_path.name
    if stem.endswith(".cbm"):
        from catboost import CatBoostRegressor

        features = load_selected_features(
            model_path.with_suffix(".selected_features.json")
        )
        X = as_numeric_matrix(data, feature_columns)
        X_imp = pd.DataFrame(
            imputer.transform(X), columns=feature_columns, index=data.index
        )
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        return np.asarray(model.predict(X_imp[features]), dtype=float)
    if stem.endswith(".xgb.json"):
        import xgboost as xgb

        feature_path = model_path.with_name(
            model_path.name.replace(".xgb.json", ".selected_features.json")
        )
        features = load_selected_features(feature_path)
        X = as_numeric_matrix(data, feature_columns)
        X_imp = pd.DataFrame(
            imputer.transform(X), columns=feature_columns, index=data.index
        )
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        return np.asarray(booster.predict(xgb.DMatrix(X_imp[features])), dtype=float)
    if stem.endswith(".ridge.joblib"):
        feature_path = model_path.with_name(
            model_path.name.replace(".ridge.joblib", ".selected_features.json")
        )
        features = load_selected_features(feature_path)
        X = as_numeric_matrix(data, feature_columns)
        X_imp = pd.DataFrame(
            imputer.transform(X), columns=feature_columns, index=data.index
        )
        model = joblib.load(model_path)
        X_model = X_imp[features]
        if isinstance(model, dict):
            scaler = model.get("scaler")
            estimator = model.get("model")
            if scaler is not None:
                X_model = scaler.transform(X_model)
            model = estimator
        return np.asarray(model.predict(X_model), dtype=float)
    raise ValueError(f"Unsupported stats260629 base model: {model_path}")


def predict_stats260629(model_dir: Path, data: pd.DataFrame) -> np.ndarray:
    stack_dir = (
        model_dir / "sources" / "stats260629_optimized_model" / "stacked_ensemble"
    )
    feature_columns = load_feature_columns(stack_dir / "feature_columns.json")
    imputer = joblib.load(stack_dir / "imputer.joblib")
    meta = load_json(stack_dir / "stack_meta_info.json")
    base_names = meta["base_names"]

    base_preds = []
    for base_name in base_names:
        candidates = [
            stack_dir / f"{base_name}.cbm",
            stack_dir / f"{base_name}.xgb.json",
            stack_dir / f"{base_name}.ridge.joblib",
        ]
        for candidate in candidates:
            if candidate.exists():
                base_preds.append(
                    predict_one_stats_base(candidate, data, imputer, feature_columns)
                )
                break
        else:
            raise FileNotFoundError(
                f"No model file found for stats260629 base {base_name} in {stack_dir}"
            )

    base_matrix = np.vstack(base_preds).T
    meta_model_path = stack_dir / "stack_meta_model.joblib"
    if meta_model_path.exists():
        meta_model = joblib.load(meta_model_path)
        if isinstance(meta_model, dict):
            meta_model = meta_model.get("model")
        return np.asarray(meta_model.predict(base_matrix), dtype=float)
    coef = np.asarray(meta["coef"], dtype=float)
    intercept = float(meta["intercept"])
    return base_matrix @ coef + intercept


def frozen_source_prediction(
    model_dir: Path, source_name: str, data: pd.DataFrame
) -> np.ndarray:
    path = (
        model_dir / "sources" / "source_predictions" / f"{source_name}_predictions.csv"
    )
    source = pd.read_csv(path)
    source["sid1"] = source["sid1"].astype(str)
    sid = data["sid1"].astype(str)
    mapped = sid.map(source.drop_duplicates("sid1").set_index("sid1")["y_pred"])
    missing = mapped.isna()
    if missing.any():
        raise ValueError(
            f"{source_name} has no frozen prediction for {int(missing.sum())} input sid1 values. "
            "Use samples included in the delivered prediction source, or retrain/provide that source model."
        )
    return mapped.to_numpy(float)


def infer_one_model(
    model_dir: Path, data: pd.DataFrame, source_mode: str = "model"
) -> pd.DataFrame:
    ensemble = load_json(model_dir / "ensemble_model.json")
    weights = ensemble["weights"]
    organ = ensemble["organ"]
    group = ensemble["group"]

    data = data.copy()
    data["sid1"] = data["sid1"].astype(str)

    current_pred = (
        predict_current_strict(model_dir, data)
        if source_mode == "model"
        else frozen_source_prediction(model_dir, "current_strict", data)
    )
    stats_pred = (
        predict_stats260629(model_dir, data)
        if source_mode == "model"
        else frozen_source_prediction(model_dir, "stats260629_optimized", data)
    )
    plot_pred = frozen_source_prediction(model_dir, "plot260506", data)

    final_pred = (
        float(weights["w_plot260506"]) * plot_pred
        + float(weights["w_stats260629_optimized"]) * stats_pred
        + float(weights["w_current_strict"]) * current_pred
    )
    out = pd.DataFrame(
        {
            "sid1": data["sid1"].to_numpy(str),
            "y_pred": final_pred,
            "plot260506_pred": plot_pred,
            "stats260629_optimized_pred": stats_pred,
            "current_strict_pred": current_pred,
            "Organ": organ,
            "group": group,
            "w_plot260506": float(weights["w_plot260506"]),
            "w_stats260629_optimized": float(weights["w_stats260629_optimized"]),
            "w_current_strict": float(weights["w_current_strict"]),
            "source_mode": source_mode,
        }
    )
    for col in ["Age", "Gender"]:
        if col in data.columns:
            out[col] = data[col].to_numpy()
    return out


def model_dirs(selected_organ: str | None, selected_group: str | None) -> list[Path]:
    dirs = []
    for path in sorted(MODEL_ROOT.glob("*/*/ensemble_model.json")):
        model_dir = path.parent
        organ = model_dir.parent.name
        group = model_dir.name
        if selected_organ and organ != selected_organ:
            continue
        if selected_group and group != selected_group:
            continue
        dirs.append(model_dir)
    return dirs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run offline inference using only model_260701 files."
    )
    parser.add_argument(
        "--input", default=str(PACKAGE_ROOT / "data_20260423" / "NL_sample_final.csv")
    )
    parser.add_argument(
        "--output",
        default=str(PACKAGE_ROOT / "predictions" / "offline_inference_predictions.csv"),
    )
    parser.add_argument("--organ", default=None)
    parser.add_argument("--group", choices=["protein", "protein_gender"], default=None)
    parser.add_argument(
        "--source-mode",
        choices=["model", "frozen"],
        default="model",
        help="model loads current/stat source models and uses frozen plot260506 predictions; frozen uses all delivered source prediction tables.",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    if "sid1" not in data.columns:
        raise ValueError("Input must contain sid1")

    frames = []
    for model_dir in model_dirs(args.organ, args.group):
        frames.append(infer_one_model(model_dir, data, source_mode=args.source_mode))
    result = pd.concat(frames, ignore_index=True)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"Wrote {len(result)} rows to {out_path}")


if __name__ == "__main__":
    main()
