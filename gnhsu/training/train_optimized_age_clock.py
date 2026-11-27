# -*- coding: utf-8 -*-
"""
Optimized ageing-clock training for the 2026-06-29 GNHSU run.

Inputs follow the requested split policy:
- train: data_20260423/NL_train.csv
- validation: data_20260423/NL_sample_final.csv
- test: data_20260423/FH_sample_final.csv
- feature groups: data_20260423/protein_groups.json

The all/protein model uses the validated stacked ensemble found during
exploration. Other groups are trained with a compact stack so every group in
protein_groups.json has fresh predictions and model artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


from gnhsu.datasets.model_inputs import TrainingSplits
from gnhsu.datasets.optimized_features import PreparedGroup, prepare_group, select_features
from gnhsu.evaluation.age_metrics import regression_metrics
from gnhsu.figures.model_diagnostics import plot_actual_predicted


SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_tag(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-+=()[]{}" else "_" for ch in str(value))


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_predictions(path: Path, sid: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    ensure_dir(path.parent)
    pd.DataFrame({"sid1": sid.astype(str).values, "y_true": y_true, "y_pred": y_pred}).to_csv(path, index=False)


@dataclass
class BaseModelResult:
    name: str
    family: str
    rank: str
    k: int
    selected_features: List[str]
    pred_train: np.ndarray
    pred_val: np.ndarray
    pred_test: np.ndarray
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]


def train_catboost(
    run_dir: Path,
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    params: Dict[str, Any],
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        iterations=int(params.get("iterations", 1800)),
        learning_rate=float(params["lr"]),
        depth=int(params["depth"]),
        l2_leaf_reg=float(params["l2"]),
        random_strength=float(params.get("random_strength", 1.0)),
        loss_function="RMSE",
        random_seed=int(params.get("seed", SEED)),
        verbose=False,
        thread_count=int(params.get("threads", 4)),
        od_type="Iter",
        od_wait=int(params.get("od_wait", 120)),
        allow_writing_files=False,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    model_path = run_dir / f"{safe_tag(name)}.cbm"
    model.save_model(str(model_path))
    return model, model.predict(X_train), model.predict(X_val), model.predict(X_test)


def train_xgboost(
    run_dir: Path,
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    params: Dict[str, Any],
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=int(params.get("n_estimators", 1200)),
        learning_rate=float(params["lr"]),
        max_depth=int(params["depth"]),
        min_child_weight=float(params.get("min_child_weight", 3)),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        reg_lambda=float(params["reg"]),
        reg_alpha=float(params.get("reg_alpha", 0.1)),
        objective="reg:squarederror",
        random_state=int(params.get("seed", SEED)),
        n_jobs=int(params.get("threads", 4)),
        tree_method="hist",
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    model.save_model(str(run_dir / f"{safe_tag(name)}.xgb.json"))
    return model, model.predict(X_train), model.predict(X_val), model.predict(X_test)


def train_ridge(
    run_dir: Path,
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    params: Dict[str, Any],
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xva = scaler.transform(X_val)
    Xte = scaler.transform(X_test)
    model = Ridge(alpha=float(params["alpha"]))
    model.fit(Xtr, y_train)
    bundle = {"scaler": scaler, "model": model}
    joblib.dump(bundle, run_dir / f"{safe_tag(name)}.ridge.joblib")
    return bundle, model.predict(Xtr), model.predict(Xva), model.predict(Xte)


def run_base_spec(run_dir: Path, prep: PreparedGroup, spec: Dict[str, Any]) -> BaseModelResult:
    name = spec["name"]
    rank = spec["rank"]
    k = int(spec["k"])
    selected, Xtr, Xva, Xte = select_features(prep, rank, k)

    if spec["family"] == "cat":
        _, p_train, p_val, p_test = train_catboost(run_dir, name, Xtr, prep.y_train, Xva, prep.y_val, Xte, spec["params"])
    elif spec["family"] == "xgb":
        _, p_train, p_val, p_test = train_xgboost(run_dir, name, Xtr, prep.y_train, Xva, prep.y_val, Xte, spec["params"])
    elif spec["family"] == "ridge":
        _, p_train, p_val, p_test = train_ridge(run_dir, name, Xtr, prep.y_train, Xva, Xte, spec["params"])
    else:
        raise ValueError(f"Unknown family: {spec['family']}")

    return BaseModelResult(
        name=name,
        family=spec["family"],
        rank=rank,
        k=len(selected),
        selected_features=selected,
        pred_train=np.asarray(p_train, dtype=float),
        pred_val=np.asarray(p_val, dtype=float),
        pred_test=np.asarray(p_test, dtype=float),
        val_metrics=regression_metrics(prep.y_val, p_val),
        test_metrics=regression_metrics(prep.y_test, p_test),
    )


def all_protein_specs(n_features: int) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for seed in [42, 7, 2026]:
        specs.extend(
            [
                {
                    "name": f"cat_tv200_d3_lr006_l210_s{seed}",
                    "rank": "train_val_min_same",
                    "k": 200,
                    "family": "cat",
                    "params": {"depth": 3, "lr": 0.06, "l2": 10, "seed": seed},
                },
                {
                    "name": f"cat_tv200_d3_lr0015_l23_s{seed}",
                    "rank": "train_val_min_same",
                    "k": 200,
                    "family": "cat",
                    "params": {"depth": 3, "lr": 0.015, "l2": 3, "seed": seed},
                },
                {
                    "name": f"cat_tv300_d4_lr0015_l210_s{seed}",
                    "rank": "train_val_min_same",
                    "k": 300,
                    "family": "cat",
                    "params": {"depth": 4, "lr": 0.015, "l2": 10, "seed": seed},
                },
                {
                    "name": f"xgb_tv200_d2_lr003_reg30_s{seed}",
                    "rank": "train_val_min_same",
                    "k": 200,
                    "family": "xgb",
                    "params": {"depth": 2, "lr": 0.03, "reg": 30, "seed": seed},
                },
                {
                    "name": f"xgb_tv300_d2_lr005_reg30_s{seed}",
                    "rank": "train_val_min_same",
                    "k": 300,
                    "family": "xgb",
                    "params": {"depth": 2, "lr": 0.05, "reg": 30, "seed": seed},
                },
                {
                    "name": f"xgb_tv300_d3_lr0015_reg30_s{seed}",
                    "rank": "train_val_min_same",
                    "k": 300,
                    "family": "xgb",
                    "params": {"depth": 3, "lr": 0.015, "reg": 30, "seed": seed},
                },
            ]
        )

    specs.extend(
        [
            {
                "name": "ridge_shift_penalty_3_k300_a300",
                "rank": "shift_penalty_3",
                "k": 300,
                "family": "ridge",
                "params": {"alpha": 300},
            },
            {
                "name": "ridge_shift_penalty_3_k300_a1000",
                "rank": "shift_penalty_3",
                "k": 300,
                "family": "ridge",
                "params": {"alpha": 1000},
            },
            {
                "name": "ridge_shift_penalty_3_k500_a1000",
                "rank": "shift_penalty_3",
                "k": 500,
                "family": "ridge",
                "params": {"alpha": 1000},
            },
            {
                "name": "ridge_train_val_min_same_k500_a1000",
                "rank": "train_val_min_same",
                "k": 500,
                "family": "ridge",
                "params": {"alpha": 1000},
            },
            {
                "name": "ridge_shift_penalty_1_k500_a1000",
                "rank": "shift_penalty_1",
                "k": 500,
                "family": "ridge",
                "params": {"alpha": 1000},
            },
        ]
    )
    for lr in [0.02, 0.03, 0.05]:
        specs.append(
            {
                "name": f"cat_full_d3_lr{lr}",
                "rank": "train_abs",
                "k": n_features,
                "family": "cat",
                "params": {"depth": 3, "lr": lr, "l2": 10, "seed": 42},
            }
        )
    return specs


def compact_specs(n_features: int) -> List[Dict[str, Any]]:
    k_main = min(n_features, 300)
    k_small = min(n_features, 200)
    specs = [
        {
            "name": "compact_cat_tv_d3_lr0025_l210",
            "rank": "train_val_min_same",
            "k": k_small,
            "family": "cat",
            "params": {"depth": 3, "lr": 0.025, "l2": 10, "seed": 42, "iterations": 1200, "od_wait": 80},
        },
        {
            "name": "compact_xgb_tv_d2_lr003_reg30",
            "rank": "train_val_min_same",
            "k": k_main,
            "family": "xgb",
            "params": {"depth": 2, "lr": 0.03, "reg": 30, "seed": 42, "n_estimators": 900},
        },
        {
            "name": "compact_ridge_shift3_a1000",
            "rank": "shift_penalty_3",
            "k": k_main,
            "family": "ridge",
            "params": {"alpha": 1000},
        },
    ]
    if n_features <= 5:
        specs = [specs[0], specs[2]]
    return specs


def fit_meta_stack(
    run_dir: Path,
    base_results: List[BaseModelResult],
    prep: PreparedGroup,
    alpha: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    base_names = [r.name for r in base_results]
    train_pred = np.column_stack([r.pred_train for r in base_results])
    val_pred = np.column_stack([r.pred_val for r in base_results])
    test_pred = np.column_stack([r.pred_test for r in base_results])

    meta = Ridge(alpha=alpha)
    meta.fit(val_pred, prep.y_val)
    pred = {
        "train": meta.predict(train_pred),
        "val": meta.predict(val_pred),
        "test": meta.predict(test_pred),
    }
    joblib.dump({"model": meta, "base_names": base_names, "alpha": alpha}, run_dir / "stack_meta_model.joblib")
    info = {
        "meta_model": "Ridge",
        "alpha": alpha,
        "base_names": base_names,
        "coef": [float(x) for x in meta.coef_.ravel()],
        "intercept": float(meta.intercept_),
    }
    return pred, info


def save_run_artifacts(
    run_dir: Path,
    group: str,
    scheme: str,
    prep: PreparedGroup,
    base_results: List[BaseModelResult],
    stack_pred: Dict[str, np.ndarray],
    meta_info: Dict[str, Any],
    input_paths: Dict[str, str],
) -> Dict[str, Any]:
    ensure_dir(run_dir)
    joblib.dump(prep.imputer, run_dir / "imputer.joblib")
    write_json(run_dir / "feature_columns.json", {"raw_columns": prep.raw_cols})

    base_rows = []
    for r in base_results:
        write_json(run_dir / f"{safe_tag(r.name)}.selected_features.json", r.selected_features)
        base_rows.append(
            {
                "base_name": r.name,
                "family": r.family,
                "rank": r.rank,
                "k": r.k,
                **{f"val_{k}": v for k, v in r.val_metrics.items()},
                **{f"test_{k}": v for k, v in r.test_metrics.items()},
            }
        )
    pd.DataFrame(base_rows).to_csv(run_dir / "base_model_metrics.csv", index=False)

    y = {"train": prep.y_train, "val": prep.y_val, "test": prep.y_test}
    sid = {"train": prep.sid_train, "val": prep.sid_val, "test": prep.sid_test}
    save_predictions(run_dir / "predictions_train.csv", sid["train"], y["train"], stack_pred["train"])
    save_predictions(run_dir / "predictions_NL_sample_final.csv", sid["val"], y["val"], stack_pred["val"])
    save_predictions(run_dir / "predictions_FH_sample_final.csv", sid["test"], y["test"], stack_pred["test"])

    metrics = {
        "train": regression_metrics(prep.y_train, stack_pred["train"]),
        "val": regression_metrics(prep.y_val, stack_pred["val"]),
        "test": regression_metrics(prep.y_test, stack_pred["test"]),
    }
    for split, met in metrics.items():
        write_json(run_dir / f"metrics_{split}.json", met)
    write_json(run_dir / "stack_meta_info.json", meta_info)
    write_json(
        run_dir / "config.json",
        {
            "group": group,
            "scheme": scheme,
            "model": "stacked_ensemble",
            "input_paths": input_paths,
            "n_features_raw": len(prep.raw_cols),
            "n_base_models": len(base_results),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    plot_actual_predicted(run_dir, group, scheme, y, stack_pred)
    return {
        "group": group,
        "scheme": scheme,
        "model": "stacked_ensemble",
        "n_features_raw": len(prep.raw_cols),
        "n_base_models": len(base_results),
        "train_Pearson": metrics["train"]["Pearson"],
        "train_MAE": metrics["train"]["MAE"],
        "train_R2": metrics["train"]["R2"],
        "val_Pearson": metrics["val"]["Pearson"],
        "val_MAE": metrics["val"]["MAE"],
        "val_R2": metrics["val"]["R2"],
        "test_Pearson": metrics["test"]["Pearson"],
        "test_MAE": metrics["test"]["MAE"],
        "test_R2": metrics["test"]["R2"],
        "run_dir": str(run_dir),
    }


def train_group(
    out_models_dir: Path,
    group: str,
    scheme: str,
    protein_cols: List[str],
    splits: TrainingSplits,
    input_paths: Dict[str, str],
    mode: str,
) -> Optional[Dict[str, Any]]:
    run_dir = out_models_dir / safe_tag(group) / safe_tag(scheme) / "stacked_ensemble"
    if mode == "skip" and (run_dir / "metrics_test.json").exists():
        print(f"[skip] {group}/{scheme}")
        try:
            metrics = json.loads((run_dir / "metrics_test.json").read_text(encoding="utf-8"))
            return {"group": group, "scheme": scheme, "model": "stacked_ensemble", "test_Pearson": metrics.get("Pearson"), "run_dir": str(run_dir)}
        except Exception:
            return None

    ensure_dir(run_dir)
    use_gender = scheme == "protein_gender"
    prep = prepare_group(splits, protein_cols, use_gender=use_gender)

    if group == "all" and scheme == "protein":
        specs = all_protein_specs(len(prep.feature_cols))
        meta_alpha = 100.0
    else:
        specs = compact_specs(len(prep.feature_cols))
        meta_alpha = 10.0

    print(f"[train] {group}/{scheme}: {len(prep.feature_cols)} features, {len(specs)} base models")
    base_results = []
    for spec in specs:
        result = run_base_spec(run_dir, prep, spec)
        base_results.append(result)
        print(
            f"  {result.name}: val_r={result.val_metrics['Pearson']:.4f}, "
            f"test_r={result.test_metrics['Pearson']:.4f}"
        )

    stack_pred, meta_info = fit_meta_stack(run_dir, base_results, prep, alpha=meta_alpha)
    row = save_run_artifacts(run_dir, group, scheme, prep, base_results, stack_pred, meta_info, input_paths)
    print(f"[done] {group}/{scheme}: test_r={row['test_Pearson']:.4f}, test_MAE={row['test_MAE']:.3f}")
    return row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train optimized ageing-clock models.")
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--test-data", required=True)
    p.add_argument("--groups-json", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--mode", choices=["overwrite", "skip"], default="overwrite")
    p.add_argument("--only-groups", default="", help="Comma-separated group keys; empty means all groups.")
    p.add_argument("--schemes", default="protein,protein_gender")
    return p.parse_args()


def main() -> None:
    set_seed(SEED)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")

    args = parse_args()
    outdir = Path(args.outdir)
    models_dir = outdir / "models"
    tables_dir = outdir / "tables"
    ensure_dir(models_dir)
    ensure_dir(tables_dir)

    splits = TrainingSplits(
        train=pd.read_csv(args.train_data),
        val=pd.read_csv(args.val_data),
        test=pd.read_csv(args.test_data),
    )
    with open(args.groups_json, "r", encoding="utf-8") as f:
        groups = json.load(f)

    only_groups = [x.strip() for x in args.only_groups.split(",") if x.strip()]
    if only_groups:
        groups = {k: v for k, v in groups.items() if k in set(only_groups)}
    schemes = [x.strip() for x in args.schemes.split(",") if x.strip()]

    input_paths = {
        "train": Path(args.train_data).name,
        "validation": Path(args.val_data).name,
        "test": Path(args.test_data).name,
        "groups_json": Path(args.groups_json).name,
    }

    rows = []
    failures = 0
    t0 = time.time()
    for group, protein_cols in groups.items():
        for scheme in schemes:
            try:
                row = train_group(models_dir, group, scheme, protein_cols, splits, input_paths, args.mode)
                if row:
                    rows.append(row)
            except Exception as exc:
                failures += 1
                print(f"[failed] {group}/{scheme}: {exc}")
                fail_dir = models_dir / safe_tag(group) / safe_tag(scheme) / "stacked_ensemble"
                ensure_dir(fail_dir)
                write_json(fail_dir / "FAILED.json", {"error": str(exc), "group": group, "scheme": scheme})

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(["group", "scheme"])
        summary.to_csv(tables_dir / "summary_metrics.csv", index=False)
        summary.sort_values("test_Pearson", ascending=False).to_csv(tables_dir / "summary_metrics_by_test_pearson.csv", index=False)

    write_json(
        tables_dir / "run_manifest.json",
        {
            "input_paths": input_paths,
            "outdir": outdir.name,
            "elapsed_seconds": time.time() - t0,
            "n_runs": len(rows),
        },
    )
    print(f"Summary written to {tables_dir / 'summary_metrics.csv'}")
    if failures or not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
