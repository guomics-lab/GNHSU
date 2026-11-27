# -*- coding: utf-8 -*-
"""
Age prediction from NMF-imputed protein matrix (GROUP-level parallel).

Key features:
- Headless-safe plotting backend: matplotlib 'Agg' (fix Tkinter main-loop crashes)
- Per-run artifacts saved under: {outdir}/{group}/{scheme}/{model}/
- Resume/skip/overwrite supported via --mode
- Bayesian hyperparameter optimization via Optuna TPE
- GROUP-level parallelism using ProcessPoolExecutor
  - Default: --n-workers 10 (recommended for 80 CPUs)
  - Each worker processes one protein group sequentially (all schemes/models inside that group)
  - Avoids oversubscription by limiting internal threads for BLAS/LGBM/XGB per process

Example:
python run_age_prediction.py \
  --train-data NL_train.csv --val-data NL_val.csv --test-data NL_test.csv \
  --groups-json protein_groups.json \
  --outdir outputs --n-trials 50 --mode skip \
  --n-workers 10
"""

from __future__ import annotations

import os
import json
import time
import random
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd

# ---- critical: headless backend to avoid Tkinter thread errors ----
import matplotlib
matplotlib.use("Agg")  # MUST be set before importing pyplot

import optuna
import joblib

from concurrent.futures import ProcessPoolExecutor, as_completed

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# sklearn regressors
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    SGDRegressor,
    HuberRegressor,
    BayesianRidge,
    QuantileRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    AdaBoostRegressor,
)

warnings.filterwarnings("ignore")


# -----------------------------
# Thread / process hygiene
# -----------------------------
from gnhsu.datasets.legacy_features import build_X_y, load_protein_groups, load_splits
from gnhsu.datasets.model_inputs import TrainingSplits
from gnhsu.figures.model_diagnostics import plot_actual_pred_and_residual


def set_global_thread_env(n_threads: int = 1):
    """
    Prevent CPU oversubscription when running multiple processes.
    Should be called early in each worker process.
    """
    os.environ.setdefault("OMP_NUM_THREADS", str(n_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(n_threads))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(n_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n_threads))


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    random.seed(seed)


def ensure_dir(path: str | Path):
    Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path: str | Path, obj: Any):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) < 2:
        return float("nan")
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    pr = pearson_corr(y_true, y_pred)
    return {"MSE": float(mse), "MAE": float(mae), "Pearson": float(pr), "R2": float(r2)}


def safe_tag(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-+=()[]{}") else "_" for ch in s)


# -----------------------------
# Model factories
# -----------------------------
def model_supports_categorical(model_name: str) -> bool:
    return model_name.lower() in {"catboost", "lightgbm"}


def needs_scaling(model_name: str) -> bool:
    return model_name.lower() in {
        "linear", "ridge", "lasso", "elasticnet", "sgd",
        "huber", "bayesianridge", "kernelridge", "svr", "knn",
        "quantile"
    }


def build_model(model_name: str, params: Dict[str, Any], seed: int = 42, per_model_threads: int = 1):
    """
    per_model_threads: limit n_jobs/threads used inside each process to avoid oversubscription.
    """
    m = model_name.lower()

    def _pipeline(est):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if needs_scaling(model_name):
            steps.append(("scaler", StandardScaler(with_mean=False)))
        steps.append(("model", est))
        return Pipeline(steps)

    if m == "lightgbm":
        import lightgbm as lgb
        # LightGBM: n_jobs controls threads
        return lgb.LGBMRegressor(random_state=seed, n_jobs=per_model_threads, min_gain_to_split=0.001, **params)

    if m == "xgboost":
        import xgboost as xgb
        tree_method = params.pop("tree_method", "hist")
        # XGBRegressor: n_jobs controls threads
        return xgb.XGBRegressor(random_state=seed, n_jobs=per_model_threads, tree_method=tree_method, **params)

    if m == "catboost":
        from catboost import CatBoostRegressor
        # CatBoost: thread_count controls threads
        return CatBoostRegressor(random_seed=seed, verbose=False, allow_writing_files=False, thread_count=per_model_threads, **params)

    if m == "rf":
        return RandomForestRegressor(random_state=seed, n_jobs=per_model_threads, **params)

    if m == "extratrees":
        return ExtraTreesRegressor(random_state=seed, n_jobs=per_model_threads, **params)

    if m == "gbrt":
        return GradientBoostingRegressor(random_state=seed, **params)

    if m == "hgb":
        return HistGradientBoostingRegressor(random_state=seed, **params)

    if m == "adaboost":
        return AdaBoostRegressor(random_state=seed, **params)

    if m == "dtree":
        return DecisionTreeRegressor(random_state=seed, **params)

    if m == "linear":
        return _pipeline(LinearRegression(**params))

    if m == "ridge":
        return _pipeline(Ridge(random_state=seed, **params))

    if m == "lasso":
        return _pipeline(Lasso(random_state=seed, **params))

    if m == "elasticnet":
        return _pipeline(ElasticNet(random_state=seed, **params))

    if m == "sgd":
        return _pipeline(SGDRegressor(random_state=seed, **params))

    if m == "huber":
        return _pipeline(HuberRegressor(**params))

    if m == "bayesianridge":
        return _pipeline(BayesianRidge(**params))

    if m == "kernelridge":
        return _pipeline(KernelRidge(**params))

    if m == "svr":
        return _pipeline(SVR(**params))

    if m == "knn":
        return _pipeline(KNeighborsRegressor(**params))

    if m == "quantile":
        return _pipeline(QuantileRegressor(**params))

    raise ValueError(f"Unknown model: {model_name}")


# -----------------------------
# Hyperparameter suggestion
# -----------------------------
def suggest_params(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
    m = model_name.lower()

    if m == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 512),
            "max_depth": trial.suggest_int("max_depth", -1, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

    if m == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1e-2, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 10.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 50.0, log=True),
            "tree_method": "hist",
        }

    if m == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 500, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 50.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "loss_function": "RMSE",
        }

    if m == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 2000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.8]),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        }

    if m == "extratrees":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 2000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.8]),
        }

    if m == "gbrt":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        }

    if m == "hgb":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-8, 10.0, log=True),
            "max_iter": trial.suggest_int("max_iter", 200, 2000),
        }

    if m == "adaboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1.0, log=True),
            "loss": trial.suggest_categorical("loss", ["linear", "square", "exponential"]),
        }

    if m == "dtree":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 40),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2", 0.3, 0.5, 0.8]),
        }

    if m == "linear":
        return {}

    if m == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-6, 1e3, log=True)}

    if m == "lasso":
        return {"alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True), "max_iter": 5000}

    if m == "elasticnet":
        return {
            "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.01, 0.99),
            "max_iter": 5000,
        }

    if m == "sgd":
        return {
            "loss": "squared_error",
            "alpha": trial.suggest_float("alpha", 1e-7, 1e-2, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"]),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
            "max_iter": trial.suggest_int("max_iter", 1000, 5000),
            "early_stopping": True,
            "validation_fraction": 0.1,
        }

    if m == "huber":
        return {
            "epsilon": trial.suggest_float("epsilon", 1.1, 2.0),
            "alpha": trial.suggest_float("alpha", 1e-7, 1e-2, log=True),
            "max_iter": 5000,
        }

    if m == "bayesianridge":
        return {
            "alpha_1": trial.suggest_float("alpha_1", 1e-7, 1e-3, log=True),
            "alpha_2": trial.suggest_float("alpha_2", 1e-7, 1e-3, log=True),
            "lambda_1": trial.suggest_float("lambda_1", 1e-7, 1e-3, log=True),
            "lambda_2": trial.suggest_float("lambda_2", 1e-7, 1e-3, log=True),
        }

    if m == "kernelridge":
        return {
            "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "polynomial", "linear"]),
            "gamma": trial.suggest_float("gamma", 1e-6, 1.0, log=True),
        }

    if m == "svr":
        return {
            "kernel": trial.suggest_categorical("kernel", ["rbf", "poly", "linear"]),
            "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
            "epsilon": trial.suggest_float("epsilon", 1e-3, 2.0, log=True),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }

    if m == "knn":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 5, 60),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_int("p", 1, 2),
        }

    if m == "quantile":
        return {
            "quantile": trial.suggest_float("quantile", 0.1, 0.9),
            "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
            "solver": "highs",
        }

    raise ValueError(f"Unknown model for suggest_params: {model_name}")


# -----------------------------
# Fit / Predict (with CatBoost categorical support)
# -----------------------------
def fit_predict(
    model_name: str,
    model,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    categorical_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = model_name.lower()
    categorical_cols = categorical_cols or []

    if m == "catboost" and len(categorical_cols) > 0:
        from catboost import Pool
        cat_indices = [X_train.columns.get_loc(c) for c in categorical_cols if c in X_train.columns]
        train_pool = Pool(X_train, y_train, cat_features=cat_indices)
        val_pool = Pool(X_val, y_val, cat_features=cat_indices)
        test_pool = Pool(X_test, y_test, cat_features=cat_indices)

        model.fit(train_pool, eval_set=val_pool, use_best_model=False)
        yhat_train = model.predict(train_pool)
        yhat_val = model.predict(val_pool)
        yhat_test = model.predict(test_pool)
        return yhat_train, yhat_val, yhat_test

    model.fit(X_train, y_train)
    return model.predict(X_train), model.predict(X_val), model.predict(X_test)


# -----------------------------
# Optuna tuning
# -----------------------------
def optuna_tune(
    model_name: str,
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_val: pd.DataFrame, y_val: np.ndarray,
    categorical_cols: Optional[List[str]],
    n_trials: int,
    seed: int,
    per_model_threads: int,
    save_trials: bool,
    run_dir: Path,
) -> Tuple[Dict[str, Any], float]:
    categorical_cols = categorical_cols or []

    def objective(trial: optuna.Trial):
        params = suggest_params(trial, model_name)
        model = build_model(model_name, params, seed=seed, per_model_threads=per_model_threads)

        _, yhat_val, _ = fit_predict(
            model_name=model_name,
            model=model,
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_val, y_test=y_val,  # dummy
            categorical_cols=categorical_cols,
        )
        return mean_squared_error(y_val, yhat_val)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_value = float(study.best_value)

    write_json(run_dir / "study_best_trial.json", {
        "best_trial_number": int(study.best_trial.number),
        "best_value": best_value,
        "best_params": best_params,
    })
    if save_trials:
        rec = []
        for t in study.trials:
            rec.append({
                "number": t.number,
                "value": t.value,
                "state": str(t.state),
                **(t.params or {}),
            })
        pd.DataFrame(rec).to_csv(run_dir / "study_trials.csv", index=False)

    return best_params, best_value


# -----------------------------
# Persistence
# -----------------------------
def save_model(model_name: str, model, run_dir: Path):
    if model_name.lower() == "catboost":
        model.save_model(str(run_dir / "model.cbm"))
    else:
        joblib.dump(model, run_dir / "model.pkl")


def done_marker(run_dir: Path) -> Path:
    return run_dir / "DONE"


# -----------------------------
# Single run (group/scheme/model)
# -----------------------------
def run_one(
    group_name: str,
    protein_cols: List[str],
    splits: TrainingSplits,
    use_gender: bool,
    gender_mode: str,
    model_name: str,
    out_dir: Path,
    data_paths: Dict[str, str],
    seed: int,
    n_trials: int,
    mode: str,
    save_trials: bool,
    per_model_threads: int,
) -> Optional[Dict[str, Any]]:
    categorical_cols: List[str] = []
    effective_gender_mode = gender_mode

    if not use_gender:
        scheme = "A_protein"
        effective_gender_mode = "none"
    else:
        scheme = f"B_protein+gender({gender_mode})"
        if gender_mode == "categorical":
            categorical_cols = ["Gender"]
        if gender_mode == "categorical" and not model_supports_categorical(model_name):
            effective_gender_mode = "numeric_forced"
            categorical_cols = []
            scheme = "B_protein+gender(numeric_forced)"

    run_dir = out_dir / safe_tag(group_name) / safe_tag(scheme) / safe_tag(model_name)
    ensure_dir(run_dir)
    done = done_marker(run_dir)

    if mode in {"skip", "update"} and done.exists():
        return None

    if mode == "overwrite":
        for p in run_dir.glob("*"):
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass

    # Data
    X_train, y_train, sid_train = build_X_y(
        splits.train, protein_cols, use_gender, gender_mode if use_gender else "numeric"
    )
    X_val, y_val, sid_val = build_X_y(
        splits.val, protein_cols, use_gender, gender_mode if use_gender else "numeric"
    )
    X_test, y_test, sid_test = build_X_y(
        splits.test, protein_cols, use_gender, gender_mode if use_gender else "numeric"
    )

    # If forced numeric, rebuild
    if use_gender and effective_gender_mode == "numeric_forced":
        X_train, y_train, sid_train = build_X_y(splits.train, protein_cols, True, "numeric")
        X_val, y_val, sid_val = build_X_y(splits.val, protein_cols, True, "numeric")
        X_test, y_test, sid_test = build_X_y(splits.test, protein_cols, True, "numeric")

    # Config
    config = {
        "group": group_name,
        "scheme": scheme,
        "use_gender": use_gender,
        "requested_gender_mode": gender_mode if use_gender else "none",
        "effective_gender_mode": effective_gender_mode,
        "categorical_cols": categorical_cols,
        "model": model_name,
        "seed": seed,
        "n_trials": n_trials,
        "n_features": int(X_train.shape[1]),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "data_paths": data_paths,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "per_model_threads": per_model_threads,
    }
    write_json(run_dir / "config.json", config)

    # Tune
    best_params, best_val_mse = optuna_tune(
        model_name=model_name,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        categorical_cols=categorical_cols,
        n_trials=n_trials,
        seed=seed,
        per_model_threads=per_model_threads,
        save_trials=save_trials,
        run_dir=run_dir,
    )
    write_json(run_dir / "best_params.json", best_params)

    # Fit final on train
    model = build_model(model_name, best_params.copy(), seed=seed, per_model_threads=per_model_threads)
    yhat_train, yhat_val, yhat_test = fit_predict(
        model_name=model_name,
        model=model,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        categorical_cols=categorical_cols
    )

    # Metrics
    met_train = regression_metrics(y_train, yhat_train)
    met_val = regression_metrics(y_val, yhat_val)
    met_test = regression_metrics(y_test, yhat_test)
    write_json(run_dir / "metrics_train.json", met_train)
    write_json(run_dir / "metrics_val.json", met_val)
    write_json(run_dir / "metrics_test.json", met_test)

    # Predictions
    def _save_pred(path: Path, sid: Optional[pd.Series], y: np.ndarray, yhat: np.ndarray):
        dfp = pd.DataFrame({
            "sid1": sid.values if sid is not None else np.arange(len(y)),
            "y_true": y,
            "y_pred": yhat
        })
        dfp.to_csv(path, index=False)

    _save_pred(run_dir / "predictions_train.csv", sid_train, y_train, yhat_train)
    _save_pred(run_dir / "predictions_val.csv", sid_val, y_val, yhat_val)
    _save_pred(run_dir / "predictions_test.csv", sid_test, y_test, yhat_test)

    # Save model
    save_model(model_name, model, run_dir)

    # Plot
    plot_actual_pred_and_residual(
        y_train, yhat_train,
        y_val, yhat_val,
        y_test, yhat_test,
        title_prefix=f"{group_name} | {scheme} | {model_name} (best_val_MSE={best_val_mse:.4f})",
        out_png=run_dir / "plot.png"
    )

    done.write_text("OK\n", encoding="utf-8")

    return {
        "group": group_name,
        "scheme": scheme,
        "use_gender": use_gender,
        "effective_gender_mode": effective_gender_mode,
        "model": model_name,
        "n_features": int(X_train.shape[1]),
        "best_val_mse_optuna": best_val_mse,
        "train_MSE": met_train["MSE"],
        "val_MSE": met_val["MSE"],
        "test_MSE": met_test["MSE"],
        "run_dir": str(run_dir),
    }


# -----------------------------
# Group runner (executed inside worker process)
# -----------------------------
def run_group_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Worker entry. Payload contains:
    - group_name, protein_cols
    - file paths, out_dir, etc.
    """
    # limit inner threads in this process
    set_global_thread_env(payload["per_model_threads"])
    set_seed(payload["seed"])

    group_name = payload["group_name"]
    protein_cols = payload["protein_cols"]

    # Load splits inside worker to avoid sending huge DataFrames across processes
    splits = load_splits(payload["train_csv"], payload["val_csv"], payload["test_csv"])

    out_dir = Path(payload["out_dir"])
    models: List[str] = payload["models"]

    data_paths = {
        "train_csv": payload["train_csv"],
        "val_csv": payload["val_csv"],
        "test_csv": payload["test_csv"],
        "groups_json": payload["groups_json"],
    }

    results = []
    errors = []

    # Scheme A
    for model_name in models:
        try:
            res = run_one(
                group_name=group_name,
                protein_cols=protein_cols,
                splits=splits,
                use_gender=False,
                gender_mode="numeric",
                model_name=model_name,
                out_dir=out_dir,
                data_paths=data_paths,
                seed=payload["seed"],
                n_trials=payload["n_trials"],
                mode=payload["mode"],
                save_trials=payload["save_trials"],
                per_model_threads=payload["per_model_threads"],
            )
            if res is not None:
                results.append(res)
        except Exception as e:
            errors.append(f"A/{model_name}: {e}")

    # Scheme B: numeric/categorical
    for gender_mode in ["numeric", "categorical"]:
        for model_name in models:
            try:
                res = run_one(
                    group_name=group_name,
                    protein_cols=protein_cols,
                    splits=splits,
                    use_gender=True,
                    gender_mode=gender_mode,
                    model_name=model_name,
                    out_dir=out_dir,
                    data_paths=data_paths,
                    seed=payload["seed"],
                    n_trials=payload["n_trials"],
                    mode=payload["mode"],
                    save_trials=payload["save_trials"],
                    per_model_threads=payload["per_model_threads"],
                )
                if res is not None:
                    results.append(res)
            except Exception as e:
                errors.append(f"B({gender_mode})/{model_name}: {e}")

    return {"group": group_name, "n_results": len(results), "n_errors": len(errors), "errors": errors}


# -----------------------------
# Summary builder
# -----------------------------
def rebuild_summary_from_disk(out_dir: str | Path):
    out_dir = Path(out_dir)
    rows = []
    for done in out_dir.rglob("DONE"):
        run_dir = done.parent
        try:
            cfg = read_json(run_dir / "config.json")
            mt = read_json(run_dir / "metrics_train.json")
            mv = read_json(run_dir / "metrics_val.json")
            mte = read_json(run_dir / "metrics_test.json")
            best_params_path = run_dir / "best_params.json"
            best_params = read_json(best_params_path) if best_params_path.exists() else {}
            row = {
                "group": cfg.get("group"),
                "scheme": cfg.get("scheme"),
                "use_gender": cfg.get("use_gender"),
                "requested_gender_mode": cfg.get("requested_gender_mode"),
                "effective_gender_mode": cfg.get("effective_gender_mode"),
                "model": cfg.get("model"),
                "seed": cfg.get("seed"),
                "n_trials": cfg.get("n_trials"),
                "n_features": cfg.get("n_features"),
                "train_MSE": mt.get("MSE"), "train_MAE": mt.get("MAE"), "train_Pearson": mt.get("Pearson"), "train_R2": mt.get("R2"),
                "val_MSE": mv.get("MSE"), "val_MAE": mv.get("MAE"), "val_Pearson": mv.get("Pearson"), "val_R2": mv.get("R2"),
                "test_MSE": mte.get("MSE"), "test_MAE": mte.get("MAE"), "test_Pearson": mte.get("Pearson"), "test_R2": mte.get("R2"),
                "run_dir": str(run_dir),
                "plot_path": str(run_dir / "plot.png"),
                "model_path": str(run_dir / ("model.cbm" if str(cfg.get("model")).lower() == "catboost" else "model.pkl")),
                "best_params": json.dumps(best_params, ensure_ascii=False),
            }
            rows.append(row)
        except Exception:
            continue

    if len(rows) == 0:
        return

    df = pd.DataFrame(rows).sort_values(["group", "scheme", "model"], ascending=True)
    df.to_csv(out_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")

    best_overall = df.sort_values(["group", "val_MSE"], ascending=True).groupby("group", as_index=False).head(1)
    best_overall.to_csv(out_dir / "best_overall_per_group.csv", index=False, encoding="utf-8-sig")

    best_A = df[df["use_gender"] == False].sort_values(["group", "val_MSE"], ascending=True).groupby("group", as_index=False).head(1)
    best_A.to_csv(out_dir / "best_schemeA_per_group.csv", index=False, encoding="utf-8-sig")

    best_B = df[df["use_gender"] == True].sort_values(["group", "val_MSE"], ascending=True).groupby("group", as_index=False).head(1)
    best_B.to_csv(out_dir / "best_schemeB_per_group.csv", index=False, encoding="utf-8-sig")


# -----------------------------
# Orchestrator
# -----------------------------
def orchestrate(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    groups_json: str,
    out_dir: str,
    seed: int,
    n_trials: int,
    mode: str,
    save_trials: bool,
    n_workers: int,
    per_model_threads: int,
    only_models: Optional[List[str]],
    only_groups: Optional[List[str]],
):
    ensure_dir(out_dir)

    protein_groups = load_protein_groups(groups_json)
    if only_groups:
        protein_groups = {k: v for k, v in protein_groups.items() if k in set(only_groups)}
        missing = [g for g in only_groups if g not in protein_groups]
        if missing:
            print(f"[Warn] Some specified groups not found: {missing}")

    models = only_models or [
        "lightgbm", "xgboost", "catboost",
        "rf", "extratrees", "gbrt", "hgb", "adaboost", "dtree",
        "linear", "ridge", "lasso", "elasticnet", "sgd", "huber", "bayesianridge",
        "kernelridge", "svr", "knn",
        "quantile",
    ]

    print(f"Total groups to run: {len(protein_groups)}")
    print(f"Using workers: {n_workers} | per-model threads inside process: {per_model_threads}")
    print(f"Mode: {mode} | n_trials: {n_trials}")

    payloads = []
    for group_name, protein_cols in protein_groups.items():
        payloads.append({
            "group_name": group_name,
            "protein_cols": protein_cols,
            "train_csv": train_csv,
            "val_csv": val_csv,
            "test_csv": test_csv,
            "groups_json": groups_json,
            "out_dir": out_dir,
            "models": models,
            "seed": seed,
            "n_trials": n_trials,
            "mode": mode,
            "save_trials": save_trials,
            "per_model_threads": per_model_threads,
        })

    # ProcessPool: safest for CPU heavy workloads + avoids GIL
    t0 = time.time()
    errors_total = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_group_worker, p): p["group_name"] for p in payloads}
        for fut in as_completed(futures):
            g = futures[fut]
            try:
                r = fut.result()
                errors_total += r["n_errors"]
                if r["n_errors"] > 0:
                    print(f"[Group {g}] done with errors={r['n_errors']}")
                    for msg in r["errors"][:10]:
                        print(f"  - {msg}")
                    if r["n_errors"] > 10:
                        print(f"  ... ({r['n_errors']-10} more)")
                else:
                    print(f"[Group {g}] done OK.")
            except Exception as e:
                errors_total += 1
                print(f"[Group {g}] FAILED: {e}")

    # rebuild global summaries from disk
    rebuild_summary_from_disk(out_dir)

    dt = time.time() - t0
    print("\n========== ALL DONE ==========")
    print(f"Elapsed seconds: {dt:.1f}")
    print(f"Total group-level errors: {errors_total}")
    print(f"Global summary: {Path(out_dir) / 'summary_metrics.csv'}")


# ---------------------------
# Args
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Age regression with Optuna tuning; group-parallel; resume/skip; saves artifacts per run.")
    p.add_argument('--train-data', type=str, required=True)
    p.add_argument('--val-data', type=str, required=True)
    p.add_argument('--test-data', type=str, required=True)
    p.add_argument('--groups-json', type=str, required=True)

    p.add_argument('--outdir', type=str, required=True)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--n-trials", type=int, default=50)

    p.add_argument(
        "--mode",
        type=str,
        default="skip",
        choices=["skip", "overwrite", "update"],
        help="skip: skip if DONE exists; overwrite: recompute; update: same as skip for DONE runs",
    )
    p.add_argument("--save-trials", type=bool, default=True, help="Save Optuna trials CSV per run (can be large)")

    # Parallel
    p.add_argument("--n-workers", type=int, default=10, help="Group-level parallelism workers (processes).")
    p.add_argument(
        "--per-model-threads",
        type=int,
        default=1,
        help="Threads used inside each model fit (n_jobs/thread_count). Keep low to avoid CPU oversubscription.",
    )

    # Optional filters
    p.add_argument("--only-models", type=str, default="", help="Comma-separated model names to run")
    p.add_argument("--only-groups", type=str, default="", help="Comma-separated group keys to run")

    return p.parse_args()


# ---------------------------
# Entry
# ---------------------------
def main():
    args = parse_args()

    # Set env in main as well (workers also set it)
    set_global_thread_env(args.per_model_threads)
    set_seed(args.random_state)

    only_models = [m.strip() for m in args.only_models.split(",") if m.strip()] if args.only_models else None
    only_groups = [g.strip() for g in args.only_groups.split(",") if g.strip()] if args.only_groups else None

    orchestrate(
        train_csv=args.train_data,
        val_csv=args.val_data,
        test_csv=args.test_data,
        groups_json=args.groups_json,
        out_dir=args.outdir,
        seed=args.random_state,
        n_trials=args.n_trials,
        mode=args.mode,
        save_trials=args.save_trials,
        n_workers=args.n_workers,
        per_model_threads=args.per_model_threads,
        only_models=only_models,
        only_groups=only_groups,
    )


if __name__ == "__main__":
    main()
