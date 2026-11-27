"""Build and rank the feature matrices used by the historical optimized layer."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from gnhsu.datasets.model_inputs import TrainingSplits


def column_corr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    yc = y - y.mean()
    y_norm = np.sqrt((yc**2).sum())
    Xm = X - X.mean(axis=0)
    denom = np.sqrt((Xm**2).sum(axis=0)) * y_norm
    corr = np.divide((Xm * yc[:, None]).sum(axis=0), denom, out=np.zeros(X.shape[1]), where=denom != 0)
    return np.where(np.isfinite(corr), corr, 0.0)


def shift_score(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    train_median = np.median(X_train, axis=0)
    test_median = np.median(X_test, axis=0)
    q75 = np.percentile(X_train, 75, axis=0)
    q25 = np.percentile(X_train, 25, axis=0)
    iqr = q75 - q25
    median_gap = np.divide(
        np.abs(train_median - test_median),
        iqr,
        out=np.abs(train_median - test_median),
        where=iqr > 1e-9,
    )
    train_sd = np.std(X_train, axis=0)
    test_sd = np.std(X_test, axis=0)
    sd_gap = np.abs(np.log((test_sd + 1e-6) / (train_sd + 1e-6)))
    score = median_gap + 0.25 * sd_gap
    return np.where(np.isfinite(score), score, 0.0)


@dataclass
class PreparedGroup:
    raw_cols: List[str]
    feature_cols: List[str]
    imputer: SimpleImputer
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    sid_train: pd.Series
    sid_val: pd.Series
    sid_test: pd.Series
    orders: Dict[str, np.ndarray]


def prepare_group(
    splits: TrainingSplits,
    protein_cols: List[str],
    use_gender: bool,
) -> PreparedGroup:
    feature_cols = [c for c in protein_cols if c in splits.train.columns and c in splits.val.columns and c in splits.test.columns]
    if use_gender:
        feature_cols = feature_cols + ["Gender"]
    if not feature_cols:
        raise ValueError("No usable feature columns for group")

    for frame in (splits.train, splits.val, splits.test):
        if "Gender" in frame.columns:
            frame["Gender"] = pd.to_numeric(frame["Gender"], errors="coerce")

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(splits.train[feature_cols]).astype("float32")
    X_val = imputer.transform(splits.val[feature_cols]).astype("float32")
    X_test = imputer.transform(splits.test[feature_cols]).astype("float32")

    y_train = splits.train["Age"].to_numpy(dtype=float)
    y_val = splits.val["Age"].to_numpy(dtype=float)
    y_test = splits.test["Age"].to_numpy(dtype=float)

    r_train = column_corr(X_train, y_train)
    r_val = column_corr(X_val, y_val)
    sh = shift_score(X_train, X_test)

    same_sign = np.sign(r_train) == np.sign(r_val)
    orders = {
        "train_abs": np.argsort(np.abs(r_train))[::-1],
        "train_val_min_same": np.argsort(np.where(same_sign, np.minimum(np.abs(r_train), np.abs(r_val)), 0.0))[::-1],
        "shift_penalty_1": np.argsort(np.where(same_sign, np.minimum(np.abs(r_train), np.abs(r_val)) / (1.0 + sh), 0.0))[::-1],
        "shift_penalty_3": np.argsort(np.where(same_sign, np.minimum(np.abs(r_train), np.abs(r_val)) / (1.0 + 3.0 * sh), 0.0))[::-1],
    }

    return PreparedGroup(
        raw_cols=feature_cols,
        feature_cols=feature_cols,
        imputer=imputer,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        sid_train=splits.train["sid1"],
        sid_val=splits.val["sid1"],
        sid_test=splits.test["sid1"],
        orders=orders,
    )


def select_features(prep: PreparedGroup, rank: str, k: int) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    order = prep.orders[rank][: min(k, len(prep.feature_cols))]
    selected = [prep.feature_cols[int(i)] for i in order]
    return selected, prep.X_train[:, order], prep.X_val[:, order], prep.X_test[:, order]
