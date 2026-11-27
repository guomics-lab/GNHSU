"""Load historical tuning splits and prepare ordered model features."""

import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gnhsu.datasets.model_inputs import TrainingSplits


def load_splits(train_csv: str, val_csv: str, test_csv: str) -> TrainingSplits:
    train = pd.read_csv(train_csv)
    val = pd.read_csv(val_csv)
    test = pd.read_csv(test_csv)
    return TrainingSplits(train=train, val=val, test=test)


def load_protein_groups(json_path: str) -> Dict[str, List[str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        groups = json.load(f)
    return groups


def build_X_y(
    df: pd.DataFrame,
    protein_cols: List[str],
    use_gender: bool,
    gender_mode: str,  # "numeric"|"categorical"
    target_col: str = "Age",
    gender_col: str = "Gender",
    id_col: str = "sid1",
) -> Tuple[pd.DataFrame, np.ndarray, Optional[pd.Series]]:
    keep_proteins = [c for c in protein_cols if c in df.columns]
    if len(keep_proteins) == 0:
        raise ValueError("No protein columns found in dataframe for this group.")

    feature_cols = keep_proteins.copy()
    if use_gender:
        if gender_col not in df.columns:
            raise ValueError(f"{gender_col} not found in dataframe.")
        feature_cols.append(gender_col)

    feature_cols = [c for c in feature_cols if c not in (id_col, target_col)]

    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=float)
    sid = df[id_col] if id_col in df.columns else None

    if use_gender:
        if gender_mode == "numeric":
            X[gender_col] = pd.to_numeric(X[gender_col], errors="coerce").astype(float)
        elif gender_mode == "categorical":
            X[gender_col] = X[gender_col].astype("category")
        else:
            raise ValueError("gender_mode must be 'numeric' or 'categorical'")

    return X, y, sid
