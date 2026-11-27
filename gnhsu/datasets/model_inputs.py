"""Read the archived model splits in the registered order."""

from dataclasses import dataclass

import pandas as pd

from gnhsu.common.paths import ROOT


MODEL_INPUTS = ROOT / "data/model_inputs"
SPLIT_NAMES = {"train": "NL_train", "val": "NL_sample_final", "test": "FH_sample_final"}


def replay_split_paths():
    return {split: MODEL_INPUTS / f"{name}.csv" for split, name in SPLIT_NAMES.items()}


def read_replay_splits():
    return {
        split: pd.read_csv(path, dtype={"sid1": str})
        for split, path in replay_split_paths().items()
    }


@dataclass
class TrainingSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
