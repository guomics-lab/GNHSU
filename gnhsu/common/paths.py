"""Locations shared by the checkout and its staged working copy."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def filesystem_path(path):
    if os.name != "nt":
        return path
    prefix = "\\\\?\\"
    name = str(path)
    if name.startswith(prefix):
        return path
    if name.startswith("\\\\"):
        return Path(prefix + "UNC\\" + name[2:])
    return Path(prefix + name)


