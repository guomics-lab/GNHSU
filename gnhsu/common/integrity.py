"""Content hashes and validation of the registered model sources."""

import hashlib
import json

from gnhsu.common.paths import ROOT, filesystem_path


def sha256(path):
    with filesystem_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_model_inputs():
    manifest = json.loads((ROOT / "audit/SOURCE_MANIFEST.json").read_text())
    for row in manifest["files"]:
        relative = row["path"]
        if relative == "code/final_pipeline/infer_three_source_stack.py":
            relative = "gnhsu/historical/infer_three_source_stack.py"
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or sha256(path) != row["sha256"]:
            raise RuntimeError(f'Input integrity check failed: {row["path"]}')
    return len(manifest["files"])
