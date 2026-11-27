"""Register the audited new Conventional component without changing history."""


from gnhsu.common.integrity import sha256 as sha
import json

from gnhsu.common.paths import ROOT
OUT = ROOT / "retraining_20261126"


def main():
    audit = json.loads((OUT / "RETRAINING_AUDIT.json").read_text())
    plan = json.loads((OUT / "TRAIN_PLAN.json").read_text())
    if not (audit["same_model_after_reload"] and audit["same_model_after_independent_refit"]):
        raise RuntimeError("The regenerated model has not passed repeatability checks")
    if sha(OUT / "TRAIN_PLAN.json") != audit["training_plan_sha256"]:
        raise RuntimeError("Training plan checksum mismatch")
    checks = {
        ROOT / audit["model_path"]: audit["model_sha256"],
        ROOT / "gnhsu/training/retrain_conventional_strict.py": plan["code_sha256"],
        ROOT / "gnhsu/training/delivered_strict_candidates.py": plan["candidate_code_sha256"],
    }
    for path, expected in checks.items():
        if sha(path) != expected:
            raise RuntimeError(f"Checksum mismatch: {path.name}")
    registry = json.loads((ROOT / "models/MODEL_REGISTRY.json").read_text())
    entry = next(m for m in registry["models"] if m["organ"] == "conventional")
    entry["current_strict_override"] = {
        "model_path": audit["model_path"],
        "model_sha256": audit["model_sha256"],
        "reference_predictions": "retraining_20261126/regenerated_strict_predictions.csv",
        "origin": "new independent refit from delivered strict candidate recipe",
        "selected_model": audit["selected_model"],
        "historical_equivalence": audit["historical_strict_predictions_reproduced_within_1e_5"],
    }
    registry["branch"] = "regenerated_20261126"
    registry["historical_registry_overwritten"] = False
    target = OUT / "MODEL_REGISTRY_REGENERATED.json"
    target.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(json.dumps({"registry_sha256": sha(target), "models": len(registry["models"])}))


if __name__ == "__main__":
    main()
