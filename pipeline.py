"""Run the GNHSU reproducibility workflows in a separate working directory."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys


from gnhsu.common.integrity import sha256
from gnhsu.common.paths import filesystem_path


REPO = Path(__file__).resolve().parent

TARGETS = (
    "qc", "proteomics", "deswan", "permutations", "robustness",
    "clinical", "models", "training", "supplementary", "july",
    "abundance", "training-legacy", "training-optimized", "training-search",
)
DEFAULT_TARGETS = (
    "abundance", "qc", "proteomics", "deswan", "clinical", "models", "training", "supplementary", "permutations",
)


def verify_archive(archive):
    reference = (REPO / "archive-manifest.sha256").read_text(encoding="ascii").strip()
    if sha256(archive / "MANIFEST.tsv") != reference:
        raise ValueError("The archive manifest does not match this code release.")
    seen = set()
    with (archive / "MANIFEST.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            rel = PurePosixPath(row["path"])
            if (rel.is_absolute() or ".." in rel.parts or "\\" in row["path"]
                    or ":" in row["path"] or not rel.parts
                    or rel.parts[0] not in {"controlled", "release_candidate"}
                    or rel.parts[0] != row["access_group"] or rel in seen):
                raise ValueError(f"Invalid manifest path: {rel}")
            seen.add(rel)
            path = archive.joinpath(*rel.parts)
            if (not path.resolve().is_relative_to(archive)
                    or filesystem_path(path).stat().st_size != int(row["bytes"])
                    or sha256(path) != row["sha256"]):
                raise ValueError(f"Archive integrity check failed: {rel}")
    if not seen:
        raise ValueError("Archive manifest contains no files.")
    physical = filesystem_path(archive)
    actual = {
        PurePosixPath(path.relative_to(physical).as_posix())
        for group in ("controlled", "release_candidate")
        for path in (physical / group).rglob("*")
        if path.is_file()
    }
    if seen != actual:
        raise ValueError("The archive contains unregistered or missing payload files.")
    print(f"Verified {len(seen)} archived files.", flush=True)
    return seen


def prepare(archive, work, entries):
    for base in (archive, REPO):
        if work.is_relative_to(base) or base.is_relative_to(work):
            raise ValueError("The work directory must be separate from the archive and code.")
    stamp = work / ".gnhsu-work"
    files = sorted((REPO / "gnhsu").rglob("*.py")) + sorted((REPO / "gnhsu").rglob("*.R"))
    digests = [sha256(archive / "MANIFEST.tsv"), sha256(Path(__file__)), *map(sha256, files)]
    names = [path.relative_to(REPO).as_posix() for path in files]
    signature = hashlib.sha256("".join([*names, *digests]).encode("utf-8")).hexdigest()
    if work.exists() and any(work.iterdir()):
        if not stamp.is_file() or stamp.read_text(encoding="ascii") != signature:
            raise ValueError("Use an empty work directory or an existing workspace for this release.")
        print("Reusing this release's working copy.", flush=True)
        return
    work.mkdir(parents=True, exist_ok=True)
    for rel in sorted(entries):
        if rel.parts[0] == "controlled":
            target = filesystem_path(work).joinpath(*rel.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(filesystem_path(archive).joinpath(*rel.parts), target)
    shutil.copytree(
        REPO / "gnhsu", filesystem_path(work) / "revision/gnhsu",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    stamp.write_text(signature, encoding="ascii")


def run_target(target, work, rscript, groups, permutations=False, trials=50, search_models=""):
    root = work / "revision"
    original = work / "original"
    deswan = work / "deswan_archive"
    deswan_results = root / "manuscript_261010/figure3_deswan"
    legacy = work / "legacy/model_260429"
    reconstructed = root / "historical_reconstruction"

    def run(module, *args):
        print(f"[{target}] {module}", flush=True)
        env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", PYTHONPATH=str(root))
        subprocess.run(
            [sys.executable, "-m", module, *map(str, args)],
            cwd=root, env=env, check=True,
        )

    def published(module, *args):
        run(module, "--source-root", original, *args)

    if target == "abundance":
        published("gnhsu.datasets.prepare_abundance", "--output", root / "upstream_reproduction/abundance")
    elif target == "qc":
        published("gnhsu.evaluation.verify_manuscript_workflow_qc")
        published("gnhsu.workflows.reproduce_upstream_panels", "--section", "replicates")
        published("gnhsu.workflows.reproduce_upstream_panels", "--section", "heatmap")
    elif target == "proteomics":
        published("gnhsu.workflows.reproduce_proteomics_panels")
    elif target in {"deswan", "permutations"}:
        if target == "permutations":
            published("gnhsu.evaluation.reproduce_manuscript_deswan", "--archive", deswan, "--permutations")
        else:
            published("gnhsu.evaluation.reproduce_manuscript_deswan", "--archive", deswan,
                      *(("--permutations",) if permutations else ()))
            published(
                "gnhsu.workflows.reproduce_manuscript_deswan_trajectories",
                "--archive", deswan, "--rscript", rscript,
            )
        run("gnhsu.workflows.render_manuscript_deswan", "--archive", deswan)
    elif target == "robustness":
        published(
            "gnhsu.evaluation.audit_deswan_permutation_robustness",
            "--reference", deswan_results, "--output", deswan_results / "permutation_robustness",
        )
    elif target == "clinical":
        published(
            "gnhsu.evaluation.verify_october_model_binaries", "--legacy-root", legacy,
            "--output", root / "manuscript_261010/agegap/BINARY_REPLAY.json",
        )
        for script in (
            "gnhsu.evaluation.verify_manuscript_agegap", "gnhsu.workflows.reproduce_manuscript_figure4",
            "gnhsu.workflows.reproduce_manuscript_figure5", "gnhsu.workflows.reproduce_manuscript_figure6",
            "gnhsu.workflows.reproduce_manuscript_figure6e", "gnhsu.evaluation.verify_manuscript_methods",
        ):
            published(script)
    elif target == "models":
        run("gnhsu.evaluation.reproduce_models", "--mode", "frozen")
        run("gnhsu.evaluation.reproduce_models", "--mode", "model", "--branch", "reconstructed")
    elif target == "training":
        run("gnhsu.training.reconstruct_historical_strict")
        run("gnhsu.evaluation.verify_model_training")
        report = json.loads(
            (reconstructed / "training_verification/TRAINING_VERIFICATION.json").read_text()
        )
        if report["weight_matches"] != 15 or report["strict_refit_passes"] != 15:
            raise RuntimeError("A registered training check failed.")
        run("gnhsu.evaluation.reproduce_models", "--mode", "model", "--branch", "reconstructed")
    elif target == "training-search":
        inputs = root / "data/model_inputs"
        run("gnhsu.training.tune_legacy_clock",
            "--train-data", inputs / "NL_train.csv",
            "--val-data", inputs / "NL_val.csv",
            "--test-data", work / "legacy/data_20260423/FH_test.csv",
            "--groups-json", inputs / "protein_groups.json",
            "--outdir", root / "results/legacy_search",
            "--n-workers", "1", "--n-trials", trials, "--only-groups", groups,
            "--only-models", search_models)
    elif target == "training-legacy":
        run("gnhsu.training.refit_legacy", "--output", root / "results/legacy_refit/REPLAY.json",
            *(("--organs", *groups.split(",")) if groups else ()))
    elif target == "training-optimized":
        inputs = root / "data/model_inputs"
        out = root / "results/optimized_training"
        run("gnhsu.training.train_optimized_age_clock",
            "--train-data", inputs / "NL_train.csv",
            "--val-data", inputs / "NL_sample_final.csv",
            "--test-data", inputs / "FH_sample_final.csv",
            "--groups-json", inputs / "protein_groups.json",
            "--outdir", out, "--schemes", "protein_gender", "--only-groups",
            groups or ",".join("all" if name == "conventional" else name
                               for name in sorted(p.name for p in (root / "models/three_source_stack").iterdir()
                                                  if p.is_dir())))
        run("gnhsu.evaluation.verify_optimized_training", "--output", out)
    elif target == "supplementary":
        published("gnhsu.evaluation.verify_remaining_figures", "--legacy-root", legacy)
    elif target == "july":
        run("gnhsu.evaluation.reproduce_models", "--mode", "frozen")
        run("gnhsu.evaluation.reproduce_models", "--mode", "model", "--branch", "reconstructed")
        run("gnhsu.workflows.legacy.reproduce_scientific_results", "--branch", "reconstructed")
        run("gnhsu.workflows.legacy.reproduce_longitudinal_from_models")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--work", type=Path, default=REPO.parent / "gnhsu_work")
    parser.add_argument("--target", action="append", choices=("all", *TARGETS))
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable or command")
    parser.add_argument("--training-groups", default="", help="Comma-separated historical group keys")
    parser.add_argument("--training-models", default="", help="Comma-separated estimators for historical tuning")
    parser.add_argument("--trials", type=int, default=50, help="Trials per model in the historical search")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    archive = args.archive.resolve()
    entries = verify_archive(archive)
    if args.verify_only:
        return
    work = args.work.resolve()
    prepare(archive, work, entries)
    targets = args.target or ["all"]
    if "all" in targets:
        targets = [*DEFAULT_TARGETS, *(target for target in targets if target not in ("all", *DEFAULT_TARGETS))]
    targets = list(dict.fromkeys(targets))
    combined_permutations = "deswan" in targets and "permutations" in targets
    if combined_permutations:
        targets.remove("permutations")
    journal = work / "PIPELINE_RUN.json"
    report = {"requested_targets": args.target or ["all"], "completed_targets": [], "status": "running"}
    try:
        for target in targets:
            run_target(target, work, args.rscript, args.training_groups,
                       permutations=combined_permutations, trials=args.trials, search_models=args.training_models)
            report["completed_targets"].append(target)
            if target == "deswan" and combined_permutations:
                report["completed_targets"].append("permutations")
            journal.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except Exception:
        report["status"] = "failed"
        report["failed_target"] = target
        raise
    else:
        report["status"] = "complete"
    finally:
        journal.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
