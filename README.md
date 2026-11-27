# GNHSU urinary proteomics and organ age modelling

This project contains the analysis, training, evaluation and figure code for the
GNHSU urinary proteomics study. The companion data archive contains the study
inputs, trained estimators, source tables and archived figures. See the
submission review below for the verification boundary and unresolved manuscript
items.

## Environments

Python 3.11.7 and R 4.5.2 on 64-bit Windows were used for verification.
[requirements.txt](requirements.txt) is the single Python dependency list for
all workflows, including Optuna training. [renv.lock](renv.lock) is the single
R environment declaration. The included R LOESS calculation uses base R and
stats from R 4.5.2. Its lockfile therefore has no external package entries.
The verified R session used Windows UCRT, LAPACK 3.12.1 and the C locale.

Create a Python environment and activate it using the command for your shell.
In PowerShell, use `.venv\Scripts\Activate.ps1`. In a POSIX shell, use
`source .venv/bin/activate`.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip check
Rscript --version
```

Set Rscript on PATH or supply its executable with `--rscript`. The workflows
use CPU computation. Allow at least 5 GiB of free space for a working copy and
its results, in addition to the archive and runtime environments. Serialized
estimators are version-sensitive. Use the registered archive and verify its
hashes before loading the models.

## Run the pipeline

The following commands assume this checkout and the extracted companion archive
are sibling directories.

```sh
python pipeline.py --archive ../GNHSU_zenodo_20261127 --verify-only
python pipeline.py --archive ../GNHSU_zenodo_20261127 --work ../gnhsu_work
```

The default run prepares abundance tables, checks QC and proteomics checkpoints,
reconstructs Figure 3 with both cohorts' original 100-permutation scans, verifies
the October models, computes Figures 4–6, audits the three-source models and
strict refits, and checks supplementary source tables. It verifies the archive
manifest and all payload hashes before copying inputs into the work directory.
Outputs and `PIPELINE_RUN.json` are written inside that directory. The journal
reports completed stages and the failing stage if a subprocess exits with an
error. Use a new work directory after changing source files or the input archive.

| Target | Computation |
| --- | --- |
| `abundance` | Batch-pool and plate-pool ratio correction from the protein-by-run workbook. |
| `qc` | Pooled QC, replicate correlations and CVs, and cohort heatmaps. |
| `proteomics` | Longitudinal proteomics and the earlier pre-October age-wave checkpoint. |
| `deswan` | October urine and serum scans, R LOESS, cross-cohort checks and Figure 3/S4 assembly. |
| `permutations` | Both cohorts' historical permutation counts. Combined with `deswan` in the default run. |
| `clinical` | Historical protein-only binary inference, calibrated age gaps and Figures 4–6. |
| `models` | Frozen component arithmetic and binary inference for all 15 three-source ensembles. |
| `training` | Conventional component reconstruction, five active strict-component refits and 15 weight-search checks. |
| `supplementary` | Supplementary source tables, legacy importance and split metrics. |
| `training-optimized` | Historical optimized-layer fitting and comparison with frozen outputs. |
| `training-legacy` | Refits of the selected legacy estimators and their per-split error report. |
| `training-search` | Original Optuna search with `--trials` trials per model, default 50. |
| `robustness` | Expanded joint and stratified permutation sensitivity analyses. |
| `july` | Earlier manuscript diagnostic branch, including longitudinal fits. |

Select targets with repeated `--target` arguments. The historical training
extensions write separate result directories. The optimized replay has three
comparisons outside its declared tolerance when all organs are requested. Its
verification command exits with an error and preserves the comparison report.

```sh
python pipeline.py --archive ../GNHSU_zenodo_20261127 --work ../gnhsu_liver --target training-optimized --training-groups liver
python pipeline.py --archive ../GNHSU_zenodo_20261127 --work ../gnhsu_refits --target training-legacy --training-groups liver,brain
python pipeline.py --archive ../GNHSU_zenodo_20261127 --work ../gnhsu_search --target training-search --training-groups adrenalgland --training-models svr --trials 2
```

The search uses the original chronological-age training and validation subsets.
Two trials check the entry point. Historical runs used 50 trials. The inference
and figure acceptance run uses the frozen archive to establish the original
published checkpoints.

## Source layout

| Directory | Responsibility |
| --- | --- |
| [gnhsu/datasets](gnhsu/datasets) | Abundance correction, participant selection, age-gap calibration, extreme groups and training matrices. |
| [gnhsu/training](gnhsu/training) | Estimator fitting, historical Optuna search and reconstructed strict models. |
| [gnhsu/evaluation](gnhsu/evaluation) | Statistical inference, prediction checks, DE-SWAN and manuscript evaluation. |
| [gnhsu/figures](gnhsu/figures) | Table-driven renderers and shared PDF and PNG export settings. |
| [gnhsu/workflows](gnhsu/workflows) | Analysis entry points connecting prepared data, fitting, evaluation and figures. |
| [gnhsu/provenance](gnhsu/provenance) | Candidate model registration and source and figure checksums. |
| [gnhsu/common](gnhsu/common) | Portable paths, shared hashes and registered-input validation. |
| [gnhsu/historical](gnhsu/historical) | Byte-preserved historical inference helper. |

The historical manifest identifies the inference source by its earlier
`code/final_pipeline/infer_three_source_stack.py` path. The integrity checker
maps that one entry to `gnhsu/historical/infer_three_source_stack.py` and
verifies its original SHA-256 digest. Model, input and archive payload hashes
remain recorded in the accompanying archive. All other code references use
the current package layout.


## Reproducibility and submission review

### Analysis checkpoints

| Checkpoint | Evidence and release interpretation |
| --- | --- |
| Abundance normalization | The historical batch-pool and plate-pool corrections are executable from the archived protein abundance matrix and metadata. Matrix dimensions, sample IDs, missingness, and all retained numeric cells are compared to the original CSV files. |
| Figure 3 and Supplementary Figure 4 | The package includes the participant-selection inputs, Python DE-SWAN scan, and base-R LOESS code. The source tables, cohort comparisons and plots were checked against the archived inputs. Both cohorts reproduced all 7,200 historical permutation-window counts. The October participant-level scan gives 455 and 81 significant proteins at ages 72 and 85. The earlier checkpoint verified by `proteomics` gives 555 and 78. A separate target runs the expanded permutation sensitivity analyses. |
| Figures 4–6 | The October panels depend on a historical **protein-only** prediction checkpoint and disease-free split-wise calibration. Binary inference for all 18 historical models reproduces 54,090 archived predictions. The later three-source **protein-plus-Gender** branch is archived and verified separately. |
| Model inference | Trained models, raw feature order, split predictions, and ensembles are registered. Hash-verified inference checks all 45 organ-by-split outputs using a tolerance of 0.00001 years. |
| Strict and ensemble fitting | The Conventional XGBoost refit and five active strict components are checked against frozen outputs. The weight search is replayed for all 15 organs. Strict candidate selection across all organs was not established. |
| Historical optimized fitting | Source training code and group definitions are included. The full replay agreed within 0.00001 years in 42 of 45 comparisons. The largest deviation was 0.00001806 years. The archived optimized feature ranking uses validation associations and the test feature distribution. |
| Legacy fitting | The refit diagnostic starts with the archived estimator settings and imputation metadata. Several legacy fits diverge under the pinned CPU environment. The recovered metadata is insufficient to isolate the causes. The protein-plus-Gender legacy refit agreed in 24 of 45 split comparisons. The archived binaries support the prediction replay. See `../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/legacy-refit-audit.json` for the per-split errors. The 50-trial adrenal-gland SVR example reproduced the original protein-plus-Gender predictions on the three historical splits within 0.000000000019 years. The search selected different hyperparameter values. |

### Manuscript decisions before release

- Reconcile the model and calibration in the Methods with the archived protein-only predictor used in October Figures 4–6. Confirm the CCFH labels distinguish 359 samples from 203 participants.
- Reconcile the Figure 1 QC run counts and incorporate the corrected Figure 4C colorbar and Figure 4D sample labels. State that the seven brain-group samples come from six participants. Obtain the editable artwork for manually assembled panels.
- For Figures 5B–D, report participant-clustered OLS and adjust the 15 tests within each disease. Confirm the Figure 5E burden results are attributed to the October disease-free age-gap branch.
- For Figure 6, verify the plotted slope definitions, model fallback and multiplicity. Figure 6D uses a pooled 120-test BH family. Retain the archived and recalculated q values with explicit provenance until the numerical differences are resolved.
- Confirm the final Figure 2 six-cluster membership and recover the exact normalized Mfuzz fit. The saved membership supports the current trajectory checkpoint. The recovered candidate fitting script uses eight clusters.
- Confirm the final Metascape and IPA assembly and terms for Figure 2, S2 and S5. The archive preserves the available enrichment inputs and outputs.
- Finalize S8–S12 artwork, numbering and labels. S11 uses sample-level pairwise tests with nominal p values. State the follow-up definition used in S12.
- Obtain approval for the participant-data availability statement, archive access arrangements, software license and required manuscript disclosures. Confirm venue-specific artifact, figure and supplementary table requirements before submission.

The earliest verified upstream input is the archived protein-by-run abundance
workbook. The full DIA-NN acquisition-to-table export, proprietary enrichment
runs, and final manually assembled page layouts require additional provenance.
A successful target reports the status of that checkpoint. See
`controlled/revision/manuscript_261010/PANEL_STATUS.tsv` in the data archive for
the panel-level source and outstanding checks.


### Figure export

The six analytical panels that previously contained 100 dpi raster layers
were regenerated with a 600 dpi export setting and embedded fonts. The 18
corresponding statistics tables were byte-identical after regeneration. See
`../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/figure-export-audit.json`. The high-resolution PDFs are in
`controlled/revision/figures/manuscript_high_resolution` in the archive.
Figure 6D retains its statistical review status.




### Recorded verification outputs

- [File audit](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/file-audit.json) covers the analysis source scan and payload format checks.
- [Replay results](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/replay-results.json) records the abundance, model, strict-fit and historical permutation checks.
- [Optimized training audit](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/optimized-training-audit.json) lists the 45 split comparisons for the historical optimized layer.
- [Legacy refit audit](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/legacy-refit-audit.json) identifies the original fitted models with recoverable prediction checkpoints.


The final review ran `--target all --target permutations --target
training-optimized --training-groups liver` from a new working directory.
All stages completed. A fresh Python installation from `requirements.txt`
passed `pip check`. The first 100 joint and stratified permutations from the
separate robustness entry point matched the corresponding archived runs.
The optional earlier-version July figure calculation completed. Its separate
longitudinal rerun was stopped after the z-score fits. The July diagnostics are
outside the current manuscript acceptance run.

### Previous layout regression

The layered implementation was compared with the preceding release using
the same registered archive. Forty-four output tables matched byte for byte.
Fifteen rendered PDFs matched pixel for pixel. The largest difference in the
45,075 predictions from the reconstructed binary branch was
`1.4210854715202004e-14` years. The archive-registered inference helper retained
its original checksum. See the [regression report](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/refactor-verification.json)
for the checked tables and figures.


### Consolidated pipeline verification

The consolidated pipeline completed all default stages and the liver optimized-training check from a fresh working directory. The historical adrenal-gland SVR search also completed through the same entry point with two trials. Forty-four source tables were byte-identical to the previous release and fifteen PDFs had identical rendered pixels. Binary prediction differences were at most `1.4210854715202004e-14` years. See [the comparison report](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/consolidation-verification.json), [the pipeline journal](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/pipeline-verification.json) and [the environment check](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/consolidated-environment-audit.json).


### Archive validation and audit records

The root-level [archive-manifest.sha256](archive-manifest.sha256) binds this code release to the companion archive manifest. The verification records are stored in the companion archive under [controlled/revision/audit/github_release_20261127](../GNHSU_zenodo_20261127/controlled/revision/audit/github_release_20261127/). The links assume the downloaded code and archive are sibling directories.


### Paired archive layout

The companion [archive guide](../GNHSU_zenodo_20261127/README.md) describes the
directory structure and staging rules. The
[compatibility report](../GNHSU_zenodo_20261127/controlled/revision/audit/package_compatibility_20261127/COMPATIBILITY.json)
records the verified code and archive pairing, registered models and executed
workflow stages.
