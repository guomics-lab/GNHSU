"""Reconstruct manuscript age gaps and disease analyses from verified frozen predictions.

The numeric targets in the July legends use the final protein-plus-Gender
three-source stack, all-sample split-wise LOWESS, and cohort-standardized gaps.
Both the historical pooled BH family and the written within-disease family are
exported explicitly; their definitions are never silently interchanged.
"""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests
from gnhsu.evaluation import directional_burden as burden

from gnhsu.common.paths import ROOT
OUT = ROOT / "results/scientific"
FIG = ROOT / "figures/reconstructed_main"
MODELS = [
    "conventional",
    "organ_nonspecific",
    "adrenalgland",
    "artery",
    "brain",
    "colon",
    "heart",
    "immune",
    "kidney",
    "liver",
    "lung",
    "muscle",
    "pancreas",
    "spleen",
    "stomach",
]
ORGANS = MODELS[2:]
LABELS = {
    "organ_nonspecific": "Organismal",
    "adrenalgland": "Adrenal gland",
    "conventional": "Conventional",
    **{o: o.title() for o in ORGANS if o != "adrenalgland"},
}
DISEASES = {"t2d": "Type 2 diabetes", "dys": "Dyslipidemia", "hyp": "Hypertension"}


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(FIG / (name + ".svg"), bbox_inches="tight")
    fig.savefig(FIG / (name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    global OUT, FIG
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=['historical', 'regenerated', 'reconstructed'], default='historical')
    args = parser.parse_args()
    if args.branch == 'regenerated':
        OUT = ROOT / 'retraining_20261126/scientific'
        FIG = ROOT / 'retraining_20261126/figures'
    elif args.branch == 'reconstructed':
        OUT = ROOT / 'historical_reconstruction/scientific'
        FIG = ROOT / 'historical_reconstruction/figures'
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9,
        }
    )
    frozen_audit = json.loads(
        (ROOT / "results/frozen/REPRODUCTION_AUDIT.json").read_text()
    )
    if frozen_audit["status"] != "pass":
        raise RuntimeError("Frozen prediction arithmetic has not passed verification")
    prediction_file = ROOT / 'results/frozen/reproduced_predictions.csv'
    binary_status_file = 'results/model/REPRODUCTION_AUDIT.json'
    status = 'reconstructed_with_explicit_legend_method_discrepancy'
    if args.branch == 'regenerated':
        regenerated_audit = json.loads((ROOT / 'retraining_20261126/RETRAINING_AUDIT.json').read_text())
        if not regenerated_audit['same_model_after_reload'] or not regenerated_audit['same_model_after_independent_refit']:
            raise RuntimeError('Regenerated component reproducibility checks did not pass')
        prediction_file = ROOT / 'retraining_20261126/regenerated_final15_predictions.csv'
        binary_status_file = 'retraining_20261126/binary_model/REPRODUCTION_AUDIT.json'
        status = 'new_regenerated_branch_not_historically_equivalent_unless_verified'
    elif args.branch == 'reconstructed':
        binary_status_file = 'historical_reconstruction/binary_model/REPRODUCTION_AUDIT.json'
        binary_audit = json.loads((ROOT / binary_status_file).read_text())
        if binary_audit['status'] != 'pass' or binary_audit['passing_final_comparisons'] != 45:
            raise RuntimeError('All 45 reconstructed predictions must pass before scientific analysis')
        prediction_file = ROOT / 'historical_reconstruction/binary_model/reproduced_predictions.csv'
        status = 'recomputed_from_verified_historical_model_inference'
    pred = pd.read_csv(prediction_file, dtype={"sid1": str})
    if pred.duplicated(["split", "sid1", "Organ"]).any():
        raise ValueError("Duplicate prediction keys")
    perf = pd.read_csv(
        ROOT / "data/reference/reported_final15_performance.tsv", sep="\t"
    ).set_index("model_name")
    metric_rows = []
    for (organ, split), s in pred.groupby(["Organ", "split"]):
        r = float(np.corrcoef(s.y_true, s.y_pred)[0, 1])
        mae = float(np.abs(s.y_true - s.y_pred).mean())
        prefix = "training" if split == "train" else split
        ref = perf.loc[LABELS[organ]]
        r2 = 1 - float(
            np.sum((s.y_true - s.y_pred) ** 2)
            / np.sum((s.y_true - s.y_true.mean()) ** 2)
        )
        metric_rows.append(
            {
                "organ": organ,
                "split": split,
                "n": len(s),
                "r": r,
                "MAE": mae,
                "R2": r2,
                "reported_r": ref[prefix + "_r"],
                "reported_MAE": ref[prefix + "_MAE"],
                "r_abs_difference": abs(r - ref[prefix + "_r"]),
                "MAE_abs_difference": abs(mae - ref[prefix + "_MAE"]),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT / "performance_verified.csv", index=False)
    performance_wide = []
    for organ, g in metrics.groupby("organ"):
        row = {"Organ": organ}
        for r in g.itertuples():
            row.update(
                {
                    r.split + "_Pearson": r.r,
                    r.split + "_MAE": r.MAE,
                    r.split + "_R2": r.R2,
                    "n_" + r.split: r.n,
                }
            )
        performance_wide.append(row)
    pd.DataFrame(performance_wide).to_csv(OUT / "performance_wide.csv", index=False)
    clinical = pd.read_csv(
        ROOT / "data/reference/split_reference/section4_clinical_agegap.csv",
        dtype={"sid1": str},
    )
    clinical = clinical.drop(
        columns=[c for c in clinical if c.startswith(("raw_", "z_"))]
    )
    meta = []
    for split, name in [
        ("train", "NL_train.csv"),
        ("val", "NL_sample_final.csv"),
        ("test", "FH_sample_final.csv"),
    ]:
        s = pd.read_csv(
            ROOT / "data/model_inputs" / name, usecols=["sid1", "Age", "Gender"]
        )
        s["split"] = split
        s["cohort_for_extreme"] = "FH" if split == "test" else "GNHS"
        meta.append(s)
    meta = pd.concat(meta, ignore_index=True)
    wide = meta.merge(
        pred.pivot(index="sid1", columns="Organ", values="y_pred").reset_index(),
        on="sid1",
        validate="one_to_one",
    )
    raw = wide[["split", "cohort_for_extreme", "sid1", "Age", "Gender"]].copy()
    expected = raw.copy()
    zed = raw.copy()
    for organ in MODELS:
        expected[organ] = np.nan
        for split in ["train", "val", "test"]:
            mask = wide.split.eq(split)
            s = wide.loc[mask]
            fit = lowess(s[organ], s.Age, frac=0.5, it=0, return_sorted=True)
            expected.loc[mask, organ] = np.interp(s.Age, fit[:, 0], fit[:, 1])
        raw[organ] = wide[organ] - expected[organ]
        zed[organ] = raw.groupby("cohort_for_extreme")[organ].transform(
            lambda x: (x - x.mean()) / x.std(ddof=0)
        )
    for name, frame in [
        ("predicted_age", wide),
        ("expected_age", expected),
        ("raw_age_gap", raw),
        ("z_age_gap_by_cohort", zed),
    ]:
        frame.to_csv(OUT / (name + ".csv"), index=False)
    for organ in MODELS:
        clinical["raw_" + organ] = clinical.sid1.map(raw.set_index("sid1")[organ])
        clinical["z_" + organ] = clinical.sid1.map(zed.set_index("sid1")[organ])
    # The legend uses every validation observation, including CKD-positive rows.
    clinical.loc[clinical.split.eq("val"), "section4_role"] = "main_analysis"
    clinical.to_csv(OUT / "clinical_canonical.csv", index=False)
    val = clinical.loc[clinical.split.eq("val")].copy()
    rows = []
    for disease in DISEASES:
        for organ in MODELS:
            s = val.dropna(subset=["z_" + organ, disease, "Age", "Gender", "Id"])
            s = s[s[disease].isin([0, 1])]
            fit = sm.OLS(
                s["z_" + organ].astype(float),
                sm.add_constant(
                    s[[disease, "Age", "Gender"]].astype(float), has_constant="add"
                ),
            ).fit(cov_type="cluster", cov_kwds={"groups": s.Id})
            ci = fit.conf_int().loc[disease]
            rows.append(
                {
                    "disease": disease,
                    "organ": organ,
                    "n": len(s),
                    "n_ids": s.Id.nunique(),
                    "cases": int(s[disease].sum()),
                    "beta": float(fit.params[disease]),
                    "se": float(fit.bse[disease]),
                    "ci_low": float(ci.iloc[0]),
                    "ci_high": float(ci.iloc[1]),
                    "p_value": float(fit.pvalues[disease]),
                }
            )
    disease_results = pd.DataFrame(rows)
    disease_results["q_historical_45"] = multipletests(
        disease_results.p_value, method="fdr_bh"
    )[1]
    disease_results["q_within_disease"] = disease_results.groupby(
        "disease"
    ).p_value.transform(lambda p: multipletests(p, method="fdr_bh")[1])
    disease_results.to_csv(OUT / "figure5_ABC_disease_results.csv", index=False)
    targets = [
        ("t2d", "organ_nonspecific", 0.453, 0.0043),
        ("dys", "spleen", -0.211, 0.018),
        ("hyp", "kidney", 0.175, 0.040),
    ]
    reconciliation = []
    for disease, organ, beta, q in targets:
        r = disease_results[
            (disease_results.disease == disease) & (disease_results.organ == organ)
        ].iloc[0]
        reconciliation.append(
            {
                "claim": f"Figure5 {disease} {organ}",
                "legend_beta": beta,
                "recomputed_beta": r.beta,
                "legend_q": q,
                "q_historical_45": r.q_historical_45,
                "q_within_disease": r.q_within_disease,
                "beta_matches_rounding": abs(r.beta - beta) < 0.0005,
                "historical_q_matches_rounding": abs(r.q_historical_45 - q)
                < (0.00005 if disease == "t2d" else 0.0005),
            }
        )
    pd.DataFrame(reconciliation).to_csv(
        OUT / "legend_numeric_reconciliation.csv", index=False
    )
    for letter, disease in zip("ABC", DISEASES):
        s = disease_results[disease_results.disease == disease].sort_values("beta")
        y = np.arange(len(s))
        fig, ax = plt.subplots(figsize=(6.5, 5.8))
        ax.errorbar(
            s.beta,
            y,
            xerr=np.vstack([s.beta - s.ci_low, s.ci_high - s.beta]),
            fmt="o",
            color="#a94f5b",
            ecolor="#777777",
            capsize=2,
        )
        ax.axvline(0, color="#444444", lw=0.8)
        ax.set_yticks(y, [LABELS[o] for o in s.organ])
        ax.set_title(f"{letter}  {DISEASES[disease]}")
        ax.set_xlabel("Disease coefficient in z-scored organ age gap")
        for i, (_, r) in enumerate(s.iterrows()):
            ax.text(
                1.02,
                i,
                f"{r.q_historical_45:.2g}" + (" *" if r.q_historical_45 < 0.05 else ""),
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
            )
        ax.text(1.02, 1.02, "q (45 tests)", transform=ax.transAxes, fontsize=8)
        fig.tight_layout()
        save(fig, "Figure5" + letter)
    design = pd.concat(
        [
            val,
            pd.DataFrame(
                [burden.direction_summary(r) for _, r in val.iterrows()],
                index=val.index,
            ),
        ],
        axis=1,
    )
    design.to_csv(OUT / "directional_burden_design.csv", index=False)
    a = burden.run_main_a(design)
    b, omnibus = burden.run_main_b(design)
    a.to_csv(OUT / "figure5D_continuous_burden.csv", index=False)
    b.to_csv(OUT / "figure5E_group_contrasts.csv", index=False)
    omnibus.to_csv(OUT / "figure5E_omnibus.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(a))
    ax.errorbar(
        a.logOR,
        y,
        xerr=np.vstack([a.logOR - a.ci_low, a.ci_high - a.logOR]),
        fmt="o",
        color="#9b6634",
        ecolor="#777777",
    )
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(
        y,
        [
            f"{DISEASES[r.disease]} | "
            + ("Accelerated" if r.term == "n_accelerated_groups" else "Delayed")
            for r in a.itertuples()
        ],
    )
    ax.set_xlabel("Log odds ratio per additional directional extreme group")
    ax.set_title("D  Directional extreme-aging burden")
    for i, r in enumerate(a.itertuples()):
        ax.text(
            1.02,
            i,
            f"q={r.q_value:.2g}" + (" *" if r.q_value < 0.05 else ""),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    save(fig, "Figure5D")
    group_order = [
        "Accelerated_single",
        "Accelerated_multiorgan",
        "Delayed_single",
        "Delayed_multiorgan",
        "Mixed_direction",
    ]
    mat = b.pivot(index="term", columns="disease", values="logOR").reindex(
        index=group_order, columns=list(DISEASES)
    )
    qmat = b.pivot(index="term", columns="disease", values="q_value").reindex(
        index=group_order, columns=list(DISEASES)
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    lim = max(abs(mat.to_numpy()).max(), 0.1)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(
        range(len(mat.columns)),
        [DISEASES[x] for x in mat.columns],
        rotation=25,
        ha="right",
    )
    ax.set_yticks(range(len(mat)), [s.replace("_", " ") for s in mat.index])
    fig.colorbar(im, ax=ax, label="Log odds ratio versus normal")
    ax.set_title("E  Directional extreme-aging group contrasts")
    for i in range(len(mat)):
        for j in range(len(mat.columns)):
            if qmat.iloc[i, j] < 0.05:
                ax.text(j, i, "*", ha="center", va="center", fontsize=15)
    fig.tight_layout()
    save(fig, "Figure5E")
    for split in ["val", "test"]:
        s = zed[zed.split.eq(split)]
        corr = s[[*ORGANS, "organ_nonspecific", "conventional"]].corr()
        corr.to_csv(OUT / f"figure4B_correlations_{split}.csv")
        display = np.ma.masked_where(
            np.triu(np.ones(corr.shape), k=1).astype(bool), corr.to_numpy()
        )
        fig, ax = plt.subplots(figsize=(7.5, 6))
        im = ax.imshow(display, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), [LABELS[o] for o in corr], rotation=90)
        ax.set_yticks(range(len(corr)), [LABELS[o] for o in corr])
        ax.set_title(f"Figure 4B  Organ age-gap correlations: {split} (n={len(s)})")
        fig.colorbar(im, ax=ax, label="Pearson r")
        main_corr = corr.loc[
            [*ORGANS, "organ_nonspecific"], [*ORGANS, "organ_nonspecific"]
        ].to_numpy()
        values = main_corr[np.tril_indices_from(main_corr, k=-1)]
        inset = ax.inset_axes([0.56, 0.60, 0.38, 0.30])
        inset.hist(values, bins=12, color="#d7a0a0", edgecolor="white")
        inset.axvline(np.median(values), color="#333333", ls=":", lw=1)
        inset.set_xlabel("Pearson r", fontsize=7)
        inset.set_ylabel("Pairs", fontsize=7)
        inset.tick_params(labelsize=6)
        fig.tight_layout()
        save(fig, "Figure4B_" + split)
    from gnhsu.workflows.legacy import run_longitudinal_models as longitudinal

    if args.branch in ('regenerated', 'reconstructed'):
        longitudinal.CLINICAL_FILE = OUT / 'clinical_canonical.csv'
    df, raw_models, organ_models = longitudinal.load_analysis_data()
    repeated, visits = longitudinal.prepare_longitudinal_subjects(df)
    visits.to_csv(OUT / "longitudinal_subject_structure.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    counts = visits.n_visits.value_counts().sort_index()
    axes[0].bar(counts.index, counts.values)
    axes[0].set_xlabel("Visits per participant")
    axes[0].set_ylabel("Participants")
    axes[1].hist(visits.followup_years, bins=12)
    axes[1].set_xlabel("Follow-up (years)")
    axes[1].set_ylabel("Participants")
    fig.suptitle(f"Figure 6A  {len(visits)} participants, {len(repeated)} observations")
    fig.tight_layout()
    save(fig, "Figure6A")
    audit = {
        'prediction_branch': args.branch,
        'prediction_file': prediction_file.relative_to(ROOT).as_posix(),
        "metric_comparisons": len(metrics),
        "max_metric_difference": float(
            metrics[["r_abs_difference", "MAE_abs_difference"]].max().max()
        ),
        "metric_match_tolerance": 1e-10,
        "legend_numeric_targets": reconciliation,
        "longitudinal_participants": len(visits),
        "longitudinal_observations": len(repeated),
        "figure5_fdr_family_plotted": "historical pooled 45 tests; requires correction of the within-disease sentence in the legend",
        "binary_inference_status_file": binary_status_file,
        "status": status,
    }
    (OUT / "SCIENTIFIC_REPRODUCTION_AUDIT.json").write_text(
        json.dumps(audit, indent=2, default=lambda x: x.item()), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, default=lambda x: x.item()))


if __name__ == "__main__":
    main()
