"""Evaluate the fixed October DE-SWAN analysis under two permutation schemes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from gnhsu.common.integrity import sha256
from gnhsu.common.paths import ROOT
from gnhsu.datasets.deswan import select_participants, standardized, workbook
from gnhsu.evaluation.deswan_permutation import BUCKET, Q, CountScan

from gnhsu.evaluation.reproduce_manuscript_deswan import (
    OUT, PEAKS, r_sample, scan,
)


DEST = OUT / "permutation_robustness"


def parcels(age, center):
    return (age >= center - BUCKET) & (age < center), (age > center) & (age <= center + BUCKET)


def exceedance(counts, observed):
    b = int(np.count_nonzero(counts >= observed))
    n = len(counts)
    interval = binomtest(b, n).proportion_ci(confidence_level=0.95, method="exact")
    return b, (b + 1) / (n + 1), float(interval.low), float(interval.high)


def summaries(scheme, matrix, reference, centers, family):
    rows = []
    maxima = matrix[:, family].max(axis=1)
    for peak in PEAKS:
        j = int(np.flatnonzero(centers == peak)[0])
        for scope, null in (("same_age", matrix[:, j]), ("all_window_maximum", maxima)):
            exceed, p, lo, hi = exceedance(null, reference[j])
            rows.append({
                "scheme": scheme, "scope": scope, "age": peak,
                "observed": reference[j], "permutations": len(matrix), "exceedances": exceed,
                "empirical_p": p, "monte_carlo_tail_ci_lower": lo,
                "monte_carlo_tail_ci_upper": hi, "null_median": np.median(null),
                "null_95th_percentile": np.quantile(null, 0.95), "null_maximum": null.max(),
            })
    return rows


def observed_diagnostics(values, age, sex, visit, reference, centers):
    windows, influence, strata = [], [], []
    complete = np.isfinite(values)
    for center in centers:
        low, high = parcels(age, center)
        record = {"age": center, "lower_n": low.sum(), "upper_n": high.sum()}
        for name, mask in (("lower", low), ("upper", high)):
            protein_n = complete[mask].sum(axis=0)
            record.update({
                f"{name}_median_observed_per_protein": np.median(protein_n),
                f"{name}_proteins_with_fewer_than_5_samples": np.count_nonzero(protein_n < 5),
                f"{name}_sample_missing_fraction": 1 - complete[mask].mean() if mask.any() else None,
            })
            if center in PEAKS:
                for code in (0, 1):
                    for timepoint in np.unique(visit):
                        strata.append({"age": center, "parcel": name,
                                       "sex": "female" if code == 0 else "male",
                                       "visit": timepoint,
                                       "n": int((mask & (sex == code) & (visit == timepoint)).sum())})
        windows.append(record)
        if center not in PEAKS:
            continue
        baseline = next(scan(values, age, (center,), BUCKET, sex))[1][2] < Q
        for i, row in enumerate(np.flatnonzero(high), 1):
            keep = np.arange(len(age)) != row
            q_values = next(scan(values[keep], age[keep], (center,), BUCKET, sex[keep]))[1][2]
            selected = q_values < Q
            influence.append({
                "age": center, "upper_parcel_deletion": i,
                "observed_count": int(reference[center - centers[0]]),
                "count_after_deletion": int(selected.sum()),
                "original_members_retained": int((selected & baseline).sum()),
                "jaccard": float((selected & baseline).sum() / (selected | baseline).sum()),
            })
    return pd.DataFrame(windows), pd.DataFrame(influence), pd.DataFrame(strata)


def simulate(scanner, age, sex, visit, n, seed, restricted, checkpoint=None):
    engine = np.random.default_rng(seed)
    strata = [np.flatnonzero((sex == code) & (visit == value))
              for code in np.unique(sex) for value in np.unique(visit)]
    count_matrix = np.empty((n, scanner.n_ages), dtype=np.int16)
    completed = 0 if checkpoint is None else len(checkpoint)
    if completed:
        if completed >= n or checkpoint.shape[1] != scanner.n_ages:
            raise ValueError("Incompatible saved permutation matrix")
        count_matrix[:completed] = checkpoint
    for i in range(n):
        if restricted:
            assignment = age.copy()
            for block in strata:
                assignment[block] = engine.permutation(age[block])
            if i >= completed:
                count_matrix[i] = scanner.counts(assignment, sex)
            elif i in (0, completed - 1) and not np.array_equal(scanner.counts(assignment, sex), checkpoint[i]):
                raise ValueError("Saved permutations do not match the replayed random stream")
        else:
            perm = engine.permutation(len(age))
            count_matrix[i] = scanner.counts(age[perm], sex[perm])
        if i >= completed and (i + 1) % 250 == 0:
            label = "blocked" if restricted else "joint"
            print(f"{label}: {i + 1}/{n} permutations", flush=True)
    return count_matrix


def render_figure(out):
    from gnhsu.figures.render_manuscript_deswan import finish, plt

    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    counts = pd.read_csv(out / "permutation_summary.tsv", sep="\t")
    support = pd.read_csv(out / "window_sample_support.tsv", sep="\t")
    loo = pd.read_csv(out / "upper_parcel_leave_one_out.tsv", sep="\t")
    samples = [
        ("Age and sex jointly shuffled", "#246789",
         pd.read_csv(out / "expanded_joint_counts.tsv.gz", sep="\t")),
        ("Age shuffled within sex and visit", "#c5712c",
         pd.read_csv(out / "sex_visit_blocked_counts.tsv.gz", sep="\t")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.1), layout="constrained")
    for ax, peak in zip(axes[0], PEAKS):
        observed = counts.loc[counts["age"].eq(peak), "observed"].iloc[0]
        for label, color, matrix in samples:
            x = np.sort(matrix[str(peak)])
            unique = np.unique(np.append(x, observed))
            tail = (len(x) - np.searchsorted(x, unique, side="left") + 1) / (len(x) + 1)
            ax.step(unique, tail, where="pre", color=color, label=label)
        ax.axhline(0.05, color="#a4a4a4", linestyle=":", linewidth=0.85)
        ax.axvline(observed, color="#222222", linestyle="--", linewidth=1.4,
                   label=f"Observed count ({observed})")
        ax.set(title=f"Age {peak}", xlabel="Significant proteins per permutation",
               ylabel="Empirical upper-tail probability", yscale="log")
        ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 0]
    for kind, color in (("lower", "#246789"), ("upper", "#c5712c")):
        ax.plot(support["age"], support[f"{kind}_n"].replace(0, np.nan),
                label=f"{kind.title()} age parcel", color=color)
    for peak in PEAKS:
        ax.axvline(peak, lw=0.8, ls=":", color="#222222")
    ax.set(title="Participant support across windows", xlabel="Central age (years)",
           ylabel="Participants per parcel", yscale="log")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 1]
    for i, peak in enumerate(PEAKS):
        group = loo.loc[loo["age"].eq(peak)]
        relative = group["count_after_deletion"] / group["observed_count"]
        y = i + np.linspace(-0.12, 0.12, len(relative))
        ax.scatter(relative, y, s=8, alpha=0.45, color="#246789")
    ax.axvline(1, color="#222222", linestyle="--", linewidth=1.4)
    ax.set(title="Remove one participant from the upper parcel",
           xlabel="Significant protein count relative to observed", yticks=[0, 1], yticklabels=PEAKS,
           ylabel="Central age (years)", ylim=(-0.55, 1.55))
    finish(fig, out, "Figure_S4_permutation_robustness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    parser.add_argument("--reference", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--permutations", type=int, default=1999)
    parser.add_argument("--blocked-permutations", type=int, default=9999)
    parser.add_argument("--extend-blocked", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    if args.figures_only:
        render_figure(args.output)
        return
    if min(args.permutations, args.blocked_permutations) < 100:
        parser.error("At least 100 permutations are required")
    start = perf_counter()
    source = args.source_root / "data" / "ratio_based_zzz" / "GNHSU_NL_unique_sample_analysis_matirx_20251112.xlsx"
    participants = select_participants(workbook(source), "NL")
    values = standardized(participants.iloc[:, 39:].to_numpy(dtype=float))
    age = np.ceil(participants["Age"].to_numpy(dtype=float)).astype(int)
    sex = participants["Gender"].to_numpy(dtype=int)
    visit = participants["Followup"].to_numpy()
    centers = np.arange(age.min(), age.max() + 1)
    scanner = CountScan(values, centers)

    historical = pd.read_csv(args.reference / "figure3_window_counts.tsv", sep="\t", index_col="age")
    count = historical["q_lt_0.05"].reindex(centers).to_numpy(dtype=int)
    if not np.array_equal(scanner.counts(age, sex), count):
        raise ValueError("Optimized sufficient statistics differ from the original observed scan")
    eligible = historical["proteins_tested"].reindex(centers).to_numpy() > 0
    prior = pd.read_csv(args.reference / "figure3_permutation_counts.tsv", sep="\t", index_col="age")
    for key in prior.columns:
        perm = r_sample(int(key.removeprefix("NL_seed")), len(age), len(age))
        if not np.array_equal(scanner.counts(age[perm], sex[perm]), prior[key].reindex(centers)):
            raise ValueError(f"Optimized counts differ from the archived permutation {key}")
    print(f"Verified the optimized scan against all historical permutations in {perf_counter()-start:.1f}s.",
          flush=True)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(source)
    if args.extend_blocked:
        old = json.loads((out / "PERMUTATION_AUDIT.json").read_text(encoding="utf-8"))
        if old["source_sha256"] != source_hash or old["blocked_random_seed"] != 20261127:
            raise ValueError("The stored permutation audit uses different inputs")
        read_counts = lambda label: pd.read_csv(
            out / f"{label}_counts.tsv.gz", sep="\t", index_col="replicate"
        ).loc[:, centers.astype(str)].to_numpy()
        joint = read_counts("expanded_joint")
        checkpoint = read_counts("sex_visit_blocked")
        if len(joint) != args.permutations:
            raise ValueError("Saved joint-permutation count differs from the requested number")
    else:
        support, influence, strata = observed_diagnostics(values, age, sex, visit, count, centers)
        support.to_csv(out / "window_sample_support.tsv", sep="\t", index=False)
        influence.to_csv(out / "upper_parcel_leave_one_out.tsv", sep="\t", index=False)
        strata.to_csv(out / "peak_parcels_by_sex_and_visit.tsv", sep="\t", index=False)
        joint = simulate(scanner, age, sex, visit, args.permutations, 20261126, False)
        checkpoint = None
    blocked = simulate(scanner, age, sex, visit, args.blocked_permutations, 20261127, True, checkpoint)
    checks = summaries("historical_joint", prior.to_numpy().T, count, centers, eligible)
    for label, matrix in (("expanded_joint", joint), ("sex_visit_blocked", blocked)):
        checks.extend(summaries(label, matrix, count, centers, eligible))
        pd.DataFrame(matrix, columns=centers).rename_axis("replicate").to_csv(
            out / f"{label}_counts.tsv.gz", sep="\t", compression={"method": "gzip", "mtime": 0}
        )
    pd.DataFrame(checks).to_csv(out / "permutation_summary.tsv", sep="\t", index=False)
    report = {
        "source_sha256": source_hash,
        "historical_observed_windows_verified": int(len(centers)),
        "estimable_windows_in_scan_family": int(eligible.sum()),
        "historical_permutation_counts_verified": int(prior.size),
        "historical_permutation_count_mismatches": 0,
        "joint_permutations": len(joint),
        "blocked_permutations": len(blocked),
        "joint_random_seed": 20261126,
        "blocked_random_seed": 20261127,
        "window_bucket_years": BUCKET,
        "protein_bh_threshold": Q,
        "scope": "Exploratory robustness analysis in the original cohort",
    }
    (out / "PERMUTATION_AUDIT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_figure(out)
    print(pd.DataFrame(checks).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
