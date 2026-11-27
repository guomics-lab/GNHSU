"""Rebuild participant-level DE-SWAN statistics from the November abundance matrices."""

import argparse
import json
from pathlib import Path

from gnhsu.common.integrity import sha256

from gnhsu.datasets.deswan import COHORTS, select_participants, standardized, workbook
from gnhsu.evaluation.deswan_permutation import CountScan

import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control


from gnhsu.common.paths import ROOT
OUT = ROOT / "manuscript_261010" / "figure3_deswan"
PEAKS = (72, 85)
Q_LEVELS = (0.05, 0.01, 0.001, 0.0001)
STATISTICS = (
    "Age{age}_coefficient", "Age{age}_pvalue", "Age{age}_padjust",
    "Gender{age}_pvalue", "Gender{age}_padjust",
    "Gendermale{age}_coefficient", "X.Intercept.{age}_coefficient",
)


def bh(pvalues):
    result = np.full_like(pvalues, np.nan)
    observed = np.isfinite(pvalues)
    result[observed] = false_discovery_control(pvalues[observed])
    return result


def window_fit(values, lower, upper, sex=None):
    """Fit additive Gaussian models using grouped sufficient statistics."""
    groups = (np.ones(len(values), dtype=bool),) if sex is None else (sex == 0, sex == 1)
    counts, totals, squares = [], [], []
    for group in groups:
        for parcel in (lower, upper):
            data = values[group & parcel]
            counts.append(np.isfinite(data).sum(axis=0))
            totals.append(np.nansum(data, axis=0))
            squares.append(np.nansum(data * data, axis=0))
    shape = (len(groups), 2, values.shape[1])
    n, y, yy = (np.asarray(item).reshape(shape) for item in (counts, totals, squares))
    n_sex = n.sum(axis=1)
    y_sex = y.sum(axis=1)
    n_parcel = n.sum(axis=0)
    y_parcel = y.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        upper_fraction = n[:, 1] / n_sex
        age_num = (y[:, 1] - upper_fraction * y_sex).sum(axis=0)
        age_den = (n[:, 0] * upper_fraction).sum(axis=0)
        beta = age_num / age_den
        rss_sex = (yy.sum(axis=1) - y_sex**2 / n_sex).sum(axis=0)
        rss_full = rss_sex - beta * age_num
        dof = n_sex.sum(axis=0) - len(groups) - 1
        valid = (dof > 0) & (age_den > 0) & (rss_full > 0)
        dispersion = np.where(valid, rss_full / dof, np.nan)
        age_p = chi2.sf(beta * age_num / dispersion, 1)
        intercept = y_sex[0] / n_sex[0] - beta * upper_fraction[0]
        if sex is None:
            return beta, age_p, bh(age_p), None, None, None, intercept
        sex_beta = y_sex[1] / n_sex[1] - beta * upper_fraction[1] - intercept
        rss_parcel = (yy.sum(axis=0) - y_parcel**2 / n_parcel).sum(axis=0)
        sex_p = chi2.sf(np.maximum(rss_parcel - rss_full, 0) / dispersion, 1)
        # With complete confounding, R retains the intercept and parcel term and aliases sex.
        aliased = (age_den == 0) & (n_sex.min(axis=0) > 0) & (n_parcel.min(axis=0) > 0)
        parcel_means = y_parcel / n_parcel
        beta = np.where(aliased, parcel_means[1] - parcel_means[0], beta)
        intercept = np.where(aliased, parcel_means[0], intercept)
    return beta, age_p, bh(age_p), sex_p, bh(sex_p), sex_beta, intercept


def scan(values, age, centers, bucket, sex=None):
    for center in centers:
        lower = (age >= center - bucket) & (age < center)
        upper = (age > center) & (age <= center + bucket)
        yield center, window_fit(values, lower, upper, sex)


def scan_table(values, age, centers, protein, bucket, sex=None):
    columns = {
        name.format(age=center): stat
        for center, result in scan(values, age, centers, bucket, sex)
        for name, stat in zip(STATISTICS, result)
        if stat is not None
    }
    return pd.DataFrame(columns, index=pd.Index(protein, name="accession")).sort_index()


def window_counts(table, thresholds=Q_LEVELS):
    q = table.filter(regex=r"^Age\d+_padjust$")
    q.columns = q.columns.str.extract(r"(\d+)", expand=False).astype(int)
    counts = pd.DataFrame({f"q_lt_{t:g}": (q < t).sum() for t in thresholds})
    counts["proteins_tested"] = q.notna().sum()
    return counts.rename_axis("age").sort_index()


def r_sample(seed, population_size, size):
    """Reproduce R's default Mersenne-Twister and rejection-based sample()."""
    state = []
    for step in range(675):
        seed = (69069 * seed + 1) & 0xFFFFFFFF
        if step >= 51:
            state.append(seed)
    engine = np.random.RandomState()
    engine.set_state(("MT19937", np.asarray(state, dtype=np.uint32), 624, 0, 0.0))
    pool = list(range(population_size))
    drawn = []
    for remaining in range(population_size, population_size - size, -1):
        bits = (remaining - 1).bit_length()
        j = remaining
        while j >= remaining:
            j = 0
            for _ in range(1 + bits // 16):
                j = (j << 16) | (int(engine.randint(0, 2**32, dtype=np.uint32)) >> 16)
            j &= (1 << bits) - 1
        drawn.append(pool[j])
        pool[j] = pool[remaining - 1]
    return np.asarray(drawn)


def replay_permutation(values, age, sex, centers, archive, prefix, out, cohort):
    archived_file = archive / "results" / "NLFH_individual_DESWAN_slide1_10buckets_100seedPermutationTest.xlsx"
    checkpoint = workbook(archived_file).filter(regex=rf"^{cohort}_seed\d+$")
    checkpoint.index = checkpoint.index.str.extract(r"(\d+)", expand=False).astype(int)
    seeds = r_sample(2025, 10000, 100) + 1
    names = [f"{cohort}_seed{s}" for s in seeds]
    if checkpoint.columns.to_list() != names:
        raise ValueError("R permutation seed order differs from the historical workbook")
    scanner = CountScan(values, centers)
    counts = {}
    for seed, name in zip(seeds, names):
        permuted = r_sample(int(seed), len(age), len(age))
        counts[name] = scanner.counts(age[permuted], sex[permuted])
    table = pd.DataFrame(counts, index=pd.Index(centers, name="age"))
    table.to_csv(out / f"{prefix}_permutation_counts.tsv", sep="\t")
    historical = checkpoint.reindex(table.index)
    overlap = historical.notna()
    mismatches = int(((table != historical) & overlap).to_numpy().sum())
    if mismatches:
        raise ValueError(f"{cohort}: {mismatches} permutation counts differ from the archive.")
    return {
        "archive_sha256": sha256(archived_file), "master_seed": 2025,
        "permutations": len(seeds), "matching_seed_order": True,
        "archived_values_compared": int(overlap.to_numpy().sum()),
        "count_mismatches": mismatches,
        "maximum_count": int(table.to_numpy().max()),
    }


def compare_statistics(current, historical):
    results = {}
    for label, pattern in {
        "age_coefficient": r"^Age\d+_coefficient$",
        "age_p": r"^Age\d+_pvalue$",
        "age_q": r"^Age\d+_padjust$",
        "sex_coefficient": r"^Gendermale\d+_coefficient$",
        "sex_p": r"^Gender\d+_pvalue$",
        "sex_q": r"^Gender\d+_padjust$",
        "intercept": r"^X\.Intercept\.\d+_coefficient$",
    }.items():
        hist = historical.filter(regex=pattern)
        calc = current.filter(regex=pattern)
        if hist.shape[1] == 0:
            continue
        if not set(hist.index) <= set(calc.index) or not set(hist.columns) <= set(calc.columns):
            raise ValueError(f"Archive and replay differ in protein or window coverage for {label}")
        omitted_rows = calc.index.difference(hist.index)
        omitted_columns = calc.columns.difference(hist.columns)
        if calc.loc[omitted_rows].notna().any().any() or calc[omitted_columns].notna().any().any():
            raise ValueError(f"Archive omits estimable statistics for {label}")
        a = calc.loc[hist.index, hist.columns].to_numpy(dtype=float)
        b = hist.to_numpy(dtype=float)
        paired = np.isfinite(a) & np.isfinite(b)
        delta = np.abs(a[paired] - b[paired])
        results[label] = {
            "windows": hist.shape[1],
            "matched_finite_values": int(paired.sum()),
            "missing_mask_mismatches": int((np.isfinite(a) ^ np.isfinite(b)).sum()),
            "max_absolute_difference": float(delta.max(initial=0)),
            "values_outside_1e-8": int((delta > 1e-8).sum()),
            "significant_membership_mismatches": int(((a < 0.05) ^ (b < 0.05)).sum())
            if label.endswith("_q") else None,
        }
    if not results:
        raise ValueError("No historical statistics columns recognized")
    return results


def peak_tables(table, out, archive):
    significant = {age: table.index[table[f"Age{age}_padjust"] < 0.05] for age in PEAKS}
    sets = pd.DataFrame({f"age_{age}": table.index.isin(ids) for age, ids in significant.items()},
                        index=table.index)
    sets.loc[sets.any(axis=1)].to_csv(out / "figure3b_peak_membership.tsv", sep="\t")
    top = {}
    for age, ids in significant.items():
        effect = table.loc[ids, f"Age{age}_coefficient"]
        top[age] = effect.abs().sort_values(ascending=False, kind="stable").head(10).index
    ordered = top[72].union(top[85], sort=False)
    cols = [f"Age{age}_{stat}" for age in PEAKS for stat in ("coefficient", "pvalue", "padjust")]
    heatmap = table.loc[ordered, cols].copy()
    for age in PEAKS:
        heatmap[f"rank_at_{age}"] = pd.Series(range(1, 11), index=top[age], dtype="Int64")
    genes = pd.read_excel(archive / "results" /
                         "NLzscore_DESWAN_slide1_10buckets_padjust0.05_Proteins_20260108.xlsx",
                         engine="calamine")
    for column in genes.columns.drop("Genes"):
        if set(genes[column].dropna()) != set(table.index[table[column] < 0.05]):
            raise ValueError(f"Significant accessions differ from the archived list in {column}")
    gene_names = {}
    for col in genes.columns.drop("Genes"):
        gene_names.update(genes[[col, "Genes"]].dropna().set_index(col)["Genes"].to_dict())
    heatmap.insert(0, "gene", heatmap.index.map(gene_names))
    heatmap.to_csv(out / "figure3c_top_proteins.tsv", sep="\t")
    significant_overlap = significant[72].intersection(significant[85])
    return {
        "age_72": int(len(significant[72])),
        "age_85": int(len(significant[85])),
        "age_72_only": int(len(significant[72].difference(significant[85]))),
        "age_85_only": int(len(significant[85].difference(significant[72]))),
        "both_ages": int(len(significant[72].intersection(significant[85]))),
        "age_centers_with_verified_significant_membership": len(genes.columns) - 1,
        "top_protein_union": ordered.to_list(),
        "top_protein_intersection": top[72].intersection(top[85]).to_list(),
        "displayed_proteins_significant_at_both_waves": ordered.intersection(significant_overlap).to_list(),
        "GDF15_absolute_coefficient_rank": {
            age: int(table.loc[ids, f"Age{age}_coefficient"].abs().rank(ascending=False)["Q99988"])
            for age, ids in significant.items()
        },
    }


def run_cohort(source_root, archive, out, cohort, permutations):
    first_protein, _ = COHORTS[cohort]
    source_file = source_root / "data" / "ratio_based_zzz" / (
        f"GNHSU_{cohort}_unique_sample_analysis_matirx_20251112.xlsx"
    )
    archived_input = archive / "inputs" / f"GNHSU_{cohort}_individual_sample_analysis_matirx20260108.xlsx"
    archived_results = archive / "results" / f"{cohort}zscore_DESWAN_slide1_10buckets_20260108.xlsx"
    print(f"Reading {cohort} source and recovering the original visit order.", flush=True)
    source = workbook(source_file)
    samples = select_participants(source, cohort)
    protein = samples.columns[first_protein:]
    raw = samples.loc[:, protein].to_numpy(dtype=float)
    age = np.ceil(samples["Age"].to_numpy(dtype=float)).astype(int)
    sex = samples["Gender"].to_numpy(dtype=float)
    if not samples["Age"].between(0, 120).all() or not np.isin(sex, [0, 1]).all():
        raise ValueError(f"{cohort}: invalid age or sex")
    result = {
        "source_sha256": sha256(source_file),
        "source_samples": len(source),
        "participants": len(samples),
        "protein_columns": len(protein),
        "selected_visits": samples["Followup"].value_counts().sort_index().to_dict(),
        "minimum_ceiling_age": int(age.min()),
        "maximum_ceiling_age": int(age.max()),
    }
    del source
    if archived_input.exists():
        historic = workbook(archived_input)
        columns_match = samples.columns.equals(historic.columns)
        index_matches = samples.index.equals(historic.index)
        abundance = historic.reindex(index=samples.index, columns=protein).to_numpy(dtype=float)
        result["archived_input"] = {
            "sha256": sha256(archived_input),
            "same_column_order": columns_match,
            "same_sample_order": index_matches,
            "same_age_id_visit_and_sex": samples[["Age", "ID", "Followup", "Gender"]].equals(
                historic.reindex(samples.index)[["Age", "ID", "Followup", "Gender"]]
            ),
            "same_abundance_cells": bool(np.array_equal(raw, abundance, equal_nan=True)),
            "max_absolute_abundance_difference": float(np.nanmax(np.abs(raw - abundance))),
        }
        del historic, abundance
    values = standardized(raw)
    centers = range(age.min(), age.max() + 1)
    table = scan_table(values, age, centers, protein, 10, sex)
    out.mkdir(parents=True, exist_ok=True)
    prefix = "figure3" if cohort == "NL" else "ccfh"
    table.to_csv(out / f"{prefix}_deswan_statistics.tsv.gz", sep="\t",
                 compression={"method": "gzip", "mtime": 0})
    window_counts(table).to_csv(out / f"{prefix}_window_counts.tsv", sep="\t")
    if archived_results.exists():
        result["archived_statistics_sha256"] = sha256(archived_results)
        result["archived_statistics_comparison"] = compare_statistics(table, workbook(archived_results))
    if cohort == "NL":
        result["figure3_peak_comparison"] = peak_tables(table, out, archive)
    if permutations:
        print(f"Replaying the 100 {cohort} label permutations.", flush=True)
        result["permutation_check"] = replay_permutation(values, age, sex, centers, archive, prefix, out, cohort)
    for bucket in (15, 20, 25):
        sensitivity = scan_table(values, age, centers, protein, bucket, sex)
        window_counts(sensitivity).to_csv(out / f"{prefix}_bucket_{bucket}_counts.tsv", sep="\t")
    for label, code in (("female", 0), ("male", 1)):
        subset = sex == code
        stratum_age = age[subset]
        stratum = scan_table(standardized(raw[subset]), stratum_age,
                             range(stratum_age.min(), stratum_age.max() + 1), protein, 10)
        window_counts(stratum).to_csv(out / f"{prefix}_{label}_window_counts.tsv", sep="\t")
        reference = archive / "results" / f"NL_{label.title() if code == 0 else label}_zscore_DESWAN_slide1_10buckets_20260108.xlsx"
        if cohort == "NL" and reference.exists():
            result[f"{label}_stratum_comparison"] = compare_statistics(stratum, workbook(reference))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    parser.add_argument("--archive", type=Path, default=OUT / "archive",
                        help="Historical results/ archive, optionally with the controlled inputs/ subdirectory")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--permutations", action="store_true")
    args = parser.parse_args()
    cohorts = COHORTS if args.cohort == "both" else (args.cohort,)
    report = {}
    for cohort in cohorts:
        report[cohort] = run_cohort(args.source_root, args.archive, args.output, cohort, args.permutations)
    report["parameters"] = {
        "age_rounding": "ceiling", "bucket_years_each_side": 10,
        "remove_center_age": True, "standardization_sd_ddof": 1,
        "test": "Gaussian GLM Type II scaled likelihood-ratio chi-square",
        "multiple_testing": "BH separately for each age center and term",
        "threshold": 0.05,
    }
    (args.output / "DESWAN_REPLAY.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
