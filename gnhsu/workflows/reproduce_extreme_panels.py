"""Recompute the Figure 4C/D group summaries and export the legend layout."""

import argparse
import json
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from gnhsu.figures.extreme_ageing import draw_body_maps, draw_heatmap

from gnhsu.common.paths import ROOT
from gnhsu.datasets.extreme_groups import summarize
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    source = args.source_root / "data/14age_model/AGE_GAP_FINAL_SPLIT_DFREF_20260820"
    archived_input = source / "00_inputs/z_age_gap.csv"
    inferred_input = (
        ROOT / "historical_reconstruction/scientific/z_age_gap_by_cohort.csv"
    )
    out = ROOT / "upstream_reproduction/extreme_panels"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
    audit = []
    for mode, path in [
        ("archived_split_disease_free", archived_input),
        ("historical_stack", inferred_input),
    ]:
        z = pd.read_csv(path, dtype={"sid1": str})
        for tag, splits in [("val", ["val"]), ("val_test", ["val", "test"])]:
            subset = z[z.split.isin(splits)].copy()
            if subset.empty or subset.duplicated(["split", "sid1"]).any():
                raise ValueError("Missing or duplicate sample keys")
            counts, means, membership = summarize(subset)
            record = {
                "input_mode": mode,
                "input_sha256": sha(path),
                "split": tag,
                "n_samples": len(subset),
                "groups": len(counts),
            }
            if mode == "archived_split_disease_free":
                tables = source / "01_age_gap/tables"
                old = pd.read_csv(tables / f"fig5d_group_mean_z_{tag}.csv")
                cmp = old.merge(
                    means,
                    on=["group_id", "organ"],
                    suffixes=("_old", "_new"),
                    validate="one_to_one",
                )
                if len(cmp) != len(old) or len(cmp) != len(means):
                    raise ValueError("Archived summary keys differ")
                np.testing.assert_array_equal(cmp.n_samples_old, cmp.n_samples_new)
                np.testing.assert_allclose(
                    cmp.mean_z_age_gap_old,
                    cmp.mean_z_age_gap_new,
                    atol=1e-12,
                    rtol=0,
                    equal_nan=True,
                )
                record["max_mean_difference"] = float(
                    (cmp.mean_z_age_gap_old - cmp.mean_z_age_gap_new).abs().max()
                )
                keys = ["group_id", "split", "sid1"]
                prior = pd.read_csv(
                    tables / f"fig5d_selected_samples_{tag}.csv", dtype={"sid1": str}
                )
                assert set(prior[keys].itertuples(index=False, name=None)) == set(
                    membership[keys].itertuples(index=False, name=None)
                )
                record["archived_membership_matches"] = True
            target = out / f"{mode}_{tag}"
            target.mkdir(exist_ok=True)
            counts.to_csv(target / "group_counts.csv", index=False)
            means.to_csv(target / "group_means.csv", index=False)
            membership.to_csv(target / "group_membership.csv", index=False)
            draw_heatmap(counts, means, target / "Figure4C.pdf")
            if tag == "val":
                draw_body_maps(counts, means, target / "Figure4D.pdf")
            audit.append(record)
    (out / "RUN_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
