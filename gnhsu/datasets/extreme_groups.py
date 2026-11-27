"""Compute sample membership and mean age gaps by extreme group."""

import pandas as pd


ORGANS = [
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
GROUPS = ["multiorgan", *ORGANS]


def summarize(z):
    high = z[ORGANS].ge(2)
    low = z[ORGANS].le(-2)
    counts, means, membership = [], [], []
    for suffix, flags, opposite in [("plus", high, low), ("minus", low, high)]:
        directional_count = flags.sum(axis=1)
        unidirectional = ~opposite.any(axis=1)
        for group in GROUPS:
            mask = (
                (directional_count > 1)
                if group == "multiorgan"
                else (directional_count == 1) & flags[group]
            )
            sub = z.loc[mask & unidirectional]
            name = f"{group}_{suffix}"
            counts.append(
                {
                    "group_id": name,
                    "n_samples": len(sub),
                    "percent_of_analysis_set": 100 * len(sub) / len(z),
                }
            )
            vals = sub[ORGANS].mean()
            for organ, value in {**vals.to_dict(), "multi_organ": vals.mean()}.items():
                means.append(
                    {
                        "group_id": name,
                        "organ": organ,
                        "mean_z_age_gap": value,
                        "n_samples": len(sub),
                    }
                )
            membership.append(sub[["split", "sid1"]].assign(group_id=name))
    return (
        pd.DataFrame(counts),
        pd.DataFrame(means),
        pd.concat(membership, ignore_index=True),
    )
