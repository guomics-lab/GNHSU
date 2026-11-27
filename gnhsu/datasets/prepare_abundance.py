"""Rebuild protein-abundance ratios from the archived protein-by-run workbook."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


BATCH = re.compile(r"b(\d+)", flags=re.IGNORECASE)


def by_batch(matrix):
    pools, samples = {}, {}
    for column in matrix.columns:
        match = BATCH.match(str(column))
        if match is None:
            continue
        batch = match.group(0).lower()
        if "pool" in str(column).lower():
            pools[batch] = column
        else:
            samples.setdefault(batch, []).append(column)
    tables = [
        matrix.loc[:, columns].div(matrix.loc[:, pools[batch]], axis=0)
        for batch, columns in samples.items()
        if batch in pools
    ]
    nonpools = [col for col in matrix if "pool" not in str(col).lower()]
    result = pd.concat(tables, axis=1).replace([np.inf, -np.inf], np.nan)
    return result.reindex(columns=nonpools).dropna(axis=1, how="all")


def by_plate(matrix, metadata):
    metadata = metadata.loc[metadata["delete"].isna()].copy()
    filename = metadata["filename"].astype(str)
    pooled = metadata.loc[metadata["pool"].notna() &
                          ~filename.str.contains("pool|rep", regex=True)]
    batch_number = metadata["Batch"].str.extract(BATCH, expand=False).astype("Int64")
    plate = (batch_number - 1) // 3 + 1
    references = {}
    for number in sorted(plate.dropna().unique()):
        first = (number - 1) * 3 + 1
        if first == 112:
            reference = "b115_32"
        else:
            ids = pooled.loc[pooled["Batch"] == f"b{first}", "sid2"]
            if ids.empty:
                raise ValueError(f"Missing workflow reference for plate {number}.")
            reference = ids.iloc[0]
        if reference in matrix:
            references[number] = reference
    sample_plates = dict(zip(metadata["sid2"].astype(str), plate))
    groups = {}
    for col in matrix:
        ref = references.get(sample_plates.get(col))
        if ref is not None and col != ref:
            groups.setdefault(ref, []).append(col)
    result = pd.concat(
        [matrix.loc[:, columns].div(matrix.loc[:, ref], axis=0) for ref, columns in groups.items()],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan)
    return result.loc[:, matrix.columns[matrix.columns.isin(result.columns)]]


def compare(result, reference):
    archived = pd.read_csv(reference, index_col=0, float_precision="round_trip")
    pd.testing.assert_index_equal(result.index, archived.index)
    pd.testing.assert_index_equal(result.columns, archived.columns)
    original = archived.to_numpy(dtype=float)
    computed = result.to_numpy(dtype=float)
    np.testing.assert_array_equal(np.isnan(computed), np.isnan(original))
    np.testing.assert_allclose(computed, original, atol=1e-12, rtol=1e-12, equal_nan=True)
    return {
        "proteins": result.shape[0], "runs": result.shape[1],
        "max_absolute_difference": float(np.nanmax(np.abs(computed - original))),
        "cell_count": result.size, "missing_count": int(np.isnan(computed).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.source_root / "data/ratio_based_zzz"
    abundance = pd.read_excel(
        source / "mat_2390pros5077samples_20250926.xlsx", index_col=0, engine="calamine",
    )
    metadata = pd.read_excel(source / "sampleinfo_identifyNum1.xlsx", engine="calamine")
    args.output.mkdir(parents=True, exist_ok=True)
    audit = {}
    for method, result in (("ratio", by_batch(abundance)), ("plate", by_plate(abundance, metadata))):
        filename = f"data_{method}_corrected.csv"
        audit[method] = compare(result, source / filename)
        result.to_csv(args.output / filename)
    (args.output / "ABUNDANCE_REPLAY.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
