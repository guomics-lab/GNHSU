"""Compare branches, record figure provenance and verify the private review release."""


from gnhsu.common.integrity import sha256 as sha
import ast
import json
import pandas as pd
import pymupdf
from PIL import Image, ImageDraw

from gnhsu.common.paths import ROOT
OUT = ROOT / "retraining_20261126"


def main():
    audit = json.loads((OUT / "binary_model/REPRODUCTION_AUDIT.json").read_text())
    if audit["status"] != "pass" or audit["passing_final_comparisons"] != 45:
        raise RuntimeError("The new branch has not passed all binary prediction checks")
    for name, columns in [
        ("FINAL_METRICS", ["organ", "split"]),
        ("BURDEN", ["disease", "term"]),
        ("GROUP_CONTRASTS", ["disease", "term"]),
    ]:
        source = {
            "FINAL_METRICS": "performance_verified.csv",
            "BURDEN": "figure5D_continuous_burden.csv",
            "GROUP_CONTRASTS": "figure5E_group_contrasts.csv",
        }[name]
        old = pd.read_csv(ROOT / "results/scientific" / source)
        new = pd.read_csv(OUT / "scientific" / source)
        if old.duplicated(columns).any() or new.duplicated(columns).any():
            raise RuntimeError(f"Ambiguous comparison keys: {name}")
        merged = old.merge(new, on=columns, suffixes=("_historical", "_regenerated"), validate="one_to_one")
        if len(merged) != len(old) or len(merged) != len(new):
            raise RuntimeError(f"Incomplete branch comparison: {name}")
        for metric in ["r", "MAE", "OR", "logOR", "q_value"]:
            if metric + "_historical" in merged:
                merged["delta_" + metric] = merged[metric + "_regenerated"] - merged[metric + "_historical"]
        merged.to_csv(OUT / f"HISTORICAL_VS_REGENERATED_{name}.csv", index=False)

    fonts, figures, tiles = [], [], []
    for path in sorted((OUT / "figures").glob("*.pdf")):
        panel = path.stem
        if panel.startswith("Figure5"):
            table = "figure5_ABC_disease_results.csv" if panel[-1] in "ABC" else "figure5D_continuous_burden.csv" if panel[-1] == "D" else "figure5E_group_contrasts.csv"
        elif panel.startswith("Figure4B"):
            table = "figure4B_correlations_" + panel.split("_")[-1] + ".csv"
        else:
            table = "longitudinal_subject_structure.csv"
        table_path = OUT / "scientific" / table
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc):
                for xref, _, kind, name, *_ in page.get_fonts(full=True):
                    fonts.append({"path": path.relative_to(ROOT).as_posix(), "page": number + 1, "font": name, "type": kind, "embedded": bool(xref and doc.extract_font(xref)[3])})
            pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.thumbnail((960, 640))
        tile = Image.new("RGB", (1000, 690), "white")
        tile.paste(image, ((1000 - image.width) // 2, 35))
        ImageDraw.Draw(tile).text((10, 8), panel + " / regenerated", fill="black")
        tiles.append(tile)
        figures.append({"panel": panel, "figure_path": path.relative_to(ROOT).as_posix(), "figure_sha256": sha(path), "source_table": table_path.relative_to(ROOT).as_posix(), "source_table_sha256": sha(table_path), "script": "gnhsu/workflows/legacy/reproduce_scientific_results.py", "script_sha256": sha(ROOT / "gnhsu/workflows/legacy/reproduce_scientific_results.py"), "model_registry_sha256": sha(OUT / "MODEL_REGISTRY_REGENERATED.json"), "branch": "regenerated_20261126", "historically_equivalent": False})
    pd.DataFrame(fonts).to_csv(OUT / "FIGURE_FONTS.csv", index=False)
    pd.DataFrame(figures).to_csv(OUT / "FIGURE_PROVENANCE.csv", index=False)
    preview = OUT / "visual_review"
    preview.mkdir(exist_ok=True)
    for start in range(0, len(tiles), 4):
        sheet = Image.new("RGB", (2000, 1380), "#eeeeee")
        for index, tile in enumerate(tiles[start:start + 4]):
            sheet.paste(tile, ((index % 2) * 1000, (index // 2) * 690))
        sheet.save(preview / f"regenerated_panels_{start // 4 + 1}.png")
    code = []
    for path in sorted((ROOT / "gnhsu").rglob("*.py")):
        text = path.read_text(encoding="utf-8-sig")
        ast.parse(text)
        code.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path), "syntax": "pass", "Chinese_characters": sum("\u3400" <= c <= "\u9fff" for c in text)})
    pd.DataFrame(code).to_csv(ROOT / "audit/DELIVERED_CODE_AUDIT.csv", index=False)
    summary = {"binary_final_comparisons_passed": audit["passing_final_comparisons"], "binary_tolerance_years": audit["tolerance"], "regenerated_main_pdfs": len(figures), "unembedded_font_resources": sum(not row["embedded"] for row in fonts), "type3_font_resources": sum(row["type"] == "Type3" for row in fonts), "code_files": len(code), "code_Chinese_characters": sum(row["Chinese_characters"] for row in code), "historical_equivalence": False, "complete_manuscript_submission_clearance": False}
    (OUT / "BRANCH_REVIEW_STATUS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.name == "RELEASE_MANIFEST.csv" or "__pycache__" in path.parts:
            continue
        manifest.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)})
    pd.DataFrame(manifest).to_csv(ROOT / "RELEASE_MANIFEST.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
