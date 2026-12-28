"""Every run in the tuning folders as a markdown table and as one CSV. Usage: minimal_markdown.py <folder name>..."""

import json
import sys

import pandas as pd

from minimal_run import OUTPUT

COLUMNS = {"purity": "purity", "OR": "OR rate", "meaning": "meaning", "completeness": "complete", "edge precision": "edge", "recovery IoU": "recovery", "near-copies": "copies", "variance explained": "var. expl.", "GeoScore": "GeoScore",
           "transfer AUC": "transfer AUC"}
table = pd.concat([pd.DataFrame([json.loads(p.read_text()) for p in (OUTPUT / name).glob("*.json")]).assign(folder=name) for name in sys.argv[1:]])
table.to_csv(OUTPUT / "all_tuning_runs.csv", index=False)
print("| run | variant | " + " | ".join(COLUMNS.values()) + " |\n|---|---|" + "---:|" * len(COLUMNS))
for _, row in table.sort_values(["folder", "recovery IoU"], ascending=[True, False]).iterrows():
    cell = lambda c: "-" if c not in row or pd.isna(row[c]) else (f"{row[c]:.0f}" if c == "GeoScore" else f"{row[c]:.2f}")
    print(f"| {row['folder']} | {row['variant']} | " + " | ".join(cell(c) for c in COLUMNS) + " |")
