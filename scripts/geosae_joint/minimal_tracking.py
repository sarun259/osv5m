"""Do the measures that need no truth follow the true ones? Spearman correlations over maps (within each run, then averaged) and over runs.

Usage: minimal_tracking.py <folder name>..."""

import json
import sys

import pandas as pd

from minimal_run import OUTPUT

PAIRS = [("transfer AUC", "purity"), ("same meaning", "purity"), ("transfer AUC", "meaning"), ("same meaning", "meaning"), ("gate edge", "edge precision"), ("gate-map AUC", "purity")]

runs, over_maps = [], []
for name in sys.argv[1:]:
    for path in sorted((OUTPUT / name).glob("*.json")):
        runs.append(json.loads(path.read_text()))
        table = pd.read_csv(path.with_suffix(".csv"))
        # Truth-free purity compares components, so it exists only for maps with two or more.
        over_maps.append({f"{a} ~ {b}": table[a].corr(table[b], method="spearman") if {a, b} <= set(table) and table[[a, b]].dropna().shape[0] >= 30 else float("nan") for a, b in PAIRS})
runs, over_maps = pd.DataFrame(runs), pd.DataFrame(over_maps)
print(pd.DataFrame({"over maps, mean of runs": over_maps.mean(), "runs": over_maps.count(), "over runs": {f"{a} ~ {b}": runs[a].corr(runs[b], method="spearman") for a, b in PAIRS}}).round(2).to_string(), f"\n{len(runs)} runs")
