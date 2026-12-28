"""Collect the runs: python two_table.py --seeds 10 --base r15 [--output screen]. Light enough for a login node.

Writes <output>.csv (every number of every run) and <output>_differences.csv: the variant minus the base, averaged over seeds, with 95% intervals from
resampling contributors. Every run used the same resamples, so a difference is taken within each resample.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path.home() / "orcd/scratch/osv5m-geosae/joint/two_regions"
SHOWN = ["GeoScore", "GeoScore T=1", "variance explained", "gate-map AUC", "gate-map AP lift", "climate AUC", "climate map IoU", "climate AP", "area AP", "area map IoU", "areas found by gate", "areas found by map"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--base", default="r15")
    parser.add_argument("--output")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for s in args.seeds for p in sorted((FOLDER / "runs").glob(f"*_s{s}.json"))]
    table = pd.DataFrame(runs)
    if args.only:
        table = table[table["variant"].isin(args.only)]
    mean = table.groupby("variant").mean().drop(columns="seed")
    print(mean.T.round(3).to_string())
    boots = {(v, s): np.load(FOLDER / f"runs/{v}_s{s}.npz") for v, s in zip(table["variant"], table["seed"])}
    rows = []
    for variant in mean.index:
        base = args.base + "_alone" * variant.endswith("_alone")
        seeds = [s for s in args.seeds if (variant, s) in boots and (base, s) in boots]
        if variant == base or not seeds:
            continue
        for name in SHOWN:
            each = np.stack([boots[variant, s][name] - boots[base, s][name] for s in seeds])
            low, high = np.quantile(each.mean(0)[1:], [0.025, 0.975])
            rows.append({"variant": variant, "minus": base, "score": name, "difference": each[:, 0].mean(), "low": low, "high": high, "seeds": " / ".join(f"{v:.3g}" for v in each[:, 0])})
    differences = pd.DataFrame(rows)
    if len(differences):
        text = differences.assign(cell=[f"{d:+.3g} [{l:.3g}, {h:.3g}]" for d, l, h in zip(differences["difference"], differences["low"], differences["high"])])
        print(text.pivot(index="score", columns="variant", values="cell").loc[SHOWN].T.to_string())
    if args.output:
        table.to_csv(FOLDER / f"{args.output}.csv", index=False)
        differences.to_csv(FOLDER / f"{args.output}_differences.csv", index=False)


if __name__ == "__main__":
    main()
