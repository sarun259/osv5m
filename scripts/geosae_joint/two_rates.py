"""How often are pairs real, and how often do they share a cue? python two_rates.py --seeds 20 21 22 [--output final_rates]

Pools the pairs of all seeds. Intervals resample maps, so they leave out the uncertainty from which contributors and seeds were drawn. "of all maps" counts maps without a testable pair as failures.
The floor is how often one of a pair's own nulls (B swapped for a component of another feature) has AUC >= 0.6. A lucky swap must also beat 90% of the others, so the true floor is at most this and at most 10%.
"""

import argparse

import numpy as np
import pandas as pd

from two_table import FOLDER

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seeds", type=int, nargs="+", required=True)
parser.add_argument("--output")
args = parser.parse_args()
random, rows = np.random.default_rng(0), []
for path in sorted((FOLDER / "runs").glob(f"*_s{args.seeds[0]}.json")):
    variant, parts, tested = path.stem.rsplit("_s", 1)[0], [], 0
    stems = [FOLDER / f"runs/{variant}_s{s}" for s in args.seeds]
    if not all(s.with_name(s.name + ".json").exists() for s in stems):
        continue
    for stem in stems:
        parts.append(pd.read_parquet(f"{stem}-pairs.parquet"))
        maps = pd.read_parquet(f"{stem}-maps.parquet")
        tested += min(512, (maps["components"] > 0).sum())
    pairs = pd.concat(parts)
    if len(pairs) < 50:  # one region per map
        continue
    far = pairs.dropna(subset="transfer")
    good = far["real"].astype(bool) & far["shares a cue"].astype(bool)
    apart = far[~far["same continent"].astype(bool)]  # neighbors by climate zone are easier, so also look at pairs across continents

    def rate(values, of=None):
        values = np.asarray(values, dtype=float)
        values = np.concatenate([values, np.zeros(of - len(values))]) if of else values
        low, high = np.quantile(random.choice(values, (1000, len(values))).mean(1), [0.025, 0.975])
        return f"{values.mean():.0%} [{low:.0%}, {high:.0%}]"
    rows.append({"variant": variant, "pairs": len(pairs), "real": rate(pairs["real"]), "real, of all maps": rate(pairs["real"], tested), "shares a cue": rate(far["shares a cue"]), "across continents": rate(apart["shares a cue"]),
                 "floor at most": f"{min(0.1, far['null passes'].mean()):.0%}", "real and shared, of all maps": rate(good, tested),
                 "each seed: real": " / ".join(f"{p['real'].astype(float).mean():.0%}" for p in parts), "each seed: shares": " / ".join(f"{p['shares a cue'].dropna().astype(float).mean():.0%}" for p in parts)})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
if args.output:
    table.to_csv(FOLDER / f"{args.output}.csv", index=False)
