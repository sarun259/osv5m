"""Compares development results: python finer_table.py [--folder screen] [--against "softmax 160"] [--rule best|argmax|T=1...] [names...]

For every variant and group: GeoScore under a rule chosen on "familiar >1 km" (its own best, unless --rule), the difference from --against, each at its
own best rule, with 95% intervals from resampling contributors. The rule is chosen on the same photos, so gains are slightly flattered.
"""

import argparse

import numpy as np
import pandas as pd

from finer_data import FINER_RUN
from finer_model import RULES

BOOTSTRAPS = 1000


def groups(table):
    main = table["familiar >1 km"]
    return {"familiar >1 km": main, "familiar >5 km": main & (table["nearest_km"] > 5), "any distance": table["familiar any distance"],
            "<1 km": table["familiar any distance"] & (table["nearest_km"] < 1), "left out": table["left out"]}


def geoscore(km):
    return 5000 * np.exp(-km / 1492.7)


def interval(gain, creator):
    codes = pd.factorize(creator)[0]
    total, count, random = np.bincount(codes, weights=gain), np.bincount(codes), np.random.default_rng(0)
    times = random.multinomial(len(count), np.full(len(count), 1 / len(count)), size=BOOTSTRAPS)
    return gain.mean(), *np.quantile((times @ total) / (times @ count), [0.025, 0.975])


def load(folder):
    """{variant: {seed: table}}, rows in the same order."""
    runs = {}
    for path in sorted((FINER_RUN / folder).glob("* s*.parquet")):
        name, _, seed = path.stem.rpartition(" s")
        runs.setdefault(name, {})[int(seed)] = pd.read_parquet(path).sort_values("row").reset_index(drop=True)
    return runs


def best_rule(tables, rules=RULES):
    chosen = next(iter(tables.values()))["familiar >1 km"]
    scores = {rule: np.mean([geoscore(t.loc[chosen, rule]).mean() for t in tables.values()]) for rule in rules}
    return max(scores, key=scores.get), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--folder", default="screen")
    parser.add_argument("--against", default="softmax 160")
    parser.add_argument("--rule", default="best")
    parser.add_argument("--plain", action="store_true", help="only argmax and one-stage rules")
    args = parser.parse_args()
    runs, rows, others = load(args.folder), [], []
    everywhere = [r for r in RULES if all(r in t.columns for tables in runs.values() for t in tables.values())]
    rules = [r for r in everywhere if "/" not in r] if args.plain else everywhere
    pick = lambda name: best_rule(runs[name], rules)[0] if args.rule == "best" else args.rule
    reference_rule = pick(args.against)
    for name in args.names or runs:
        tables, rule = runs[name], pick(name)
        scores = best_rule(tables, everywhere)[1]
        first = next(iter(tables.values()))
        seeds = sorted(set(tables) & set(runs[args.against]))
        row = {"variant": name, "seeds": len(tables), "rule": rule, "argmax": scores["argmax"], "T=1": scores["T=1"], "T=2": scores["T=2"]}
        detail = {"variant": name}
        for group, chosen in groups(first).items():
            points = np.mean([geoscore(t[rule]) for t in tables.values()], axis=0)
            row[group] = points[chosen].mean()
            if name != args.against and seeds:
                gain = np.mean([geoscore(tables[s][rule]) - geoscore(runs[args.against][s][reference_rule]) for s in seeds], axis=0)
                mean, low, high = interval(gain[chosen], first.loc[chosen, "creator"])
                detail[group] = f"{mean:+.0f} [{low:.0f}, {high:.0f}]"
        chosen = first["familiar >1 km"]
        average = lambda values: np.mean([values(t[chosen]) for t in tables.values()])
        row |= {f"<{k} km": 100 * average(lambda t: (t[rule] < k).mean()) for k in [25, 100, 250]} | {"median km": average(lambda t: t[rule].median())}
        # Loss of GeoScore even with the right place, and the rest, from choosing a wrong one.
        row |= {"lost inside": 5000 - average(lambda t: geoscore(t["oracle"]).mean()), "lost by wrong place": average(lambda t: (geoscore(t["oracle"]) - geoscore(t[rule])).mean())}
        rows.append(row)
        others.append(detail)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(1).to_string(index=False), f"\n\nminus '{args.against}' ({reference_rule})")
    print(pd.DataFrame(others).to_string(index=False))


if __name__ == "__main__":
    main()
