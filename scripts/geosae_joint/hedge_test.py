"""Apply the hedges chosen on seed 10 to seeds 20-22, unchanged, and compare them.

    JOB=<id> bash run.sh hedge_test hedge_test.py

New people: contributors without training photos in that seed, who were not left out in seed 10 either. Writes hedge_test.csv (scores),
hedge_differences.csv (paired differences, 95% intervals over contributors) and hedge_curves.csv (the T, L sweep, for the figure).
"""

import numpy as np
import pandas as pd
import torch

from common import OUTPUT, Data, nearest_place  # first
from final_compare import compare
from hedge import DEVELOPMENT_RUNS, GEOSCORE_KM, LENGTHS, RUNS, TEMPERATURES, Evidence, describe, kilometers_between, photo_groups, score, sphere_mean, summaries, summarize, sweep, true_kilometers
from hedge_learn import fit_blender, fit_picker

METRICS = ["points", "<100 km", "<250 km", ">2500 km", "country"]


def column(temperature, length):
    return TEMPERATURES.index(temperature) * len(LENGTHS) + LENGTHS.index(length)


def fit_on_seed_10(kind):
    """The global hedges and the learned ones. L is fixed at the GeoScore kernel: with T chosen, L from 750 to 3000 km score the same."""
    data = Data(people_seed=10)
    evidence, places, group = Evidence(DEVELOPMENT_RUNS[kind], data), data.places, photo_groups(data, 10)
    shape, points, own = {}, {}, {}
    for who in ["new", "familiar"]:
        rows = torch.from_numpy((group == who).nonzero()[0]).cuda()
        shape[who], _ = summaries(evidence, rows, places)
        kilometers = true_kilometers(data, rows)
        points[who] = score(kilometers.gather(1, sweep(evidence, rows, places).flatten(1)))
        if who == "new":
            likelihood_inputs = (rows, shape[who], kilometers, nearest_place(data.held_points[rows], places))
    columns = [column(t, GEOSCORE_KM) for t in TEMPERATURES]
    new, familiar = (points[who].mean(0)[columns] for who in ["new", "familiar"])
    best = columns[new.argmax()]
    # The mild hedge: the best for new people among those that cost familiar people nothing.
    harmless = familiar >= points["familiar"][:, column(1.0, 0)].mean()
    mild = columns[new.where(harmless, torch.zeros_like(new)).argmax()]
    print(f"{kind}: chosen on seed 10: T={TEMPERATURES[best // len(LENGTHS)]}, mild T={TEMPERATURES[mild // len(LENGTHS)]}", flush=True)
    calibrator = fit_blender(evidence, *likelihood_inputs, places, constant=True, likelihood=1.0)
    factors = {name: value.item() for name, value in zip(calibrator.parts, calibrator.settings(shape["new"][:1])[0][0])}
    print("   calibrated 1/T:", {name: round(value, 3) for name, value in factors.items()})
    # Both groups count the same, although there are more familiar photos.
    weights = torch.cat([torch.full((len(p),), 1 / len(p), device="cuda") for p in points.values()])
    both = fit_picker(torch.cat(list(shape.values())), torch.cat(list(points.values())), weights, hidden=64)
    return {"best": best, "mild": mild, "picker": fit_picker(shape["new"], points["new"], hidden=64), "picker for both": both, "factors": factors}


def guesses_of_every_rule(chosen, evidence, rows, data):
    """{rule: (photos, 3) points}, and the sweep."""
    places, swept = data.places, sweep(evidence, rows, data.places)
    flat, kilometers = swept.flatten(1), true_kilometers(data, rows)
    points = score(kilometers.gather(1, flat))
    pick = lambda columns: flat.gather(1, columns[:, None])[:, 0]
    best_t = chosen["best"] // len(LENGTHS)
    of_best_t = torch.arange(best_t * len(LENGTHS), (best_t + 1) * len(LENGTHS), device="cuda")
    probability = evidence.log_posterior(rows).exp()
    shape, _ = summaries(evidence, rows, places)
    calibrated = evidence.log_posterior(rows, scales=chosen["factors"]).exp()
    nearness = (-kilometers_between(places.points, places.points) / GEOSCORE_KM).exp()
    result = {"argmax": flat[:, column(1.0, 0)], "GeoScore kernel, T=1": flat[:, column(1.0, GEOSCORE_KM)], "geometric median, T=1": flat[:, column(1.0, np.inf)],
              "best global hedge": flat[:, chosen["best"]], "mild global hedge": flat[:, chosen["mild"]], "T per kind of evidence": (calibrated @ nearness).argmax(1), "learned hedge": pick(chosen["picker"](shape)), "learned on both groups": pick(chosen["picker for both"](shape)),
              "oracle L": pick(of_best_t[points[:, of_best_t].argmax(1)]), "oracle T and L": pick(points.argmax(1))}
    result = {name: places.points[guess] for name, guess in result.items()}
    return {"argmax": result.pop("argmax"), "average of top 5": sphere_mean(probability, places.points, 5), "average of all": sphere_mean(probability, places.points, 10**6)} | result, kilometers.gather(1, flat)


@torch.no_grad()
def test(model, seed, chosen, data):
    evidence = Evidence(RUNS[model].format(seed=seed), data)
    group, tables, curves = photo_groups(data, seed, exclude_seed=10), [], []
    for who in ["new", "familiar"]:
        rows = torch.from_numpy((group == who).nonzero()[0]).cuda()
        rules, swept = guesses_of_every_rule(chosen, evidence, rows, data)
        spread = None
        for name, guess in rules.items():
            table = describe(guess, evidence, rows, data)
            if spread is None:  # by the original posterior around the original guess
                mode, before = guess, table["mass within 500 km"]
                spread = np.where(before > 0.8, "concentrated", "spread out")
            moved = 6371 * (guess * mode).sum(1).clamp(-1, 1).arccos().cpu().numpy()
            tables.append(table.assign(rule=name, spread=spread, moved=moved, before=before, model=model, seed=seed, group=who, photo=rows.cpu().numpy(), person=data.held_creator[rows.cpu().numpy()]))
        for i, (t, l) in enumerate((t, l) for t in TEMPERATURES for l in LENGTHS):
            km = swept[:, i]
            curves.append({"model": model, "seed": seed, "group": who, "T": t, "L": l, "GeoScore": score(km).mean().item(), "median km": km.median().item(), "mean km": km.mean().item()}
                          | {f"<{limit} km": (km < limit).float().mean().item() for limit in [100, 250, 750, 2500]})
    return pd.concat(tables), pd.DataFrame(curves)


def main():
    pd.set_option("display.width", 250)
    chosen = {kind: fit_on_seed_10(kind) for kind in DEVELOPMENT_RUNS}
    tables, curves = [], []
    for seed in [20, 21, 22]:
        data = Data(people_seed=seed)
        for model in RUNS:
            table, curve = test(model, seed, chosen[model.split()[0]], data)
            tables.append(table)
            curves.append(curve)
            print(f"seed {seed}, {model} done", flush=True)
    photos, curves = pd.concat(tables, ignore_index=True), pd.concat(curves)
    curves.to_csv(OUTPUT / "hedge_curves.csv", index=False)
    photos["<100 km"], photos["<250 km"], photos[">2500 km"] = photos["km"] < 100, photos["km"] < 250, photos["km"] > 2500

    scores = []
    for part in ["all", "concentrated", "spread out"]:
        chunk = photos if part == "all" else photos[photos["spread"] == part]
        per_seed = chunk.groupby(["model", "group", "seed", "rule"], sort=False)[list(photos)].apply(lambda t: pd.Series(summarize(t))).reset_index()
        mean = per_seed.groupby(["model", "group", "rule"], sort=False).mean().drop(columns="seed").reset_index()
        scores += [per_seed.assign(part=part), mean.assign(part=part, seed="mean")]
        for (model, group), t in mean.groupby(["model", "group"], sort=False):
            if part == "all" or model == "maps":
                print(f"\n{model}, {group}, {part}: mean of seeds 20-22\n{t.drop(columns=['model', 'group']).round(3).to_string(index=False)}", flush=True)
    pd.concat(scores).to_csv(OUTPUT / "hedge_test.csv", index=False)

    differences = []
    pairs = [("best global hedge", "argmax"), ("mild global hedge", "argmax"), ("average of top 5", "argmax"), ("GeoScore kernel, T=1", "argmax"), ("best global hedge", "GeoScore kernel, T=1"), ("T per kind of evidence", "best global hedge"),
             ("learned hedge", "best global hedge"), ("learned hedge", "argmax"), ("learned on both groups", "mild global hedge")]
    for (model, group), chunk in photos.groupby(["model", "group"], sort=False):
        for part in ["all", "concentrated", "spread out"]:
            some = chunk if part == "all" else chunk[chunk["spread"] == part]
            for second, first in pairs if part == "all" else pairs[:1]:
                for metric in METRICS:
                    # compare() works on a table with one value per (model, photo), called "points".
                    table = some[["seed", "photo", "person"]].assign(model=some["rule"], points=some[metric].astype(float) * (1 if metric == "points" else 100))
                    differences.append({"model": model, "group": group, "part": part, "metric": metric} | compare(table, second, first, draws=1000))
    # Is hedging worth more to the maps or to the softmax? Compare the gains photo by photo.
    wide = photos[photos["rule"].isin(["argmax", "best global hedge"])].pivot(index=["model", "group", "seed", "photo", "person"], columns="rule", values="points")
    gain = (wide["best global hedge"] - wide["argmax"]).rename("points").reset_index()
    for group, chunk in gain.groupby("group"):
        for suffix in ["", " more"]:
            differences.append({"model": "gain of hedging", "group": group, "part": "all", "metric": "points"} | compare(chunk, "maps" + suffix, "softmax" + suffix, draws=1000))
    differences = pd.DataFrame(differences)
    differences.to_csv(OUTPUT / "hedge_differences.csv", index=False)
    print("\n" + differences.drop(columns=["photos", "people", "top person"]).round(1).to_string(index=False), flush=True)

    print("\nWhat happens to photos that the best global hedge moves by more than 250 km")
    for (model, group), chunk in photos.groupby(["model", "group"], sort=False):
        old, new = (chunk[chunk["rule"] == rule].reset_index(drop=True) for rule in ["argmax", "best global hedge"])
        moved = new["moved"] > 250
        better, worse = new["km"] < old["km"] - 100, new["km"] > old["km"] + 100
        print(f"{model}, {group}: moved {moved.mean():.1%}; of these {better[moved].mean():.1%} got closer by over 100 km, {worse[moved].mean():.1%} farther; mean gain {(new['points'] - old['points'])[moved].mean():.0f}; "
              f"mass within 500 km, before {old['mass within 500 km'][moved].mean():.2f}, after {new['mass within 500 km'][moved].mean():.2f}; more mass near the new guess in {(new['mass within 500 km'] > old['mass within 500 km'])[moved].mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
