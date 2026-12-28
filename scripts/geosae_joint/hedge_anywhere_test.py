"""Off-cell hedges on seeds 20-22. The rules below were written down before this script was first run, from seed 10 alone.

    JOB=<id> CPUS=8 bash run.sh hedge_anywhere_test hedge_anywhere_test.py

Seeds 20-22 were already used for the rules in hedge_test.py, so they are not untouched data.
"""

import json
import time

import numpy as np
import pandas as pd
import torch
from matplotlib.path import Path as Polygon

from build_site import load_countries  # after common, which it imports first
from common import OUTPUT, Data
from final_compare import compare
from hedge import DEVELOPMENT_RUNS, GEOSCORE_KM, RUNS, held_points, nearest_training_km, photo_groups
from hedge_anywhere import ARGMAX, BASELINE, SCORES, EvidenceWithGates, Rules, Searcher, error_km, information
from hedge_learn import fit_picker
from hedge_point_net import fit_point_net, net_inputs

MEDIAN = ("best", "power", 1, 2.8, "anywhere")
PLANNED = {"argmax": ARGMAX, "T=2 cell": BASELINE, "T=2 anywhere": ("best", "exp", GEOSCORE_KM, 2.0, "anywhere"), "median anywhere": MEDIAN, "median, cells only": ("best", "power", 1, 2.8, "cells"),
           "power 1.5 anywhere": ("best", "power", 1.5, 2.8, "anywhere"), "power 1.5, cells only": ("best", "power", 1.5, 2.8, "cells"), "within 2,500 km anywhere": ("best", "within", 2500, 2.0, "anywhere"), "plain mean, T=2": ("mean", "share", 1.0, 2.0)}
# Two switches (lowest decile, and the one chosen for GeoScore), three learned rules and the constant are added in main().


def in_sea(points, shapes):
    """Is each point outside every country? The outlines are coarse, so small islands count as sea."""
    xyz = points.cpu().numpy()
    flat = np.stack([np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), np.degrees(np.arcsin(xyz[:, 2].clip(-1, 1)))], 1)
    land = np.zeros(len(flat), bool)
    for country in shapes:
        inside = np.zeros(len(flat), bool)
        for ring in country:
            inside ^= Polygon(np.asarray(ring).reshape(-1, 2)).contains_points(flat)  # xor, so that holes are not land
        land |= inside
    return ~land


def learn_on_seed_10(plan):
    data = Data(people_seed=10)
    evidence, searcher = EvidenceWithGates(DEVELOPMENT_RUNS["maps"], data), Searcher(data.places)
    rows = torch.from_numpy((photo_groups(data, 10) == "new").nonzero()[0]).cuda()
    rules, truth = Rules(evidence, rows, data.places, searcher), held_points(data)[rows]
    inputs, keys = net_inputs(rules, data.places)
    learned = {}
    for score_name in ["GeoScore", "mean km"]:
        options = [BASELINE] + [as_rule(plan["rules"][score_name][family]) for family in plan["rules"][score_name] if family != "switch when uninformed"]
        offered = torch.from_numpy(np.stack([SCORES[score_name](error_km(rules(rule), truth)) for rule in options], 1).astype(np.float32)).cuda()
        learned[score_name] = (options, fit_picker(inputs, offered / offered.std() * 1000, hidden=64, steps=400))
    network = fit_point_net(inputs, keys, truth, "mean km")
    claimed = information(evidence, rows, searcher)["expected GeoScore"]
    return learned, network, np.quantile(claimed, np.arange(1, 10) / 10)


def as_rule(rule):
    return tuple(rule)


@torch.no_grad()
def guesses(rules, plan, learned, network, limits, info, places):
    points = {name: rules(rule) for name, rule in PLANNED.items()}
    claimed = torch.from_numpy(info["expected GeoScore"]).cuda()
    points["median only for the least informed 10%"] = torch.where((claimed <= limits[0])[:, None], points["median anywhere"], points["T=2 cell"])
    switch = plan["rules"]["GeoScore"]["switch when uninformed"]
    low = torch.from_numpy(info[switch["measure"]] <= switch["limit"]).cuda()
    points["switch chosen for GeoScore"] = torch.where(low[:, None], rules(as_rule(switch["rule"])), points["T=2 cell"])
    inputs, keys = net_inputs(rules, places)
    for score_name, (options, gate) in learned.items():
        offered = torch.stack([rules(rule) for rule in options], 1)
        points[f"learned gate for {score_name}"] = offered[torch.arange(len(offered)), gate(inputs)]
    points["network point for mean km"] = network(inputs, keys)
    points["best constant for GeoScore"] = rules(as_rule(plan["constants"]["GeoScore"]))
    points["best constant for mean km"] = rules(as_rule(plan["constants"]["mean km"]))
    return points


def main():
    begin, plan = time.time(), json.loads((OUTPUT / "hedge_anywhere_plan.json").read_text())
    learned, network, limits = learn_on_seed_10(plan)
    shapes, _ = load_countries()
    tables = []
    for seed in [20, 21, 22]:
        data = Data(people_seed=seed)
        searcher = Searcher(data.places)
        for model in ["maps", "maps more"]:
            evidence, group = EvidenceWithGates(RUNS[model].format(seed=seed), data), photo_groups(data, seed, exclude_seed=10)
            for who in ["new", "familiar"]:
                rows = torch.from_numpy((group == who).nonzero()[0]).cuda()
                rules, info = Rules(evidence, rows, data.places, searcher), information(evidence, rows, searcher)
                for name, points in guesses(rules, plan, learned, network, limits, info, data.places).items():
                    interesting = model == "maps" and who == "new"
                    tables.append(pd.DataFrame({"km": error_km(points, held_points(data)[rows]), "sea": in_sea(points, shapes) if interesting else np.nan, "far": (nearest_training_km(points.float(), data) > 200).cpu().numpy(), "decile": np.searchsorted(limits, info["expected GeoScore"]),
                                                "rule": name, "model": model, "group": who, "seed": seed, "photo": rows.cpu().numpy(), "person": data.held_creator[rows.cpu().numpy()]}))
        print(f"seed {seed} done, {time.time() - begin:.0f} s", flush=True)
    photos = pd.concat(tables, ignore_index=True)
    for name, score in SCORES.items():
        photos[name] = score(photos["km"].to_numpy())
    photos.to_parquet(OUTPUT / "hedge_anywhere_photos.parquet")

    scores = photos.groupby(["model", "group", "seed", "rule"], sort=False)[[*SCORES, "sea", "far"]].mean().join(photos.groupby(["model", "group", "seed", "rule"], sort=False)["km"].median().rename("median km"))
    scores = scores.groupby(["model", "group", "rule"], sort=False).mean()
    scores["root mean square km"] = 1000 * (-scores.pop("mean square km")) ** 0.5
    scores["mean km"] *= -1
    scores.to_csv(OUTPUT / "hedge_anywhere_test.csv")
    for key in [("maps", "new"), ("maps", "familiar"), ("maps more", "new")]:
        print(f"\n{key}, mean of seeds 20-22\n{scores.loc[key].round(3).to_string()}", flush=True)

    deciles = photos[(photos["group"] == "new")].groupby(["model", "decile", "rule"], sort=False)[[*SCORES, "sea", "far"]].mean()
    deciles["photos"] = photos[(photos["group"] == "new")].groupby(["model", "decile", "rule"], sort=False).size()
    deciles.to_csv(OUTPUT / "hedge_anywhere_deciles.csv")
    print("\nleast informed decile, new people, maps\n" + deciles.loc[("maps", 0)].round(3).to_string())

    differences = []
    for model, who, part in [("maps", "new", "all"), ("maps", "new", "least informed 10%"), ("maps", "familiar", "all"), ("maps more", "new", "all"), ("maps more", "new", "least informed 10%")]:
        chunk = photos[(photos["model"] == model) & (photos["group"] == who) & ((part == "all") | (photos["decile"] == 0))]
        for second, first in [(name, "T=2 cell") for name in photos["rule"].unique() if name != "T=2 cell"] + [("median anywhere", "median, cells only"), ("power 1.5 anywhere", "power 1.5, cells only"), ("median anywhere", "best constant for mean km")]:
            for metric in SCORES:
                differences.append({"model": model, "group": who, "part": part, "score": metric} | compare(chunk[["seed", "photo", "person"]].assign(model=chunk["rule"], points=chunk[metric]), second, first, draws=1000))
    differences = pd.DataFrame(differences)
    differences.to_csv(OUTPUT / "hedge_anywhere_differences.csv", index=False)
    show = differences[differences["score"].isin(["GeoScore", "mean km", "mean square km", "<2500 km"])]
    print("\n" + show.drop(columns=["top person", "photos"]).round(1).to_string(index=False), f"\n{time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
