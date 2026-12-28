"""Train and score models with many small fixed maps, next to ordinary SAEs of the same width."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from many_small import ManyConfig, SmallMaps, Surroundings, train_many  # first: makes the other folders importable
from local_scores import area_under_curve
from map_report import make_areas
from metrics import hard_map, linear_scores, map_values, score_model, two_level_maps

from concepts import climate_classes
from continents import points_to_continent
from geo_sae import NUM_CELLS, Config
from geo_sae import train as train_ordinary
from grow_maps import spread_places
from polygon_regions import fibonacci_cells, nearest_cell
from real import EVALUATION_PER_CELL, balanced_rows, load_split
from run_real import SCORED
from scoring import average_precision_table, codes_in_batches, variance_explained

PLANTS = ["saguaro", "Joshua", "redwoods", "Florida"]


@torch.no_grad()
def best_on_spots(scores, points, country, select, train_points, train_country, kilometers, count=300):
    """The same fixed disks for every model: AUC against the rest of the country, best feature picked on half the photos."""
    device = points.device
    fine = fibonacci_cells(20_000, device)
    places, photos = nearest_cell(train_points, fine).unique(return_counts=True)
    spots = spread_places(fine[places[photos >= 20]] if kilometers >= 200 else train_points[torch.randperm(len(train_points), generator=torch.Generator().manual_seed(5))[:20_000].to(device)],
                          count, torch.Generator().manual_seed(999))
    small = SmallMaps(spots, torch.full((count,), float(kilometers), device=device), [])
    member = small(points)
    near = Surroundings(small, train_points, train_country)(points, country, member) > 0
    found = []
    for s in range(count):
        home = member[:, s] > 0
        parts = [near[:, s] & half for half in [select, ~select]]
        if min((home & part).sum() for part in parts) < 10 or min((~home & part).sum() for part in parts) < 10:
            continue
        best = area_under_curve(scores[parts[0]], home[parts[0]]).argmax()
        found.append(area_under_curve(scores[parts[1]][:, [best]], home[parts[1]])[0].item())
    return pd.Series(found)


@torch.no_grad()
def own_spot_table(sae, small, broad, encodings, points, country, train_points, train_country):
    """For every small feature, on all held-out photos: AUC in its own country, and how it behaves when it is on."""
    surroundings, rows = Surroundings(small, train_points, train_country), []
    member = torch.cat([small(b) > 0 for b in points.split(8192)])
    logits = torch.cat([sae.gate_logits(sae.normalize(b.float()))[:, broad:].half() for b in encodings.split(8192)])
    for f in range(member.shape[1]):
        home = member[:, f]
        if home.sum() < 10:
            continue
        near = points @ small.centers[f] > 0.98771 if surroundings.by_distance[f] else country == surroundings.home[f]  # cos(1000 km)
        near = near | home
        rest = near & ~home
        if rest.sum() < 10:
            continue
        on = logits[:, f] > 0
        rows.append({"feature": broad + f, "km": small.radius_km[f].item(), "test photos": home.sum().item(), "AUC": area_under_curve(logits[near, f].float()[:, None], home[near])[0].item(),
                     "on at home": on[home].float().mean().item(), "home when on": (on & home).sum().item() / max(1, on.sum().item())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data_dir", "areas", "climate_table", "variants", "output"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda")
    models = Path(f"{args.output}-models")
    models.mkdir(parents=True, exist_ok=True)
    cells = fibonacci_cells(NUM_CELLS, device)
    encodings, train_points, _, names, train_meta = load_split(args.data_dir, "train", device)
    all_test, all_points, labels, _, all_meta = load_split(args.data_dir, "evaluation", device)
    codes = torch.from_numpy(pd.factorize(pd.concat([train_meta["unique_country"], all_meta["unique_country"]]).fillna("?"))[0].astype("int64")).to(device)
    train_country, all_country = codes[: len(train_meta)], codes[len(train_meta):]
    keep = balanced_rows(all_points, EVALUATION_PER_CELL)
    test, points, country, metadata = all_test[keep], all_points[keep], all_country[keep], all_meta.iloc[keep.cpu().numpy()].reset_index(drop=True)
    labels = labels[keep][:, [names.index(name) for name in SCORED]]
    select = torch.rand(len(keep), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
    continent = points_to_continent(points)
    climate = climate_classes(metadata["latitude"].to_numpy(), metadata["longitude"].to_numpy(), args.climate_table)
    areas, table = make_areas(metadata, climate, continent.cpu().numpy()), pd.read_csv(args.areas)
    table = table[table["probe AP"] >= 0.6].reset_index(drop=True)
    truth = torch.stack([torch.from_numpy(areas[n]).to(device) for n in table["area"]], 1)
    small_area = torch.tensor((table["train share"] < 0.004).to_numpy(), device=device)

    variants, rows = json.loads(args.variants.read_text()), []
    for seed, name in [(s, n) for s in args.seeds for n in variants][args.part :: args.parts]:
        options = dict(variants[name])
        ordinary, shuffled = options.pop("ordinary", False), options.pop("shuffled", False)
        moved = torch.randperm(len(train_points), generator=torch.Generator(device).manual_seed(seed), device=device) if shuffled else torch.arange(len(train_points), device=device)
        where = train_points[moved]
        print(f"start {name}, seed {seed}", flush=True)
        saved = {"variant": name, "options": variants[name], "seed": seed}
        if ordinary:
            sae, _ = train_ordinary(encodings, where, Config(seed=seed, **options))
        else:
            config = ManyConfig(seed=seed, **options)
            sae, maps, small = train_many(encodings, where, config, train_country[moved])
            saved |= {"maps": maps.state_dict(), "small": small.state_dict(), "levels": small.levels}
        torch.save(saved | {"sae": sae.state_dict()}, models / f"{name.replace(' ', '_').replace(',', '')}_seed{seed}.pt")
        with torch.no_grad():
            scores = linear_scores(sae, test)
            if ordinary:
                values, inside = None, two_level_maps(codes_in_batches(sae, encodings, False), where, cells)[nearest_cell(points, cells)]
            else:
                values = torch.cat([map_values(maps, points), small(points)], 1)
                inside = hard_map(values)
            result, _ = score_model(scores, inside, labels, continent, select, points, cells, values)
            chosen = average_precision_table(scores[select], truth[select]).argmax(0)
            precision = average_precision_table(scores[~select][:, chosen], truth[~select]).diagonal()
            row = {"variant": name, "seed": seed, "features": scores.shape[1], "primary": result["primary"], "AP": result["AP"], "small AP": precision[small_area].median().item(),
                   "larger AP": precision[~small_area].median().item(), "var_expl": variance_explained(sae, test)}
            row |= {plant: precision[[i for i, a in enumerate(table["area"]) if plant in a][0]].item() for plant in PLANTS}
            for kilometers in [250, 50]:
                row[f"spots {kilometers} km"] = best_on_spots(scores, points, country, select, train_points, train_country, kilometers).median()
            if not ordinary:
                own = own_spot_table(sae, small, config.num_broad, all_test, all_points, all_country, train_points, train_country)
                own.to_csv(models / f"{name.replace(' ', '_').replace(',', '')}_seed{seed}-own.csv", index=False)
                row |= {"own AUC": own["AUC"].median(), "home when on": own["home when on"].median()}
                print(own.groupby("km").agg(features=("AUC", "size"), photos=("test photos", "median"), AUC=("AUC", "median"), top10=("AUC", lambda v: v.quantile(.9)), on_at_home=("on at home", "median"), home_when_on=("home when on", "median")).round(3).to_string(), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(f"{args.output}-scores-part{args.part}.csv", index=False)
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
