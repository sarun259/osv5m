"""What maps did one model find, how finely do they locate an image, and which small areas did they miss?

Writes to output_dir: families.png + families.csv (groups of similar maps), locate.csv (location error), areas.csv
(small areas: a supervised probe's score next to the best single feature's), and plants.csv (areas with a distinctive plant).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "geosae_location"))
from trainer import MapConfig, make_maps  # first: makes the other folders importable
from metrics import distinct_maps, hard_map, linear_scores, map_values

from concepts import climate_classes
from continents import NAMES, points_to_continent
from geo_sae import GateSAE
from plot_maps import BLUES, draw_countries
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell
from real import EVALUATION_PER_CELL, balanced_rows, load, load_split
from scoring import average_precision_table, train_linear_probe

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Rough hand-drawn boxes (south, north, west, east) and the plant or landscape that should give the place away.
PLANTS = {
    "Joshua trees, Mojave": (33.7, 37.2, -118.3, -113.5), "saguaro, Sonoran Desert": (28.5, 34.2, -113.8, -110.3),
    "coast redwoods": (37, 42.1, -124.5, -121.8), "fynbos, Western Cape": (-34.9, -32, 17.8, 21.5),
    "paramo/high Andes, Colombia-Ecuador": (-1, 6, -79, -72.5), "wax palms/coffee, Quindio": (4, 5, -76, -75),
    "volcanic scrub, Canary Islands": (27.5, 29.5, -18.3, -13.3), "south Florida palms": (24.3, 27.5, -83, -79.8),
    "cerrado, Brazil": (-19, -12, -51, -44), "caatinga, Brazil": (-11, -4, -43, -36),
    "Hawaii": (18.5, 22.5, -160.5, -154.5), "treeless lava, Iceland": (63, 67, -25, -13),
}


def load_model(path, dimensions, train_points, cells):
    saved = torch.load(path, map_location=cells.device, weights_only=True)
    config = MapConfig(seed=saved["seed"], **saved["options"])
    sae = GateSAE(dimensions, config.num_features, config.k, tied=True).to(cells.device)
    sae.load_state_dict(saved["sae"])
    maps = make_maps(config, train_points, cells, points_to_continent(train_points))
    maps.load_state_dict(saved["maps"])
    return sae, maps


@torch.no_grad()
def gate_values(sae, encodings):
    return torch.cat([torch.sigmoid(sae.gate_logits(sae.normalize(batch.float()))) for batch in encodings.split(8192)])


def group_maps(inside_cells, count):
    """Average-linkage clusters of the hard maps by correlation over places. Returns (group per map, medoid per group)."""
    member = inside_cells.float()
    standard = (member - member.mean(0)) / member.std(0)
    correlation = (standard.T @ standard / len(member)).cpu().numpy().astype(np.float64)
    distance = np.clip(1 - (correlation + correlation.T) / 2, 0, None)
    np.fill_diagonal(distance, 0)
    group = fcluster(linkage(squareform(distance, checks=False), "average"), count, "maxclust") - 1
    medoid = [np.flatnonzero(group == g)[distance[np.ix_(group == g, group == g)].sum(1).argmin()] for g in range(group.max() + 1)]
    return group, np.array(medoid)


def train_locator(inputs, cell, num_cells, steps=4000):
    """Softmax regression from the inputs to the image's 320 km cell: how much location information do they hold?"""
    mean, scale = inputs.float().mean(0), inputs.float().std(0).clamp(min=1e-3)
    layer = torch.nn.Linear(inputs.shape[1], num_cells).to(inputs.device)
    optimizer = torch.optim.Adam(layer.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1, 0.02, steps)
    for _ in range(steps):
        rows = torch.randint(len(inputs), (4096,), device=inputs.device)
        loss = torch.nn.functional.cross_entropy(layer((inputs[rows].float() - mean) / scale), cell[rows])
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
    return lambda batch: torch.cat([layer((b.float() - mean) / scale).detach().argmax(1) for b in batch.split(8192)])


def kilometers(first, second):
    return EARTH_RADIUS_KM * (first * second).sum(1).clamp(-1, 1).arccos()


def summary(name, error):
    return {"guess from": name, "median km": error.median().item(), **{f"within {km} km": (error < km).float().mean().item() for km in [250, 750, 2500]}}


def signature_error(inside, points):
    """Perfect-detector limit: guess a random other image that is in exactly the same maps."""
    group = torch.unique(inside, dim=0, return_inverse=True)[1]
    order = (group.float() + torch.rand(len(group), device=group.device) * 0.9).argsort()
    partner = order.roll(1)
    same = group[order] == group[partner]
    return kilometers(points[order[same]], points[partner[same]]), group.max().item() + 1


def best_match(first, second):
    """IoU of every column of first with every column of second."""
    first, second = first.float(), second.float()
    both = first.T @ second
    return both / (first.sum(0)[:, None] + second.sum(0) - both).clamp(min=1)


def make_areas(metadata, climate, continent):
    names = {f"country {c}": (metadata["unique_country"] == c).to_numpy(bool) for c in metadata["unique_country"].dropna().unique()}
    names |= {f"region {r}": (metadata["unique_region"] == r).to_numpy(bool) for r in metadata["unique_region"].dropna().unique()}
    names |= {f"climate {c} / {place}": (climate == c) & (continent == i) for c in np.unique(climate) for i, place in enumerate(NAMES)}
    latitude, longitude = metadata["latitude"], metadata["longitude"]
    names |= {f"plant {k}": (latitude.between(s, n) & longitude.between(w, e)).to_numpy(bool) for k, (s, n, w, e) in PLANTS.items()}
    return names


def report_maps(args, cells, sae, inside, size, inside_fine, fine, train, train_points, test, points, metadata):
    device = points.device
    # 1. Groups of similar maps
    used = inside_fine.any(0).nonzero().ravel()
    group, medoid = group_maps(inside_fine[:, used], args.groups)
    medoid = used[torch.from_numpy(medoid).to(device)]
    group_order = np.argsort(-np.bincount(group))
    x, y, z = fine.cpu().numpy().T
    longitude, latitude = np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z))
    figure, axes = plt.subplots(6, 6, figsize=(24, 13), layout="constrained")
    rows = []
    for number, (g, axis) in enumerate(zip(group_order, axes.flat), 1):
        columns = used[torch.from_numpy(np.flatnonzero(group == g)).to(device)]
        share = inside_fine[:, columns].float().mean(1)
        here = inside[:, medoid[g]].cpu().numpy()
        top = metadata["unique_country"][here].value_counts()
        rows.append({"group": number, "features": len(columns), "medoid": medoid[g].item(), "photo share": size[medoid[g]].item(),
                     "countries": " ".join(f"{c}:{n / here.sum():.0%}" for c, n in top.head(6).items())})
        draw_countries(axis, args.countries)
        axis.scatter(longitude, latitude, c=share.cpu(), s=1.5, cmap=BLUES, vmin=0, vmax=1, linewidths=0, zorder=2)
        axis.set_title(f"{number}: {len(columns)} features, {'/'.join(top.index[:3])}", loc="left", fontsize=11)
    figure.suptitle(f"The {args.groups} groups of similar maps. Dark = inside nearly all of the group's maps.", x=0.005, ha="left", fontsize=15)
    figure.savefig(args.output_dir / "families.png", dpi=75)
    pd.DataFrame(rows).to_csv(args.output_dir / "families.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    # 2. How finely do they locate an image?
    located = []
    for name, columns in [(f"perfect detection, {args.groups} group maps", medoid), ("perfect detection, all maps", used)]:
        error, signatures = signature_error(inside[:, columns], points)
        located.append({**summary(name, error), "different combinations": signatures})
    codes, train_codes = gate_values(sae, test), gate_values(sae, train)
    occupied, train_cell = nearest_cell(train_points, cells).unique(return_inverse=True)
    errors = {}
    for name, first, second in [(f"{args.groups} group features", train_codes[:, medoid], codes[:, medoid]), ("all features", train_codes, codes), ("raw encoding", train, test)]:
        guess = train_locator(first, train_cell, len(occupied))(second)
        errors[name] = kilometers(cells[occupied][guess], points)
        located.append(summary(name, errors[name]))
    located = pd.DataFrame(located)
    located.to_csv(args.output_dir / "locate.csv", index=False)
    print(located.round(3).to_string(index=False), flush=True)
    by_country = pd.DataFrame({"country": metadata["unique_country"], **{k: v.cpu().numpy() for k, v in errors.items()}}).groupby("country").agg(["median", "size"])
    by_country.to_csv(args.output_dir / "locate_by_country.csv")


def report_areas(args, sae, inside, size, train, train_points, train_meta, test, points, metadata, select):
    device = points.device
    # 3. Small areas: does any feature find what a supervised probe can find?
    where = lambda table: climate_classes(table["latitude"].to_numpy(), table["longitude"].to_numpy(), args.climate_table)
    areas = make_areas(metadata, where(metadata), points_to_continent(points).cpu().numpy())
    train_areas = make_areas(train_meta, where(train_meta), points_to_continent(train_points).cpu().numpy())
    half = select.cpu().numpy()
    names = [n for n, m in areas.items() if n in train_areas and train_areas[n].sum() >= 100 and min((m & half).sum(), (m & ~half).sum()) >= 15]
    truth = torch.from_numpy(np.stack([areas[n] for n in names], 1)).to(device)
    train_truth = torch.from_numpy(np.stack([train_areas[n] for n in names], 1)).to(device)
    print(f"{len(names)} small areas", flush=True)
    result = pd.DataFrame({"area": names, "train share": train_truth.float().mean(0).cpu(), "test images": truth.sum(0).cpu()})
    probe = torch.cat([b for b in map(train_linear_probe(train, train_truth, steps=4000), test.split(8192))])
    fresh = ~select
    result["probe AP"] = torch.stack([average_precision_table(probe[fresh][:, [i]], truth[fresh][:, [i]])[0, 0] for i in range(len(names))]).cpu()
    ordinary, _, _ = load(args.sae, device)
    for label, scores in [("geo", linear_scores(sae, test)), ("SAE", linear_scores(ordinary, test))]:
        chosen = average_precision_table(scores[select], truth[select]).argmax(0)
        picked = scores[fresh][:, chosen]
        result[f"{label} AP"] = torch.stack([average_precision_table(picked[:, [i]], truth[fresh][:, [i]])[0, 0] for i in range(len(names))]).cpu()
        result[f"{label} feature"] = chosen.cpu()
    overlap = best_match(inside[select], truth[select]).argmax(0)
    result["best map IoU"] = best_match(inside[fresh], truth[fresh]).gather(0, overlap[None])[0].cpu()
    result["map feature"] = overlap.cpu()
    result["map share"] = size[overlap].cpu()
    result.to_csv(args.output_dir / "areas.csv", index=False)
    print(result.sort_values("train share").groupby(pd.cut(result["train share"], [0, .001, .003, .01, .03, .1, 1]), observed=True)[["probe AP", "geo AP", "SAE AP", "best map IoU"]].median().round(3).to_string())

    # Plants: inside one country, can the box be told from the rest? Otherwise recognizing the country is enough.
    rows = []
    for i, name in enumerate(names):
        if name.startswith("plant"):
            country = metadata["unique_country"][areas[name]].mode()[0]
            near = torch.from_numpy((metadata["unique_country"] == country).to_numpy(bool)).to(device) & fresh
            def separation(scores):
                positive, negative = scores[near & truth[:, i]], scores[near & ~truth[:, i]]
                return (positive[:, None] > negative).float().mean().item() if len(negative) >= 15 else float("nan")
            rows.append({"plant": name[6:], "country": country, "probe AUC in country": separation(probe[:, i]),
                         "geo AUC in country": separation(linear_scores(sae, test[:])[:, result["geo feature"][i]]), **result.loc[i, ["train share", "probe AP", "geo AP", "SAE AP", "best map IoU", "map share"]]})
    pd.DataFrame(rows).to_csv(args.output_dir / "plants.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data_dir", "model", "sae", "countries", "climate_table", "output_dir"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=36)
    parser.add_argument("--stage", choices=["maps", "areas"], required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(0)
    cells = fibonacci_cells(5000, device)
    train, train_points, _, _, train_meta = load_split(args.data_dir, "train", device)
    test, points, _, _, metadata = load_split(args.data_dir, "evaluation", device)
    keep = balanced_rows(points, EVALUATION_PER_CELL)
    test, points, metadata = test[keep], points[keep], metadata.iloc[keep.cpu().numpy()].reset_index(drop=True)
    select = torch.rand(len(keep), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
    sae, maps = load_model(args.model, test.shape[1], train_points, cells)
    inside, train_inside = hard_map(map_values(maps, points)), hard_map(map_values(maps, train_points))
    fine = fibonacci_cells(20_000, device)
    fine = fine[nearest_cell(train_points, fine).unique()]
    # hard_map cuts at half of each map's own peak, which it finds among the places given, so give it these places.
    inside_fine = hard_map(map_values(maps, fine))
    size = train_inside.float().mean(0)
    print(f"{(~train_inside.any(0)).sum()} empty maps; distinct {distinct_maps(inside):.0f}; map share of photos, 5/50/95%: "
          + ", ".join(f"{v:.3%}" for v in size.quantile(torch.tensor([.05, .5, .95], device=device)).tolist())
          + f"; share of land cells: {', '.join(f'{v:.2%}' for v in inside_fine.float().mean(0).quantile(torch.tensor([.05, .5, .95], device=device)).tolist())}", flush=True)
    if args.stage == "maps":
        report_maps(args, cells, sae, inside, size, inside_fine, fine, train, train_points, test, points, metadata)
    else:
        report_areas(args, sae, inside, size, train, train_points, train_meta, test, points, metadata, select)


if __name__ == "__main__":
    main()
