"""Train ordinary and map-matching SAEs on the balanced subset of real encodings, then score them on held-out sequences.

Models are saved to <output_dir>/models and reused if present. Each part writes <output_dir>/scores-part<i>.csv and
concepts-part<i>.csv. Everything is scored on images whose driving sequence was never trained on.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from continents import best_worldwide_features, continent_eraser, points_to_continent
from geo_sae import Config, fit_regions_to_frozen_activations, make_sae, train
from polygon_regions import PolygonRegions, fibonacci_cells, nearest_cell
from scoring import average_precision_table, best_features, codes_in_batches, intersection_over_union, train_linear_probe, variance_explained
from sae import load_sae
from synthetic import to_unit

EVALUATION_PER_CELL = 100


def load_split(data_dir, name, device):
    encodings = torch.from_numpy(np.load(data_dir / f"{name}_encodings.npy")).to(device)
    metadata = pd.read_parquet(data_dir / f"{name}_metadata.parquet")
    labels = pd.read_parquet(data_dir / f"{name}_labels.parquet")
    points = to_unit(*(torch.tensor(metadata[column].to_numpy(), device=device) for column in ["latitude", "longitude"])).float()
    return encodings, points, torch.from_numpy(labels.to_numpy()).to(device), list(labels.columns), metadata


def balanced_rows(points, per_cell, seed=0):
    """Up to per_cell random images from each 320 km cell, so scores aren't mostly about the US and Europe."""
    cell = nearest_cell(points, fibonacci_cells(5000, points.device)).cpu().numpy()
    order = np.random.default_rng(seed).permutation(len(cell))
    rank = pd.Series(cell[order]).groupby(cell[order]).cumcount().to_numpy()
    return torch.from_numpy(np.sort(order[rank < per_cell])).to(points.device)


def save(path, sae, regions, config):
    torch.save({"sae": sae.state_dict(), "regions": regions.state_dict(), "amplitude": regions.amplitude,
                "config": dataclasses.asdict(config)}, path)


def load(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    config = Config(**saved["config"])
    sae = make_sae(saved["sae"]["decoder"].shape[1], config).to(device)
    sae.load_state_dict(saved["sae"])
    regions = PolygonRegions(config.num_features, config.num_regions, config.num_corners, saved["regions"]["center"], 100, config.max_radius_km)
    regions.load_state_dict(saved["regions"])
    regions.amplitude = saved["amplitude"]
    return sae, regions.to(device), config


def config_is_gated(sae):
    return hasattr(sae, "log_size")


def parts_alike(regions, encodings, points, min_images=30):
    """Do a feature's separate regions look alike? Mean cosine between their average encodings, minus the overall average.

    1 is identical and unrelated places give about 0 (also returned: the same for polygons of different features).
    Only regions over 2,000 km apart are compared, since neighbors look alike anyway.
    """
    # One column per polygon. The first 2,048 features are plenty for an average, and all of 16,384 would not fit in memory.
    inside = torch.cat([(regions.signed_km(batch) > 0)[:, :2048].flatten(1) for batch in points.split(1024)]).float()
    count = inside.sum(0)
    centered = encodings.float() - encodings.float().mean(0)
    look = torch.nn.functional.normalize((inside.T @ centered) / count.clamp(min=1)[:, None], dim=1)
    place = torch.nn.functional.normalize(inside.T @ points, dim=1)
    num_features, num_regions = min(2048, regions.center.shape[0]), regions.center.shape[1]
    usable = count >= min_images
    def compare(first, second):
        kept = usable[first] & usable[second] & ((place[first] * place[second]).sum(1) < np.cos(2000 / 6371))
        return (look[first] * look[second]).sum(1)[kept].mean().item()
    pairs = torch.combinations(torch.arange(num_regions, device=points.device))
    base = torch.arange(num_features, device=points.device)[:, None] * num_regions
    first, second = (base + pairs[:, 0]).ravel(), (base + pairs[:, 1]).ravel()
    return compare(first, second), compare(first, second[torch.randperm(len(second), device=points.device)])


def score(name, sae, regions, encodings, points, labels, label_names, select):
    row = {"method": name, "features": len(sae.decoder), "k": sae.k, "var_expl": variance_explained(sae, encodings)}
    codes = {after: codes_in_batches(sae, encodings, after) for after in [True, False]}
    chosen, precision = max((best_features(codes[after], labels, select) for after in [True, False]), key=lambda result: result[1].mean().item())
    row["concept_AP"] = precision.mean().item()
    concepts = pd.DataFrame({"method": name, "concept": label_names, "feature": chosen.cpu(), "AP": precision.cpu(),
                             "base_rate": labels.float().mean(0).cpu()})
    # The same question asked inside each continent, which a feature for one single place can't pass.
    worldwide = best_worldwide_features(codes[False], labels, label_names, points_to_continent(points), select)
    row["worldwide_AUC"] = np.mean([entry["mean"] for entry in worldwide.values()])
    row["worldwide_desert"] = worldwide["desert"]["mean"]
    for column, key in [("worldwide_feature", "feature"), ("worldwide_AUC", "mean")]:
        concepts[column] = [worldwide.get(name, {}).get(key) for name in label_names]
    row["L0"] = (codes[False] > 0).float().sum(1).mean().item()
    if regions is not None:
        inside = regions.inside(points)
        concepts["map_IoU"] = intersection_over_union(inside[:, chosen], labels).cpu()
        # The map (not only the code) that best matches each concept, picked on half the images and scored on the rest.
        overlap = lambda part: torch.stack([intersection_over_union(inside[part], labels[part][:, [c]]) for c in range(labels.shape[1])], dim=1)
        best_map = overlap(select).argmax(0)
        concepts["best_map"], concepts["best_map_IoU"] = best_map.cpu(), overlap(~select).gather(0, best_map[None])[0].cpu()
        row |= {"concept_IoU": concepts["map_IoU"].mean(), "best_map_IoU": concepts["best_map_IoU"].mean()}
        share = inside.float().mean(0)
        alive = ((share > 0.001) & (share < 0.5) & (codes[False].amax(0) > 0)).nonzero().ravel()
        # Does the image alone predict the feature's own map?
        own = torch.cat([average_precision_table(codes[False][:, [f]], inside[:, [f]])[0] for f in alive.tolist()] or [torch.zeros(1, device=points.device)])
        row |= {"map_features": len(alive), "own_map_AP": own.median().item(), "own_AP>0.7": (own > 0.7).float().mean().item(),
                "map_share": share[alive].median().item()}
        everywhere = fibonacci_cells(5000, points.device)
        row["area_share"] = regions.inside(everywhere, batch_size=512).float().mean(0)[alive].median().item()
        if config_is_gated(sae):
            # When a feature is on, is the image inside its map? And how often is it on for images inside?
            on = codes[False] > 0.5 * sae.log_size.exp()
            both, enough = (on & inside).sum(0).float(), on.sum(0) >= 20
            row |= {"on_features": int(enough.sum()), "on_is_inside": (both / on.sum(0))[enough].median().item(),
                    "inside_is_on": (both / inside.sum(0).clamp(min=1))[enough].median().item(), "on_per_image": on.float().sum(1).mean().item()}
        row["parts_alike"], row["parts_alike_chance"] = parts_alike(regions, encodings, points)
    return row, concepts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True, help="JSON file: {name: {config option: value}}")
    parser.add_argument("--old_saes", type=Path, nargs="*", default=[], help="sae.pt files from scripts/sae, scored for comparison")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (args.output_dir / "models").mkdir(parents=True, exist_ok=True)

    encodings, points, labels, label_names, _ = load_split(args.data_dir, "train", device)
    held_out, held_out_points, held_out_labels, _, _ = load_split(args.data_dir, "evaluation", device)
    keep = balanced_rows(held_out_points, EVALUATION_PER_CELL)
    held_out, held_out_points, held_out_labels = held_out[keep], held_out_points[keep], held_out_labels[keep]
    select = torch.rand(len(keep), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
    print(f"{len(encodings):,} training and {len(held_out):,} balanced evaluation images on {device}", flush=True)
    rows, concept_tables = [], []

    def record(row, concepts):
        rows.append(row)
        concept_tables.append(concepts)
        pd.DataFrame(rows).to_csv(args.output_dir / f"scores-part{args.part}.csv", index=False)
        pd.concat(concept_tables).to_csv(args.output_dir / f"concepts-part{args.part}.csv", index=False)
        print(pd.DataFrame([row]).round(3).to_string(index=False), flush=True)

    if args.part == 0:
        probe = train_linear_probe(encodings, labels)
        precision = average_precision_table(probe(held_out), held_out_labels).diagonal()
        record({"method": "supervised probe", "concept_AP": precision[:].mean().item()},
               pd.DataFrame({"method": "supervised probe", "concept": label_names, "AP": precision.cpu(), "base_rate": held_out_labels.float().mean(0).cpu()}))
        for path in args.old_saes:
            record(*score(f"old {path.parent.name}", load_sae(path, device), None, held_out, held_out_points, held_out_labels, label_names, select))

    variants = json.loads(args.variants.read_text())
    if any(options.get("erase_continent") for options in variants.values()):
        eraser = continent_eraser(encodings, points_to_continent(points))
        erase = lambda table: torch.cat([eraser(batch).half() for batch in table.split(65536)])
        erased, erased_held_out = erase(encodings), erase(held_out)
    for name in list(variants)[args.part :: args.parts]:
        options = dict(variants[name])
        erase_continent = options.pop("erase_continent", False)
        train_encodings, test_encodings = (erased, erased_held_out) if erase_continent else (encodings, held_out)
        shuffle_locations = options.pop("shuffle_locations", False)
        path = args.output_dir / "models" / f"{name.replace(' ', '_')}.pt"
        print(name, options, flush=True)
        if not path.exists():
            config = Config(**options)
            train_points = points[torch.randperm(len(points), device=device)] if shuffle_locations else points
            sae, regions = train(train_encodings, train_points, config)
            if regions is None:
                frozen = lambda batch, sae=sae: codes_in_batches(sae, batch, after_topk=False)
                regions = fit_regions_to_frozen_activations(frozen, train_encodings, train_points, config)
            save(path, sae, regions, config)
        sae, regions, _ = load(path, device)
        record(*score(name, sae, regions, test_encodings, held_out_points, held_out_labels, label_names, select))


if __name__ == "__main__":
    main()
