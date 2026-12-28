"""Compare the ordinary SAE and variants of the map-matching SAE on made-up encodings with known regions.

Each true region (1-5 blobs) shows itself through several visual cues, each present in only some of its images:
sand, scrub and a pale sky for a desert, say. There are also scene features unrelated to location. This copies what
RESULTS.md found in the real encodings, where ordinary SAE features are cues and scenes rather than places.
Image locations are real ones, so density is as uneven as in the real data.
"""

import argparse
import dataclasses
import math
from pathlib import Path

import pandas as pd
import torch

from geo_sae import Config, fit_regions_to_frozen_activations, train
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell
from scoring import average_precision_table, best_features, codes_in_batches, intersection_over_union, train_linear_probe, variance_explained

NUM_CONCEPTS, CUES_PER_CONCEPT, NUM_SCENES, DIMS = 40, 4, 60, 128


def to_unit(latitude, longitude):
    latitude, longitude = torch.deg2rad(latitude), torch.deg2rad(longitude)
    return torch.stack([latitude.cos() * longitude.cos(), latitude.cos() * longitude.sin(), latitude.sin()], dim=-1)


def load_locations(path, count, device):
    table = pd.read_parquet(path, columns=["latitude", "longitude"])
    points = to_unit(*(torch.tensor(table[name].to_numpy(), device=device).float() for name in ["latitude", "longitude"]))
    cell = nearest_cell(points, fibonacci_cells(5000, device))
    # Square-root balancing: a cell with 100x the images gets 10x the draws.
    weight = 1 / cell.bincount(minlength=5000)[cell].float().sqrt()
    chosen = points[torch.multinomial(weight, count, replacement=True)]
    return torch.nn.functional.normalize(chosen + torch.randn_like(chosen) * 20 / EARTH_RADIUS_KM, dim=1)


def make_concepts(points):
    """(images, concepts) bool: unions of 1-5 blobs with wavy edges, deliberately not polygons."""
    columns = []
    while len(columns) < NUM_CONCEPTS:
        member = torch.zeros(len(points), dtype=torch.bool, device=points.device)
        for _ in range(int(torch.randint(1, 6, ()))):
            center = points[torch.randint(len(points), ())]
            radius_km = 300 * 6 ** torch.rand(()).item()  # 300-1,800 km, log-uniform
            wave, phase = torch.randn(3, device=points.device) * 6, torch.rand(()).item() * 2 * math.pi
            distance_km = EARTH_RADIUS_KM * (points @ center).clamp(-1, 1).arccos()
            member |= distance_km < radius_km * (1 + 0.35 * torch.sin(points @ wave * 2 + phase))
        if 0.01 < member.float().mean() < 0.2:
            columns.append(member)
    return torch.stack(columns, dim=1)


def make_encodings(concepts, cue_rate, noise):
    """Sum of one direction per cue or scene present in the image, plus noise in every coordinate."""
    device, images = concepts.device, len(concepts)
    in_region = concepts.repeat_interleave(CUES_PER_CONCEPT, dim=1).float()
    cue_probability = 0.01 + (cue_rate - 0.01) * in_region
    scene_probability = (0.03 + 0.09 * torch.rand(NUM_SCENES, device=device)).expand(images, -1)
    probability = torch.cat([cue_probability, scene_probability], dim=1)
    strength = torch.bernoulli(probability) * (1 + 0.3 * torch.randn_like(probability)).clamp(min=0.2)
    directions = torch.nn.functional.normalize(torch.randn(probability.shape[1], DIMS, device=device), dim=1)
    return strength @ directions + noise * torch.randn(images, DIMS, device=device)


def hybrid_variance(sae, encodings, num_training, config):
    """Variance explained by k/2 map features plus k/2 of 256 free features trained on the remainder."""
    half = dataclasses.replace(config, geo_weight=0.0, region_weight=0.0, k=config.k // 2)
    sae.k = config.k // 2
    with torch.no_grad():
        remainder = torch.cat([batch - sae.reconstruct(batch) for batch in encodings.split(8192)])
    free, _ = train(remainder[:num_training], encodings.new_zeros(num_training, 3) + torch.tensor([0.0, 0, 1], device=encodings.device), half)
    unexplained = (remainder[num_training:] - free.reconstruct(remainder[num_training:])).square().sum()
    held_out = encodings[num_training:]
    return (1 - unexplained / (held_out - sae.input_mean).square().sum()).item()


def evaluate(name, sae, regions, held_out, held_out_points, concepts, select):
    row = {"method": name, "var_expl": variance_explained(sae, held_out)}
    # Score with and without TopK and keep the better one, so neither model is held back by that choice.
    results = [best_features(codes_in_batches(sae, held_out, after_topk), concepts, select) for after_topk in [True, False]]
    chosen, precision = max(results, key=lambda result: result[1].mean().item())
    row |= {"AP_mean": precision.mean().item(), "AP>0.5": (precision > 0.5).float().mean().item()}
    inside = regions.inside(held_out_points)
    row["IoU_mean"] = intersection_over_union(inside[:, chosen], concepts).mean().item()
    row["IoU>0.5"] = (intersection_over_union(inside[:, chosen], concepts) > 0.5).float().mean().item()
    # Is each feature's image-only code predictive of its own map?
    codes = codes_in_batches(sae, held_out, False)
    share_inside = inside.float().mean(0)
    alive = (share_inside > 0.002) & (share_inside < 0.5) & (codes.amax(0) > 0)
    own = torch.cat([average_precision_table(codes[:, f : f + 1], inside[:, f : f + 1])[0] for f in alive.nonzero().ravel().tolist()] or [torch.zeros(1)])
    row |= {"map_features": int(alive.sum()), "own_map_AP": own.median().item(), "map_share": share_inside[alive].median().item(),
            "L0": (codes > 0).float().sum(1).mean().item()}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=Path, required=True, help="parquet file with latitude and longitude")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=int, default=250_000)
    parser.add_argument("--cue_rate", type=float, default=0.35)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="*", help="run only these variants")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--part", type=int, default=0, help="run every --parts-th variant, starting at this one")
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    points = load_locations(args.locations, args.images + 50_000, device)
    concepts = make_concepts(points)
    encodings = make_encodings(concepts, args.cue_rate, args.noise)
    training, held_out = slice(None, args.images), slice(args.images, None)
    select = torch.arange(50_000, device=device) % 2 == 0
    print(f"{args.images:,} images on {device}; concepts cover {concepts.float().mean(0).min():.1%}-{concepts.float().mean(0).max():.1%} of images", flush=True)

    probe = train_linear_probe(encodings[training], concepts[training])
    ceiling = average_precision_table(probe(encodings[held_out]), concepts[held_out]).diagonal().mean().item()
    print(f"Supervised linear probe: mean AP {ceiling:.3f}. Chance: {concepts[held_out].float().mean():.3f}", flush=True)

    base = Config(num_features=256, k=16, epochs=args.epochs, seed=args.seed)
    variants = {
        "sae": {},
        "fixed random maps": {"geo_weight": 3.0, "region_weight": 1.0, "learn_regions": False},
        "shuffled locations": {"geo_weight": 3.0, "region_weight": 1.0},
        "geo 1": {"geo_weight": 1.0, "region_weight": 1.0},
        "geo 3": {"geo_weight": 3.0, "region_weight": 1.0},
        "geo 3 warmup": {"geo_weight": 3.0, "region_weight": 1.0, "warmup_share": 0.3},
        "geo 3 no region term": {"geo_weight": 3.0},
        "geo 3 strength": {"geo_weight": 3.0, "region_weight": 1.0, "amplitude": "strength"},
        "geo 3 no relocation": {"geo_weight": 3.0, "region_weight": 1.0, "relocate_every": 10**9},
        "geo 10": {"geo_weight": 10.0, "region_weight": 1.0},
        "geo 10 strong region term": {"geo_weight": 10.0, "region_weight": 10.0},
        "geo 30 strong region term": {"geo_weight": 30.0, "region_weight": 10.0},
    }
    variants = {f"{name} | seed {args.seed}": options for name, options in variants.items()}
    rows = []
    names = [name for name in variants if not args.only or name in args.only][args.part :: args.parts]
    for name in names:
        changes = variants[name]
        print(name, flush=True)
        config = dataclasses.replace(base, **changes)
        train_points = points[training]
        if "shuffled" in name:
            train_points = train_points[torch.randperm(len(train_points), device=device)]
        sae, regions = train(encodings[training], train_points, config)
        if regions is None:
            frozen = lambda batch, sae=sae: codes_in_batches(sae, batch, after_topk=False)
            regions = fit_regions_to_frozen_activations(frozen, encodings[training], train_points, config)
        row = evaluate(name, sae, regions, encodings[held_out], points[held_out], concepts[held_out], select)
        if config.geo_weight > 0:
            # An ordinary SAE on what the map features leave over. Half the features and k, so totals match "sae"
            # when the map features' own TopK is also halved.
            row["var_expl_hybrid"] = hybrid_variance(sae, encodings, args.images, config)
        rows.append(row)
        table = pd.DataFrame(rows).assign(probe_AP=ceiling)
        table.to_csv(f"{args.output}-part{args.part}.csv", index=False)
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)
    print(table.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
