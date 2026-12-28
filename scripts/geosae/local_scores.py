"""Can one feature tell a small spot from the rest of the same country? The same fixed spots for every model.

For each of 300 evenly spread 250 km disks, picks the best feature on half of the held-out photos and scores it on the
other half, by AUC against the rest of the country. Spots don't match the ones any model was trained on, except by
chance. Also gives each small feature's AUC on its own spot. The ceiling is a supervised probe trained on each spot.
"""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch

from grow_maps import GrowConfig, local_surroundings, spread_places
from metrics import linear_scores

from geo_sae import Config, GateSAE, make_sae
from polygon_regions import fibonacci_cells, nearest_cell
from real import EVALUATION_PER_CELL, balanced_rows, load_split

SPOT_KM = 250.0


def area_under_curve(scores, positive):
    """AUC of every column of scores for one bool vector, from ranks."""
    ranks = scores.argsort(0).argsort(0).float() + 1
    wins = ranks[positive].sum(0) - positive.sum() * (positive.sum() + 1) / 2
    return wins / (positive.sum() * (~positive).sum())


def train_local_probe(encodings, points, spots, compare, steps=1500):
    """One logistic detector per spot, each trained only on the photos its spot is compared with."""
    mean, scale = encodings.float().mean(0), encodings.float().std()
    probe = torch.nn.Linear(encodings.shape[1], len(spots)).to(points.device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1, 0.02, steps)
    for _ in range(steps):
        rows = torch.randint(len(encodings), (8192,), device=points.device)
        counts, target = compare(rows), (points[rows] @ spots.T > math.cos(SPOT_KM / 6371.0)).float()
        wrong = torch.nn.functional.binary_cross_entropy_with_logits(probe((encodings[rows].float() - mean) / scale), target, reduction="none")
        loss = ((wrong * counts).sum(0) / counts.sum(0).clamp(min=1)).sum()
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
    return lambda batch: probe((batch.float() - mean) / scale).detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data_dir", "output"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(0)
    train, train_points, _, _, train_meta = load_split(args.data_dir, "train", device)
    test, points, _, _, metadata = load_split(args.data_dir, "evaluation", device)
    keep = balanced_rows(points, EVALUATION_PER_CELL)
    test, points, metadata = test[keep], points[keep], metadata.iloc[keep.cpu().numpy()]
    codes, uniques = pd.factorize(pd.concat([train_meta["unique_country"], metadata["unique_country"]]).fillna("?"))
    country = torch.from_numpy(codes.astype("int64")).to(device)
    train_country, test_country = country[: len(train)], country[len(train):]
    select = torch.rand(len(keep), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
    fine = fibonacci_cells(20_000, device)
    places, photos = nearest_cell(train_points, fine).unique(return_counts=True)
    spots = spread_places(fine[places[photos >= 20]], 300, torch.Generator().manual_seed(999))

    def surroundings(where):
        """(photos of the spot's surroundings, photos of the spot) as bool tables over held-out photos."""
        # Home countries come from the training photos, so that they match training.
        joint = torch.cat([train_points, points])
        compare, _ = local_surroundings(joint, country, where, SPOT_KM)
        rows = torch.arange(len(train), len(joint), device=device)
        return torch.cat([compare(r).bool() for r in rows.split(8192)]), points @ where.T > math.cos(SPOT_KM / 6371.0)

    near, home = surroundings(spots)
    usable = [s for s in range(len(spots)) if all((near[:, s] & home[:, s] & half).sum() >= 10 and (near[:, s] & ~home[:, s] & half).sum() >= 10 for half in [select, ~select])]
    probe = train_local_probe(train, train_points, spots, local_surroundings(train_points, train_country, spots, SPOT_KM)[0])(test)
    ceiling = pd.Series([area_under_curve(probe[(k := near[:, s] & ~select)][:, [s]], home[k, s])[0].item() for s in usable])
    print(f"{len(usable)} usable spots; supervised probe AUC: median {ceiling.median():.3f}, share of spots above 0.8: {(ceiling > .8).mean():.0%}", flush=True)

    rows = [{"model": "supervised probe", "best feature AUC": ceiling.median(), "spots above 0.8": (ceiling > .8).mean()}]
    for path in args.models:
        saved = torch.load(path, map_location=device, weights_only=True)
        options = {k: v for k, v in saved["options"].items() if k not in ["shuffled", "usual", "ordinary"]}
        if saved["options"].get("ordinary"):
            sae = make_sae(test.shape[1], Config(**options)).to(device)
        else:
            sae = GateSAE(test.shape[1], 1024, 512, tied=True).to(device)
        sae.load_state_dict(saved["sae"])
        with torch.no_grad():
            scores = linear_scores(sae, test)
        found = []
        for s in usable:
            first, second = near[:, s] & select, near[:, s] & ~select
            best = area_under_curve(scores[first], home[first, s]).argmax()
            found.append(area_under_curve(scores[second][:, [best]], home[second, s])[0].item())
        found, row = pd.Series(found), {"model": saved["variant"], "seed": saved["seed"]}
        row |= {"best feature AUC": found.median(), "spots above 0.8": (found > .8).mean()}
        if "num_broad" in options:
            broad = GrowConfig(**options).num_broad
            start = torch.nn.functional.normalize(saved["maps"]["center"][broad:, 0], dim=1)
            own_near, own_home = surroundings(start)
            own = pd.Series([area_under_curve(scores[k][:, [broad + f]], own_home[k, f])[0].item() for f in range(len(start))
                             if (own_home[(k := own_near[:, f]), f]).sum() >= 20 and (~own_home[k, f]).sum() >= 20])
            row |= {"own spot AUC": own.median(), "own 10%": own.quantile(.1), "own above 0.8": (own > .8).mean()}
        rows.append(row)
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
