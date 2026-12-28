"""Quick comparisons on the saved encodings (encoder frozen), on the development split: python finer_screen.py <variants.json> --seeds 0 [--part 0/2]

    python finer_screen.py ceilings      what choosing the right place every time would give, per grid

Writes finer_run/screen/<variant> s<seed>.parquet: per photo the distance of every rule's guess. finer_table.py compares them.
Time: 2 to 6 minutes per variant. Memory: 10 GB of encodings plus at most 20 GB on the GPU.
"""

import argparse
import json
import time
from dataclasses import asdict

import pandas as pd
import torch

from finer_data import FINER_RUN, FinerData, chord_to_km  # first: makes the older folders importable
from finer_model import RULES, Guesser, Trainer, pair_kilometers
from full_model import Scorer
from joint import JointConfig
from scipy.spatial import cKDTree

SHARED = {"people_power": 0.5, "disks": (), "cells": (384, 1536)}
SCREEN = FINER_RUN / "screen"
SCHEMES = ["160", "100", "50", "25", "160,100,50:50", "160,100,50:200", "160,100,50,25:50", "160,100,50,25:200", "160,100,50,25:1000"]


def dev_rows(data):
    return torch.cat(list(data.groups.values())).unique()


def photo_table(data, rows):
    numbers = rows.numpy()
    table = pd.DataFrame({"row": numbers, "creator": data.creator[numbers], "nearest_km": data.nearest_km[rows].numpy()})
    for name, chosen in data.groups.items():
        table[name] = torch.isin(rows, chosen).numpy()
    # Distance if the right place were always chosen: the nearest place.
    places = torch.nn.functional.normalize(data.places.points.double(), dim=1).cpu().numpy()
    return table.assign(oracle=chord_to_km(cKDTree(places).query(data.exact[numbers])[0]))


@torch.no_grad()
def evaluate(data, score_batch, rows, small=None):
    """score_batch(rows) -> log posteriors. Adds one column of km per rule."""
    table, guesser, guesses = photo_table(data, rows), Guesser(data.places), {rule: [] for rule in RULES}
    for batch in rows.split(2048):
        scores = score_batch(batch).float()
        if not scores.isfinite().all():
            raise FloatingPointError("scores are not finite")
        for rule in RULES:
            guesses[rule].append(guesser(scores, rule))
    truth = torch.from_numpy(data.exact[rows.numpy()]).cuda()
    for rule in RULES:
        table[rule] = pair_kilometers(data.places.points[torch.cat(guesses[rule])], truth).cpu().numpy()
    if small is not None:  # is the argmax guess in the same smallest map cell as the photo? Then the small maps can't tell them apart.
        finest = lambda points: small.centers[-small.levels[-1]:].double() @ points.double().T
        table["same small cell"] = (finest(data.places.points[torch.cat(guesses["argmax"])]).argmax(0) == torch.cat([finest(t).argmax(0) for t in truth.split(4096)])).cpu().numpy()
    return table


def summary(table, rules=("argmax", "T=1", "T=2")):
    rows = []
    for name in ["familiar >1 km", "left out"]:
        part = table[table[name]]
        geo = {rule: (5000 * torch.exp(-torch.tensor(part[rule].to_numpy()) / 1492.7)).mean().item() for rule in RULES}
        best = max(geo, key=geo.get)
        rows.append(f"{name}: " + ", ".join(f"{r} {geo[r]:.0f}" for r in rules) + f", best {best} {geo[best]:.0f}, <100 km {(part['argmax'] < 100).mean():.1%}")
    return " | ".join(rows)


def ceilings():
    results = []
    for scheme in SCHEMES:
        data = FinerData("dev", scheme)
        table = photo_table(data, dev_rows(data))
        for name in data.groups:
            km = torch.tensor(table.loc[table[name], "oracle"].to_numpy())
            results.append({"scheme": scheme, "places": len(data.places), "group": name, "GeoScore": 5000 * (-km / 1492.7).exp().mean().item(), "median km": km.median().item(), "<100 km": (km < 100).double().mean().item(), "<25 km": (km < 25).double().mean().item()})
        print(pd.DataFrame(results[-len(data.groups):]).round(3).to_string(header=False), flush=True)
    pd.DataFrame(results).to_csv(FINER_RUN / "ceilings.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants")
    parser.add_argument("--seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--steps", type=int, help="only for tests")
    args = parser.parse_args()
    assert torch.get_float32_matmul_precision() == "highest"
    if args.variants == "ceilings":
        return ceilings()
    SCREEN.mkdir(exist_ok=True)
    part, parts = map(int, args.part.split("/"))
    todo = [(seed, name, options) for seed in args.seeds for name, options in json.load(open(args.variants)).items()][part::parts]
    encodings, loaded = None, {}
    for seed, name, options in todo:
        path, start, options = SCREEN / f"{name} s{seed}.parquet", time.time(), dict(options)
        if path.exists():
            continue
        scheme = options.pop("places")
        if scheme not in loaded:
            loaded = {scheme: FinerData("dev", scheme)}
        data = loaded[scheme]
        encodings = data.encodings().cuda() if encodings is None else encodings
        config = JointConfig(**SHARED | {"head_decay": 0.3 if options.get("head") == "softmax" else 1.0} | options, seed=seed)
        steps = args.steps or len(data.draws) // config.batch_size
        torch.cuda.reset_peak_memory_stats()
        trainer = Trainer(data, config, steps, sample=encodings[data.statistics_rows[:200_000].cuda()], weight_rows=data.draws.cuda())
        # Each seed sees the photos in another order.
        draws = data.draws if seed == 0 else data.draws[torch.randperm(len(data.draws), generator=torch.Generator().manual_seed(seed))]
        for rows in draws.split(config.batch_size)[:steps]:
            parts_of_loss = trainer.step(rows.cuda(), encodings[rows.cuda()])
            if trainer.step_number % 500 == 0:
                print(f"    {name}: step {trainer.step_number}/{steps}, {time.time() - start:.0f} s, " + ", ".join(f"{k} {v.item():.3f}" for k, v in parts_of_loss.items()), flush=True)
        if config.head == "maps":
            trainer.model.measure_inside_share(data.train_points)
        scorer = Scorer(trainer.model, data.places)
        table = evaluate(data, lambda batch: scorer(encodings[batch.cuda()].float()), dev_rows(data), getattr(trainer.model, "small", None))
        table.attrs = {"name": name, "seed": seed, "places": len(data.places), "config": json.dumps(asdict(config))}
        table.to_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        print(f"{name} s{seed}, {len(data.places):,} places, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB: {summary(table)}", flush=True)
        del trainer, scorer


if __name__ == "__main__":
    main()
