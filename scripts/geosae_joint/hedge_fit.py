"""Compare ways to choose a hedge on seed 10's left-out people, by 5-fold cross-validation over people. hedge_test.py uses the winners.

    JOB=<id> bash run.sh hedge_fit_maps hedge_fit.py --kind maps
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import Data, nearest_place  # first
from final_compare import compare
from hedge import DEVELOPMENT_RUNS, LENGTHS, OUTPUT, TEMPERATURES, Evidence, photo_groups, score, summaries, sweep, true_kilometers, GEOSCORE_KM
from hedge_learn import fit_blender, fit_picker

SEEDS_PER_NETWORK = 3  # cross-validated scores are averaged over this many network starts


def encoding_axes(data, count=32):
    """Main directions of the original CLIP encodings, which are the same for every model and seed."""
    sample = data.train[:: max(1, len(data.train) // 50_000)].float()
    mean = sample.mean(0)
    return mean, torch.linalg.eigh((sample - mean).T @ (sample - mean)).eigenvectors[:, -count:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=list(DEVELOPMENT_RUNS), required=True)
    kind, begin = parser.parse_args().kind, time.time()
    data = Data(people_seed=10)
    evidence, places = Evidence(DEVELOPMENT_RUNS[kind], data), data.places
    rows = torch.from_numpy((photo_groups(data, 10) == "new").nonzero()[0]).cuda()
    person = data.held_creator[rows.cpu().numpy()]
    fold = torch.from_numpy(pd.util.hash_array(person.astype("int64") + 999) % 5).cuda().long()
    shape, names = summaries(evidence, rows, places)
    mean, axes = encoding_axes(data)
    inputs = {"shape": shape, "shape + encoding": torch.cat([shape, (data.held[rows].float() - mean) @ axes], 1)}
    kilometers, own = true_kilometers(data, rows), nearest_place(data.held_points[rows], places)
    guesses = sweep(evidence, rows, places)
    points = score(kilometers.gather(1, guesses.flatten(1)))  # (photos, temperatures * lengths)
    column = lambda t, l: TEMPERATURES.index(t) * len(LENGTHS) + LENGTHS.index(l)
    print(f"{kind}: {len(rows):,} photos by {len(np.unique(person)):,} people, {len(names)} summaries, {time.time() - begin:.0f} s", flush=True)
    results = {"argmax": points[:, column(1.0, 0)], "GeoScore kernel, T=1": points[:, column(1.0, GEOSCORE_KM)]}

    def cross_validate(name, fit_and_guess, repeats=1):
        """fit_and_guess(train mask, test mask, seed) -> guessed places or points of the test photos."""
        total = torch.zeros(len(rows), device="cuda")
        for f in range(5):
            for seed in range(repeats):
                out = fit_and_guess(fold != f, fold == f, seed)
                total[fold == f] += (out if out.is_floating_point() else score(kilometers[fold == f].gather(1, out[:, None])[:, 0])) / repeats
        results[name] = total
        print(f"  {name}: {total.mean():.1f}, {time.time() - begin:.0f} s", flush=True)

    def global_choice(columns):
        def run(train, test, seed):
            best = columns[points[train][:, columns].mean(0).argmax()]
            return points[test][:, best]
        return run

    every = torch.arange(points.shape[1], device="cuda")
    grid = every.view(len(TEMPERATURES), len(LENGTHS))
    cross_validate("global L, T=1", global_choice(grid[1]))
    cross_validate("global T, GeoScore kernel", global_choice(grid[:, LENGTHS.index(GEOSCORE_KM)]))
    cross_validate("global T and L", global_choice(every))
    best_t = points.mean(0).argmax().item() // len(LENGTHS)
    best_l = points.mean(0).argmax().item() % len(LENGTHS)
    # Networks. The columns limit what may vary per photo.
    options = {"T and L": every, "only L": grid[best_t], "only T": grid[:, best_l]}
    for given, x in inputs.items():
        for hidden in [0, 64]:
            for what, columns in options.items():
                if what == "T and L" or (given == "shape" and hidden == 64):
                    def pick(train, test, seed):
                        return points[test][:, columns].gather(1, fit_picker(x[train], points[train][:, columns], hidden=hidden, seed=seed)(x[test])[:, None])[:, 0]
                    cross_validate(f"picker {what}: {given}, hidden {hidden}", pick, SEEDS_PER_NETWORK)

    def blend(x, **options):
        def run(train, test, seed):
            model = fit_blender(evidence, rows[train], x[train], kilometers[train], own[train], places, seed=seed, **options)
            return model.guess(evidence, rows[test], x[test])
        return run

    constant, calibrate = dict(constant=True), dict(likelihood=1.0)
    blends = {"calibrated: T per kind of evidence": ("shape", constant | calibrate), "blender: T per kind of evidence and L": ("shape", constant)}
    blends |= {f"calibrated per photo: {given}, hidden {hidden}": (given, dict(hidden=hidden) | calibrate) for given in inputs for hidden in [0, 64]}
    blends |= {f"blender per photo: shape, hidden {hidden}": ("shape", dict(hidden=hidden)) for hidden in [0, 64]}
    for name, (given, settings) in blends.items():
        cross_validate(name, blend(inputs[given], **settings), SEEDS_PER_NETWORK if "hidden" in name else 1)
    results["oracle: best L per photo"] = points[:, grid[best_t]].amax(1)
    results["oracle: best T and L per photo"] = points.amax(1)

    table = pd.concat([pd.DataFrame({"model": name, "seed": 10, "photo": np.arange(len(rows)), "person": person, "points": p.cpu().numpy()}) for name, p in results.items()])
    differences = pd.DataFrame([{"GeoScore": table.loc[table["model"] == name, "points"].mean()} | compare(table, name, "global T and L", draws=1000) for name in results if name != "global T and L"])
    print(differences.drop(columns=["photos", "people", "top person", "s10"]).round(1).to_string(index=False), flush=True)
    differences.to_csv(OUTPUT / f"hedge_fit_{kind}.csv", index=False)

if __name__ == "__main__":
    main()
