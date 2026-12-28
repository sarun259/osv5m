"""Does model B's gain over model A survive for unfamiliar photographers and for places far from any training photo?

    CUDA_VISIBLE_DEVICES="" JOB=<id> CPUS=3 bash run.sh robustness_x robustness.py --out x.csv \\
        --runs tune1/softmax_seed10 tuned1/softmax_tuned_seed10 --compare tune1/softmax_seed10:tuned1/softmax_tuned_seed10

Scores data.test on the CPU, split by whether the photo's contributor also took training photos (nearby or anywhere), by
distance to the nearest training photo, by both, and by continent. Intervals resample contributors, not photos.
"""

import argparse

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, OUTPUT, Data, location_scores, nearest_cell  # first: makes the older folders importable
from continents import NAMES, points_to_continent
from joint import load_geo_model
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells
from synthetic import to_unit

FAMILIARITY = ["here (<25 km)", "elsewhere only", "never"]
NEARNESS = ["<1 km", "1-10 km", ">10 km"]


def small_data():
    """Data on the CPU, so that the training runs keep the GPU. Small batches need 0.7 GB instead of 5 GB."""
    nearest_cell.__defaults__ = (8192,)
    return Data(device="cpu")


def load_run(name, data):
    """name: <run>/<variant>_seed<s>. Returns (score_batch for location_scores, held-out encodings, GeoModel or None)."""
    saved = torch.load(OUTPUT / f"{name}.pt", map_location="cpu", weights_only=True)
    held, source = data.held, saved["options"].get("encodings")
    if "encoder" in saved or source:
        source = source.format(seed=saved["seed"]) if source else name
        held = torch.load(OUTPUT / f"{source}-encodings.pt", map_location="cpu", weights_only=True, mmap=True)["held"].float()
        # Fine-tuning moves encodings, but a photo's own old encoding must stay closer than another photo's. This would fail if
        # the held-out rows were in a different order.
        old, new = ((x[:2000].float() - x[:2000].float().mean(0)) for x in [data.held, held])
        own = torch.nn.functional.cosine_similarity(old, new)
        assert len(held) == len(data.held) and own.median() > torch.nn.functional.cosine_similarity(old, new.roll(1, 0)).median() + 0.2, name
    state = saved["model"]
    if saved["config"]["head"] == "softmax":
        def score_batch(rows):
            normalized = (held[rows].float() - state["input_mean"]) / state["input_scale"]
            return normalized @ state["weight"].T + state["bias"] + data.places.log_prior
        return score_batch, held, None
    model = load_geo_model(state, data.device, saved["levels"])
    with torch.no_grad():
        place_values = model.map_values(data.places.points)
    logits = lambda rows: model.sae.gate_logits(model.sae.normalize(held[rows].float()))
    return lambda rows: model.place_scores(logits(rows), place_values, data.places.log_prior), held, model


def describe_photos(data):
    """One row per test photo: its contributor, how familiar that person and this place are, and its continent."""
    train_creator, creator = (pd.read_parquet(GEOSAE / f"data/{name}_extra.parquet")["creator_id"] for name in ["train", "evaluation"])
    rows = data.test.numpy()
    creator = creator.iloc[data.held_rows.numpy()[rows]].reset_index(drop=True)
    # The few photos without a contributor each count as their own, never-seen person.
    creator, train_creator = creator.fillna(pd.Series(-1.0 - np.arange(len(creator)))), train_creator.fillna(-1e9)
    codes = torch.from_numpy(pd.factorize(pd.concat([creator, train_creator]))[0].astype("int64"))
    creator, train_creator = codes.split([len(rows), len(train_creator)])
    # float64, because near 1 a float32 cosine only resolves about 2 km.
    unit = lambda table: to_unit(*(torch.tensor(table[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"]))
    points, train_points = unit(data.held_metadata.iloc[rows]), unit(data.train_metadata)
    nearest, nearest_own = [], []
    for batch, person in zip(points.split(256), creator.split(256)):
        closeness = batch @ train_points.T
        nearest.append(closeness.amax(1))
        nearest_own.append(closeness.masked_fill_(person[:, None] != train_creator, -2).amax(1))  # -2: has no training photo
    kilometers = lambda closeness: EARTH_RADIUS_KM * closeness.clamp(-1, 1).arccos()
    nearest, nearest_own = torch.cat(nearest), torch.cat(nearest_own)
    familiarity = np.select([(nearest_own > -2) & (kilometers(nearest_own) < 25), nearest_own > -2], FAMILIARITY[:2], FAMILIARITY[2])
    nearness = np.select([kilometers(nearest) < 1, kilometers(nearest) <= 10], NEARNESS[:2], NEARNESS[2])
    continent = np.array(NAMES)[points_to_continent(data.held_points[data.test]).numpy()]
    return pd.DataFrame({"creator": creator, "familiarity": familiarity, "nearness": nearness, "continent": continent,
                         "cell": nearest_cell(data.held_points[data.test], fibonacci_cells(5000, data.device)).numpy()})


def make_groups(photos, minimum):
    """{(split, group): row mask}. The first group of each split is what the others' gains are compared with."""
    groups = {("all", "all"): np.ones(len(photos), bool)}
    for column, values in [("familiarity", FAMILIARITY), ("nearness", NEARNESS)]:
        groups |= {(column, value): (photos[column] == value).to_numpy() for value in values}
    for near in NEARNESS:
        groups |= {("crossed", f"{near} | {who}"): ((photos["nearness"] == near) & (photos["familiarity"] == who)).to_numpy() for who in FAMILIARITY}
    groups |= {("continent", name): (photos["continent"] == name).to_numpy() for name in NAMES}
    return {key: mask for key, mask in groups.items() if mask.sum() >= minimum}


def matched_gains(gain, photos, draws=4000):
    """Familiar and unfamiliar contributors photograph different regions. Compare them in the same 320 km cell and nearness class.

    Each familiar photo is weighted by (unfamiliar photos / familiar photos) of its stratum, so both sides cover the same places.
    """
    familiar = (photos["familiarity"] == FAMILIARITY[0]).to_numpy()
    stratum = photos.groupby(["cell", "nearness"]).ngroup().to_numpy()
    known, new = (np.bincount(stratum[side], minlength=stratum.max() + 1) for side in [familiar, ~familiar])
    shared = ((known > 0) & (new > 0))[stratum]
    people, person = np.unique(photos["creator"], return_inverse=True)
    sides = [np.where(familiar & shared, new[stratum] / np.maximum(known[stratum], 1), 0), (~familiar & shared).astype(float)]
    totals, weights = (np.stack([np.bincount(person, side * value, len(people)) for side in sides], 1) for value in [gain, 1.0])
    rng, resampled = np.random.default_rng(0), []
    for _ in range(draws):
        repeat = np.bincount(rng.integers(len(people), size=len(people)), minlength=len(people))
        resampled.append((repeat @ totals) / (repeat @ weights))
    mean, resampled = totals.sum(0) / weights.sum(0), np.array(resampled)
    columns = {"familiar": (mean[0], resampled[:, 0]), "unfamiliar": (mean[1], resampled[:, 1]), "unfamiliar minus familiar": (mean[1] - mean[0], resampled[:, 1] - resampled[:, 0])}
    rows = [{"split": "matched places", "group": name, "photos": count, "gain": value, "low": np.percentile(draw, 2.5), "high": np.percentile(draw, 97.5)}
            for (name, (value, draw)), count in zip(columns.items(), [(familiar & shared).sum(), (~familiar & shared).sum(), shared.sum()])]
    return pd.DataFrame(rows)


def paired_differences(gain, creator, groups, draws=4000):
    """Mean gain per group with 95% intervals, and how much it differs from the split's first group (same resamples)."""
    people, person = np.unique(creator, return_inverse=True)
    totals = np.stack([np.bincount(person, gain * mask, len(people)) for mask in groups.values()], 1)
    counts = np.stack([np.bincount(person, mask, len(people)) for mask in groups.values()], 1)
    rng, resampled = np.random.default_rng(0), []
    for _ in range(draws):
        # Draw as many contributors as there are, with replacement; each brings all their photos.
        weight = np.bincount(rng.integers(len(people), size=len(people)), minlength=len(people))
        resampled.append((weight @ totals) / np.maximum(weight @ counts, 1))
    resampled, mean, keys, rows = np.array(resampled), totals.sum(0) / counts.sum(0), list(groups), []
    interval = lambda column: np.percentile(column, [2.5, 97.5])
    for g, (split, group) in enumerate(keys):
        first = next(i for i, key in enumerate(keys) if key[0] == split)
        low, high = interval(resampled[:, g])
        versus_low, versus_high = interval(resampled[:, g] - resampled[:, first])
        rows.append({"split": split, "group": group, "photos": int(counts[:, g].sum()), "people": (counts[:, g] > 0).sum(), "top person": counts[:, g].max() / counts[:, g].sum(),
                     "gain": mean[g], "low": low, "high": high, "vs first": mean[g] - mean[first], "vs low": versus_low, "vs high": versus_high})
    return pd.DataFrame(rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--compare", nargs="*", default=[], help="A:B gives B minus A")
    parser.add_argument("--out", required=True, help="file name in the joint folder")
    parser.add_argument("--min_photos", type=int, default=300)
    args = parser.parse_args()
    pairs = [pair.split(":") for pair in args.compare]
    assert {name for pair in pairs for name in pair} <= set(args.runs), "compare only listed runs"
    data = small_data()
    print("loaded data", flush=True)
    photos = describe_photos(data)
    groups = make_groups(photos, args.min_photos)
    print(f"{len(photos):,} test photos by {photos['creator'].nunique():,} people\n{pd.crosstab(photos['nearness'], photos['familiarity']).reindex(index=NEARNESS, columns=FAMILIARITY).to_string()}", flush=True)
    points, models, tables = {}, [], []
    for name in args.runs:
        result, error = location_scores(load_run(name, data)[0], data.test, data, return_errors=True)
        error = error.double().numpy()
        points[name] = 5000 * np.exp(-error / 1492.7)
        print(f"{name}: GeoScore {result['GeoScore']:.1f}, median {result['median km']:.1f} km, nats {result['nats']:.3f}", flush=True)
        models += [{"model": name, "split": split, "group": group, "photos": mask.sum(), "GeoScore": points[name][mask].mean(), "median km": np.median(error[mask])} for (split, group), mask in groups.items()]
    models = pd.DataFrame(models)
    order = [group for _, group in groups]
    for value, digits in [("GeoScore", 0), ("median km", 0)]:
        table = models.pivot(index="group", columns="model", values=value).loc[order, args.runs]
        print(f"\n{value}\n{table.round(digits).astype(int).to_string()}", flush=True)
    for first, second in pairs:
        table = paired_differences(points[second] - points[first], photos["creator"].to_numpy(), groups)
        # Points still to be won differ between groups, so also: which share of model A's missing points did B win back?
        table["share of missing"] = [(points[second] - points[first])[mask].mean() / (5000 - points[first][mask]).mean() for mask in groups.values()]
        print(f"\nGeoScore of {second} minus {first}, 95% intervals over contributors; 'vs first' compares with the split's first group\n{table.round(3).round({c: 0 for c in ['gain', 'low', 'high', 'vs first', 'vs low', 'vs high']}).to_string(index=False)}", flush=True)
        matched = matched_gains(points[second] - points[first], photos)
        print(f"same places (320 km cell and nearness class):\n{matched.round(0).to_string(index=False)}", flush=True)
        table = pd.concat([table, matched])
        tables.append(table.assign(model=f"{second} minus {first}"))
    pd.concat([models.assign(kind="model"), *[table.assign(kind="difference") for table in tables]]).to_csv(OUTPUT / args.out, index=False)


if __name__ == "__main__":
    main()
