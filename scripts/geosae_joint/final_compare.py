"""The final comparison: how well does each model locate photos by people who were left out of its training?

    CUDA_VISIBLE_DEVICES="" JOB=<id> CPUS=6 bash run.sh final_compare final_compare.py

Uses whichever final runs exist (see FINAL). Each seed s is scored with its own Data(people_seed=s), which leaves out its own
fifth of the contributors. "Unfamiliar": all held-out photos by people with no training photo. "Familiar": photos of data.test by
people with some. Intervals resample contributors; one who is left out in several seeds is a single cluster.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, OUTPUT, Data, location_scores, nearest_cell  # first: makes the older folders importable
from robustness import load_run
from synthetic import to_unit

FINAL = {"softmax_frozen": "f", "maps_frozen": "f", "maps_frozen_no_Bayes_loss": "f", "softmax_tuned": "t", "maps_joint": "j", "maps_joint_no_Bayes_loss": "j",
         "maps_after_softmax_tuning": "j", "softmax_frozen_more": "m", "maps_frozen_more": "m", "softmax_tuned_more": "m", "maps_joint_more": "m"}
FINAL = {name: f"final_s{{seed}}{folder}/{name}_seed{{seed}}" for name, folder in FINAL.items()}
COMPARISONS = [("maps_joint", "maps_frozen"), ("maps_frozen", "maps_frozen_no_Bayes_loss"), ("maps_joint", "softmax_tuned"), ("maps_frozen", "softmax_frozen"),
               ("softmax_tuned", "softmax_frozen"), ("maps_joint", "maps_joint_no_Bayes_loss"), ("maps_joint", "maps_after_softmax_tuning"), ("maps_joint_more", "maps_joint"),
               ("maps_joint_more", "maps_frozen_more"), ("maps_frozen_more", "maps_frozen"), ("maps_joint_more", "softmax_tuned_more")]
SPLIT_BY_DISTANCE = COMPARISONS[:3]


def find_runs(templates, seeds):
    """Finished runs as {seed: {name: path}}. A tuned encoder's encodings are written after its model, so both must exist."""
    found = {}
    for seed in seeds:
        for name, template in templates.items():
            path = template.format(seed=seed)
            if not (OUTPUT / f"{path}.pt").exists():
                print(f"not there: {path}")
            elif "encoder" in torch.load(OUTPUT / f"{path}.pt", map_location="cpu", weights_only=True, mmap=True) and not (OUTPUT / f"{path}-encodings.pt").exists():
                print(f"no encodings yet: {path}")
            else:
                found.setdefault(seed, {})[name] = path
    return found


def check_run(path, seed, places, geo_score):
    """Is this the right model, whole, and does it score the same here as right after its training?"""
    saved = torch.load(OUTPUT / f"{path}.pt", map_location="cpu", weights_only=True, mmap=True)
    assert saved["seed"] == seed and all(value.isfinite().all() for value in saved["model"].values()), path
    assert saved["config"]["head"] == "maps" or len(saved["model"]["bias"]) == places, f"{path} was trained with other places"
    tables = [pd.read_csv(table) for table in OUTPUT.glob(f"{path.split('/')[0]}-part*.csv")]
    recorded = [score for table in tables for score in table.loc[(table["variant"] == saved["variant"]) & (table["seed"] == seed), "GeoScore"]]
    assert not recorded or min(abs(score - geo_score) for score in recorded) < 2, f"{path}: {geo_score:.1f} here, {recorded} after training"
    return "matches its training log" if recorded else "NOT CHECKED: no score in a training log"


def all_creators():
    return pd.read_parquet(GEOSAE / "data/train_extra.parquet", columns=["creator_id"])["creator_id"].to_numpy()


@torch.no_grad()
def score_seed(seed, runs, exclude_seed=None):
    """One row per (model, photo): error, right country, contributor, group and whether a training photo is within 10 km."""
    torch.set_num_threads(2)
    nearest_cell.__defaults__ = (8192,)  # 0.7 GB instead of 5 GB
    data, tables = Data(device="cpu", people_seed=seed), []
    # Someone missing from the training photos can still be among the extra photos of the "more" models, unless they are left
    # out. They are unfamiliar to only some models, so they are in neither group.
    extra = pd.read_parquet(OUTPUT / "extra_photos.parquet", columns=["creator_id"])["creator_id"].astype("float64").fillna(0).to_numpy()
    extra = extra[pd.util.hash_array(extra.astype("int64") + seed) % 5 != 0]
    known = np.isin(data.held_creator, data.train_creator)
    only_extra = ~known & np.isin(data.held_creator, extra)
    is_test = np.zeros(len(data.held), bool)
    is_test[data.test.numpy()] = True
    group = np.select([~known & ~only_extra, known & is_test], ["unfamiliar", "familiar"], "")
    group[data.held_creator == 0] = ""  # contributor not recorded
    if exclude_seed is not None:
        # Settings were chosen by scores on the people left out in that seed, or never in training. Keep only the others.
        seen = (pd.util.hash_array(data.held_creator.astype("int64") + exclude_seed) % 5 == 0) | ~np.isin(data.held_creator, all_creators())
        print(f"seed {seed}: dropping {((group == 'unfamiliar') & seen).sum():,} of {(group == 'unfamiliar').sum():,} unfamiliar photos, by people also unfamiliar in seed {exclude_seed}", flush=True)
        group[(group == "unfamiliar") & seen] = ""
    # float64, because near 1 a float32 cosine only resolves about 2 km.
    unit = lambda table: to_unit(*(torch.tensor(table[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"]))
    unfamiliar = (group == "unfamiliar").nonzero()[0]
    train_points, near = unit(data.train_metadata), np.zeros(len(group), bool)
    near[unfamiliar] = torch.cat([(batch @ train_points.T).amax(1) > np.cos(10 / 6371) for batch in unit(data.held_metadata.iloc[unfamiliar]).split(256)]).numpy()
    print(f"seed {seed}: {len(unfamiliar):,} unfamiliar photos by {len(np.unique(data.held_creator[unfamiliar])):,} people, {near.sum():,} of them within 10 km of a training photo; "
          f"{(group == 'familiar').sum():,} familiar; {only_extra.sum()} left out because their people are only in the extra photos", flush=True)
    rows = torch.arange(len(data.held))
    for name, path in runs.items():
        _, error = location_scores(load_run(path, data)[0], rows, data, return_errors=True)
        points = 5000 * np.exp(-error.double().numpy() / 1492.7)
        status = check_run(path, seed, len(data.places), points[is_test].mean())
        print(f"seed {seed}: {path} {status}", flush=True)
        tables.append(pd.DataFrame({"seed": seed, "model": name, "photo": rows.numpy(), "person": data.held_creator, "group": group, "near": near,
                                    "km": error.numpy(), "points": points, "country": data.right_country.numpy()})[group != ""])
    return pd.concat(tables)


def summarize(photos):
    return pd.Series({"photos": len(photos), "GeoScore": photos["points"].mean(), "per person": photos.groupby("person")["points"].mean().mean(),
                      "median km": photos["km"].median(), "<250 km": (photos["km"] < 250).mean(), "country": photos["country"].mean()})


def compare(photos, second, first, draws=4000):
    """GeoScore of `second` minus `first` on the same photos, pooled over the seeds that have both."""
    wide = photos[photos["model"].isin([second, first])].pivot(index=["seed", "photo", "person"], columns="model", values="points").dropna().reset_index()
    wide["gain"] = wide[second] - wide[first]
    people = wide.groupby("person")["gain"].agg(["sum", "size", "mean"]).to_numpy()
    # Row d says how often resample d draws each person. Each draw brings all of the person's photos, from every seed.
    drawn = np.random.default_rng(0).multinomial(len(people), np.full(len(people), 1 / len(people)), size=draws)
    interval = lambda values: np.percentile(values, [2.5, 97.5])
    (low, high), (person_low, person_high) = interval(drawn @ people[:, 0] / (drawn @ people[:, 1])), interval(drawn @ people[:, 2] / len(people))
    return {"comparison": f"{second} - {first}", "photos": len(wide), "people": len(people), "top person": people[:, 1].max() / len(wide), "gain": wide["gain"].mean(), "low": low, "high": high,
            "per person": people[:, 2].mean(), "pp low": person_low, "pp high": person_high} | {f"s{seed}": gain for seed, gain in wide.groupby("seed")["gain"].mean().items()}


def show(title, table):
    digits = {column: 3 if column in ["top person", "<250 km", "country"] else 1 for column in table.select_dtypes("number")}
    print(f"\n{title}\n{table.round(digits).to_string(index=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22])
    parser.add_argument("--runs", nargs="*", help="name=path with {seed} in it, instead of the final runs")
    parser.add_argument("--exclude_seed", type=int, help="drop unfamiliar people who were also unfamiliar in this seed (10: used to choose settings)")
    parser.add_argument("--out", default="final_compare.csv", help="file name in the joint folder")
    args = parser.parse_args()
    found = find_runs(dict(run.split("=", 1) for run in args.runs) if args.runs else FINAL, args.seeds)
    if not found:
        sys.exit("no finished runs")
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        photos = pd.concat(pool.map(score_seed, found.keys(), found.values(), [args.exclude_seed] * len(found)), ignore_index=True)
    order, results = list(dict.fromkeys(name for runs in found.values() for name in runs)), []
    for group in ["unfamiliar", "familiar"]:
        part = photos[photos["group"] == group]
        per_seed = pd.DataFrame([{"model": name, "seed": seed} | summarize(part[(part["model"] == name) & (part["seed"] == seed)]).to_dict() for name in order for seed in found if name in found[seed]])
        average = per_seed.groupby("model", sort=False).mean().drop(columns="seed").reset_index()
        average.insert(1, "seed", ["mean of " + "+".join(map(str, per_seed.loc[per_seed["model"] == name, "seed"])) for name in average["model"]])
        show(f"{group.upper()} contributors, each seed", per_seed)
        show(f"{group.upper()} contributors, mean over seeds (compare only models with the same seeds)", average)
        results += [table.assign(kind="scores", group=group) for table in [per_seed.astype({"seed": str}), average]]
    subsets = [("unfamiliar", photos["group"] == "unfamiliar", COMPARISONS), ("familiar", photos["group"] == "familiar", COMPARISONS),
               ("unfamiliar, training photo <10 km", (photos["group"] == "unfamiliar") & photos["near"], SPLIT_BY_DISTANCE),
               ("unfamiliar, training photo >10 km", (photos["group"] == "unfamiliar") & ~photos["near"], SPLIT_BY_DISTANCE)]
    for group, mask, comparisons in subsets:
        rows = [compare(photos[mask], second, first) for second, first in comparisons if any({second, first} <= set(runs) for runs in found.values())]
        if rows:
            show(f"{group.upper()}: GeoScore differences, 95% intervals over contributors ('per person': every person counts once)", pd.DataFrame(rows))
            results.append(pd.DataFrame(rows).assign(kind="difference", group=group))
    pd.concat(results).to_csv(OUTPUT / args.out, index=False)
    print(f"\nsaved {OUTPUT / args.out}")


if __name__ == "__main__":
    main()
