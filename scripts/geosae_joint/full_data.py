"""Everything the full run trains on, worked out once from the train split: python full_data.py --shards <local tar folder>

Writes full_run/prepared.pt: which photos are monitored, how often each photo is drawn, the draws in order, and the candidate places.
Every job loads that file, so a resumed or second job sees exactly the same photos in the same order.

Sampling. A 320 km cell with n photos gets a share of the draws proportional to n ** (1 - DENSITY_POWER), spread evenly over its photos,
but no photo is drawn more than MAX_REPEATS times. FULL_RUN_PLAN.md says why.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, NUM_PLACES, OUTPUT  # first: makes the older folders importable
from index_shards import INDEX
from polygon_regions import fibonacci_cells, nearest_cell
from synthetic import to_unit

ENCODINGS = GEOSAE.parent / "osv5m-encodings"
TRAIN_CSV = GEOSAE / "external/osv5m_train_csv/train.csv"
FULL_RUN = OUTPUT / "full_run"
PREPARED = FULL_RUN / "prepared.pt"

DENSITY_POWER = 0.5
MAX_REPEATS = 4
TOTAL_DRAWS = 9_216_000  # 4,500 steps of 2,048
MONITOR_SHARE = 100  # one contributor in this many is never trained on
MONITOR_PER_CELL = 50
NUM_STATISTICS = 1_000_000  # draws that stand for the training distribution wherever map sizes or means are measured
SEED = 0


def draw_rates(cell, total):
    """Expected number of draws of each photo. Cells at the cap get less than they ask for, and the others share the rest."""
    photos = np.bincount(cell).astype(float)
    wanted = np.where(photos > 0, photos.clip(1) ** -DENSITY_POWER, 0)  # per photo
    low, high = 0.0, 1e12
    for _ in range(200):  # bisection: the number of draws grows with the scale
        scale = (low + high) / 2
        draws = (np.minimum(scale * wanted, MAX_REPEATS) * photos).sum()
        low, high = (scale, high) if draws < total else (low, scale)
    return np.minimum(scale * wanted, MAX_REPEATS)[cell]


def draw_order(rates, total, random):
    """Photo numbers in training order. Each photo appears floor(rate) or ceil(rate) times, `rate` on average."""
    # Systematic sampling: walk along the photos in random order and count how many whole numbers each one's stretch covers.
    shuffled = random.permutation(len(rates))
    ends = np.floor(np.cumsum(rates[shuffled]) + random.random()).astype(np.int64)
    times = np.diff(ends, prepend=0)
    drawn = np.repeat(shuffled, times)
    # The j-th of a photo's m draws falls at a random moment of the j-th of m equal parts of the run, so repeats are far apart.
    first = np.repeat(np.cumsum(times) - times, times)
    part = np.arange(len(drawn)) - first
    moment = (part + random.random(len(drawn))) / np.repeat(times, times)
    order = drawn[np.argsort(moment)]
    assert abs(len(order) - total) <= 2, len(order)
    return order


def prepare():
    start, random = time.time(), np.random.default_rng(SEED)
    table = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["id", "latitude", "longitude", "sequence", "unique_country"])
    index = pd.read_parquet(INDEX)
    ids = table["id"].astype(str)
    assert (ids.to_numpy() == index["id"].astype(str).to_numpy()).all(), "metadata and tar index are in different orders"
    creators = pd.read_csv(TRAIN_CSV, usecols=["id", "creator_id"], dtype=str).set_index("id")["creator_id"]
    assert creators.index.is_unique
    # 0: not recorded (119 photos).
    creator = creators.reindex(ids).astype("float64").fillna(0).astype("int64").to_numpy()
    print(f"read tables, {time.time() - start:.0f} s", flush=True)

    points = to_unit(*(torch.tensor(table[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"])).cuda()
    cell = nearest_cell(points.float(), fibonacci_cells(5000, "cuda")).cpu().numpy()
    grid_place = nearest_cell(points.float(), fibonacci_cells(NUM_PLACES, "cuda"), 8192)
    monitored = (pd.util.hash_array(creator + 1_000_003) % MONITOR_SHARE == 0) & (creator != 0)
    # A sequence belongs to one contributor, but make sure that none is split between training and monitoring.
    sequence = pd.factorize(table["sequence"])[0]
    trained = ~monitored & ~np.isin(sequence, sequence[monitored])
    rows = np.flatnonzero(trained)

    rates = np.zeros(len(table))
    rates[rows] = draw_rates(cell[rows], TOTAL_DRAWS)
    draws = rows[draw_order(rates[rows], TOTAL_DRAWS, random)][: TOTAL_DRAWS // 2048 * 2048]
    assert trained[draws].all() and np.bincount(draws).max() <= MAX_REPEATS

    shuffled = random.permutation(np.flatnonzero(monitored))
    rank = pd.Series(cell[shuffled]).groupby(cell[shuffled]).cumcount().to_numpy()
    monitor_rows = np.sort(shuffled[rank < MONITOR_PER_CELL])

    # Candidate places: every 160 km cell with a training photo, located at the mean of its photos. Its prior is its share of the draws.
    trained_rows, weight = torch.from_numpy(rows).cuda(), torch.from_numpy(rates[rows]).cuda()
    occupied, place = grid_place[trained_rows].unique(return_inverse=True)
    place_points = torch.nn.functional.normalize(torch.zeros(len(occupied), 3, dtype=torch.float64, device="cuda").index_add_(0, place, points[trained_rows]), dim=1)
    prior = torch.zeros(len(occupied), dtype=torch.float64, device="cuda").index_add_(0, place, weight)
    country = torch.from_numpy(pd.factorize(table["unique_country"].fillna("?"))[0].astype("int64"))

    # How many different photos of the same person in the same place the run shows: the loss weight is this ** -people_power.
    crowd = pd.DataFrame({"person": creator[rows], "place": place.cpu().numpy(), "seen": np.minimum(rates[rows], 1)})
    crowding = np.ones(len(table), dtype="float32")
    crowding[rows] = crowd.groupby(["person", "place"])["seen"].transform("sum").clip(lower=1).to_numpy()

    shards = sorted(index["shard"].unique())
    torch.save({
        "points": points.float().cpu(), "country": country, "creator": torch.from_numpy(creator), "crowding": torch.from_numpy(crowding),
        "draws": torch.from_numpy(draws), "monitor_rows": torch.from_numpy(monitor_rows),
        "place_points": place_points.float().cpu(), "log_prior": (prior / prior.sum()).log().float().cpu(),
        "shards": shards, "shard": torch.from_numpy(index["shard"].map({name: i for i, name in enumerate(shards)}).to_numpy()),
        "offset": torch.from_numpy(index["offset"].to_numpy()), "size": torch.from_numpy(index["size"].to_numpy()),
    }, PREPARED.with_suffix(".tmp"))
    PREPARED.with_suffix(".tmp").rename(PREPARED)

    times = np.bincount(draws, minlength=len(table))
    per_cell = np.bincount(cell[draws], minlength=5000)
    print(f"{monitored.sum():,} photos by {len(np.unique(creator[monitored]))} contributors kept out ({(~trained).sum():,} with their sequences), {len(monitor_rows):,} of them scored\n"
          f"{len(rows):,} training photos by {len(np.unique(creator[rows])):,} contributors in {len(np.unique(cell[rows]))} cells; {len(occupied)} places\n"
          f"{len(draws):,} draws of {(times > 0).sum():,} different photos; drawn 0/1/2/3/4 times: {np.bincount(times[rows], minlength=5).tolist()}\n"
          f"share of draws in the 50 busiest cells: {np.sort(per_cell)[-50:].sum() / len(draws):.1%} (of photos: {np.sort(np.bincount(cell[rows]))[-50:].sum() / len(rows):.1%})\n"
          f"loss weight before normalizing, 1/50/99% of draws: {np.quantile(crowding[draws] ** -0.5, [.01, .5, .99]).round(3).tolist()}, {time.time() - start:.0f} s", flush=True)


class FullData:
    """prepared.pt on the training device, with what the trainer needs."""

    def __init__(self, device="cuda"):
        saved = torch.load(PREPARED, weights_only=True)
        self.device = torch.device(device)
        self.points, self.country = saved["points"].to(device), saved["country"].to(device)
        self.creator, self.crowding = saved["creator"].numpy(), saved["crowding"].to(device)
        self.draws, self.monitor_rows = saved["draws"], saved["monitor_rows"]
        self.places = SavedPlaces(saved["place_points"].to(device), saved["log_prior"].to(device))
        self.photo_index = {name: saved[name].numpy() for name in ["shard", "offset", "size"]} | {"shards": saved["shards"]}
        statistics = self.draws[torch.randperm(len(self.draws), generator=torch.Generator().manual_seed(SEED))[:NUM_STATISTICS]]
        self.statistics_rows = statistics
        self.train_points, self.train_country = self.points[statistics.to(device)], self.country[statistics.to(device)]

    def encodings(self):
        """The original CLIP encodings of all train photos, in memory (10 GB)."""
        return torch.from_numpy(np.load(ENCODINGS / "train_features.npy"))


class SavedPlaces:
    def __init__(self, points, log_prior):
        self.points, self.log_prior = points, log_prior

    def __len__(self):
        return len(self.points)


if __name__ == "__main__":
    assert torch.get_float32_matmul_precision() == "highest"
    FULL_RUN.mkdir(exist_ok=True)
    assert not PREPARED.exists(), "already prepared; training jobs may depend on it"
    prepare()
