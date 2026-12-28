"""Finer candidate places, and a development split that imitates how the test photos were separated from train.

    python finer_data.py      writes finer_run/dev.pt, once

Development split, from train photos only:
- "left out": 5% of all contributors are never trained on, at most 50 photos per 320 km cell are scored.
- "familiar": 5% of everyone else's driving sequences are held out whole.
  The paper keeps one photo per 100 m cell, then removes test photos within 1 km of a training photo or from a shared sequence. So
  the main group is familiar photos over 1 km from every training photo, one per 100 m cell, spread over 320 km cells like the training draws.
"""

import time

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

import full_data
from full_data import ENCODINGS, PREPARED, TOTAL_DRAWS, TRAIN_CSV, SavedPlaces, draw_order, draw_rates  # first: makes the older folders importable
from common import NUM_PLACES, OUTPUT
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells
from synthetic import to_unit

FINER_RUN = OUTPUT / "finer_run"
DEV = FINER_RUN / "dev.pt"
PEOPLE_SHARE, SEQUENCE_SHARE = 20, 20  # one in this many is held out
MAIN_PHOTOS, NEAR_PHOTOS, LEFT_OUT_PER_CELL = 25_000, 15_000, 50


def chord_to_km(chord):
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))


def grid_cells(points, spacing_km):
    """Which cell of a grid each photo is in. float64 and a tree, since float32 cosines are off by up to 2 km between near neighbors.

    spacing_km counts as in the 160 km grid, which has 20,000 cells: half the spacing, four times the cells.
    """
    count = round(NUM_PLACES * (160 / spacing_km) ** 2)
    index = np.arange(count) + 0.5
    z, longitude = 1 - 2 * index / count, np.pi * (1 + 5**0.5) * index
    ring = np.sqrt(1 - z**2)
    return cKDTree(np.stack([ring * np.cos(longitude), ring * np.sin(longitude), z], 1)).query(points, workers=-1)[1]


def place_numbers(points, scheme):
    """A place number for every training photo. scheme "160": cells of that grid. "160,100,50:200": the finest of these grids in which
    the photo's cell holds at least 200 photos not already placed in a finer cell; the coarsest grid takes all the rest."""
    spacings, _, minimum = scheme.partition(":")
    spacings = sorted(float(s) for s in spacings.split(","))  # finest first
    assert len(spacings) == 1 or minimum
    number, waiting, used = np.full(len(points), -1), np.arange(len(points)), 0
    for spacing in spacings:
        cell = np.unique(grid_cells(points[waiting], spacing), return_inverse=True)[1]
        enough = np.bincount(cell)[cell] >= (int(minimum) if spacing != spacings[-1] else 1)
        kept = np.unique(cell[enough], return_inverse=True)[1]
        number[waiting[enough]] = used + kept
        used += kept.max() + 1 if len(kept) else 0
        waiting = waiting[~enough]
    assert len(waiting) == 0 and len(np.unique(number)) == used
    return number


def make_places(points, rows, rates, scheme, device="cuda"):
    """Each place sits at the mean of its training photos. Its prior is its share of the draws."""
    number = place_numbers(points[rows], scheme)
    total = np.stack([np.bincount(number, weights=points[rows, axis]) for axis in range(3)], 1)
    prior = np.bincount(number, weights=rates[rows])
    places = SavedPlaces(torch.from_numpy(total / np.linalg.norm(total, axis=1, keepdims=True)).float().to(device), torch.from_numpy(np.log(prior / prior.sum())).float().to(device))
    assert places.points.isfinite().all() and places.log_prior.isfinite().all()
    # The 160 km region of each place, for a guess in two stages.
    places.region = torch.from_numpy(np.unique(grid_cells(total / np.linalg.norm(total, axis=1, keepdims=True), 160), return_inverse=True)[1]).to(device)
    return places


def exact_points():
    table = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["latitude", "longitude"])
    return to_unit(*(torch.tensor(table[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"])).numpy()


class FinerData(full_data.FullData):
    """split "full": last night's draws, contributors and loss weights, unchanged. "dev": the same rules without the held-out photos."""

    def __init__(self, split, scheme, device="cuda"):
        path = {"full": PREPARED, "dev": DEV}[split]
        full_data.PREPARED = path  # the parent class loads this file
        super().__init__(device)
        saved = torch.load(path, weights_only=True)
        points = exact_points()
        if split == "dev":
            rates, self.groups = saved["rates"].numpy(), {name: rows for name, rows in saved["groups"].items()}
            self.nearest_km = saved["nearest_km"]
        else:
            # As in full_data.prepare: everyone but the monitored contributors.
            creator = saved["creator"].numpy()
            rows = np.flatnonzero(~((pd.util.hash_array(creator + 1_000_003) % full_data.MONITOR_SHARE == 0) & (creator != 0)))
            assert len(rows) == 4_878_691  # as printed when it was prepared: no sequence was split
            rates = np.zeros(len(points))
            rates[rows] = draw_rates(self.coarse_cells()[rows], TOTAL_DRAWS)
        rows = np.flatnonzero(rates)
        assert np.isin(self.draws.numpy(), rows).all()
        self.scheme, self.places, self.exact = scheme, make_places(points, rows, rates, scheme, device), points

    def coarse_cells(self):
        from polygon_regions import nearest_cell
        return nearest_cell(self.points, fibonacci_cells(5000, self.device)).cpu().numpy()


def spread_like(rows, cell, share, total, random):
    """About `total` of these rows, with each 320 km cell's part proportional to `share`, as far as the cell has enough."""
    shuffled = random.permutation(rows)
    rank = pd.Series(cell[shuffled]).groupby(cell[shuffled]).cumcount().to_numpy()
    available = np.bincount(cell[rows], minlength=len(share))
    low, high = 0.0, 1e9
    for _ in range(100):
        scale = (low + high) / 2
        low, high = (scale, high) if np.minimum(available, scale * share).sum() < total else (low, scale)
    quota = scale * share + random.random(len(share))  # rounds up or down at random
    return np.sort(shuffled[rank < np.floor(quota)[cell[shuffled]]])


def prepare_dev():
    start, random = time.time(), np.random.default_rng(1)
    saved = torch.load(PREPARED, weights_only=True)
    points, creator = exact_points(), saved["creator"].numpy()
    table = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["id", "sequence", "latitude", "longitude"])
    sequence_name = table["sequence"].astype(str)
    sequence = pd.factorize(sequence_name)[0]
    from polygon_regions import nearest_cell
    cell = nearest_cell(saved["points"].cuda(), fibonacci_cells(5000, "cuda")).cpu().numpy()

    left_out = (pd.util.hash_array(creator + 2_000_003) % PEOPLE_SHARE == 0) & (creator != 0)
    left_out |= (pd.util.hash_array(creator + 1_000_003) % full_data.MONITOR_SHARE == 0) & (creator != 0)  # those of the full run too
    left_out |= np.isin(sequence, sequence[left_out])
    held = ~left_out & (pd.util.hash_array(("finer" + sequence_name).to_numpy(object)) % SEQUENCE_SHARE == 0)
    rows = np.flatnonzero(~left_out & ~held)
    assert not set(sequence[held]) & set(sequence[rows])

    total = int(TOTAL_DRAWS * len(rows) / 4_878_691)
    rates = np.zeros(len(points))
    rates[rows] = draw_rates(cell[rows], total)
    draws = rows[draw_order(rates[rows], total, random)][: total // 4096 * 4096]
    print(f"{len(rows):,} training photos, {len(draws):,} draws; {held.sum():,} photos held out by sequence, {left_out.sum():,} by {len(np.unique(creator[left_out]))} contributors; {time.time() - start:.0f} s", flush=True)

    # Loss weights as in full_data.prepare, on the 160 km grid whatever places are tried, so that only the places change.
    crowd = pd.DataFrame({"person": creator[rows], "place": place_numbers(points[rows], "160"), "seen": np.minimum(rates[rows], 1)})
    crowding = np.ones(len(points), dtype="float32")
    crowding[rows] = crowd.groupby(["person", "place"])["seen"].transform("sum").clip(lower=1).to_numpy()

    candidates = np.flatnonzero(held | left_out)
    nearest = np.full(len(points), np.nan)
    nearest[candidates] = chord_to_km(cKDTree(points[rows]).query(points[candidates], workers=-1)[0])
    # One photo per 100 m cell (0.0009 degrees of latitude, and as much on the ground in longitude).
    latitude, longitude = (table[c].to_numpy(dtype="float64") for c in ["latitude", "longitude"])
    row_number = np.round(latitude / 0.0009)
    column_number = np.round(longitude * np.cos(np.radians(row_number * 0.0009)) / 0.0009)
    shuffled = random.permutation(candidates)
    first = ~pd.DataFrame({"a": row_number[shuffled], "b": column_number[shuffled]}).duplicated().to_numpy()
    one_each = np.zeros(len(points), bool)
    one_each[shuffled[first]] = True

    familiar = held & one_each & np.isin(creator, np.unique(creator[rows])) & (creator != 0)
    share = np.bincount(cell[draws], minlength=5000) / len(draws)
    near = np.flatnonzero(familiar)
    stranger = random.permutation(np.flatnonzero(left_out & one_each))
    rank = pd.Series(cell[stranger]).groupby(cell[stranger]).cumcount().to_numpy()
    groups = {"familiar >1 km": spread_like(np.flatnonzero(familiar & (nearest > 1)), cell, share, MAIN_PHOTOS, random),
              "familiar any distance": spread_like(near, cell, share, NEAR_PHOTOS, random),
              "left out": np.sort(stranger[rank < LEFT_OUT_PER_CELL])}
    for name, chosen in groups.items():
        spread = np.bincount(cell[chosen], minlength=5000) / len(chosen)
        print(f"{name}: {len(chosen):,} photos by {len(np.unique(creator[chosen])):,} contributors in {(spread > 0).sum()} cells; nearest training photo 10/50/90%: "
              f"{np.quantile(nearest[chosen], [.1, .5, .9]).round(2).tolist()} km, over 1 km {np.mean(nearest[chosen] > 1):.0%}, over 5 km {np.mean(nearest[chosen] > 5):.0%}; "
              f"share of draws not matched: {abs(spread - share).sum() / 2:.2f}", flush=True)
    torch.save(saved | {"crowding": torch.from_numpy(crowding), "draws": torch.from_numpy(draws), "rates": torch.from_numpy(rates), "nearest_km": torch.from_numpy(nearest),
                        "monitor_rows": torch.from_numpy(groups["left out"]), "groups": {name: torch.from_numpy(chosen) for name, chosen in groups.items()}}, DEV.with_suffix(".tmp"))
    DEV.with_suffix(".tmp").rename(DEV)
    print(f"saved, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    FINER_RUN.mkdir(exist_ok=True)
    assert not DEV.exists(), "already prepared; other jobs may depend on it"
    prepare_dev()
