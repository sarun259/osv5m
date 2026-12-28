"""Data, candidate places and location scores shared by every experiment in this folder. Import it first.

The older GeoSAE code is uncommitted in the main checkout, so it is imported from there by absolute path.
Splits: "train" (392,112 photos), and the 40,986 balanced held-out photos, of which 8,000 random ones are "tuning"
(for choosing settings) and the rest are "test" (location scores that get reported).

93% of those photos are by people with training photos within 25 km, so they mostly test recognition of a person's roads or
camera. Data(people_seed=s) removes a random fifth of all contributors from training. Their held-out photos are the honest
test of geography: see Evaluator.location, "unfamiliar".
"""

import sys
from pathlib import Path

MAIN_SCRIPTS = Path("/home/sarun/osv5m/scripts")
for folder in ["sae", "geosae", "geosae_location"]:
    sys.path.insert(0, str(MAIN_SCRIPTS / folder))
GEOSAE = Path("/home/sarun/orcd/scratch/osv5m-geosae")
OUTPUT = GEOSAE / "joint"

import numpy as np
import pandas as pd
import torch

from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell
from real import EVALUATION_PER_CELL, balanced_rows, load_split

NUM_PLACES = 20_000  # about 160 km apart
NUM_TUNING = 8_000


class Data:
    """encodings/points/country for train and for the balanced held-out photos; `tuning` and `test` index the latter."""

    def __init__(self, device="cuda", people_seed=None, extra=False):
        """extra: also draw training photos from the ~350,000 in extra_photos.pt (see epoch_rows)."""
        folder = GEOSAE / "data"
        self.device = torch.device(device)
        self.train, self.train_points, _, self.label_names, self.train_metadata = load_split(folder, "train", self.device)
        encodings, points, labels, _, metadata = load_split(folder, "evaluation", self.device)
        keep = balanced_rows(points, EVALUATION_PER_CELL)
        self.held_rows = keep  # rows of evaluation_encodings.npy
        self.held, self.held_points, self.held_labels = encodings[keep], points[keep], labels[keep]
        self.held_metadata = metadata.iloc[keep.cpu().numpy()].reset_index(drop=True)
        names = pd.concat([self.train_metadata["unique_country"], self.held_metadata["unique_country"]]).fillna("?")
        codes = torch.from_numpy(pd.factorize(names)[0].astype("int64")).to(self.device)
        self.train_country, self.held_country = codes[: len(self.train)], codes[len(self.train):]
        shuffled = torch.randperm(len(keep), generator=torch.Generator().manual_seed(0)).to(self.device)
        self.tuning, self.test = shuffled[:NUM_TUNING].sort().values, shuffled[NUM_TUNING:].sort().values
        creators = [pd.read_parquet(folder / f"{name}_extra.parquet")["creator_id"].fillna(0).to_numpy() for name in ["train", "evaluation"]]
        self.train_creator, self.held_creator = creators[0], creators[1][keep.cpu().numpy()]
        self.token_rows = torch.arange(len(self.train))  # rows of the activation cache
        self.held_token_rows = torch.arange(len(self.train), len(self.train) + len(self.held))
        # The pool holds every photo that training may draw. It starts with the training photos themselves.
        self.pool, self.pool_points, self.pool_country = self.train, self.train_points, self.train_country
        pool_creator, cell = self.train_creator, nearest_cell(self.train_points, fibonacci_cells(5000, self.device))
        if extra:
            more, table = torch.load(OUTPUT / "extra_photos.pt", weights_only=True), pd.read_parquet(OUTPUT / "extra_photos.parquet")
            assert (more["train_cell320"].to(self.device) == cell).float().mean() > 0.9999
            code = dict(zip(names, codes.tolist()))
            self.pool = torch.cat([self.pool, more["encodings"].to(self.device)])
            self.pool_points = torch.cat([self.pool_points, more["points"].to(self.device)])
            # A country missing from the balanced photos gets the code of "?".
            self.pool_country = torch.cat([self.pool_country, torch.tensor([code.get(c, code.get("?", 0)) for c in table["unique_country"].fillna("?")], device=self.device)])
            self.token_rows = torch.cat([self.token_rows, torch.arange(len(table)) + len(self.train) + len(self.held)])
            pool_creator, cell = np.concatenate([pool_creator, table["creator_id"].astype("float64").fillna(0).to_numpy()]), torch.cat([cell, more["cell320"].to(self.device)])
        if people_seed is not None:
            # By a hash of the id, so that the same people are left out whatever other photos are loaded.
            keep_pool = torch.from_numpy(pd.util.hash_array(pool_creator.astype("int64") + people_seed) % 5 != 0).to(self.device)
            keep_train = keep_pool[: len(self.train)]
            self.pool, self.pool_points, self.pool_country, cell = (t[keep_pool] for t in [self.pool, self.pool_points, self.pool_country, cell])
            self.train, self.train_points, self.train_country = (t[keep_train] for t in [self.train, self.train_points, self.train_country])
            self.token_rows, self.train_creator = self.token_rows[keep_pool.cpu()], self.train_creator[keep_train.cpu().numpy()]
            self.train_metadata = self.train_metadata[keep_train.cpu().numpy()].reset_index(drop=True)
            pool_creator = pool_creator[keep_pool.cpu().numpy()]
        self.pool_cell, self.pool_creator = cell, pool_creator
        self.cell_quota = cell[: len(self.train)].bincount(minlength=5000)
        self.places = Places(self.train_points, self.train_country)

    def crowding(self):
        """For every pool photo: how many pool photos the same person has in the same place (160 km)."""
        place = nearest_place(self.pool_points, self.places).cpu().numpy()
        pairs = pd.DataFrame({"person": self.pool_creator, "place": place})
        return torch.tensor(pairs.groupby(["person", "place"])["place"].transform("size").to_numpy(), device=self.device, dtype=torch.float32)

    def epoch_rows(self):
        """Pool rows for one epoch, in random order: as many from each 320 km cell as the training set has.

        So extra photos change which photos are seen, but not how many come from where. Without extras this is a shuffle.
        """
        key = torch.rand(len(self.pool), device=self.device, dtype=torch.float64)
        order = (self.pool_cell + key).argsort()  # sorted by cell, random inside each
        cell = self.pool_cell[order]
        first = torch.searchsorted(cell, cell)  # where each photo's cell begins
        chosen = order[torch.arange(len(order), device=self.device) - first < self.cell_quota[cell]]
        return chosen[torch.randperm(len(chosen), device=self.device)]


class Places:
    """Candidate answers: cells of a 160 km grid that contain training photos. A guess is the mean location of its photos."""

    def __init__(self, train_points, train_country):
        grid = fibonacci_cells(NUM_PLACES, train_points.device)
        occupied, self.train_place, photos = nearest_cell(train_points, grid, 8192).unique(return_inverse=True, return_counts=True)
        total = torch.zeros(len(occupied), 3, device=train_points.device).index_add_(0, self.train_place, train_points)
        self.points = torch.nn.functional.normalize(total, dim=1)
        self.log_prior = (photos / photos.sum()).log()
        votes = torch.zeros(len(occupied), int(train_country.max()) + 1, device=train_points.device)
        self.country = votes.index_put_((self.train_place, train_country), torch.ones(len(train_points), device=train_points.device), accumulate=True).argmax(1)

    def __len__(self):
        return len(self.points)


def distance_km(first, second):
    return EARTH_RADIUS_KM * (first * second).sum(1).clamp(-1, 1).arccos()


@torch.no_grad()
def location_scores(score_batch, rows, data, batch_size=2048, return_errors=False):
    """score_batch(held-out row numbers) -> (photos, places) log posterior up to a constant. The best place is the guess."""
    best, true_loss = [], []
    own = nearest_place(data.held_points[rows], data.places)
    for batch, target in zip(rows.split(batch_size), own.split(batch_size)):
        scores = score_batch(batch).float()
        best.append(scores.argmax(1))
        true_loss.append(torch.nn.functional.cross_entropy(scores, target, reduction="none"))
    best = torch.cat(best)
    error = distance_km(data.places.points[best], data.held_points[rows])
    data.right_country = data.places.country[best] == data.held_country[rows]
    result = {"median km": error.median().item(), "GeoScore": (5000 * (-error / 1492.7).exp()).mean().item(),
              "country": (data.places.country[best] == data.held_country[rows]).float().mean().item(),
              # Calibration matters for a posterior: mean -log P(true place), in nats.
              "nats": torch.cat(true_loss).mean().item(), **{f"<{km} km": (error < km).float().mean().item() for km in [100, 250, 750, 2500]}}
    return (result, error) if return_errors else result


def nearest_place(points, places):
    return nearest_cell(points, places.points)
