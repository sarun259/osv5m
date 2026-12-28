"""Choose about 350,000 more train photos for the token cache: the next ones in prepare_data.py's per-cell order.

The existing 392,112 are those ranked below 600 in their 320 km cell. These are ranked 600 <= rank < M. Writes extra_photos.pt and
extra_photos.parquet; extra photo i is cache row 433,098 + i.
"""

import time

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, OUTPUT  # also makes the older scripts importable
from polygon_regions import fibonacci_cells, nearest_cell
from sae import choose_evaluation_rows, load_data
from synthetic import to_unit

WANTED, EXISTING_PER_CELL = 350_000, 600
ENCODINGS = GEOSAE.parent / "osv5m-encodings"


def main():
    start = time.time()
    assert torch.get_float32_matmul_precision() == "highest"
    features, metadata, is_held_out = load_data(ENCODINGS)
    points = to_unit(torch.from_numpy(metadata["latitude"].to_numpy()), torch.from_numpy(metadata["longitude"].to_numpy())).float()
    cell = nearest_cell(points, fibonacci_cells(5000, "cpu"))
    print(f"assigned cells, {time.time() - start:.0f} s", flush=True)

    # Exactly prepare_data.py's order: same seed, same input.
    shuffled = np.random.default_rng(0).permutation(np.flatnonzero(~is_held_out))
    rank = pd.Series(cell.numpy()[shuffled]).groupby(cell.numpy()[shuffled]).cumcount().to_numpy()
    existing = np.sort(shuffled[rank < EXISTING_PER_CELL])
    train_metadata = pd.read_parquet(GEOSAE / "data" / "train_metadata.parquet", columns=["id", "train_row"])
    assert (existing == train_metadata["train_row"].to_numpy()).all()
    # photos_below[m] = photos ranked below m. Pick the M that brings the number of extra photos closest to WANTED.
    photos_below = np.concatenate([[0], np.bincount(rank).cumsum()])
    limit = int(np.abs(photos_below - photos_below[EXISTING_PER_CELL] - WANTED).argmin())
    chosen = np.sort(shuffled[(rank >= EXISTING_PER_CELL) & (rank < limit)])

    evaluation = choose_evaluation_rows(metadata, is_held_out)
    evaluation_metadata = pd.read_parquet(GEOSAE / "data" / "evaluation_metadata.parquet", columns=["train_row", "sequence"])
    assert (evaluation == evaluation_metadata["train_row"].to_numpy()).all() and len(evaluation) == 139_303
    assert not metadata["sequence"].iloc[chosen].isin(set(evaluation_metadata["sequence"])).any(), "held-out sequence"
    assert not np.isin(chosen, existing).any()
    print(f"M = {limit}: {len(chosen):,} extra photos in {len(np.unique(cell.numpy()[chosen]))} cells; reproduced the existing "
          f"{len(existing):,} exactly, {time.time() - start:.0f} s", flush=True)

    table = metadata.iloc[chosen][["id", "latitude", "longitude", "unique_country", "sequence"]].reset_index(drop=True)
    creators = pd.read_csv(GEOSAE / "external/osv5m_train_csv/train.csv", usecols=["id", "creator_id"], dtype=str)
    creator_of = creators.drop_duplicates("id").set_index("id")["creator_id"]
    assert len(creator_of) == len(creators), "repeated ids in train.csv"
    table["creator_id"] = creator_of.reindex(table["id"].astype(str)).to_numpy()
    print(f"photos without a creator_id: {table['creator_id'].isna().sum()}, {time.time() - start:.0f} s", flush=True)

    encodings = np.empty((len(chosen), features.shape[1]), dtype="float16")
    for first in range(0, len(chosen), 20_000):
        encodings[first: first + 20_000] = features[chosen[first: first + 20_000]]
        if first % 100_000 == 0:
            print(f"read {first:,} encodings, {time.time() - start:.0f} s", flush=True)
    torch.save({"encodings": torch.from_numpy(encodings), "points": points[chosen], "cell320": cell[chosen], "train_cell320": cell[existing],
                "M": limit, "first_cache_row": 433_098}, OUTPUT / "extra_photos.pt")
    table.to_parquet(OUTPUT / "extra_photos.parquet")
    print(table.head(3).to_string(), f"\n{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
