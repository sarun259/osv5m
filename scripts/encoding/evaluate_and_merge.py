"""Score the published model on the encoded train images, and optionally merge the shards.

With --merge, writes the two files to train heads from (row i of one matches row i of the other):
    <output_dir>/train_features.npy    float16, (images, 1024); open with np.load(..., mmap_mode="r")
    <output_dir>/train_metadata.parquet
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import reverse_geocoder
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from metrics.utils import haversine


def add_scores(table):
    predicted = table[["predicted_latitude", "predicted_longitude"]].to_numpy(np.float64)
    actual = table[["latitude", "longitude"]].to_numpy(np.float64)
    distance = haversine(torch.from_numpy(np.radians(predicted)), torch.from_numpy(np.radians(actual)))
    table["distance_km"] = distance.numpy()
    # Same GeoGuessr formula as metrics/distance_based.py.
    table["geoscore"] = 5000 * np.exp(-table["distance_km"] / 1492.7)
    table["correct_cell"] = table["predicted_quadtree_10_1000"] == table["quadtree_10_1000"]

    # mode=1 is single-process; the default starts a process pool.
    places = reverse_geocoder.search(list(map(tuple, predicted)), mode=1)
    table["correct_country"] = np.array([place["cc"] for place in places]) == table["unique_country"]
    for radius in [1, 25, 200, 750, 2500]:
        table[f"within_{radius}_km"] = table["distance_km"] < radius


def print_scores(table):
    # Train images cluster in a few well-photographed areas. The second column uses the repo's
    # weighting, 1 / density^0.75 over a 100x100 lat/lon grid, so those areas count for less.
    images_in_bin = table.groupby(["lon_bin", "lat_bin"])["id"].transform("size")
    density_weights = images_in_bin**-0.75
    score_columns = ["geoscore", "distance_km", "correct_country", "correct_cell"]
    score_columns += [column for column in table.columns if column.startswith("within_")]
    scores = pd.DataFrame(
        {
            "all images equal": table[score_columns].mean(),
            "density weighted": [np.average(table[column], weights=density_weights) for column in score_columns],
        }
    )
    print(f"\nPublished model on {len(table):,} TRAIN images (it may have trained on these)")
    print(scores.round(3).to_string())


def merge_features(output_dir, parquet_paths, num_images):
    # Writing through a memory map keeps only one shard in memory instead of all ~10 GB.
    merged = np.lib.format.open_memmap(
        output_dir / "train_features.npy", mode="w+", dtype=np.float16, shape=(num_images, 1024)
    )
    start = 0
    for shard_number, parquet_path in enumerate(parquet_paths, 1):
        features = np.load(parquet_path.with_name(f"{parquet_path.stem}_features.npy"))
        merged[start : start + len(features)] = features
        start += len(features)
        if shard_number % 50 == 0:
            print(f"Merged {shard_number}/{len(parquet_paths)} shards", flush=True)
    assert start == num_images, f"{start} feature rows but {num_images} metadata rows"
    merged.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True, help="same as for encode_train.py")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    parquet_paths = sorted((args.output_dir / "shards").glob("*.parquet"))
    tables = []
    for shard_number, parquet_path in enumerate(parquet_paths, 1):
        table = pd.read_parquet(parquet_path)
        add_scores(table)
        tables.append(table)
        if shard_number % 50 == 0:
            print(f"Scored {shard_number}/{len(parquet_paths)} shards", flush=True)
    table = pd.concat(tables, ignore_index=True)
    assert table["id"].is_unique
    print_scores(table)

    if args.merge:
        merge_features(args.output_dir, parquet_paths, len(table))
        table.to_parquet(args.output_dir / "train_metadata.parquet")
        print(f"Wrote {len(table):,} rows to {args.output_dir}")


if __name__ == "__main__":
    main()
