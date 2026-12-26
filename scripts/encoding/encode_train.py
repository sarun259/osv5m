"""Encode the OSV-5M train images with the published model and save its predictions.

Reads the WebDataset shards of osv5m/osv5m-wds (train/0000.tar ... 0489.tar). For each shard it writes
    <output_dir>/shards/0000_features.npy   float16, (images, 1024): the CLS token the head reads
    <output_dir>/shards/0000.parquet        one row per image, same order: metadata + model predictions
Finished shards are skipped, so an interrupted job can simply be resubmitted.
"""

import argparse
import io
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

# The repo is not an installable package, and the model config refers to utils/quadtree_10_1000.csv
# relative to the repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from models.huggingface import Geolocalizer

METADATA_COLUMNS = [
    "id",
    "latitude",
    "longitude",
    "sequence",
    "lon_bin",
    "lat_bin",
    "unique_country",
    "unique_region",
    "unique_sub-region",
    "unique_city",
    "quadtree_10_1000",
]


class ShardImages(IterableDataset):
    """Yields (shard name, image batch, metadata rows, is last batch of shard)."""

    def __init__(self, shard_paths, transform, batch_size):
        self.shard_paths = shard_paths
        self.transform = transform
        self.batch_size = batch_size

    def __iter__(self):
        # Each worker reads whole shards front to back. This keeps disk reads sequential, and means
        # one shard's batches all come from one worker, in order.
        worker = get_worker_info()
        worker_id, num_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        for shard_path in self.shard_paths[worker_id::num_workers]:
            yield from self.read_shard(shard_path)

    def read_shard(self, shard_path):
        images, rows = {}, {}
        with tarfile.open(shard_path) as shard:
            for member in shard:
                image_id, extension = member.name.split(".", 1)
                if extension == "jpg":
                    image = Image.open(io.BytesIO(shard.extractfile(member).read()))
                    images[image_id] = self.transform(image.convert("RGB"))
                elif extension == "json":
                    metadata = json.load(shard.extractfile(member))
                    rows[image_id] = {key: metadata[key] for key in METADATA_COLUMNS}

                # An image's files are adjacent in the tar, but in no guaranteed order. Emitting only
                # when both dicts are full and hold the same ids keeps images and rows aligned.
                # Using > rather than >= holds one image back, so the final batch is never empty.
                if len(images) > self.batch_size and images.keys() == rows.keys():
                    batch_ids = list(images)[: self.batch_size]
                    yield (
                        shard_path.stem,
                        torch.stack([images.pop(i) for i in batch_ids]),
                        [rows.pop(i) for i in batch_ids],
                        False,
                    )
        assert images.keys() == rows.keys(), f"{shard_path}: image without metadata"
        yield (
            shard_path.stem,
            torch.stack(list(images.values())),
            [rows[i] for i in images],
            True,
        )


def load_published_model(device):
    model = Geolocalizer.from_pretrained("osv5m/baseline")

    # from_pretrained ignores missing or unexpected weights by default, which would silently leave
    # layers untrained. Loading again with strict=True raises an error instead.
    weights_path = hf_hub_download("osv5m/baseline", "pytorch_model.bin")
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    # The checkpoint also stores the quadtree cells, which this code reads from the CSV instead.
    # They must agree, or class i would mean a different place than it did in training.
    for name in ["cell_center", "cell_size_up", "cell_size_down"]:
        assert torch.allclose(weights.pop(f"head.{name}"), getattr(model.head, name)), name
        del weights[f"model.head.{name}"]  # model.head and head are the same module
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def encode_batch(model, images, device):
    images = images.to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        tokens = model.backbone({"img": images})
    features = tokens[:, 0].to(torch.float16)
    assert torch.isfinite(features).all(), "feature overflowed float16"

    # Predict from the rounded features we save, so the evaluation also validates the saved file.
    # The MLP takes token 0 of a (batch, tokens, dim) tensor, hence the extra dimension.
    prediction = model.head(model.mid(features.float().unsqueeze(1)), None)
    return (
        features.cpu().numpy(),
        torch.rad2deg(prediction["gps"]).cpu().numpy(),
        prediction["label"].argmax(dim=-1).cpu().numpy(),
    )


def save_shard(output_dir, shard_name, batches):
    features, rows, predicted_degrees, predicted_cells = zip(*batches)
    table = pd.DataFrame([row for batch_rows in rows for row in batch_rows])
    table[["predicted_latitude", "predicted_longitude"]] = np.concatenate(predicted_degrees)
    table["predicted_quadtree_10_1000"] = np.concatenate(predicted_cells)

    np.save(output_dir / f"{shard_name}_features.npy", np.concatenate(features))
    # The parquet file marks a shard as finished, so it is written last and renamed into place:
    # a job killed mid-write never leaves a shard that looks complete.
    temporary_path = output_dir / f"{shard_name}.parquet.tmp"
    table.to_parquet(temporary_path)
    temporary_path.rename(output_dir / f"{shard_name}.parquet")
    return len(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard_dir", type=Path, required=True, help="folder with the train .tar files")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_shards", type=int, help="only process the first N shards of the shuffled order")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    shard_dir, output_dir = args.shard_dir.resolve(), args.output_dir.resolve() / "shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_ROOT)

    # Shards are sorted by location. A fixed shuffle makes the first N a sample of the whole world.
    shard_paths = sorted(shard_dir.glob("*.tar"))
    assert shard_paths, f"no .tar files in {shard_dir}"
    random.Random(0).shuffle(shard_paths)
    shard_paths = shard_paths[: args.max_shards]
    remaining = [path for path in shard_paths if not (output_dir / f"{path.stem}.parquet").exists()]
    print(f"{len(remaining)} of {len(shard_paths)} shards left to encode", flush=True)
    if not remaining:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}", flush=True)
    model = load_published_model(device)
    loader = DataLoader(
        ShardImages(remaining, model.transform, args.batch_size),
        batch_size=None,  # the dataset already yields batches
        num_workers=min(args.num_workers, len(remaining)),
        pin_memory=device.type == "cuda",
    )

    start_time = last_print = time.time()
    images_done = shards_done = 0
    unfinished = {}  # shard name -> batches so far; holds about one shard per worker (~20 MB each)
    for shard_name, images, rows, is_last in loader:
        features, predicted_degrees, predicted_cells = encode_batch(model, images, device)
        unfinished.setdefault(shard_name, []).append((features, rows, predicted_degrees, predicted_cells))
        images_done += len(rows)
        if is_last:
            save_shard(output_dir, shard_name, unfinished.pop(shard_name))
            shards_done += 1
        if time.time() - last_print > 30 or shards_done == len(remaining):
            last_print = time.time()
            images_per_second = images_done / (last_print - start_time)
            # Shards hold 10,000 images each, except the last.
            hours_left = max(0, len(remaining) * 10_000 - images_done) / images_per_second / 3600
            print(
                f"{shards_done}/{len(remaining)} shards saved, {images_done:,} images, "
                f"{images_per_second:,.0f} images/s, at most {hours_left:.1f} h left",
                flush=True,
            )


if __name__ == "__main__":
    main()
