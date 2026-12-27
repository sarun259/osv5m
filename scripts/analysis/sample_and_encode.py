"""Encode a small worldwide sample of OSV-5M train images on a laptop.

Downloads a few random images from every train shard (about 0.25 GB in total, not 329 GB), then encodes
them with the same model code as scripts/encoding/encode_train.py. Writes to <output_dir>:
    images/sample.tar    the sampled images and their metadata
    features.npy         float32, (images, 1024)
    metadata.parquet     one row per image, same order, with the model's predicted location
"""

import argparse
import io
import os
import random
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "encoding"))

from encode_train import ShardImages, load_published_model

SHARD_URL = "https://huggingface.co/datasets/osv5m/osv5m-wds/resolve/main/train/{:04d}.tar"
NUM_SHARDS = 490
CHUNK_BYTES = 256 * 1024  # an image and its metadata take about 70 KB
TAR_BLOCK = 512


def read_first_complete_image(chunk):
    """Return {file name: bytes} for the first image in a chunk cut from the middle of a tar, or None."""
    # Tar files are sequences of 512-byte blocks, and every file starts with a header block that has
    # "ustar" at byte 257. Each file here is preceded by an extra "PaxHeader" entry, and each image is
    # stored as .dinov2*.npy, .jpg, .json, .street_clip.npy. So a tar read is valid from any PaxHeader.
    for start in range(0, len(chunk) - TAR_BLOCK, TAR_BLOCK):
        if chunk[start + 257 : start + 262] == b"ustar" and b"PaxHeader" in chunk[start : start + 100]:
            break
    else:
        return None

    files = {}
    position = start
    while position + TAR_BLOCK <= len(chunk):
        header = tarfile.TarInfo.frombuf(chunk[position : position + TAR_BLOCK], "utf-8", "strict")
        data_start = position + TAR_BLOCK
        data_end = data_start + header.size
        if data_end > len(chunk):
            return None
        if header.name.endswith(".jpg"):
            files = {header.name: chunk[data_start:data_end]}
        # Keep the metadata only if we already hold the .jpg it belongs to. Otherwise the chunk began
        # between the two, and we continue to the next image.
        elif header.name.endswith(".json") and header.name.replace(".json", ".jpg") in files:
            files[header.name] = chunk[data_start:data_end]
            return files
        # File contents are padded with zeros up to a whole number of blocks.
        position = data_start + -(-header.size // TAR_BLOCK) * TAR_BLOCK
    return None


def sample_shard(shard_index, images_per_shard):
    rng = random.Random(shard_index)
    # Hugging Face redirects to a signed storage URL. Resolving it once per shard avoids its rate limit.
    redirect = requests.head(SHARD_URL.format(shard_index), timeout=60)
    redirect.raise_for_status()
    storage_url, shard_bytes = redirect.headers["Location"], int(redirect.headers["X-Linked-Size"])

    # Split the shard into equal slices and read at one random offset in each, so that the sample is
    # spread over the whole shard (shards are sorted by location).
    slice_bytes = (shard_bytes - CHUNK_BYTES) // images_per_shard
    images = []
    with requests.Session() as session:
        for slice_index in range(images_per_shard):
            offset = slice_index * slice_bytes + rng.randrange(slice_bytes)
            offset -= offset % TAR_BLOCK
            byte_range = {"Range": f"bytes={offset}-{offset + CHUNK_BYTES - 1}"}
            response = session.get(storage_url, headers=byte_range, timeout=60)
            response.raise_for_status()
            assert response.status_code == 206, "server ignored the byte range"
            images.append(read_first_complete_image(response.content))
    return images


def download_sample(tar_path, images_per_shard):
    print(f"Downloading {images_per_shard} images from each of {NUM_SHARDS} shards", flush=True)
    files, incomplete, start_time = {}, 0, time.time()
    with ThreadPoolExecutor(16) as pool:
        shards = [pool.submit(sample_shard, index, images_per_shard) for index in range(NUM_SHARDS)]
        for shards_done, shard in enumerate(as_completed(shards), 1):
            for image_files in shard.result():
                incomplete += image_files is None
                files.update(image_files or {})
            if shards_done % 50 == 0 or shards_done == NUM_SHARDS:
                print(f"{shards_done}/{NUM_SHARDS} shards, {time.time() - start_time:.0f} s", flush=True)
    print(f"{len(files) // 2} images; {incomplete} reads held no complete image", flush=True)

    # Threads finish in any order, so sort to make reruns identical.
    temporary_path = tar_path.with_suffix(".tmp")
    with tarfile.open(temporary_path, "w") as sample:
        for name in sorted(files):
            header = tarfile.TarInfo(name)
            header.size = len(files[name])
            sample.addfile(header, io.BytesIO(files[name]))
    temporary_path.rename(tar_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "outputs" / "encoding_cuts")
    parser.add_argument("--images_per_shard", type=int, default=2)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    os.chdir(REPO_ROOT)  # the model config uses paths relative to the repo root

    tar_path = output_dir / "images" / "sample.tar"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    if not tar_path.exists():
        download_sample(tar_path, args.images_per_shard)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading model on {device}", flush=True)
    # Only the encoder uses the GPU: the head needs float64, which Apple GPUs don't support.
    model = load_published_model(torch.device("cpu"))
    model.backbone.to(device)
    batches, images_done, start_time = [], 0, time.time()
    for _, images, rows, _ in ShardImages([tar_path], model.transform, batch_size=64):
        # Same steps as encode_batch in encode_train.py, including rounding features to float16.
        with torch.inference_mode():
            features = model.backbone({"img": images.to(device)})[:, 0].cpu().to(torch.float16)
            assert torch.isfinite(features).all(), "feature overflowed float16"
            prediction = model.head(model.mid(features.float().unsqueeze(1)), None)
        batches.append((features.numpy(), torch.rad2deg(prediction["gps"]).numpy(), rows))
        images_done += len(rows)
        if len(batches) % 4 == 0:
            print(f"{images_done:,} encoded, {images_done / (time.time() - start_time):.0f} images/s", flush=True)

    features, predicted_degrees, rows = zip(*batches)
    metadata = pd.DataFrame([row for batch_rows in rows for row in batch_rows])
    metadata[["predicted_latitude", "predicted_longitude"]] = np.concatenate(predicted_degrees)
    np.save(output_dir / "features.npy", np.concatenate(features).astype(np.float32))
    metadata.to_parquet(output_dir / "metadata.parquet")
    print(f"Saved {len(metadata):,} encodings to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
