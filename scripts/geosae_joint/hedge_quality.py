"""Measure image quality (blur, darkness, contrast, detail) of held-out photos by new people. Writes hedge_quality.parquet: numbers only.

    JOB=<id> CPUS=12 bash run.sh hedge_quality hedge_quality.py

All of seed 10's new people (7,521 photos), a random 7,000 photos of new people in seeds 20-22, and the website's 300: about 1 GB, one bounded read each.
"""

import io
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import laplace, sobel

from build_site import SITE  # after common, which it imports first
from common import OUTPUT, Data
from hedge import photo_groups
from index_shards import INDEX, SHARDS

TEST_SAMPLE = 7000


def measure(task):
    """Quality numbers at a common width of 512 pixels, so that they do not depend on the resolution."""
    row, shard, offset, size = task
    with open(SHARDS / f"{shard}.tar", "rb") as file:
        content = os.pread(file.fileno(), size, offset)
    try:  # an unreadable photo is reported as missing
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except OSError:
        return {"row": row}
    width, height = image.size
    color = np.asarray(image.resize((512, max(1, round(512 * height / width))), Image.LANCZOS), dtype=np.float32)
    gray = color @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    shares = np.bincount(gray.clip(0, 255).astype(int).ravel(), minlength=256) / gray.size
    edges = np.hypot(sobel(gray, 0), sobel(gray, 1))
    return {"row": row, "pixels": width * height, "log bytes per pixel": np.log(size / (width * height)), "log sharpness": np.log(laplace(gray).var() + 1e-3), "brightness": gray.mean(), "contrast": gray.std(),
            "dark share": (gray < 30).mean(), "white share": (gray > 245).mean(), "tone entropy": -(shares[shares > 0] * np.log(shares[shares > 0])).sum(), "edge share": (edges > 60).mean(), "colorfulness": color.std(2).mean()}


def main():
    begin, chosen, tests = time.time(), set(), set()
    for seed in [10, 20, 21, 22]:
        data = Data(people_seed=seed)
        rows = (photo_groups(data, seed, exclude_seed=None if seed == 10 else 10) == "new").nonzero()[0].tolist()
        (chosen if seed == 10 else tests).update(rows)
    chosen |= set(np.random.default_rng(0).choice(sorted(tests), TEST_SAMPLE, replace=False).tolist())
    page = SITE.read_text()
    site = json.JSONDecoder().raw_decode(page[page.index('id="data">') + len('id="data">'):])[0]
    row_of = {str(photo): row for row, photo in enumerate(data.held_metadata["id"])}
    chosen = sorted(chosen | {row_of[photo["id"]] for photo in site["photos"]})
    del data
    torch.cuda.empty_cache()
    ids = {str(photo): row for photo, row in row_of.items() if row in set(chosen)}
    index = pd.read_parquet(INDEX, filters=[("id", "in", list(ids))])
    tasks = sorted((ids[i], s, int(o), int(n)) for i, s, o, n in zip(index["id"], index["shard"], index["offset"], index["size"]))
    print(f"{len(chosen):,} photos wanted, {len(tasks):,} in the index, {sum(t[3] for t in tasks) / 1e9:.2f} GB, {time.time() - begin:.0f} s", flush=True)
    results = []
    with Pool(12) as pool:
        for result in pool.imap_unordered(measure, sorted(tasks, key=lambda t: (t[1], t[2])), chunksize=16):
            results.append(result)
            if len(results) % 2000 == 0:
                print(f"{len(results):,} done, {time.time() - begin:.0f} s", flush=True)
    table = pd.DataFrame(results).set_index("row").sort_index()
    table.to_parquet(OUTPUT / "hedge_quality.parquet")
    print(f"{table.isna().any(axis=1).sum()} unreadable\n{table.describe().round(3).to_string()}")


if __name__ == "__main__":
    main()
