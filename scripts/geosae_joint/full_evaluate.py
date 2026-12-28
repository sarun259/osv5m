"""The full run's evaluation. FULL_RUN_PLAN.md fixes what is computed; nothing here is chosen by looking at test results.

    python full_evaluate.py score --photos test --models maps published  each model scores the photos once
    python full_evaluate.py report --photos test                                                    tables from the saved guesses

--photos monitor uses photos of the train split by left-out contributors, to test this script.
Guesses go to full_run/<out>/<model>.parquet. A model whose file exists is never scored again.
"""

import argparse
import os
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from full_data import ENCODINGS, FULL_RUN, TRAIN_CSV, FullData  # first: makes the older folders importable
from full_model import Scorer, rebuild_model
from full_photos import FrozenBlocks, photo_parts
from full_report import write_report
from full_split import NUM_TEST, RESERVED_IDS, SCORED_IDS, TEST_CSV, is_reserved
from hedge import GEOSCORE_KM, hedged, kernel, kilometers_between
from joint import JointConfig
from tokens import LastBlocks

MAIN_CHECKOUT = Path("/home/sarun/osv5m")  # the published model's code and cell table
# From osv5m/osv5m. The tars in osv5m/osv5m-wds, where train came from, hold 1,115 test photos twice and lack 2,094.
# Where both have a photo, the bytes were the same in all 340 compared.
TEST_ZIPS = ENCODINGS.parent / "osv5m-wds/test_zips"
LABELS = ["latitude", "longitude", "sequence", "creator_id", "unique_country", "unique_region", "unique_sub-region", "unique_city"]


def read_labels(path, ids):
    wanted = set(ids)
    # In pieces, so that the labels of other photos are dropped right away. keep_default_na=False: otherwise Namibia, "NA", would be missing.
    pieces = pd.read_csv(path, usecols=["id", *LABELS], dtype=str, keep_default_na=False, chunksize=200_000)
    table = pd.concat([piece[piece["id"].isin(wanted)] for piece in pieces]).set_index("id")
    assert table.index.is_unique
    table = table.loc[ids].reset_index()
    return table.assign(latitude=table["latitude"].astype(float), longitude=table["longitude"].astype(float),
                        creator_id=pd.to_numeric(table["creator_id"], errors="coerce").fillna(0).astype("int64"))


def monitor_photos(data, limit):
    rows = data.monitor_rows[:limit] if limit else data.monitor_rows
    ids = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["id"])["id"].astype(str).to_numpy()[rows.numpy()]
    return rows, data.photo_index, read_labels(TRAIN_CSV, ids)


def index_zip(path):
    """Where each photo's JPEG sits in a zip that stores its files uncompressed."""
    rows = []
    with zipfile.ZipFile(path) as archive, open(path, "rb") as file:
        for entry in archive.infolist():
            if entry.filename.endswith(".jpg"):
                assert entry.compress_type == zipfile.ZIP_STORED
                # A file's contents follow a 30-byte header, whose last four bytes give the lengths of the name and the extra field after it.
                file.seek(entry.header_offset + 26)
                name_length, extra_length = struct.unpack("<HH", file.read(4))
                rows.append((Path(entry.filename).stem, path.stem, entry.header_offset + 30 + name_length + extra_length, entry.file_size))
    return pd.DataFrame(rows, columns=["id", "shard", "offset", "size"])


def test_photos():
    """The half of the test photos that full_split.py chose for scoring. The other half is never decoded, and its labels are dropped unread."""
    scored, reserved = (pd.read_parquet(path) for path in [SCORED_IDS, RESERVED_IDS])
    assert all((table["sequence"].map(is_reserved) == half).all() for table, half in [(scored, False), (reserved, True)]), "the halves were changed"
    assert len(scored) + len(reserved) == NUM_TEST
    names = sorted(path.name for path in TEST_ZIPS.glob("*.zip"))
    index = pd.concat([index_zip(TEST_ZIPS / name) for name in names], ignore_index=True)  # reads only file names and positions
    assert index["id"].is_unique and set(index["id"]) == set(scored["id"]) | set(reserved["id"]), "the zips and test.csv hold different photos"
    index = index[index["id"].isin(set(scored["id"]))].sort_values(["shard", "offset"]).reset_index(drop=True)
    labels = read_labels(TEST_CSV, index["id"].to_numpy())
    train = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["id", "sequence"]).astype(str)
    assert not labels["id"].isin(set(train["id"])).any() and not labels["sequence"].isin(set(train["sequence"])).any(), "test photos that were trained on"
    check_not_reserved(labels)
    print(f"{len(labels):,} test photos to score, {len(reserved):,} reserved; no id or sequence is in train", flush=True)
    shards = [name.removesuffix(".zip") for name in names]
    photo_index = {"suffix": ".zip", "shards": shards, "shard": index["shard"].map({name: i for i, name in enumerate(shards)}).to_numpy(), "offset": index["offset"].to_numpy(), "size": index["size"].to_numpy()}
    return torch.arange(len(index)), photo_index, labels


def check_not_reserved(labels):
    reserved = pd.read_parquet(RESERVED_IDS)
    assert not labels["id"].isin(set(reserved["id"])).any() and not labels["sequence"].isin(set(reserved["sequence"])).any(), "reserved test photos"


def degrees(points):
    points = torch.nn.functional.normalize(points.double(), dim=1)
    return torch.rad2deg(torch.stack([points[:, 2].clamp(-1, 1).asin(), torch.atan2(points[:, 1], points[:, 0])], 1))


class OurModel:
    """A checkpoint from full_train.py. Guesses: argmax, and best expected GeoScore at T = 1 and T = 2, among the training places."""

    def __init__(self, name, data):
        saved = torch.load(FULL_RUN / name / "last.pt", map_location="cuda", weights_only=True)
        self.note = f"{saved['step']} of {saved['steps']} steps, {saved['photos_seen']:,} photos, saved {saved['saved']}"
        config = JointConfig(**saved["config"])
        self.scorer = Scorer(rebuild_model(config, saved["model"], data.device), data.places)
        self.encoder = LastBlocks(config.train_blocks).cuda().eval()
        self.encoder.load_state_dict(saved["encoder"])
        self.place_degrees = degrees(data.places.points)
        self.kernel = kernel(kilometers_between(data.places.points, data.places.points), GEOSCORE_KM)

    @torch.no_grad()
    def __call__(self, pixels, hidden):
        scores = self.scorer(self.encoder(hidden))
        flat = lambda temperature: (scores / temperature).softmax(1)
        guesses = {"T=2": hedged(flat(2), self.kernel), "T=1": hedged(flat(1), self.kernel), "argmax": hedged(flat(1), None)}
        return {name: self.place_degrees[guess] for name, guess in guesses.items()}


class PublishedModel:
    """osv5m/baseline, loaded and run exactly as in encode_train.py."""

    note = "osv5m/baseline"

    def __init__(self):
        sys.path.insert(0, str(MAIN_CHECKOUT / "scripts/encoding"))
        os.chdir(MAIN_CHECKOUT)  # its cell table has a relative path
        from encode_train import encode_batch, load_published_model
        self.encode_batch, self.model = encode_batch, load_published_model(torch.device("cuda"))

    def __call__(self, pixels, hidden):
        mean, std = (torch.tensor(values, device="cuda").view(1, 3, 1, 1) for values in self.model_normalization())
        _, predicted, _ = self.encode_batch(self.model, (pixels.cuda().float() / 255 - mean) / std, torch.device("cuda"))
        return {"own": torch.from_numpy(predicted)}

    def model_normalization(self):
        normalize = [t for t in self.model.transform.transforms if hasattr(t, "std")]
        assert len(normalize) == 1
        return normalize[0].mean, normalize[0].std


def score(args, folder):
    names = [name for name in args.models if not (folder / f"{name}.parquet").exists()]
    if not names:
        print("every model has already scored these photos", flush=True)
        return
    # Loaded before any test photo is read, so that a missing checkpoint can't leave the evaluation half done.
    data = FullData()
    models = {name: PublishedModel() if name == "published" else OurModel(args.checkpoint or name, data) for name in names}
    rows, photo_index, labels = test_photos() if args.photos == "test" else monitor_photos(data, args.limit)
    trained_on = data.creator[data.draws.unique().numpy()]
    labels["known_contributor"] = np.isin(labels["creator_id"], trained_on[trained_on != 0])
    frozen, guesses, start, last = FrozenBlocks().cuda(), {name: [] for name in names}, time.time(), time.time()
    shard_folder, done = TEST_ZIPS if args.photos == "test" else args.shards, 0
    for part_rows, pixels in photo_parts(rows, photo_index, shard_folder, args.workers):
        hidden = frozen(pixels)
        for name, model in models.items():
            guesses[name].append({variant: guess.cpu() for variant, guess in model(pixels, hidden).items()})
        done += len(part_rows)
        if time.time() - last > 30 or done == len(rows):
            last = time.time()
            print(f"{done:,}/{len(rows):,} photos, {done / (last - start):,.0f}/s", flush=True)
    for name, model in models.items():
        table = labels.copy()
        if args.photos == "test":
            check_not_reserved(table)
        for variant in guesses[name][0]:
            table[[f"{variant} latitude", f"{variant} longitude"]] = torch.cat([part[variant] for part in guesses[name]]).double().numpy()
        (folder / f"{name}.note.txt").write_text(model.note + "\n")
        table.to_parquet(folder / f"{name}.tmp")
        (folder / f"{name}.tmp").rename(folder / f"{name}.parquet")
        print(f"saved {name}: {model.note}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["score", "report"])
    parser.add_argument("--photos", choices=["monitor", "test"], required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--out", help="folder inside full_run/; default: <photos>")
    parser.add_argument("--shards", type=Path, help="local train tars, for --photos monitor")
    parser.add_argument("--checkpoint", help="only for tests: use this run's checkpoint")
    parser.add_argument("--limit", type=int, help="only for tests")
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()
    assert torch.get_float32_matmul_precision() == "highest"
    assert arguments.photos == "monitor" or not (arguments.checkpoint or arguments.limit), "test photos are scored once, by the final models"
    output = FULL_RUN / (arguments.out or arguments.photos)
    output.mkdir(exist_ok=True)
    score(arguments, output) if arguments.action == "score" else write_report(output, arguments.photos)
