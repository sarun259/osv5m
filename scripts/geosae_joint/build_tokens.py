"""Cache the hidden states entering CLIP's block 22 on this node's /tmp, for Data().train then Data().held.

    build_tokens.py [--smoke]     --smoke: ~2,000 photos from 4 shards, into a separate folder
    build_tokens.py --extra [--receive_only]     append the photos of select_extra.py after the existing rows, which stay usable
                                  throughout. --receive_only: encode nothing here (no GPU use), only store what the other node sends
    ... --part i --parts n        only every n-th batch; run all n at once, on both nodes. A busy GPU gives each process a turn, so
                                  more processes get more turns. With parts, only check_tokens.py verify_extra marks the rows as usable
Run it on both nodes at once. One works from the first photo on, the other from the last photo back, and each sends its
results to the other, so every photo is encoded once. Rows already on disk from an interrupted run are checked and kept.
/tmp/sarun_osv5m_joint/hidden.bin       row i starts at byte i * ROW_BYTES
/tmp/sarun_osv5m_joint/similarity.npy   cosine(last two blocks applied to row i, saved encoding), NaN if never written
/tmp/sarun_osv5m_joint/complete.json    exists only once every row was written
"""

import argparse
import io
import hashlib
import json
import os
import socket
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client, Listener

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPVisionModel

from common import OUTPUT, Data
from index_shards import INDEX, SHARDS
from tokens import CACHE, CLIP_NAME, FIRST_CACHED_BLOCK, NUM_HELD, NUM_TRAIN, ROW_BYTES, TOKENS, WIDTH, LastBlocks, aligned_buffer

BATCH = 256
LISTENING_NODE, PORT = "node3203", 48731
KEY_FILE = INDEX.with_name("peer_key")  # random bytes only we can read; keeps strangers on the cluster off the port
MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]  # from the published model's config


class PhotoBatches(Dataset):
    """Item i is a batch of photos that are neighbors in one or two tars, as uint8 pixels (normalized later, on the GPU)."""

    def __init__(self, photos):
        self.batches = [photos.iloc[start: start + BATCH] for start in range(0, len(photos), BATCH)]
        self.crop = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                                        transforms.CenterCrop(224), transforms.PILToTensor()])

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, number):
        pixels, rows = [], []
        for shard, photos in self.batches[number].groupby("shard"):
            file = os.open(SHARDS / f"{shard}.tar", os.O_RDONLY)
            os.posix_fadvise(file, 0, 0, os.POSIX_FADV_RANDOM)
            for offset, size, row in zip(photos["offset"], photos["size"], photos["row"]):
                pixels.append(self.crop(Image.open(io.BytesIO(os.pread(file, size, offset))).convert("RGB")))
                rows.append(row)
            os.close(file)
        return number, torch.stack(pixels), torch.tensor(rows)


def connect(port):
    key = KEY_FILE.read_bytes()
    if socket.gethostname().startswith(LISTENING_NODE):
        with Listener((LISTENING_NODE, port), authkey=key) as listener:
            return listener.accept()
    while True:
        try:
            return Client((LISTENING_NODE, port), authkey=key)
        except ConnectionRefusedError:  # the other node is still starting
            time.sleep(1)


class Cache:
    """hidden.bin plus the bookkeeping of which batches are in it. Batch n holds the photos batch_rows[n]."""

    def __init__(self, path, batch_rows, first_row, end_row, sparse):
        assert all(rows.min() >= first_row and rows.max() < end_row for rows in batch_rows)
        self.batch_rows = batch_rows
        self.done = np.zeros(len(batch_rows), dtype=bool)
        self.similarity = np.full(end_row, np.nan, dtype="float32")
        self.file = os.open(path, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600)
        # Unless it is a small test, reserve all the space now rather than run out halfway. Keeps existing contents.
        (os.ftruncate if sparse else lambda file, size: os.posix_fallocate(file, 0, size))(self.file, len(self.similarity) * ROW_BYTES)

    def pieces(self, number, buffer):
        memory = memoryview(buffer.numpy())
        for position, row in enumerate(self.batch_rows[number].tolist()):
            yield memory[position * ROW_BYTES:(position + 1) * ROW_BYTES], row * ROW_BYTES

    def write(self, number, buffer, batch_similarity):
        for piece, offset in self.pieces(number, buffer):
            assert os.pwrite(self.file, piece, offset) == ROW_BYTES
        self.similarity[self.batch_rows[number]] = batch_similarity
        self.done[number] = True

    def read(self, number, buffer):
        for piece, offset in self.pieces(number, buffer):
            assert os.preadv(self.file, [piece], offset) == ROW_BYTES
        return buffer[: len(self.batch_rows[number]) * ROW_BYTES]


class Peer:
    """The other node. Messages: (batch number, similarities) then the batch's bytes; None when it has nothing more to send."""

    def __init__(self, connection, cache):
        self.connection, self.cache, self.lock = connection, cache, threading.Lock()
        order = hashlib.sha256(np.concatenate(cache.batch_rows).tobytes()).hexdigest()
        connection.send((order, cache.done.copy()))
        peer_order, self.already_has = connection.recv()
        assert peer_order == order, "the two nodes disagree on the order of photos"
        self.receiver = ThreadPoolExecutor(1)
        self.received = self.receiver.submit(self.receive)

    def send(self, number, buffer, batch_similarity):
        with self.lock:
            self.connection.send((number, batch_similarity))
            self.connection.send_bytes(memoryview(buffer.numpy())[: len(self.cache.batch_rows[number]) * ROW_BYTES])

    def receive(self):
        buffer, batches = aligned_buffer(BATCH), 0
        while (message := self.connection.recv()) is not None:
            number, batch_similarity = message
            self.connection.recv_bytes_into(memoryview(buffer.numpy()))
            self.cache.write(number, buffer, batch_similarity)
            batches += 1
        return batches

    def finish(self):
        with self.lock:
            self.connection.send(None)
        return self.received.result()


def finish(args, folder, cache, photos, peer, start, encoded):
    batches_received = peer.finish()
    os.fsync(cache.file)
    if args.parts == 1 and args.extra and not args.smoke:
        existing = np.load(folder / "similarity.npy")[: NUM_TRAIN + NUM_HELD]
        cache.similarity[: len(existing)] = existing
    np.save(folder / ("similarity.npy" if args.parts == 1 else f"similarity_part{args.part}.npy"), cache.similarity)
    written = cache.similarity[photos["row"].to_numpy()]
    summary = {"rows": len(cache.similarity), "written": int(np.isfinite(written).sum()), "seconds": round(time.time() - start), "encoded here": encoded,
               "batches received": batches_received, "cosine min": float(written.min()), "cosine median": float(np.median(written)),
               "below 0.999": int((written < 0.999).sum()), "peak GPU GB": round(torch.cuda.max_memory_reserved() / 1e9, 1), "node": socket.gethostname()}
    print(summary, flush=True)
    assert summary["written"] == len(photos) and cache.done.all(), "some rows were never written"
    if args.parts > 1:
        return
    # Renamed into place, because running jobs may read it at any moment.
    (folder / "complete.tmp").write_text(json.dumps(summary))
    (folder / "complete.tmp").rename(folder / "complete.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--receive_only", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    folder = CACHE.with_name(CACHE.name + "_smoke") if args.smoke else CACHE
    folder.mkdir(exist_ok=True)
    if not args.extra:
        (folder / "complete.json").unlink(missing_ok=True)

    if args.extra:
        first_row = NUM_TRAIN + NUM_HELD
        ids = pd.read_parquet(OUTPUT / "extra_photos.parquet", columns=["id"])["id"].astype(str).to_numpy()
        saved_encodings = torch.load(OUTPUT / "extra_photos.pt", weights_only=True, mmap=True)["encodings"]
    else:
        first_row, data = 0, Data()
        assert (len(data.train), len(data.held)) == (NUM_TRAIN, NUM_HELD)
        saved_encodings = torch.cat([data.train, data.held]).cpu()
        ids = pd.concat([data.train_metadata["id"], data.held_metadata["id"]]).astype(str).to_numpy()
        del data
    end_row = first_row + len(ids)
    photos = pd.DataFrame({"id": ids, "row": np.arange(first_row, end_row)}).merge(pd.read_parquet(INDEX), on="id", validate="one_to_one")
    assert len(photos) == len(ids), "some photos are in no shard"
    photos = photos.sort_values(["shard", "offset"])
    if args.smoke:
        photos = photos[photos["shard"].isin(photos["shard"].unique()[[5, 150, 300, 450]])].groupby("shard").head(1024)

    assert args.parts == 1 or args.extra
    photos = photos[np.arange(len(photos)) // BATCH % args.parts == args.part]
    dataset = PhotoBatches(photos)
    cache = Cache(folder / "hidden.bin", [batch["row"].to_numpy() for batch in dataset.batches],
                  first_row, end_row, sparse=args.smoke)

    if args.receive_only:
        peer = Peer(connect(PORT + args.smoke + 2 * args.part), cache)
        start = time.time()
        while not peer.received.done():
            time.sleep(15)
            print(f"{cache.done.sum()}/{len(dataset)} batches received, {time.time() - start:.0f} s", flush=True)
        finish(args, folder, cache, photos, peer, start, encoded=0)
        return

    clip = CLIPVisionModel.from_pretrained(CLIP_NAME).eval().cuda()
    clip.vision_model.encoder.layers = clip.vision_model.encoder.layers[:FIRST_CACHED_BLOCK]
    last_blocks = LastBlocks(0).cuda()
    mean, std = (torch.tensor(values, device="cuda").view(1, 3, 1, 1) for values in (MEAN, STD))

    @torch.inference_mode()
    def similarity(number, hidden):
        saved = saved_encodings[torch.from_numpy(cache.batch_rows[number] - first_row)].cuda().float()
        return torch.cosine_similarity(last_blocks(hidden), saved)

    forward = socket.gethostname().startswith(LISTENING_NODE)
    order = range(len(dataset)) if forward else range(len(dataset))[::-1]
    # Keep what an interrupted run wrote. It wrote in this order, so stop at the first long gap.
    buffer, gap = aligned_buffer(BATCH), 0
    for number in order:
        hidden = cache.read(number, buffer).cuda().view(torch.float16).view(-1, ROW_BYTES // 2)[:, : TOKENS * WIDTH]
        check = similarity(number, hidden.reshape(-1, TOKENS, WIDTH)).cpu().numpy()
        if (check > 0.999).all():  # false for NaN and for unwritten (zero) rows
            cache.similarity[cache.batch_rows[number]], cache.done[number], gap = check, True, 0
        elif (gap := gap + 1) > 20:
            break
    print(f"{cache.done.sum()} of {len(dataset)} batches were already on disk", flush=True)

    peer = Peer(connect(PORT + args.smoke + 2 * args.part), cache)
    has_or_will_get = lambda number: cache.done[number] or peer.already_has[number]
    # A generator, so each batch's status is looked up only when a loader worker is about to start on it.
    todo = (number for number in order if not has_or_will_get(number))
    loader = DataLoader(dataset, batch_size=None, sampler=todo, num_workers=args.workers, prefetch_factor=2, pin_memory=True)

    buffer_for_old = aligned_buffer(BATCH)

    def send_old(number):
        cache.read(number, buffer_for_old)
        peer.send(number, buffer_for_old, cache.similarity[cache.batch_rows[number]])

    def store(number, buffer, copied, batch_similarity):
        copied.synchronize()
        batch_similarity = batch_similarity.cpu().numpy()
        cache.write(number, buffer, batch_similarity)
        peer.send(number, buffer, batch_similarity)
        return buffer

    start = last_print = time.time()
    first_done, encoded = cache.done.sum(), 0
    free, writing = deque(aligned_buffer(BATCH) for _ in range(8)), deque()
    with ThreadPoolExecutor(8) as writers, ThreadPoolExecutor(1) as old_sender, torch.inference_mode():
        old = [old_sender.submit(send_old, number) for number in np.flatnonzero(cache.done & ~peer.already_has)]
        for number, pixels, rows in loader:
            if time.time() - last_print > 15:
                last_print = time.time()
                rate = (cache.done.sum() - first_done) * BATCH / (last_print - start)
                print(f"{cache.done.sum() * BATCH:,}/{len(photos):,} photos here, {rate:,.0f}/s with the other node's "
                      f"({encoded / (last_print - start):,.0f}/s encoded here), {(~cache.done).sum() * BATCH / max(rate, 1) / 60:.1f} min left, "
                      f"worst cosine {np.nanmin(cache.similarity):.5f}", flush=True)
                if peer.received.done():
                    peer.received.result()  # raises if receiving failed
            if has_or_will_get(number):
                continue
            assert (rows.numpy() == cache.batch_rows[number]).all()
            images = (pixels.cuda(non_blocking=True).float() / 255 - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                hidden = clip(pixel_values=images).last_hidden_state.to(torch.float16)
            assert hidden.isfinite().all(), "hidden state overflowed float16"
            padded = torch.zeros(len(rows), ROW_BYTES // 2, dtype=torch.float16, device="cuda")
            padded[:, : TOKENS * WIDTH] = hidden.flatten(1)
            check = similarity(number, hidden)
            buffer = free.popleft() if free else writing.popleft().result()
            buffer[: len(rows) * ROW_BYTES].copy_(padded.view(torch.uint8).flatten(), non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
            writing.append(writers.submit(store, number, buffer, copied, check))
            encoded += len(rows)
        for future in [*writing, *old]:
            future.result()
    finish(args, folder, cache, photos, peer, start, encoded)


if __name__ == "__main__":
    main()
