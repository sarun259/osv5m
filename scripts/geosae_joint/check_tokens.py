"""Check the finished cache on this node and time its use.    check_tokens.py [verify] [verify_extra] [checksum] [accept_checksums] [load] [gradients] [train] [train_small]"""

import hashlib
import json
import mmap
import os
import socket
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from common import GEOSAE, OUTPUT, Data
from tokens import CACHE, NUM_HELD, NUM_TRAIN, ROW_BYTES, LastBlocks, TokenBatches

BATCH = 2048
VERIFIED_NODE = "node3206"


def gpu_neighbors():
    query = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True).stdout.strip()


def verify():
    """Read every row back from disk and compare with the saved encodings. Also 2,000 random rows, in random order."""
    data = Data()
    saved = torch.cat([data.train, data.held])
    del data
    blocks = LastBlocks(0).cuda()
    for name, rows in [("2,000 random rows", torch.randperm(len(saved), generator=torch.Generator().manual_seed(1))[:2000]),
                       ("all rows", torch.arange(len(saved)))]:
        similarity, seen, start = [], [], time.time()
        for numbers, hidden in TokenBatches(rows, BATCH, shuffle=name != "all rows"):
            similarity.append(torch.cosine_similarity(blocks(hidden), saved[numbers].float()))
            seen.append(numbers)
            if len(seen) % 50 == 0:
                print(f"  {len(seen) * BATCH:,}/{len(rows):,} rows, {len(seen) * BATCH / (time.time() - start):,.0f}/s", flush=True)
        similarity, seen = torch.cat(similarity), torch.cat(seen)
        assert (seen.sort().values == rows.cuda().sort().values).all()
        print(f"{name}: cosine min {similarity.min():.6f}, median {similarity.median():.6f}, "
              f"not above 0.999: {(~(similarity > 0.999)).sum()} of {len(rows):,}, {time.time() - start:.0f} s", flush=True)
    assert len(saved) == NUM_TRAIN + NUM_HELD


def verify_extra(batch_size=256):
    """Read all rows added by build_tokens.py --extra, and 5,000 older ones, back from disk. If all are right, make them usable.

    Reads the file directly because TokenBatches refuses rows that complete.json does not cover yet. Small batches: the GPU is shared.
    """
    first_extra = NUM_TRAIN + NUM_HELD
    extra = torch.load(OUTPUT / "extra_photos.pt", weights_only=True, mmap=True)["encodings"]
    old_rows = np.sort(np.random.default_rng(1).choice(NUM_TRAIN, 5000, replace=False))
    old = torch.from_numpy(np.load(GEOSAE / "data" / "train_encodings.npy", mmap_mode="r")[old_rows])
    rows, saved = torch.cat([torch.from_numpy(old_rows), first_extra + torch.arange(len(extra))]), torch.cat([old, extra])
    preview = CACHE.with_name(CACHE.name + "_unchecked")  # the same file, with its own complete.json
    preview.mkdir()
    (preview / "hidden.bin").symlink_to(CACHE / "hidden.bin")
    (preview / "complete.json").write_text(json.dumps({"rows": first_extra + len(extra)}))
    blocks, similarity, start = LastBlocks(0).cuda(), [], time.time()
    for number, (_, hidden) in enumerate(TokenBatches(rows, batch_size, shuffle=False, cache=preview)):
        similarity.append(torch.cosine_similarity(blocks(hidden), saved[number * batch_size:][:batch_size].cuda().float()))
        if number % 200 == 199:
            print(f"  {(number + 1) * batch_size:,}/{len(rows):,} rows, {(number + 1) * batch_size / (time.time() - start):,.0f}/s", flush=True)
    shutil.rmtree(preview)  # removes the link, not the file
    similarity = torch.cat(similarity).cpu()
    for name, part in [("5,000 older rows", similarity[:5000]), ("extra rows", similarity[5000:])]:
        print(f"{name}: cosine min {part.min():.6f}, median {part.median():.6f}, not above 0.999: {(~(part > 0.999)).sum()} of {len(part):,}", flush=True)
    assert len(similarity) == len(rows) and (similarity > 0.99).all(), "wrong or unwritten rows; complete.json left as it was"
    np.save(OUTPUT / "extra_similarity.npy", similarity[5000:].numpy())
    publish(similarity[5000:].numpy())


def publish(extra_similarity):
    first_extra = NUM_TRAIN + NUM_HELD
    np.save(CACHE / "similarity.npy", np.concatenate([np.load(CACHE / "similarity.npy")[:first_extra], extra_similarity]))
    # Renamed into place, because running jobs may read it at any moment.
    (CACHE / "complete.tmp").write_text(json.dumps({"rows": first_extra + len(extra_similarity), "node": socket.gethostname()}))
    (CACHE / "complete.tmp").rename(CACHE / "complete.json")
    print(f"{first_extra + len(extra_similarity):,} rows are now usable on {socket.gethostname()}", flush=True)


def checksum():
    """SHA-256 of every row on this node, without the GPU. Lets a node whose GPU is full be checked against a verified one."""
    file = os.open(CACHE / "hidden.bin", os.O_RDONLY | os.O_DIRECT)
    count, start, thread = os.fstat(file).st_size // ROW_BYTES, time.time(), threading.local()

    def hash_row(row):
        if not hasattr(thread, "buffer"):
            thread.buffer = mmap.mmap(-1, ROW_BYTES)  # page-aligned, as O_DIRECT needs
        assert os.preadv(file, [thread.buffer], row * ROW_BYTES) == ROW_BYTES
        return hashlib.sha256(thread.buffer).digest()

    hashes = bytearray()
    with ThreadPoolExecutor(8) as pool:
        for first in range(0, count, 20_000):
            hashes += b"".join(pool.map(hash_row, range(first, min(first + 20_000, count))))
            if first % 100_000 == 0:
                print(f"  {first:,}/{count:,} rows hashed, {time.time() - start:.0f} s", flush=True)
    np.save(OUTPUT / f"row_hashes_{socket.gethostname()}.npy", np.frombuffer(hashes, dtype="uint8").reshape(count, 32))


def accept_checksums():
    """Make the extra rows usable here if every byte equals the verified node's."""
    mine, verified = (np.load(OUTPUT / f"row_hashes_{node}.npy") for node in (socket.gethostname(), VERIFIED_NODE))
    different = (mine != verified).any(axis=1)
    first_extra = NUM_TRAIN + NUM_HELD
    print(f"rows that differ from {VERIFIED_NODE}: {different[first_extra:].sum()} of {len(mine) - first_extra:,} extra, {different[:first_extra].sum()} of {first_extra:,} older")
    assert len(mine) == len(verified) and not different[first_extra:].any()
    publish(np.load(OUTPUT / "extra_similarity.npy"))


def load(batches=20):
    source, start = iter(TokenBatches(torch.arange(NUM_TRAIN)[: batches * BATCH * 9], BATCH, seed=int(time.time()))), None
    for number, _ in enumerate(source):
        if number == 3:  # the prefetched batches are not representative
            torch.cuda.synchronize()
            start = time.time()
        if number == batches + 3:
            break
    torch.cuda.synchronize()
    print(f"loading alone: {batches * BATCH / (time.time() - start):,.0f} photos/s   (GPU: {gpu_neighbors()})", flush=True)


def gradients():
    """All settings give the same encodings; only the intended blocks get gradients; save_memory does not change them."""
    _, hidden = next(iter(TokenBatches(torch.arange(NUM_TRAIN), 600, seed=3)))
    target, reference, saved_gradients = torch.randn(600, 1024, device="cuda"), LastBlocks(0).cuda()(hidden), []
    for num_trained, save_memory in [(1, False), (2, False), (2, True)]:
        blocks = LastBlocks(num_trained, save_memory).cuda()
        encodings = blocks(hidden)
        (encodings * target).mean().backward()
        assert all((p.grad is not None) == (number >= 2 - num_trained) for number, block in enumerate(blocks.blocks) for p in block.parameters())
        saved_gradients.append(torch.cat([p.grad.flatten() for p in blocks.blocks[1].parameters()] + [p.grad.flatten() for p in blocks.blocks[0].parameters() if num_trained == 2]))
        print(f"num_trained={num_trained} save_memory={save_memory}: largest change in encodings {(encodings - reference).abs().max():.2g}, dtype {encodings.dtype}")
    print(f"gradient cosine, save_memory on vs off: {torch.cosine_similarity(saved_gradients[1], saved_gradients[2], dim=0):.6f}")


def train(num_trained, save_memory=False, steps=12):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    blocks = LastBlocks(num_trained, save_memory).cuda()
    optimizer = torch.optim.AdamW([p for p in blocks.parameters() if p.requires_grad], lr=1e-6)
    target = torch.randn(BATCH, 1024, device="cuda")
    compute = 0.0
    for number, (_, hidden) in enumerate(TokenBatches(torch.arange(NUM_TRAIN), BATCH, seed=7)):
        torch.cuda.synchronize()
        if number == 3:
            start, compute = time.time(), 0.0
        if number == steps + 3:
            break
        step_start = time.time()
        (blocks(hidden) * target).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        compute += time.time() - step_start
    print(f"num_trained={num_trained} save_memory={save_memory}: {steps * BATCH / (time.time() - start):,.0f} photos/s with loading, {steps * BATCH / compute:,.0f} photos/s of GPU work, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB   (GPU: {gpu_neighbors()})", flush=True)


if __name__ == "__main__":
    print("GPU before:", gpu_neighbors(), flush=True)
    for step in sys.argv[1:]:
        {"verify": verify, "verify_extra": verify_extra, "checksum": checksum, "accept_checksums": accept_checksums, "load": load, "gradients": gradients, "train": lambda: [train(1), train(2)],
         "train_small": lambda: [train(1, steps=40), train(2, save_memory=True, steps=30)]}[step]()
