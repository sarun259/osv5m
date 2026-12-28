"""Record where every train photo's JPEG sits inside its .tar, so later jobs can read single photos: id -> (shard, offset, size).

Walks only the tar headers (about 1/5 of the bytes).
"""

import os
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

SHARDS = Path("/home/sarun/orcd/scratch/osv5m-wds/train")
INDEX = Path("/home/sarun/orcd/scratch/osv5m-geosae/joint/photo_offsets.parquet")
WINDOW = 32768  # one read this long covers all small files between two photos


def index_shard(path):
    rows = []
    file = os.open(path, os.O_RDONLY)
    os.posix_fadvise(file, 0, 0, os.POSIX_FADV_RANDOM)
    file_size = os.fstat(file).st_size
    position, window_start, window = 0, 0, b""
    while position < file_size:
        if position + 512 > window_start + len(window):
            window_start, window = position, os.pread(file, WINDOW, position)
        header = window[position - window_start:][:512]
        if header[0] == 0:  # the archive ends with zero blocks
            break
        assert header[156:157] in b"0x", header[156:157]  # a normal file, or a PAX header (timestamps only) before one
        name, size = header[:100].rstrip(b"\0").decode(), int(header[124:135], 8)
        if name.endswith(".jpg"):
            rows.append((name.removesuffix(".jpg"), path.stem, position + 512, size))
        position += 512 + (size + 511) // 512 * 512  # contents are padded to 512-byte blocks
    os.close(file)
    return pd.DataFrame(rows, columns=["id", "shard", "offset", "size"])


if __name__ == "__main__":
    paths, start, tables = sorted(SHARDS.glob("*.tar")), time.time(), []
    with Pool(14) as pool:
        for table in pool.imap(index_shard, paths):
            tables.append(table)
            if len(tables) % 50 == 0:
                print(f"{len(tables)}/{len(paths)} shards, {time.time() - start:.0f} s", flush=True)
    index = pd.concat(tables, ignore_index=True)
    assert len(index) == 4_894_684 and index["id"].is_unique, len(index)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(INDEX.with_suffix(".tmp"))
    INDEX.with_suffix(".tmp").rename(INDEX)
    print(f"{len(index):,} photos, {time.time() - start:.0f} s")
