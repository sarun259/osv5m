"""Repeats an earlier joint run with photos decoded on the fly instead of the activation cache, to test full_photos.py.

    python check_pipeline.py <local tar folder> <run_joint.py arguments>
"""

import sys

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, OUTPUT  # first: makes the older folders importable
import run_joint
import tokens
from full_data import FullData
from full_photos import FrozenBlocks, photo_parts

SHARD_FOLDER = sys.argv.pop(1)
photo_index = FullData("cpu").photo_index
number_of = pd.Series(np.arange(len(photo_index["size"])), index=pd.read_parquet(GEOSAE.parent / "osv5m-encodings/train_metadata.parquet", columns=["id"])["id"].astype(str))


class PhotoTokenBatches:
    def __init__(self, rows, batch_size, shuffle=False, seed=0, epochs=1):
        assert not shuffle and epochs == 1
        self.rows, self.batch_size = torch.as_tensor(rows).cpu(), batch_size
        data = run_joint_data[0]
        ids = pd.concat([pd.read_parquet(GEOSAE / "data/train_metadata.parquet", columns=["id"])["id"], data.held_metadata["id"],
                         pd.read_parquet(OUTPUT / "extra_photos.parquet", columns=["id"])["id"]]).astype(str)
        self.photos = torch.from_numpy(number_of[ids.to_numpy()].to_numpy())
        self.frozen = FrozenBlocks().cuda()

    def __iter__(self):
        parts, held = photo_parts(self.photos[self.rows], photo_index, SHARD_FOLDER, 16), []
        for rows in self.rows.split(self.batch_size):
            while sum(len(h) for h in held) < len(rows):
                held.append(self.frozen(next(parts)[1]))
            hidden = torch.cat(held)
            held = [hidden[len(rows):]]
            yield rows.cuda(), hidden[: len(rows)]


run_joint_data, original_data = [], run_joint.Data


def remember_data(*arguments, **options):
    run_joint_data[:] = [original_data(*arguments, **options)]
    return run_joint_data[0]


run_joint.Data, tokens.TokenBatches = remember_data, PhotoTokenBatches
run_joint.main()
