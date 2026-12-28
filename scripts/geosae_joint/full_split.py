"""Splits the official test photos into a half to score now and a reserved half, once: python full_split.py

Reads only the id and sequence columns of test.csv. The half depends on a salted hash of the sequence id, so a drive is never split.
Writes full_run/test_scored_ids.parquet and test_reserved_ids.parquet.
"""

import hashlib

import pandas as pd

from full_data import ENCODINGS, FULL_RUN  # first: makes the older folders importable

TEST_CSV = ENCODINGS.parent / "osv5m-wds/test/test.csv"
SALT = "osv5m-test-half-2026-12-28:"
NUM_TEST = 210_122
SCORED_IDS, RESERVED_IDS = FULL_RUN / "test_scored_ids.parquet", FULL_RUN / "test_reserved_ids.parquet"


def is_reserved(sequence):
    return hashlib.sha256((SALT + sequence).encode()).digest()[0] % 2 == 1


if __name__ == "__main__":
    assert not SCORED_IDS.exists() and not RESERVED_IDS.exists(), "the halves are already fixed"
    table = pd.read_csv(TEST_CSV, usecols=["id", "sequence"], dtype=str, keep_default_na=False)
    assert len(table) == NUM_TEST and table["id"].is_unique
    assert (table["sequence"] != "").all(), "photos without a sequence id"
    train = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["id", "sequence"]).astype(str)
    shared = table["id"].isin(set(train["id"])).sum(), table["sequence"].isin(set(train["sequence"])).sum()
    print(f"test photos that are in train: {shared[0]}; with a sequence that is in train: {shared[1]}")
    assert shared == (0, 0)
    reserved = table["sequence"].map(is_reserved)
    assert not set(table["sequence"][reserved]) & set(table["sequence"][~reserved])
    table[reserved].reset_index(drop=True).to_parquet(RESERVED_IDS)
    table[~reserved].reset_index(drop=True).to_parquet(SCORED_IDS)
    print(f"{(~reserved).sum():,} photos in {table['sequence'][~reserved].nunique():,} sequences to score, {reserved.sum():,} in {table['sequence'][reserved].nunique():,} reserved")
