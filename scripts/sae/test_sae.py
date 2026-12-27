"""Checks with known answers. Run: python scripts/sae/test_sae.py (about a minute on a laptop CPU)."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from region_metrics import RegionMetrics
from sae import choose_evaluation_rows, load_data, load_sae


def test_recovers_planted_features():
    """Encodings built from known sparse features: the SAE should find those directions."""
    rng = np.random.default_rng(0)
    num_images, num_true, active_per_image = 60_000, 256, 4
    directions = rng.standard_normal((num_true, 1024))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    active = rng.random((num_images, num_true)).argsort(axis=1)[:, :active_per_image]
    strengths = rng.uniform(5, 10, active.shape)
    encodings = 1 + np.einsum("ij,ijd->id", strengths, directions[active])

    with tempfile.TemporaryDirectory() as folder:
        np.save(Path(folder) / "train_features.npy", encodings.astype(np.float16))
        pd.DataFrame({"sequence": np.arange(num_images).astype(str)}).to_parquet(Path(folder) / "train_metadata.parquet")
        subprocess.run([sys.executable, Path(__file__).with_name("train_sae.py"), "--encodings_dir", folder, "--output_dir", folder,
                        "--num_features", "512", "--k", "4", "--epochs", "12", "--batch_size", "512", "--learning_rate", "1e-3"], check=True)
        sae = load_sae(Path(folder) / "sae.pt", torch.device("cpu"))
    best_match = (torch.from_numpy(directions).float() @ sae.decoder.detach().T).max(dim=1).values
    recovered = (best_match > 0.9).float().mean().item()
    print(f"planted features recovered: {recovered:.0%}")
    assert recovered > 0.9


def test_region_metrics():
    """Images spread evenly over the globe: compact sets should score as regional and random ones shouldn't."""
    rng = np.random.default_rng(0)
    num_images = 20_000
    metadata = pd.DataFrame({"latitude": np.degrees(np.arcsin(rng.uniform(-1, 1, num_images))), "longitude": rng.uniform(-180, 180, num_images)})
    metadata["unique_country"] = np.where(metadata["longitude"] < 0, "WEST", "EAST")
    metadata["unique_region"] = metadata["unique_country"]
    metrics = RegionMetrics(metadata, rng)
    two_regions = np.union1d(metrics.nearest_images(0, 100), metrics.nearest_images(1, 100))
    regional = metrics.statistics(two_regions)
    scattered = metrics.statistics(rng.choice(num_images, 200, replace=False))
    assert regional["in_3x1000km"] == 1 and regional["out_3x1000km"] < 0.05
    assert regional["neighbor_share"] > 0.8
    assert scattered["in_3x1000km"] < 0.1 and scattered["neighbor_lift"] < 3
    west = metrics.statistics(np.flatnonzero(metadata["longitude"] < 0))
    assert west["countries_for_80_percent"] == 1 and west["countries"].startswith("WEST 100% (2x)")
    assert west["centroid_distance_km"] > 19_000  # opposite hemispheres: about half the Earth's circumference


def test_evaluation_images_come_from_different_sequences():
    with tempfile.TemporaryDirectory() as folder:
        np.save(Path(folder) / "train_features.npy", np.zeros((5000, 4), dtype=np.float16))
        pd.DataFrame({"sequence": (np.arange(5000) // 5).astype(str)}).to_parquet(Path(folder) / "train_metadata.parquet")
        _, metadata, is_held_out = load_data(folder)
        sequences = metadata["sequence"]
        assert not set(sequences[is_held_out]) & set(sequences[~is_held_out])
        rows = choose_evaluation_rows(metadata, is_held_out)
        assert sequences[rows].is_unique and set(sequences[rows]) == set(sequences[is_held_out])


if __name__ == "__main__":
    test_region_metrics()
    test_evaluation_images_come_from_different_sequences()
    test_recovers_planted_features()
    print("all checks passed")
