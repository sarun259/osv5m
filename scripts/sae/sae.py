"""A TopK sparse autoencoder (Gao et al. 2024, "Scaling and evaluating sparse autoencoders") and data loading."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HELD_OUT_SHARE = 0.1


class TopKSAE(nn.Module):
    """Writes each encoding as mean + a sum of at most k feature directions, each with a positive strength.

    There are more features than encoding dimensions, but only k may be used per image. This pushes each
    feature to stand for something that recurs across images, instead of an arbitrary mixture.
    """

    def __init__(self, input_dim, num_features, k):
        super().__init__()
        self.k = k
        # Each decoder row is one feature's direction. They have length 1, so that a feature's strength
        # is measured by its activation alone.
        directions = nn.functional.normalize(torch.randn(num_features, input_dim), dim=1)
        self.decoder = nn.Parameter(directions)
        # Starting the encoder as the decoder's transpose means features respond to their own direction
        # from the first step, which leaves far fewer features permanently unused.
        self.encoder = nn.Parameter(directions.clone())
        self.encoder_bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("input_mean", torch.zeros(input_dim))
        self.register_buffer("input_scale", torch.ones(()))

    def normalize(self, encodings):
        return (encodings - self.input_mean) / self.input_scale

    def activations(self, normalized):
        """Strength of every feature, before keeping only the top k."""
        return torch.relu(normalized @ self.encoder.T + self.encoder_bias)

    def encode(self, encodings):
        """Return (strengths, feature indices), both of shape (images, k). Unused slots have strength 0."""
        return self.activations(self.normalize(encodings)).topk(self.k, dim=1)

    def decode(self, strengths, indices):
        """Weighted sum of the chosen directions, in normalized units."""
        dense = torch.zeros(len(strengths), len(self.decoder), device=strengths.device, dtype=strengths.dtype)
        return dense.scatter(1, indices, strengths) @ self.decoder

    def reconstruct(self, encodings):
        return self.decode(*self.encode(encodings)) * self.input_scale + self.input_mean


def load_sae(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    sae = TopKSAE(checkpoint["input_dim"], checkpoint["num_features"], checkpoint["k"])
    sae.load_state_dict(checkpoint["state"])
    return sae.eval().to(device)


def load_data(encodings_dir):
    """Return the encodings (memory-mapped), their metadata, and a boolean mask of held-out images."""
    encodings_dir = Path(encodings_dir)
    features = np.load(encodings_dir / "train_features.npy", mmap_mode="r")
    metadata = pd.read_parquet(encodings_dir / "train_metadata.parquet")
    assert len(features) == len(metadata)
    assert metadata["sequence"].notna().all()
    # Images from one driving sequence are near-duplicates, so whole sequences are held out.
    sequence_index, sequences = pd.factorize(metadata["sequence"])
    is_held_out = np.random.default_rng(0).random(len(sequences)) < HELD_OUT_SHARE
    return features, metadata, is_held_out[sequence_index]


def choose_evaluation_rows(metadata, is_held_out):
    """One random image from each held-out sequence, so no two evaluation images share a sequence."""
    held_out = metadata.loc[is_held_out, ["sequence"]]
    return np.sort(held_out.sample(frac=1, random_state=0).drop_duplicates("sequence").index.to_numpy())
