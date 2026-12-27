"""Train a sparse autoencoder on the OSV-5M encodings written by scripts/encoding/evaluate_and_merge.py.

The training encodings are kept on the GPU (about 9 GB for all of train). Cost per batch is about
12 * batch_size * num_features * 1024 operations: 0.8 trillion with the defaults, well under 0.1 s on an L40S.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from sae import TopKSAE, load_data

AUXILIARY_FEATURES = 512
AUXILIARY_WEIGHT = 1 / 32


def auxiliary_loss(sae, activations, residual, is_dead):
    """Give unused features a gradient, by asking them to explain what the used ones missed.

    A feature outside every image's top k gets no gradient from the main loss, so it could never recover.
    Here the top AUXILIARY_FEATURES among only the dead features reconstruct the main reconstruction's
    error. The small weight keeps this from distorting the features that already work.
    """
    count = min(AUXILIARY_FEATURES, int(is_dead.sum()))
    strengths, indices = activations.masked_fill(~is_dead, 0).topk(count, dim=1)
    return (sae.decode(strengths, indices) - residual).square().mean() / residual.square().mean()


@torch.no_grad()
def unexplained_variance(sae, encodings, batch_size):
    """Share of the encodings' variance that reconstruction loses: 0 is perfect, 1 is no better than the mean."""
    error = total = 0.0
    for batch in encodings.split(batch_size):
        normalized = sae.normalize(batch.float())
        error += (sae.decode(*sae.encode(batch.float())) - normalized).square().sum().item()
        total += normalized.square().sum().item()
    return error / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encodings_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_features", type=int, default=8192)
    parser.add_argument("--k", type=int, default=32, help="features allowed per image")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    args = parser.parse_args()
    if (args.output_dir / "sae.pt").exists():
        print(f"{args.output_dir / 'sae.pt'} exists, skipping training", flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading encodings", flush=True)
    features, _, is_held_out = load_data(args.encodings_dir)
    train = torch.from_numpy(features[np.flatnonzero(~is_held_out)]).to(device)
    held_out_rows = np.random.default_rng(0).permutation(np.flatnonzero(is_held_out))[:50_000]
    held_out = torch.from_numpy(features[np.sort(held_out_rows)]).to(device)
    print(f"{len(train):,} training images, {len(held_out):,} held-out images for checks, on {device}", flush=True)

    sae = TopKSAE(train.shape[1], args.num_features, args.k).to(device)
    # Subtract the mean, then divide by one overall number so that coordinates have variance 1 on average.
    # The mean is most of a typical encoding's length, and would otherwise use up features. Coordinates
    # already have similar spreads, so scaling each separately isn't needed.
    sample = train[torch.randperm(len(train), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(dim=0))
    sae.input_scale.copy_(sample.var(dim=0).mean().sqrt())
    del sample

    batches_per_epoch = max(1, len(train) // args.batch_size)
    total_steps = args.epochs * batches_per_epoch
    optimizer = torch.optim.Adam(sae.parameters(), lr=args.learning_rate, eps=1e-6)
    # Constant learning rate, then a linear drop to 0 over the last fifth to settle.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (total_steps - step) / (0.2 * total_steps)))
    batches_since_active = torch.zeros(args.num_features, device=device)

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(train), device=device)
        for batch_index in range(batches_per_epoch):
            rows = order[batch_index * args.batch_size : (batch_index + 1) * args.batch_size]
            normalized = sae.normalize(train[rows].float())
            activations = sae.activations(normalized)
            strengths, indices = activations.topk(args.k, dim=1)
            residual = normalized - sae.decode(strengths, indices)
            loss = residual.square().mean()  # inputs have variance 1, so this is the unexplained share

            batches_since_active += 1
            batches_since_active[indices[strengths > 0]] = 0
            is_dead = batches_since_active > batches_per_epoch  # unused for a whole epoch
            if is_dead.any():
                loss = loss + AUXILIARY_WEIGHT * auxiliary_loss(sae, activations, residual.detach(), is_dead)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            # Without this, the model could shrink activations and grow directions instead of learning.
            with torch.no_grad():
                sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))

        minutes = (time.time() - start_time) / 60
        print(f"epoch {epoch}/{args.epochs}: held-out variance explained {1 - unexplained_variance(sae, held_out, args.batch_size):.1%}, "
              f"{int(is_dead.sum())} dead features, {minutes:.1f} min, {minutes / epoch * (args.epochs - epoch):.1f} min left", flush=True)

    checkpoint = {"state": sae.state_dict(), "input_dim": train.shape[1], "num_features": args.num_features, "k": args.k}
    # Renaming at the end means a job killed mid-write never leaves a file that looks finished.
    torch.save(checkpoint, args.output_dir / "sae.pt.tmp")
    (args.output_dir / "sae.pt.tmp").rename(args.output_dir / "sae.pt")
    print(f"Saved {args.output_dir / 'sae.pt'}", flush=True)


if __name__ == "__main__":
    main()
