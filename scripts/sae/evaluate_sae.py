"""Test whether SAE features are regions, on one image from each held-out driving sequence.

A feature's set is the images where it is active. The same measures are computed for control sets of
matching sizes. Writes to <sae_dir>: feature_statistics.csv, control_statistics.csv, pairs.parquet,
evaluation_images.parquet, codes.npz (images x features) and summary.txt.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse
import torch

from region_metrics import RegionMetrics, great_circle_km, to_unit_vectors
from sae import choose_evaluation_rows, load_data, load_sae

MIN_IMAGES = 20  # features active for fewer evaluation images are too rare to measure
NUM_CONTROL_SETS = 1000
NUM_RANDOM_PAIRS = 200_000
REPO_ROOT = Path(__file__).resolve().parents[2]


@torch.inference_mode()
def encode_images(sae, encodings, device, batch_size=8192):
    """Return the codes as a sparse (images, features) matrix, and the reconstructed encodings."""
    rows, columns, values, reconstructions = [], [], [], []
    for start in range(0, len(encodings), batch_size):
        batch = torch.from_numpy(encodings[start : start + batch_size]).to(device).float()
        strengths, indices = (tensor.cpu().numpy() for tensor in sae.encode(batch))
        image, slot = np.nonzero(strengths)
        rows.append(image + start)
        columns.append(indices[image, slot])
        values.append(strengths[image, slot])
        reconstructions.append(sae.reconstruct(batch).cpu())
    shape = (len(encodings), len(sae.decoder))
    codes = scipy.sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape)
    return codes, torch.cat(reconstructions)


@torch.inference_mode()
def score_published_head(encodings, metadata, device):
    """Median error (km) and GeoScore of the published head when it is given these encodings."""
    from encode_train import load_published_model  # needs the repo root as working directory

    model = load_published_model(device)
    actual = to_unit_vectors(metadata["latitude"].to_numpy(), metadata["longitude"].to_numpy())
    predicted = []
    for batch in encodings.split(1024):
        predicted.append(torch.rad2deg(model.head(model.mid(batch.to(device).float().unsqueeze(1)), None)["gps"]).cpu().numpy())
    predicted = np.concatenate(predicted)
    distance = great_circle_km((to_unit_vectors(predicted[:, 0], predicted[:, 1]) * actual).sum(axis=1))
    return np.median(distance), (5000 * np.exp(-distance / 1492.7)).mean()


def make_control_sets(encodings, metrics, set_sizes, rng):
    """Yield (kind, member rows). Sizes are drawn from the real features' sizes, so the kinds are comparable."""
    centered = encodings.astype(np.float32) - encodings.mean(axis=0, dtype=np.float32)
    country_index = metrics.places["unique_country"][0]
    images_per_country = np.bincount(country_index)
    for _ in range(NUM_CONTROL_SETS):
        size = rng.choice(set_sizes)
        yield "random images", rng.choice(len(encodings), size, replace=False)
        # The highest values of one encoder coordinate, or of its negative.
        coordinate = centered[:, rng.integers(centered.shape[1])] * rng.choice([-1, 1])
        yield "encoder coordinate", np.argpartition(-coordinate, size)[:size]
        # The same for a random mixture of coordinates: does the SAE find better directions than chance?
        yield "random direction", np.argpartition(-(centered @ rng.standard_normal(centered.shape[1]).astype(np.float32)), size)[:size]
        # The hypothesis, version 1: active only in a few countries, though not for every image there.
        order = rng.permutation(len(images_per_country))
        chosen = order[: max(3, np.searchsorted(images_per_country[order].cumsum(), size) + 1)]
        yield "three countries", rng.choice(np.flatnonzero(np.isin(country_index, chosen)), size, replace=False)
        # Version 2: active for every image in a few compact regions.
        centers = rng.choice(len(encodings), 5, replace=False)
        yield "five regions", np.unique(np.concatenate([metrics.nearest_images(center, size // 5) for center in centers]))
        yield "one region", metrics.nearest_images(rng.integers(len(encodings)), size)


def measure_sets(named_sets, metrics, total):
    results, start_time = [], time.time()
    for done, (name, members) in enumerate(named_sets, 1):
        results.append({"name": name, **metrics.statistics(members)})
        if done % 1000 == 0 or done == total:
            elapsed = time.time() - start_time
            print(f"  {done:,}/{total:,} sets, {elapsed:.0f} s, {elapsed / done * (total - done):.0f} s left", flush=True)
    return pd.DataFrame(results)


def compare_pairs(codes, metrics, rng):
    """For random and nearby pairs of images, count the features that are active in exactly one of the two."""
    num_images = codes.shape[0]
    random_pairs = pd.DataFrame(rng.integers(num_images, size=(NUM_RANDOM_PAIRS, 2)), columns=["first", "second"]).assign(kind="random")
    nearby_first = rng.choice(num_images, min(20_000, num_images), replace=False)
    nearby_pairs = pd.DataFrame({"first": np.repeat(nearby_first, metrics.neighbors.shape[1]),
                                 "second": metrics.neighbors[nearby_first].ravel(), "kind": "nearby"})
    pairs = pd.concat([random_pairs, nearby_pairs], ignore_index=True)
    pairs[["first", "second"]] = np.sort(pairs[["first", "second"]].to_numpy(), axis=1)  # A-B is the same pair as B-A
    pairs = pairs[pairs["first"] != pairs["second"]].drop_duplicates().reset_index(drop=True)
    first, second = pairs["first"].to_numpy(), pairs["second"].to_numpy()
    vectors = metrics.unit_vectors
    pairs["distance_km"] = great_circle_km((vectors[first] * vectors[second]).sum(axis=1))
    active = (codes > 0).astype(np.int32)
    pairs["shared_features"] = np.asarray(active[first].multiply(active[second]).sum(axis=1)).ravel()
    active_counts = np.asarray(active.sum(axis=1)).ravel()
    pairs["sets_separating"] = active_counts[first] + active_counts[second] - 2 * pairs["shared_features"]
    return pairs


def feature_overlap(codes, usable):
    """Largest |correlation| of each usable feature's set with any other's, and the effective number of sets."""
    active = (codes[:, usable] > 0).astype(np.float32)
    share = np.asarray(active.mean(axis=0)).ravel()
    both = (active.T @ active).toarray() / active.shape[0]
    correlation = (both - np.outer(share, share)) / np.sqrt(np.outer(share * (1 - share), share * (1 - share)))
    # Participation ratio of the eigenvalues, using sum(eigenvalue^2) = sum(entry^2) for symmetric matrices.
    effective = len(share) ** 2 / (correlation**2).sum()
    np.fill_diagonal(correlation, 0)
    return np.abs(correlation).max(axis=1), effective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encodings_dir", type=Path, required=True)
    parser.add_argument("--sae_dir", type=Path, required=True, help="folder with sae.pt")
    args = parser.parse_args()
    encodings_dir, sae_dir = args.encodings_dir.resolve(), args.sae_dir.resolve()
    os.chdir(REPO_ROOT)  # the published model's config uses paths relative to the repo root
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lines = []

    def report(text):
        print(text, flush=True)
        lines.append(str(text))

    features, metadata, is_held_out = load_data(encodings_dir)
    rows = choose_evaluation_rows(metadata, is_held_out)
    encodings, metadata = features[rows], metadata.iloc[rows].reset_index(drop=True)
    metadata.assign(train_row=rows).to_parquet(sae_dir / "evaluation_images.parquet")
    sae = load_sae(sae_dir / "sae.pt", device)
    codes, reconstructed = encode_images(sae, encodings, device)
    scipy.sparse.save_npz(sae_dir / "codes.npz", codes)
    metrics = RegionMetrics(metadata, rng)
    neighbor_km = great_circle_km((metrics.unit_vectors[:, None] * metrics.unit_vectors[metrics.neighbors]).sum(axis=2))
    report(f"{len(rows):,} evaluation images, {metadata['unique_country'].nunique()} countries, "
           f"median distance to the 10 map neighbors {np.median(neighbor_km):.0f} km")

    # Quality: an SAE that loses the location information can't tell us how it is represented.
    original = torch.from_numpy(encodings).float()
    unexplained = (reconstructed - original).square().sum() / (original - sae.input_mean.cpu()).square().sum()
    active_images = np.asarray((codes > 0).sum(axis=0)).ravel()
    usable = np.flatnonzero(active_images >= MIN_IMAGES)
    report(f"Variance explained {1 - unexplained:.1%}; {codes.nnz / len(rows):.1f} active features per image")
    report(f"{len(usable):,} of {codes.shape[1]:,} features active in at least {MIN_IMAGES} images; {(active_images == 0).sum():,} never active")
    mean_only = sae.input_mean.cpu().expand_as(original)
    for name, version in [("original", original), ("SAE reconstruction", reconstructed), ("mean encoding only", mean_only)]:
        median_km, geoscore = score_published_head(version, metadata, device)
        report(f"Published head on {name}: median error {median_km:,.0f} km, GeoScore {geoscore:,.0f}")

    print("Measuring features", flush=True)
    by_feature = codes.tocsc()
    feature_sets = ((feature, by_feature.indices[by_feature.indptr[feature] : by_feature.indptr[feature + 1]]) for feature in usable)
    statistics = measure_sets(feature_sets, metrics, len(usable)).rename(columns={"name": "feature"})
    statistics["max_correlation"], effective = feature_overlap(codes, usable)
    statistics.to_csv(sae_dir / "feature_statistics.csv", index=False)
    print("Measuring controls", flush=True)
    controls = measure_sets(make_control_sets(encodings, metrics, active_images[usable], rng), metrics, 6 * NUM_CONTROL_SETS)
    controls = controls.rename(columns={"name": "kind"})
    controls.to_csv(sae_dir / "control_statistics.csv", index=False)

    combined = pd.concat([statistics.assign(kind="SAE feature"), controls])
    combined["gap_5x1000km"] = combined["in_5x1000km"] - combined["out_5x1000km"]
    combined["regional_broad"] = (combined["in_5x1000km"] >= 0.8) & (combined["out_5x1000km"] <= 0.3)
    combined["regional_fine"] = (combined["in_10x250km"] >= 0.8) & (combined["out_10x250km"] <= 0.1)
    columns = ["images", "neighbor_share", "neighbor_lift", "centroid_distance_km", "spread_ratio", "in_5x1000km",
               "out_5x1000km", "gap_5x1000km", "in_10x250km", "out_10x250km", "countries_for_80_percent"]
    groups = combined.groupby("kind")
    report("\nMedians over sets\n" + groups[columns].median().round(3).T.to_string())
    report("\n95th percentile over sets\n" + groups[columns].quantile(0.95).round(3).T.to_string())
    report("\nShare of sets that are regional. Broad: 5 disks of 1,000 km hold at least 80% of the set and at most 30% of other\n"
           "images. Fine: 10 disks of 250 km hold at least 80% of the set and at most 10% of other images.\n"
           + (100 * groups[["regional_broad", "regional_fine"]].mean()).round(1).to_string())
    report(f"\nLargest |correlation| of a feature with any other: median {statistics['max_correlation'].median():.2f}; "
           f"effective number of independent sets {effective:,.0f} of {len(usable):,}")

    pairs = compare_pairs(codes, metrics, rng)
    pairs.to_parquet(sae_dir / "pairs.parquet")
    report("\nFeatures separating a pair of images\n" + pairs.groupby("kind")["sets_separating"].describe().round(1).to_string())
    bins = pd.cut(pairs["distance_km"], [0, 1, 10, 30, 100, 300, 1000, 3000, 20100], include_lowest=True)
    report(pairs.groupby(bins, observed=True)[["sets_separating", "shared_features"]].agg(["count", "mean"]).round(2).to_string())
    (sae_dir / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
