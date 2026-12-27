"""Test whether thresholding one coordinate of the encoding cuts the map into regions.

Each coordinate defines a set: the images whose value is above that coordinate's median. The same
statistics are computed for control sets, because the raw numbers mean little by themselves.
Reads the output of sample_and_encode.py and writes coordinate_statistics.csv, control_statistics.csv
and pairs.parquet next to it. plot_cuts.py draws the figures.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371
NUM_NEIGHBORS = 10
NUM_RANDOM_PAIRS = 200_000
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "encoding_cuts"


def to_unit_vectors(latitude, longitude):
    latitude, longitude = np.radians(latitude), np.radians(longitude)
    return np.stack(
        [np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)], axis=1
    )


def great_circle_km(cosine):
    return EARTH_RADIUS_KM * np.arccos(np.clip(cosine, -1, 1))


def above_median(values):
    return values > np.median(values, axis=0)


def find_geographic_neighbors(distance_km, sequences):
    # Images from one driving sequence look alike AND are close together. Counting them as neighbors
    # would make any set look geographic, so they are excluded.
    same_sequence = sequences[:, None] == sequences[None, :]
    allowed_distance = np.where(same_sequence, np.inf, distance_km)
    return np.argpartition(allowed_distance, NUM_NEIGHBORS, axis=1)[:, :NUM_NEIGHBORS]


def set_statistics(is_in, unit_vectors, distance_km, neighbors):
    """is_in is a boolean (images, sets) matrix. Returns one row of statistics per set."""
    is_in_float = is_in.astype(np.float32)
    set_size = is_in_float.sum(axis=0)
    complement_size = len(is_in) - set_size

    # Centroid on a sphere: average the 3D unit vectors, then project back to the surface. Averaging
    # latitude and longitude directly breaks at the 180 degree meridian.
    centroid_in = unit_vectors.T @ is_in_float
    centroid_out = unit_vectors.sum(axis=0)[:, None] - centroid_in
    centroid_in = centroid_in / np.linalg.norm(centroid_in, axis=0)
    centroid_out = centroid_out / np.linalg.norm(centroid_out, axis=0)

    # Column s of (distance @ is_in) holds each image's summed distance to the members of set s.
    # Summing that over the members counts every ordered pair inside the set once, and the diagonal
    # adds 0, so dividing by size * (size - 1) gives the mean distance between two distinct members.
    distance_to_set = distance_km @ is_in_float
    within_in = (distance_to_set * is_in_float).sum(axis=0) / (set_size * (set_size - 1))
    distance_to_complement = distance_km.sum(axis=1, keepdims=True) - distance_to_set
    within_out = (distance_to_complement * (1 - is_in_float)).sum(axis=0) / (complement_size * (complement_size - 1))
    within_all = distance_km.sum() / (len(is_in) * (len(is_in) - 1))

    # Guess each image's side by a majority vote of its nearest neighbors on the map. If the set is a
    # union of regions, however many, this is right except near borders. If it is unrelated to
    # location, it is right half the time. A tied vote counts as half right.
    neighbor_share_in = is_in_float[neighbors].mean(axis=1)
    vote_is_right = np.where(neighbor_share_in == 0.5, 0.5, (neighbor_share_in > 0.5) == is_in)

    return pd.DataFrame(
        {
            "centroid_distance_km": great_circle_km((centroid_in * centroid_out).sum(axis=0)),
            "spread_ratio_in": within_in / within_all,
            "spread_ratio_out": within_out / within_all,
            "neighbor_vote_accuracy": vote_is_right.mean(axis=0),
        }
    )


def make_control_sets(features, unit_vectors, countries, rng, num_sets):
    num_images = len(features)

    # Unrelated to location: a random half of the images.
    random_halves = above_median(rng.random((num_images, num_sets)))

    # Unrelated to the encoder's axes: project on random directions. If these score like single
    # coordinates, then individual coordinates are not special. Standardizing first keeps a few
    # large-valued coordinates from dominating every projection.
    standardized = (features - features.mean(axis=0)) / features.std(axis=0)
    random_directions = above_median(standardized @ rng.standard_normal((features.shape[1], num_sets)))

    # The hypothesis taken literally: "US | Brazil | ...". Add countries in random order until the
    # list covers half the images.
    country_index, country_names = pd.factorize(countries)
    country_sizes = np.bincount(country_index)
    country_lists = np.zeros((num_images, num_sets), dtype=bool)
    for set_index in range(num_sets):
        order = rng.permutation(len(country_names))
        chosen = order[np.cumsum(country_sizes[order]) - country_sizes[order] < num_images / 2]
        country_lists[:, set_index] = np.isin(country_index, chosen)

    # The most compact option: slice the globe once with a randomly oriented plane.
    single_cuts = above_median(unit_vectors @ rng.standard_normal((3, num_sets)))

    return {
        "random half": random_halves,
        "random direction": random_directions,
        "random country list": country_lists,
        "single cut of globe": single_cuts,
    }


def describe_countries(is_in, countries, min_images=15):
    """For each set, list the countries most above and most below, with the share of images above."""
    share_in = pd.DataFrame(is_in).groupby(countries).mean()
    share_in = share_in[pd.Series(countries).value_counts().reindex(share_in.index).to_numpy() >= min_images]
    descriptions = []
    for set_index in share_in.columns:
        ranked = share_in[set_index].sort_values(ascending=False)
        text = [f"{country} {share:.0%}" for country, share in ranked.items()]
        descriptions.append((", ".join(text[:6]), ", ".join(text[:-7:-1])))
    return pd.DataFrame(descriptions, columns=["countries_most_above", "countries_most_below"])


def sample_pairs(is_in, distance_km, sequences, neighbors, rng):
    num_images = len(is_in)
    first = rng.integers(num_images, size=NUM_RANDOM_PAIRS)
    second = rng.integers(num_images, size=NUM_RANDOM_PAIRS)
    random_pairs = pd.DataFrame({"first": first, "second": second, "kind": "random"})
    # Random pairs are almost never close together, so also pair each image with its map neighbors.
    nearby_pairs = pd.DataFrame(
        {"first": np.repeat(np.arange(num_images), NUM_NEIGHBORS), "second": neighbors.ravel(), "kind": "nearby"}
    )
    pairs = pd.concat([random_pairs, nearby_pairs], ignore_index=True)
    # A-B and B-A are the same pair: put the smaller index first, then drop repeats.
    pairs[["first", "second"]] = np.sort(pairs[["first", "second"]].to_numpy(), axis=1)
    pairs = pairs.drop_duplicates()
    pairs = pairs[sequences[pairs["first"]] != sequences[pairs["second"]]].reset_index(drop=True)
    first, second = pairs["first"].to_numpy(), pairs["second"].to_numpy()
    pairs["distance_km"] = distance_km[first, second]
    # A set separates a pair when exactly one of the two images is in it.
    pairs["sets_separating"] = (is_in[first] != is_in[second]).sum(axis=1)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    # Memory: the distance matrix is images^2 * 4 bytes, so about 100 MB for 5,000 images. It would
    # be 10 GB for 50,000, so use a sample for anything larger.
    features = np.load(args.data_dir / "features.npy")
    metadata = pd.read_parquet(args.data_dir / "metadata.parquet")
    sequences = metadata["sequence"].to_numpy()
    countries = metadata["unique_country"].fillna("unknown").to_numpy()
    unit_vectors = to_unit_vectors(metadata["latitude"], metadata["longitude"]).astype(np.float32)
    distance_km = great_circle_km(unit_vectors @ unit_vectors.T).astype(np.float32)
    np.fill_diagonal(distance_km, 0)
    neighbors = find_geographic_neighbors(distance_km, sequences)
    neighbor_distance = np.take_along_axis(distance_km, neighbors, axis=1)
    print(f"{len(features):,} images, {len(np.unique(sequences)):,} sequences, {len(np.unique(countries))} countries")
    print(f"Median distance to the {NUM_NEIGHBORS} map neighbors: {np.median(neighbor_distance):.0f} km")

    is_above = above_median(features)
    coordinate_statistics = set_statistics(is_above, unit_vectors, distance_km, neighbors)
    # The top tenth asks the same about strong activations: how often is a map neighbor of a
    # top-tenth image also in the top tenth? Chance is 10%.
    is_top_tenth = features > np.quantile(features, 0.9, axis=0)
    neighbor_is_top = is_top_tenth[neighbors].mean(axis=1)
    coordinate_statistics["top_tenth_neighbor_share"] = (neighbor_is_top * is_top_tenth).sum(axis=0) / is_top_tenth.sum(axis=0)
    coordinate_statistics = coordinate_statistics.join(describe_countries(is_above, countries))
    coordinate_statistics.to_csv(args.data_dir / "coordinate_statistics.csv", index_label="coordinate")

    controls = make_control_sets(features, unit_vectors, countries, rng, features.shape[1])
    control_statistics = pd.concat(
        {name: set_statistics(sets, unit_vectors, distance_km, neighbors) for name, sets in controls.items()},
        names=["control", "set"],
    )
    control_statistics.to_csv(args.data_dir / "control_statistics.csv")

    print("\nMedian over sets [5th, 95th percentile]")
    summary = pd.concat([coordinate_statistics.assign(control="single coordinate"), control_statistics.reset_index()])
    for column in ["centroid_distance_km", "spread_ratio_in", "spread_ratio_out", "neighbor_vote_accuracy", "top_tenth_neighbor_share"]:
        print(f"\n{column}\n{summary.groupby('control')[column].quantile([0.5, 0.05, 0.95]).unstack().round(3)}")

    # How different are the partitions? Correlation of two in/out columns is +-1 if they are the same
    # split of the images and 0 if they are unrelated.
    correlation = np.corrcoef(is_above.T.astype(np.float32))
    between_sets = np.abs(correlation[np.triu_indices(len(correlation), k=1)])
    eigenvalues = np.linalg.eigvalsh(correlation)
    print(f"\n|correlation| between two coordinates' sets: median {np.median(between_sets):.3f}, "
          f"99th percentile {np.quantile(between_sets, 0.99):.3f}, max {between_sets.max():.3f} "
          f"(chance is about {0.674 / np.sqrt(len(features)):.3f})")
    # Participation ratio: equals k when k independent directions share the variance equally.
    print(f"Effective number of independent sets: {eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum():.0f} of {len(correlation)}")

    pairs = sample_pairs(is_above, distance_km, sequences, neighbors, rng)
    pairs.to_parquet(args.data_dir / "pairs.parquet")
    print(f"\nSets separating a pair\n{pairs.groupby('kind')['sets_separating'].describe().round(0)}")


if __name__ == "__main__":
    main()
