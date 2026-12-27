"""What percent of each set lies within X km of its top Y cluster centers?

Uses the sets from analyze_cuts.py (one per single coordinate, plus the controls). Also measures how
much of the opposite side lies in the same clusters: images are concentrated in Europe and the US, so
any set looks clustered, and only the gap between the two sides shows that the set is regional.
Writes cluster_coverage.csv and figures/7_cluster_coverage.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_cuts import DEFAULT_DIR, above_median, great_circle_km, make_control_sets, to_unit_vectors

RADII_KM = [250, 500, 1000, 2000]
MAX_CLUSTERS = 10
COLORS = {"single coordinate": "#f47230", "random direction": "#191919", "random half": "#8a8a8a",
          "random country list": "#257de0", "single cut of globe": "#00b894"}


def cluster_coverage(is_in, distance_km, radius_km):
    """Return two (MAX_CLUSTERS, sets) arrays: the share of each set, and of its complement, covered."""
    # Greedy maximum coverage. A cluster is a disk of the given radius centered on a member image.
    # Repeatedly pick the disk holding the most members not yet covered. Choosing the best Y disks
    # exactly is NP-hard, but greedy always covers at least 1 - 1/e = 63% of what the best choice
    # covers, because coverage has diminishing returns. K-means would not fit the question as well: it
    # minimizes squared distance, so it can put a center in empty space between two groups.
    in_same_disk = (distance_km <= radius_km).astype(np.float32)
    members = is_in.astype(np.float32)
    covered = np.zeros_like(is_in)
    set_indices = np.arange(is_in.shape[1])
    coverage_in, coverage_out = [], []
    for _ in range(MAX_CLUSTERS):
        # Entry (i, s) counts the uncovered members of set s within the radius of image i.
        newly_covered = in_same_disk @ (members * ~covered)
        # Only members may be centers. Multiplying by membership gives every other image a gain of 0.
        centers = (newly_covered * members).argmax(axis=0)
        # Column s of this lookup marks every image, on either side, inside the disk chosen for set s.
        covered |= in_same_disk[:, centers].astype(bool)
        coverage_in.append((covered & is_in).sum(axis=0) / is_in.sum(axis=0))
        coverage_out.append((covered & ~is_in).sum(axis=0) / (~is_in).sum(axis=0))
    return np.array(coverage_in), np.array(coverage_out)


def plot_coverage(table, figure_path):
    figure, axes = plt.subplots(2, len(RADII_KM), figsize=(16, 7), sharex=True, sharey="row", layout="constrained")
    medians = table.groupby(["kind", "radius_km", "clusters"])[["in", "gap"]].median()
    for column, radius_km in enumerate(RADII_KM):
        for row, measure in enumerate(["in", "gap"]):
            for kind, color in COLORS.items():
                line = medians.loc[(kind, radius_km), measure]
                style = "--" if kind == "random direction" else "-"
                axes[row, column].plot(line.index, 100 * line, style, color=color, linewidth=2, label=kind)
            axes[row, column].spines[["top", "right"]].set_visible(False)
        axes[0, column].set_title(f"within {radius_km:,} km", loc="left")
        axes[1, column].set_xlabel("top Y clusters")
    axes[0, 0].set_ylabel("% of the set covered")
    axes[1, 0].set_ylabel("% of the set covered minus\n% of the other side covered")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.savefig(figure_path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DIR)
    data_dir = parser.parse_args().data_dir

    features = np.load(data_dir / "features.npy")
    metadata = pd.read_parquet(data_dir / "metadata.parquet")
    unit_vectors = to_unit_vectors(metadata["latitude"], metadata["longitude"]).astype(np.float32)
    distance_km = great_circle_km(unit_vectors @ unit_vectors.T)
    np.fill_diagonal(distance_km, 0)
    countries = metadata["unique_country"].fillna("unknown").to_numpy()
    controls = make_control_sets(features, unit_vectors, countries, np.random.default_rng(0), features.shape[1])
    all_sets = {"single coordinate": above_median(features), **controls}

    tables = []
    for kind, above in all_sets.items():
        # Both sides of a cut are candidate region lists, so cluster each of them.
        for side, is_in in [("above", above), ("below", ~above)]:
            for radius_km in RADII_KM:
                coverage_in, coverage_out = cluster_coverage(is_in, distance_km, radius_km)
                clusters, set_index = np.indices(coverage_in.shape)
                tables.append(pd.DataFrame({
                    "kind": kind, "side": side, "radius_km": radius_km, "clusters": clusters.ravel() + 1,
                    "set": set_index.ravel(), "in": coverage_in.ravel(), "out": coverage_out.ravel()}))
        print(f"clustered: {kind}", flush=True)
    table = pd.concat(tables, ignore_index=True)
    table["gap"] = table["in"] - table["out"]
    table[table["kind"] == "single coordinate"].to_csv(data_dir / "cluster_coverage.csv", index=False)

    shown = table[table["clusters"].isin([1, 3, 5, 10])]
    for measure in ["in", "out", "gap"]:
        print(f"\nMedian % ({measure})")
        print((100 * shown.pivot_table(index=["radius_km", "kind"], columns="clusters", values=measure, aggfunc="median")).round(0))
    encoder = table[(table["kind"] == "single coordinate") & (table["radius_km"] == 1000) & (table["clusters"] == 5)]
    print(f"\nLargest gaps, 5 clusters of 1,000 km\n{encoder.nlargest(8, 'gap').round(2).to_string(index=False)}")
    lists = table[(table["kind"] == "random country list") & (table["radius_km"] == 1000) & (table["clusters"] == 5)]
    print(f"Country lists, gap 5th percentile: {lists['gap'].quantile(0.05):.2f}")
    plot_coverage(table, data_dir / "figures" / "7_cluster_coverage.png")


if __name__ == "__main__":
    main()
