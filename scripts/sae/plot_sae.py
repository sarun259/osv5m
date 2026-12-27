"""Draw the figures for one evaluated SAE. Writes PNGs to <sae_dir>/figures.

With --shard_dir, also draws figures that contain street photos, into <sae_dir>/figures_with_photos.
Needs --countries: ne_110m_admin_0_countries.geojson from Natural Earth.
"""

import argparse
import io
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet
import scipy.sparse
from PIL import Image

import region_metrics  # noqa: F401  (makes scripts/analysis importable)
from plot_cuts import BLUE, INK, MUTED, ORANGE, draw_base_map, load_country_outlines

FEATURES_PER_GROUP = 6
PHOTOS_PER_FEATURE = 8
KINDS = ["random images", "random direction", "encoder coordinate", "SAE feature", "three countries", "five regions", "one region"]


def choose_features(statistics):
    gap = (statistics["in_5x1000km"] - statistics["out_5x1000km"]).sort_values(ascending=False)
    middle = len(gap) // 2
    groups = {"Most regional": gap.index[:FEATURES_PER_GROUP],
              "Typical": gap.index[middle - FEATURES_PER_GROUP // 2 :][:FEATURES_PER_GROUP],
              "Random": np.random.default_rng(0).choice(gap.index, FEATURES_PER_GROUP, replace=False)}
    return {name: statistics.loc[index] for name, index in groups.items()}


def plot_maps(chosen, codes, metadata, outlines, path):
    longitude, latitude = metadata["longitude"].to_numpy(), metadata["latitude"].to_numpy()
    figure, axes = plt.subplots(6, 3, figsize=(18, 21), layout="constrained")
    for group_index, (group, features) in enumerate(chosen.items()):
        for axis, feature in zip(axes[2 * group_index : 2 * group_index + 2].flat, features.itertuples()):
            members = codes[:, feature.feature].nonzero()[0]
            draw_base_map(axis, outlines)
            axis.scatter(longitude, latitude, s=0.3, color="#d0d0d0", linewidths=0, rasterized=True)
            axis.scatter(longitude[members], latitude[members], s=7, color=ORANGE, linewidths=0, alpha=0.8, zorder=2)
            axis.set_title(f"{group}: feature {feature.feature}, {feature.images} images\n{' | '.join(feature.countries.split(' | ')[:4])}", fontsize=8)
    figure.suptitle("Orange: held-out images where the feature is active. Below: share of them in each country (times the usual share).")
    figure.savefig(path)
    plt.close(figure)


def plot_statistics(combined, path):
    panels = {"neighbor_share": "Share of map neighbors also in the set", "centroid_distance_km": "Centroid distance, set to all others (km)",
              "spread_ratio": "Mean distance within set / within all images", "gap_5x1000km": "Covered by top 5 disks of 1,000 km:\nset minus other images"}
    figure, axes = plt.subplots(1, 4, figsize=(20, 3.8), sharey=True, layout="constrained")
    for axis, (column, title) in zip(axes, panels.items()):
        boxes = axis.boxplot([combined.loc[combined["kind"] == kind, column] for kind in KINDS], orientation="horizontal",
                             whis=(5, 95), showfliers=False, widths=0.5, patch_artist=True, medianprops={"color": INK})
        for kind, box in zip(KINDS, boxes["boxes"]):
            box.set(facecolor=ORANGE if kind == "SAE feature" else "#d9d9d9", edgecolor=MUTED)
        axis.set_yticks(range(1, len(KINDS) + 1), KINDS)
        axis.set_title(title)
    figure.supxlabel("box: middle half of the sets; whiskers: 5th to 95th percentile", fontsize=8, color=MUTED)
    figure.savefig(path)
    plt.close(figure)


def plot_pairs(pairs, path):
    figure, (histogram, trend) = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained")
    bins = np.arange(-0.5, pairs["shared_features"].max() + 1.5)
    for kind, color in [("random", BLUE), ("nearby", ORANGE)]:
        counts = pairs.loc[pairs["kind"] == kind, "shared_features"]
        histogram.hist(counts, bins, weights=np.full(len(counts), 1 / len(counts)), histtype="step", color=color, linewidth=2, label=f"{kind} pairs")
    histogram.set(xlabel="features active in both images", ylabel="share of pairs")
    histogram.legend(frameon=False)
    bins = pd.cut(pairs["distance_km"], [0, 1, 10, 30, 100, 300, 1000, 3000, 8000, 20100], include_lowest=True)
    means = pairs.groupby(bins, observed=True)["sets_separating"].mean()
    trend.plot(range(len(means)), means, color=BLUE, linewidth=2, marker="o")
    trend.set_xticks(range(len(means)), [f"{max(b.left, 0):,.0f}-{b.right:,.0f}" for b in means.index], rotation=30, ha="right")
    trend.set(xlabel="distance between the two images (km)", ylabel="mean features separating the pair")
    figure.savefig(path)
    plt.close(figure)


def plot_cells(table, path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    titles = {"km_to_cell_best_10": "10 best images: median distance to the cell (km)", "top_neighbor_share": "100 best images: map neighbors also among them"}
    for axis, (column, title) in zip(axes, titles.items()):
        for values, color in [("SAE features", ORANGE), ("encoder coordinates", BLUE)]:
            quantiles = table[table["values"] == values].groupby("count")[column].quantile([0.25, 0.5, 0.75]).unstack()
            axis.fill_between(quantiles.index, quantiles[0.25], quantiles[0.75], color=color, alpha=0.15, linewidth=0)
            axis.plot(quantiles.index, quantiles[0.5], color=color, linewidth=2, marker="o", label=values)
        axis.set_xscale("log", base=2)
        axis.set(xlabel="values combined per cell")
        axis.set_title(title)
    axes[0].legend(frameon=False)
    figure.savefig(path)
    plt.close(figure)


def load_photos(metadata, image_rows, shard_dir, encodings_dir):
    """Read photos out of the training tars. Finding files means scanning a tar, so each is opened once."""
    parquet_paths = sorted((encodings_dir / "shards").glob("*.parquet"))  # same order as when merging
    shard_starts = np.cumsum([0] + [pyarrow.parquet.read_metadata(path).num_rows for path in parquet_paths])
    image_rows = np.unique(image_rows)
    shards = np.searchsorted(shard_starts, metadata["train_row"].to_numpy()[image_rows], side="right") - 1
    photos = {}
    for done, shard in enumerate(np.unique(shards), 1):
        wanted = {f"{metadata['id'].iloc[row]}.jpg": row for row in image_rows[shards == shard]}
        with tarfile.open(shard_dir / f"{parquet_paths[shard].stem}.tar") as tar:
            for member in tar:
                if member.name in wanted:
                    photo = Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
                    photo.thumbnail((400, 400))
                    photos[wanted.pop(member.name)] = photo
                    if not wanted:
                        break
        assert not wanted, f"missing from {parquet_paths[shard].stem}.tar: {list(wanted)}"
        if done % 10 == 0:
            print(f"photos: {done}/{len(np.unique(shards))} shards", flush=True)
    return photos


def plot_photo_grid(grid, titles, photos, metadata, path):
    figure, axes = plt.subplots(len(grid), len(grid[0]), figsize=(2.6 * len(grid[0]), 2.3 * len(grid)), layout="constrained", squeeze=False)
    for axis_row, image_rows, title in zip(axes, grid, titles):
        for column, (axis, image_row) in enumerate(zip(axis_row, image_rows)):
            axis.imshow(photos[image_row])
            axis.axis("off")
            place = f"{metadata['unique_country'].iloc[image_row]}, {metadata['unique_region'].iloc[image_row]}"
            axis.set_title(f"{title}\n{place}" if column == 0 else place, fontsize=7)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae_dir", type=Path, required=True)
    parser.add_argument("--countries", type=Path, required=True)
    parser.add_argument("--encodings_dir", type=Path)
    parser.add_argument("--shard_dir", type=Path)
    args = parser.parse_args()
    figure_dir = args.sae_dir / "figures"
    figure_dir.mkdir(exist_ok=True)

    metadata = pd.read_parquet(args.sae_dir / "evaluation_images.parquet")
    codes = scipy.sparse.load_npz(args.sae_dir / "codes.npz").tocsc()
    # Namibia's code is NA, which pandas would otherwise read as missing.
    statistics = pd.read_csv(args.sae_dir / "feature_statistics.csv", keep_default_na=False)
    controls = pd.read_csv(args.sae_dir / "control_statistics.csv", keep_default_na=False)
    pairs = pd.read_parquet(args.sae_dir / "pairs.parquet")
    combined = pd.concat([statistics.assign(kind="SAE feature"), controls])
    combined["gap_5x1000km"] = combined["in_5x1000km"] - combined["out_5x1000km"]
    chosen = choose_features(statistics)

    plot_maps(chosen, codes, metadata, load_country_outlines(args.countries), figure_dir / "1_feature_maps.png")
    plot_statistics(combined, figure_dir / "2_set_statistics.png")
    plot_pairs(pairs, figure_dir / "3_pairs.png")
    plot_cells(pd.read_csv(args.sae_dir / "cell_combinations.csv"), figure_dir / "4_cell_combinations.png")
    if not args.shard_dir:
        return

    photo_dir = args.sae_dir / "figures_with_photos"
    photo_dir.mkdir(exist_ok=True)
    strongest, titles = {}, {}
    for group, features in chosen.items():
        strongest[group] = [codes[:, feature].toarray().ravel().argsort()[::-1][:PHOTOS_PER_FEATURE] for feature in features["feature"]]
        titles[group] = [f"feature {feature}" for feature in features["feature"]]
    # Hard pairs: far apart, yet with the most features in common.
    hard = pairs[(pairs["kind"] == "random") & (pairs["distance_km"] > 1000)].nlargest(PHOTOS_PER_FEATURE, "shared_features")
    hard_grid = [hard["first"].to_numpy(), hard["second"].to_numpy()]
    all_rows = np.concatenate([np.concatenate(rows) for rows in strongest.values()] + hard_grid)
    photos = load_photos(metadata, all_rows, args.shard_dir, args.encodings_dir)
    for group in chosen:
        plot_photo_grid(strongest[group], titles[group], photos, metadata, photo_dir / f"strongest_{group.lower().replace(' ', '_')}.png")
    plot_photo_grid(hard_grid, ["top: first image", "bottom: second image"], photos, metadata, photo_dir / "hard_pairs.png")


if __name__ == "__main__":
    main()
