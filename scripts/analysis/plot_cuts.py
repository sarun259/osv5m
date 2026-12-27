"""Draw the figures for analyze_cuts.py. Writes PNGs to <data_dir>/figures.

Needs countries.geojson in data_dir: ne_110m_admin_0_countries.geojson from Natural Earth
(github.com/nvkelso/natural-earth-vector).
"""

import argparse
import io
import json
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from analyze_cuts import DEFAULT_DIR, above_median

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("below_above", [BLUE, "#efefef", ORANGE])
CELL_DEGREES = 10
MIN_IMAGES_PER_CELL = 3

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.titlelocation": "left",
                     "axes.titlesize": 9, "savefig.dpi": 160, "savefig.bbox": "tight"})


def load_country_outlines(path):
    outlines = []
    for country in json.loads(path.read_text())["features"]:
        shape = country["geometry"]
        polygons = [shape["coordinates"]] if shape["type"] == "Polygon" else shape["coordinates"]
        outlines += [np.array(polygon[0]) for polygon in polygons]
    return outlines


def draw_base_map(axis, outlines):
    axis.add_collection(LineCollection(outlines, colors="#b0b0b0", linewidths=0.4, zorder=1))
    axis.set(xlim=(-180, 180), ylim=(-57, 80), xticks=[], yticks=[], aspect=1.2)
    axis.spines[:].set_visible(False)


def choose_coordinates(statistics):
    """Three coordinates each from the top, middle and bottom of the location-predictability ranking."""
    ranked = statistics["neighbor_vote_accuracy"].sort_values(ascending=False).index
    middle = len(ranked) // 2
    return {"Most geographic": ranked[:3], "Typical": ranked[middle - 1 : middle + 2], "Least geographic": ranked[-3:]}


def plot_maps(chosen, statistics, features, metadata, outlines, figure_dir):
    is_above = above_median(features)
    longitude, latitude = metadata["longitude"].to_numpy(), metadata["latitude"].to_numpy()
    point_figure, point_axes = plt.subplots(3, 3, figsize=(17, 8.5), layout="constrained")
    share_figure, share_axes = plt.subplots(3, 3, figsize=(17, 8.5), layout="constrained")
    bins = [np.arange(-180, 181, CELL_DEGREES), np.arange(-90, 91, CELL_DEGREES)]
    images_per_cell = np.histogram2d(longitude, latitude, bins)[0]

    draw_order = np.random.default_rng(0).permutation(len(features))  # so neither color hides the other
    for row, (group, coordinates) in enumerate(chosen.items()):
        for column, coordinate in enumerate(coordinates):
            above = is_above[:, coordinate]
            accuracy = statistics.loc[coordinate, "neighbor_vote_accuracy"]
            title = f"{group}: coordinate {coordinate} (map neighbors predict side {accuracy:.0%})"

            axis = point_axes[row, column]
            draw_base_map(axis, outlines)
            axis.scatter(longitude[draw_order], latitude[draw_order], s=5, linewidths=0, alpha=0.8, zorder=2,
                         c=np.where(above[draw_order], ORANGE, BLUE))
            axis.set_title(title)

            axis = share_axes[row, column]
            above_per_cell = np.histogram2d(longitude[above], latitude[above], bins)[0]
            share = np.where(images_per_cell >= MIN_IMAGES_PER_CELL, above_per_cell / np.maximum(images_per_cell, 1), np.nan)
            mesh = axis.pcolormesh(*bins, share.T, cmap=DIVERGING, vmin=0, vmax=1, zorder=0)
            draw_base_map(axis, outlines)
            axis.set_title(title)

    handles = [plt.Line2D([], [], marker="o", linestyle="", color=color) for color in (ORANGE, BLUE)]
    point_figure.legend(handles, ["above median", "below median"], loc="outside upper right", ncols=2, frameon=False)
    point_figure.savefig(figure_dir / "1_maps_points.png")
    share_figure.colorbar(mesh, ax=share_axes, shrink=0.5, label=f"share of images above median, per {CELL_DEGREES}° cell")
    share_figure.savefig(figure_dir / "2_maps_share.png")


def plot_statistics(statistics, controls, figure_dir):
    panels = {
        "neighbor_vote_accuracy": "How often 10 map neighbors predict the side (50% = chance)",
        "centroid_distance_km": "Distance between centroids of above and below (km)",
        "spread_ratio_in": "Mean distance within the above set / within all images",
    }
    names = ["random half", "random direction", "single coordinate", "random country list", "single cut of globe"]
    combined = pd.concat([statistics.assign(control="single coordinate"), controls])
    figure, axes = plt.subplots(1, 3, figsize=(17, 3.6), sharey=True, layout="constrained")
    for axis, (column, title) in zip(axes, panels.items()):
        groups = [combined.loc[combined["control"] == name, column] for name in names]
        boxes = axis.boxplot(groups, orientation="horizontal", whis=(5, 95), showfliers=False, widths=0.5,
                             patch_artist=True, medianprops={"color": INK})
        for name, box in zip(names, boxes["boxes"]):
            box.set(facecolor=ORANGE if name == "single coordinate" else "#d9d9d9", edgecolor=MUTED)
        axis.set_yticks(range(1, len(names) + 1), names)
        axis.set_title(title)
    figure.supxlabel("box: middle half of the sets; whiskers: 5th to 95th percentile", fontsize=8, color=MUTED)
    figure.savefig(figure_dir / "3_set_statistics.png")


def plot_pairs(pairs, num_sets, figure_dir):
    figure, (histogram, trend) = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained")
    bins = np.arange(0, num_sets + 1, 8)
    for kind, color, label in [("random", BLUE, "random pairs"), ("nearby", ORANGE, "map neighbors, different sequence")]:
        counts = pairs.loc[pairs["kind"] == kind, "sets_separating"]
        histogram.hist(counts, bins, weights=np.full(len(counts), 1 / len(counts)), histtype="step", color=color, linewidth=2, label=label)
    # If the sets were independent coin flips, the count would be Binomial(num_sets, 1/2).
    mean, deviation = num_sets / 2, np.sqrt(num_sets) / 2
    histogram.axvspan(mean - 2 * deviation, mean + 2 * deviation, color="#e4e4e4", zorder=0, label="95% range if sets were independent")
    histogram.set(xlabel=f"sets separating the pair (of {num_sets})", ylabel="share of pairs", xlim=(0.2 * num_sets, 0.8 * num_sets))
    histogram.set_title("How many sets separate a pair")
    histogram.legend(frameon=False, loc="upper left")

    edges = np.array([0, 1, 10, 30, 100, 300, 1000, 2000, 4000, 8000, 12000, 20100])
    quantiles = pairs.groupby(pd.cut(pairs["distance_km"], edges), observed=True)["sets_separating"].quantile([0.05, 0.5, 0.95]).unstack()
    positions = np.arange(len(quantiles))
    trend.fill_between(positions, quantiles[0.05], quantiles[0.95], color="#cce3fd", label="5th to 95th percentile")
    trend.plot(positions, quantiles[0.5], color=BLUE, linewidth=2, marker="o", markersize=6, label="median")
    trend.set_xticks(positions, [f"{b.left:,.0f}-{b.right:,.0f}" for b in quantiles.index], rotation=35, ha="right")
    trend.set(xlabel="distance between the two images (km)", ylabel="sets separating the pair")
    trend.set_title("Separation against distance (random and nearby pairs together)")
    trend.legend(frameon=False, loc="lower right")
    figure.savefig(figure_dir / "4_pair_separation.png")


def plot_extreme_pairs(pairs, metadata, tar_path, figure_dir, num_pairs=6):
    far_random = pairs[(pairs["kind"] == "random") & (pairs["distance_km"] > 1000)]
    nearby = pairs[(pairs["kind"] == "nearby") & (pairs["distance_km"] < 10)]
    rows = {"5_hard_pairs.png": far_random.nsmallest(num_pairs, "sets_separating"),
            "6_easy_nearby_pairs.png": nearby.nlargest(num_pairs, "sets_separating")}
    with tarfile.open(tar_path) as images:
        for file_name, extreme_pairs in rows.items():
            figure, axes = plt.subplots(2, num_pairs, figsize=(3 * num_pairs, 5), layout="constrained")
            for column, pair in enumerate(extreme_pairs.itertuples()):
                for row, image_index in enumerate([pair.first, pair.second]):
                    image = metadata.iloc[image_index]
                    axes[row, column].imshow(Image.open(io.BytesIO(images.extractfile(f"{image['id']}.jpg").read())))
                    axes[row, column].axis("off")
                    axes[row, column].set_title(f"{image['unique_country']}, {image['unique_region']}", fontsize=8)
                axes[0, column].set_title(f"{pair.sets_separating} sets, {pair.distance_km:,.0f} km\n" + axes[0, column].get_title(loc="left"), fontsize=8)
            figure.savefig(figure_dir / file_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DIR)
    data_dir = parser.parse_args().data_dir
    figure_dir = data_dir / "figures"
    figure_dir.mkdir(exist_ok=True)

    features = np.load(data_dir / "features.npy")
    metadata = pd.read_parquet(data_dir / "metadata.parquet")
    statistics = pd.read_csv(data_dir / "coordinate_statistics.csv", index_col="coordinate")
    controls = pd.read_csv(data_dir / "control_statistics.csv")
    pairs = pd.read_parquet(data_dir / "pairs.parquet")
    outlines = load_country_outlines(data_dir / "countries.geojson")

    chosen = choose_coordinates(statistics)
    for group, coordinates in chosen.items():
        for coordinate in coordinates:
            row = statistics.loc[coordinate]
            print(f"{group} {coordinate}\n  above: {row['countries_most_above']}\n  below: {row['countries_most_below']}")
    plot_maps(chosen, statistics, features, metadata, outlines, figure_dir)
    plot_statistics(statistics, controls, figure_dir)
    plot_pairs(pairs, features.shape[1], figure_dir)
    plot_extreme_pairs(pairs, metadata, data_dir / "images" / "sample.tar", figure_dir)


if __name__ == "__main__":
    main()
