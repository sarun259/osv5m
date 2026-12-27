"""How many hidden coordinates does it take before a map cell's score becomes geographic?

The classif branch scores cell c as (sum over j of weight[c, j] * hidden[j]) + bias[c]. For a sample of
cells, this keeps only the k coordinates with the largest |weight[c, j]| and tests the resulting value
like the single coordinates before: which images score high, and are they clustered on the map?
k = 1 is a single coordinate, and k = 512 ranks images exactly as the full cell score does.
Writes cell_combinations.csv and figures 8 and 9 to outputs/mlp_classif_cuts.
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "encoding"))

from analyze_cuts import above_median, find_geographic_neighbors, great_circle_km, set_statistics, to_unit_vectors
from cluster_cuts import cluster_coverage
from encode_train import load_published_model
from plot_cuts import BLUE, MUTED, ORANGE, draw_base_map, load_country_outlines

DATA_DIR = REPO_ROOT / "outputs" / "mlp_classif_cuts"
NUM_CELLS = 1024
COORDINATE_COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
TOP_SHARE = 0.1
NUM_CLUSTERS = 3
RADIUS_KM = 1000


def keep_top_coordinates(weights, priority, count):
    """Zero all but the `count` highest-priority coordinates in each row (cell) of weights."""
    kept = np.argsort(-priority, axis=1)[:, :count]
    sparse_weights = np.zeros_like(weights)
    np.put_along_axis(sparse_weights, kept, np.take_along_axis(weights, kept, axis=1), axis=1)
    return sparse_weights


def top_share(scores):
    return scores > np.quantile(scores, 1 - TOP_SHARE, axis=0)


def top_statistics(is_top, distance_km, neighbors, distance_to_cell):
    """Per-cell statistics of the images that score highest for the cell."""
    coverage_in, coverage_out = cluster_coverage(is_top, distance_km, RADIUS_KM)
    return pd.DataFrame({
        # If a top image's map neighbors are usually top images too, the set is made of regions.
        "top_neighbor_share": (is_top[neighbors].mean(axis=1) * is_top).sum(axis=0) / is_top.sum(axis=0),
        "clusters_in": coverage_in[NUM_CLUSTERS - 1],
        "clusters_out": coverage_out[NUM_CLUSTERS - 1],
        "km_to_cell": np.nanmedian(np.where(is_top, distance_to_cell, np.nan), axis=0),
    })


def plot_trends(table, references, figure_path):
    panels = {"neighbor_vote_accuracy": "Median cut: map neighbors guess the side",
              "top_neighbor_share": "Top 10%: map neighbors also in top 10%",
              "clusters_gap": f"Top 10%: covered by {NUM_CLUSTERS} clusters of {RADIUS_KM:,} km,\nminus share of other images covered",
              "km_to_cell_best_10": "10 best images: median distance to the cell (km)"}
    figure, axes = plt.subplots(1, 4, figsize=(18, 4), layout="constrained")
    for axis, (column, title) in zip(axes, panels.items()):
        for choice, color in [("most influential", ORANGE), ("random coordinates", BLUE)]:
            quantiles = table[table["choice"] == choice].groupby("count")[column].quantile([0.25, 0.5, 0.75]).unstack()
            axis.fill_between(quantiles.index, quantiles[0.25], quantiles[0.75], color=color, alpha=0.15, linewidth=0)
            axis.plot(quantiles.index, quantiles[0.5], color=color, linewidth=2, marker="o", label=choice)
        for name, style in [("ideal", "--"), ("chance", ":")]:
            axis.axhline(references.loc[name, column], color=MUTED, linestyle=style, label=name)
        axis.set_xscale("log", base=2)
        axis.set_xticks(COORDINATE_COUNTS, COORDINATE_COUNTS)
        axis.set(xlabel="coordinates combined")
        axis.set_title(title)
    axes[0].legend(frameon=False, loc="center left")
    figure.savefig(figure_path)


def plot_example_cells(weights, hidden, cell_centers, metadata, figure_path, counts=(1, 4, 16, 64, 512), num_examples=4):
    outlines = load_country_outlines(DATA_DIR / "countries.geojson")
    figure, axes = plt.subplots(num_examples, len(counts), figsize=(22, 2.4 * num_examples), layout="constrained")
    # The cells were drawn at random, so the first few are an unselected sample.
    for row in range(num_examples):
        for axis, count in zip(axes[row], counts):
            sparse_weights = keep_top_coordinates(weights, np.abs(weights), count)
            is_top = top_share(hidden @ sparse_weights[row])
            draw_base_map(axis, outlines)
            axis.scatter(metadata["longitude"], metadata["latitude"], s=2, color="#c4c4c4", linewidths=0)
            axis.scatter(metadata["longitude"][is_top], metadata["latitude"][is_top], s=9, color=ORANGE, linewidths=0)
            axis.scatter(cell_centers[row, 1], cell_centers[row, 0], s=90, marker="x", color=BLUE, linewidths=2, zorder=3)
            axis.set_title(f"top {count} coordinate{'s' * (count > 1)}")
    figure.suptitle("Orange: the 10% of images scoring highest for the cell marked with a blue cross. One row per cell.")
    figure.savefig(figure_path)


def main():
    os.chdir(REPO_ROOT)  # the model config uses paths relative to the repo root
    rng = np.random.default_rng(0)
    metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")
    hidden = np.load(DATA_DIR / "features.npy")
    unit_vectors = to_unit_vectors(metadata["latitude"], metadata["longitude"]).astype(np.float32)
    distance_km = great_circle_km(unit_vectors @ unit_vectors.T).astype(np.float32)
    np.fill_diagonal(distance_km, 0)
    neighbors = find_geographic_neighbors(distance_km, metadata["sequence"].to_numpy())

    model = load_published_model(torch.device("cpu"))
    final_layer = model.mid.classif[-1]
    all_weights, bias = final_layer.weight.detach().numpy(), final_layer.bias.detach().numpy()
    all_centers = model.head.cell_center.numpy() * [90, 180]  # stored as latitude / 90, longitude / 180

    # Check that rows of the weights and cell centers match: the best cell should be near the image.
    best_cell = (hidden @ all_weights.T + bias).argmax(axis=1)
    best_centers = to_unit_vectors(all_centers[best_cell, 0], all_centers[best_cell, 1])
    error_km = great_circle_km((best_centers * unit_vectors).sum(axis=1))
    print(f"Median distance from image to its best-scoring cell: {np.median(error_km):.0f} km")
    assert np.median(error_km) < 100

    cells = rng.choice(len(all_weights), NUM_CELLS, replace=False)
    weights, cell_centers = all_weights[cells], all_centers[cells]
    distance_to_cell = great_circle_km(unit_vectors @ to_unit_vectors(cell_centers[:, 0], cell_centers[:, 1]).T)
    squared = np.sort(weights**2, axis=1)[:, ::-1].cumsum(axis=1) / (weights**2).sum(axis=1, keepdims=True)
    full_scores = hidden @ weights.T
    print("Spread of the hidden coordinates' standard deviations (5th, 50th, 95th percentile):",
          np.quantile(hidden.std(axis=0), [0.05, 0.5, 0.95]).round(2))

    def all_statistics(scores):
        cut = set_statistics(above_median(scores), unit_vectors, distance_km, neighbors)
        table = cut.join(top_statistics(top_share(scores), distance_km, neighbors, distance_to_cell))
        best_images = np.argsort(-scores, axis=0)[:10]
        table["km_to_cell_best_10"] = np.median(np.take_along_axis(distance_to_cell, best_images, axis=0), axis=0)
        return table

    tables = []
    for choice, priority in [("most influential", np.abs(weights)), ("random coordinates", rng.random(weights.shape))]:
        for count in COORDINATE_COUNTS:
            scores = hidden @ keep_top_coordinates(weights, priority, count).T
            table = all_statistics(scores).assign(choice=choice, count=count, cell=cells)
            table["correlation_with_full"] = [np.corrcoef(a, b)[0, 1] for a, b in zip(scores.T, full_scores.T)]
            if choice == "most influential":
                table["share_of_squared_weight"] = squared[:, count - 1]
            tables.append(table)
        print(f"done: {choice}", flush=True)
    table = pd.concat(tables, ignore_index=True)

    # Ideal: score images by closeness to the cell. Chance: random scores.
    references = pd.DataFrame({"ideal": all_statistics(-distance_to_cell).median(),
                               "chance": all_statistics(rng.random(distance_to_cell.shape)).median()}).T
    for frame in (table, references):
        frame["clusters_gap"] = frame["clusters_in"] - frame["clusters_out"]
    table.to_csv(DATA_DIR / "cell_combinations.csv", index=False)

    columns = ["neighbor_vote_accuracy", "centroid_distance_km", "top_neighbor_share", "clusters_in", "clusters_out",
               "km_to_cell", "km_to_cell_best_10", "correlation_with_full", "share_of_squared_weight"]
    print("\nMedians over cells\n", table.groupby(["choice", "count"])[columns].median().round(2).to_string())
    print("\n", references[columns[:7]].round(2).to_string())
    plot_trends(table, references, DATA_DIR / "figures" / "8_cell_combinations.png")
    plot_example_cells(weights, hidden, cell_centers, metadata, DATA_DIR / "figures" / "9_example_cells.png")


if __name__ == "__main__":
    main()
