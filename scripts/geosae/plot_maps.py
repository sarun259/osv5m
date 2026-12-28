"""Maps of chosen features: the learned polygons over the true climate, where images activate the feature, and the best old SAE feature.

Rows are either concepts (the best feature is picked on half the evaluation images) or feature numbers.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from concepts import CLIMATES
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell
from real import EVALUATION_PER_CELL, balanced_rows, load, load_split
from sae import load_sae
from scoring import average_precision_table, codes_in_batches

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, MUTED, OUTLINE = "#ffffff", "#191919", "#666666", "#c2c2c2"
POLYGON, TRUTH = "#257de0", "#f2a600"
BLUES = LinearSegmentedColormap.from_list("blues", ["#e7e7e7", "#84b9f3", "#257de0", "#0e3d7e"])


def draw_countries(axis, path):
    for country in json.loads(Path(path).read_text())["features"]:
        shape = country["geometry"]
        for polygon in shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]:
            axis.plot(*np.array(polygon[0])[:, :2].T, color=OUTLINE, linewidth=0.4, zorder=1)
    axis.set(xlim=(-170, 180), ylim=(-57, 80), xticks=[], yticks=[], aspect=1.2, facecolor=SURFACE)
    for spine in axis.spines.values():
        spine.set_visible(False)


def polygon_outlines(regions, feature, min_km=50):
    """Longitude and latitude along each polygon's edge, by walking out from the center along every bearing."""
    center = torch.nn.functional.normalize(regions.center[feature], dim=-1)
    heading = regions.heading[feature]
    east = torch.nn.functional.normalize(heading - (heading * center).sum(-1, keepdim=True) * center, dim=-1)
    north = torch.linalg.cross(center, east)
    radius = regions.corner_km()[feature]
    step, fine = 2 * math.pi / regions.num_corners, 40
    for r in range(len(center)):
        if radius[r].mean() < min_km:
            continue
        points = []
        for corner in range(regions.num_corners):
            first, second = radius[r, corner], radius[r, (corner + 1) % regions.num_corners]
            for past in np.linspace(0, step, fine, endpoint=False):
                # The same straight edge between corners as PolygonRegions.signed_km.
                angle = (first * second * math.sin(step) / (first * math.sin(past) + second * math.sin(step - past))) / EARTH_RADIUS_KM
                bearing = corner * step + past
                points.append(angle.cos() * center[r] + angle.sin() * (math.cos(bearing) * east[r] + math.sin(bearing) * north[r]))
        x, y, z = torch.stack(points + points[:1]).detach().cpu().numpy().T
        longitude, latitude = np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z))
        # Break the line where it crosses the 180 degree meridian.
        longitude = np.where(np.abs(np.diff(longitude, prepend=longitude[0])) > 180, np.nan, longitude)
        yield longitude, latitude


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--old_saes", type=Path, nargs="+", required=True)
    parser.add_argument("--climate_table", type=Path, required=True)
    parser.add_argument("--countries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", required=True, help="concept names, or <feature number>=<title>")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    held_out, points, labels, label_names, _ = load_split(args.data_dir, "evaluation", device)
    keep = balanced_rows(points, EVALUATION_PER_CELL)
    held_out, points, labels = held_out[keep], points[keep], labels[keep]
    select = torch.rand(len(keep), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
    sae, regions, _ = load(args.model, device)
    codes = codes_in_batches(sae, held_out, after_topk=False)
    climate = pd.read_csv(args.climate_table, sep=r"\s+")

    rows = []
    for text in args.rows:
        if "=" in text:
            feature, title = text.split("=")
            target = regions.inside(points)[:, [int(feature)]]
            rows.append({"title": title, "feature": int(feature), "target": target, "classes": None})
        else:
            target = labels[:, [label_names.index(text)]]
            feature = average_precision_table(codes[select], target[select])[:, 0].argmax().item()
            rows.append({"title": text, "feature": feature, "target": target, "classes": CLIMATES.get(text)})
    for row in rows:
        row["old"], row["old_selection"] = None, -1.0
    for path in args.old_saes:
        old_codes = codes_in_batches(load_sae(path, device), held_out, after_topk=False)
        for row in rows:
            precision = average_precision_table(old_codes[select], row["target"][select])[:, 0]
            if precision.max() > row["old_selection"]:
                row["old_selection"], row["old"] = precision.max().item(), old_codes[:, precision.argmax()].clone()

    cells = fibonacci_cells(5000, device)
    cell = nearest_cell(points, cells)
    count = cell.bincount(minlength=5000)
    shown = count >= 5
    x, y, z = cells[shown].cpu().numpy().T
    longitude, latitude = np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z))
    figure, axes = plt.subplots(len(rows), 3, figsize=(16, 2.75 * len(rows)), facecolor=SURFACE, squeeze=False, layout="constrained")
    for axis_row, row in zip(axes, rows):
        fresh = ~select
        score = lambda values: average_precision_table(values[fresh][:, None], row["target"][fresh]).item()
        for axis in axis_row:
            draw_countries(axis, args.countries)
        if row["classes"]:
            true = climate[climate["Cls"].isin(row["classes"])]
            axis_row[0].scatter(true["Lon"], true["Lat"], s=0.8, marker="s", color=TRUTH, linewidths=0, zorder=2)
        for outline in polygon_outlines(regions, row["feature"]):
            axis_row[0].plot(*outline, color=POLYGON, linewidth=2, zorder=3)
        for axis, values in [(axis_row[1], codes[:, row["feature"]]), (axis_row[2], row["old"])]:
            mean = (torch.zeros(5000, device=device).index_add_(0, cell, values) / count.clamp(min=1))[shown].cpu().numpy()
            order = np.argsort(mean)
            # Each feature has its own units, so colors run from 0 to that feature's 99th percentile cell.
            axis.scatter(longitude[order], latitude[order], c=mean[order], s=9, cmap=BLUES, vmin=0, vmax=max(np.quantile(mean, 0.99), 1e-6), linewidths=0, zorder=2)
        axis_row[0].set_title(f"{row['title']}  (feature {row['feature']})", loc="left", color=INK, fontsize=12, fontweight="bold")
        axis_row[1].set_title(f"New feature, from images only: AP {score(codes[:, row['feature']]):.2f}", loc="left", color=MUTED, fontsize=11)
        axis_row[2].set_title(f"Best old SAE feature: AP {score(row['old']):.2f}", loc="left", color=MUTED, fontsize=11)
    figure.suptitle("Blue outlines: learned map. Yellow: true climate zone (where one exists). Dots: average activation on held-out images, "
                    "darker = stronger, one dot per 320 km cell.", x=0.005, ha="left", color=INK, fontsize=12)
    figure.savefig(args.output, dpi=110)
    print("saved", args.output)


if __name__ == "__main__":
    main()
