"""The same 24 random feature numbers' maps in two models: python two_figure_maps.py r15 r2_cap1 --seed 20

Draws the full soft map, with the outline of the drawn map (half of the peak). Feature numbers don't correspond between models: it is one random draw used twice.
"""

import argparse

import matplotlib
import numpy as np
import torch

from common import GEOSAE  # first: makes the older folders importable
from plot_maps import BLUES, INK, MUTED, draw_countries
from synthetic import to_unit
from two_model import load_two
from two_table import FOLDER

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("models", nargs=2)
parser.add_argument("--titles", nargs=2, default=["15 regions, no size cap", "2 regions"])
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()
latitude, longitude = np.arange(-56.5, 80, 1), np.arange(-169.5, 180, 1)
grid = torch.tensor(np.stack(np.meshgrid(latitude, longitude, indexing="ij"), -1).reshape(-1, 2))
points = to_unit(grid[:, 0], grid[:, 1]).float().cuda()
features = np.sort(np.random.default_rng(1).choice(512, 24, replace=False))
figure = plt.figure(figsize=(17.5, 13.5), facecolor="white")
for half, (name, title) in enumerate(zip(args.models, args.titles)):
    maps = load_two(FOLDER / f"runs/{name}_s{args.seed}.pt")[0].maps
    with torch.no_grad():
        values = torch.cat([maps(b, 75.0)[:, features] for b in points.split(2048)]).cpu().numpy().reshape(len(latitude), len(longitude), -1)
    block = figure.add_gridspec(8, 3, left=0.01 + 0.5 * half, right=0.49 + 0.5 * half, top=0.93, bottom=0.01, hspace=0.18, wspace=0.02)
    figure.text(0.01 + 0.5 * half, 0.965, title, fontsize=17, color=INK)
    for i, f in enumerate(features):
        axis, v = figure.add_subplot(block[i // 3, i % 3]), values[..., i]
        axis.imshow(np.where(v > 0.02, v, np.nan), origin="lower", extent=(-170, 180, -57, 80), cmap=BLUES, vmin=0, vmax=1, aspect=1.2, zorder=0)
        draw_countries(axis, GEOSAE.parent / "countries.geojson")
        if v.max() > 0.05:
            axis.contour(longitude, latitude, v, levels=[v.max() / 2], colors=[INK], linewidths=0.8, zorder=3)
        axis.set_title(f"feature {f}, peak {v.max():.2f}", fontsize=9, color=MUTED, loc="left", pad=2)
figure.text(0.01, 0.945, "The same 24 random feature numbers for both. Darker blue: higher map value (0 to 1). Black line: the drawn map, above half of the peak.", fontsize=11, color=MUTED)
path = FOLDER / f"maps_{args.models[0]}_vs_{args.models[1]}_s{args.seed}.png"
figure.savefig(path, dpi=80)
print(path)
