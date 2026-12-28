"""Draw how a GeoSAE located some held-out photos: the posterior over places, and the features that argued most for the guess.

    CUDA_VISIBLE_DEVICES="" JOB=<id> CPUS=3 bash run.sh explain_x explain.py --run tune1/cells_384+1536_seed10

One row per photo. Photos are random among those located within --good_km, one per continent, plus one random photo missed by
over 2,500 km; --seed draws others. The figure contains street photos, so it is only written to scratch, never to the repo.
"""

import argparse
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from PIL import Image

from common import OUTPUT, location_scores  # first: makes the older folders importable
from continents import NAMES, points_to_continent
from grow_maps import BLUR_KM
from index_shards import INDEX, SHARDS
from robustness import load_run, small_data
from synthetic import to_unit

COUNTRIES = Path("/home/sarun/orcd/scratch/countries.geojson")  # Natural Earth 110m
FIGURES = OUTPUT / "figures_with_photos"
INK, MUTED, LAND, BORDER = "#191919", "#666666", "#efefef", "#b5b5b5"
TRUE, GUESS = "#008a17", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#efefef", "#b9d6f7", "#5a9fec", "#1c5fb4", "#0a2a5c"])
WORLD = (-170, 180, -56, 76)


def load_land():
    rings = []
    for country in json.loads(COUNTRIES.read_text())["features"]:
        shape = country["geometry"]
        polygons = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        rings += [Outline(np.array(ring)[:, :2], closed=True) for polygon in polygons for ring in polygon]
    return Outline.make_compound_path(*rings)


def read_photo(photo_id):
    index = pd.read_parquet(INDEX, filters=[("id", "==", str(photo_id))])
    assert len(index) == 1, photo_id
    place = index.iloc[0]
    with open(SHARDS / f"{place['shard']}.tar", "rb") as file:
        return Image.open(io.BytesIO(os.pread(file.fileno(), int(place["size"]), int(place["offset"])))).convert("RGB")


def degrees(points):
    return torch.rad2deg(torch.atan2(points[:, 1], points[:, 0])).numpy(), torch.rad2deg(points[:, 2].clamp(-1, 1).asin()).numpy()


def draw_base(axis, land, limits):
    axis.set(xlim=limits[:2], ylim=limits[2:], xticks=[], yticks=[])
    axis.set_aspect(1 / np.cos(np.radians(np.mean(limits[2:]))) if limits != WORLD else 1.2, adjustable="box")
    axis.add_patch(PathPatch(land, facecolor=LAND, edgecolor=BORDER, linewidth=0.3, zorder=0))
    axis.spines[:].set(color="#dddddd", linewidth=0.6)


def draw_marks(axis, guess, truth):
    # The guess is an open ring, so that it still shows when the true location is on top of it.
    axis.scatter(*guess, s=110, marker="o", facecolor="none", edgecolor="white", linewidth=3.4, zorder=5)
    axis.scatter(*guess, s=110, marker="o", facecolor="none", edgecolor=GUESS, linewidth=1.8, zorder=6)
    axis.scatter(*truth, s=30, marker="X", facecolor=TRUE, edgecolor="white", linewidth=0.7, zorder=7)


def window(guess, height):
    """A map window around the guess, as wide on the page as WORLD is, kept inside the plotted latitudes."""
    middle = np.clip(guess[1], -56 + height / 2, 78 - height / 2)
    width = height * (WORLD[1] - WORLD[0]) / (1.2 * (WORLD[3] - WORLD[2])) / np.cos(np.radians(middle))
    return (guess[0] - width / 2, guess[0] + width / 2, middle - height / 2, middle + height / 2)


def grid(limits, width, height):
    longitude, latitude = torch.meshgrid(torch.linspace(*limits[:2], width), torch.linspace(*limits[2:], height), indexing="xy")
    return to_unit(latitude.ravel(), longitude.ravel())


def explain(model, encoding, places):
    """Posterior over places, and every feature's evidence for the best one, compared with the average place under the prior."""
    logits = model.sae.gate_logits(model.sae.normalize(encoding[None].float()))[0]
    place_values = model.map_values(places.points)
    posterior = model.place_scores(logits[None], place_values, places.log_prior)[0].softmax(0)
    guess = posterior.argmax()
    average_map = places.log_prior.exp() @ place_values
    evidence = model.log_trust.exp() * (logits - model.base_logit()) * (place_values[guess] - average_map)
    return posterior, guess, evidence, logits, place_values[guess]


@torch.no_grad()
def choose_photos(error, data, good_km, seed):
    generator = torch.Generator().manual_seed(seed)
    continent, chosen = points_to_continent(data.held_points[data.test]), []
    for name in ["europe", "africa", "asia", "south america", "north america"]:
        good = ((error < good_km) & (continent == NAMES.index(name))).nonzero().ravel()
        chosen.append(good[torch.randint(len(good), (1,), generator=generator)].item())
    missed = (error > 2500).nonzero().ravel()
    return chosen + [missed[torch.randint(len(missed), (1,), generator=generator)].item()]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--good_km", type=float, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--features", type=int, default=4)
    args = parser.parse_args()
    data, land = small_data(), load_land()
    score_batch, held, model = load_run(args.run, data)
    assert model is not None, "a softmax run has no maps to draw"
    _, error = location_scores(score_batch, data.test, data, return_errors=True)
    chosen, broad = choose_photos(error, data, args.good_km, args.seed), len(model.maps.center)
    place_degrees = degrees(data.places.points)
    # Broad maps are slow to evaluate, so all of them are evaluated once: (pixels, broad features).
    broad_images = torch.cat([model.maps(points, BLUR_KM) for points in grid(WORLD, 240, 110).split(2048)])
    figure, axes = plt.subplots(len(chosen), args.features + 2, figsize=(17, 1.72 * len(chosen) + 0.95), gridspec_kw={"width_ratios": [1.05, 1.75] + [1.25] * args.features})
    figure.subplots_adjust(left=0.01, right=0.99, top=0.885, bottom=0.008, wspace=0.05, hspace=0.2)
    for row, number in zip(axes, chosen):
        held_row = data.test[number].item()
        info = data.held_metadata.iloc[held_row]
        posterior, best, evidence, logits, inside = explain(model, held[held_row], data.places)
        guess, truth = (place_degrees[0][best], place_degrees[1][best]), (info["longitude"], info["latitude"])
        row[0].imshow(read_photo(info["id"]))
        row[0].axis("off")
        region = str(info["unique_region"]).split("_")[0]
        row[0].set_title(f"{region if region != 'nan' else ''} {info['unique_country']}: off by {error[number]:,.0f} km", fontsize=9, color=INK, loc="left")

        draw_base(row[1], land, WORLD)
        shown = (posterior > 1e-3).nonzero().ravel()
        shown = shown[posterior[shown].argsort()]
        row[1].scatter(place_degrees[0][shown], place_degrees[1][shown], s=9, c=posterior[shown].log10(), cmap=BLUES, vmin=-3.5, vmax=0, linewidth=0, zorder=3)
        draw_marks(row[1], guess, truth)
        near = data.places.points @ data.places.points[best] > np.cos(250 / 6371)
        row[1].set_title(f"P(guess) {posterior[best]:.0%}, within 250 km {posterior[near].sum():.0%}; net {evidence.sum():+.1f} nats", fontsize=9, color=INK, loc="left")

        print(f"\n{info['id']} {region} {info['unique_country']}: error {error[number]:.0f} km, evidence total {evidence.sum():.1f} nats "
              f"(broad maps {evidence[:broad].sum():.1f}, small {evidence[broad:].sum():.1f})", flush=True)
        for axis, feature in zip(row[2:], evidence.topk(args.features).indices.tolist()):
            small = feature >= broad
            limits = window(guess, 14) if small else WORLD
            draw_base(axis, land, limits)
            values = model.small(grid(limits, 280, 140))[:, feature - broad].view(140, 280) if small else broad_images[:, feature].view(110, 240)
            values = values.numpy()
            for over_sea in [True, False]:  # faint over the sea, since the outlines miss small islands
                image = axis.imshow(np.ma.masked_less(values, 0.02), extent=limits, origin="lower", cmap=BLUES, vmin=0, vmax=1, aspect="auto", zorder=1, interpolation="nearest", alpha=0.25 if over_sea else 1)
                if not over_sea:
                    image.set_clip_path(land, axis.transData)
            axis.set_aspect(1 / np.cos(np.radians(np.mean(limits[2:]))) if small else 1.2, adjustable="box")
            axis.add_patch(PathPatch(land, facecolor="none", edgecolor=BORDER, linewidth=0.4, zorder=2))
            draw_marks(axis, guess, truth)
            # A gate below its usual rate argues for places outside the map.
            state = f"gate {torch.sigmoid(logits[feature]):.1%}, usually {torch.sigmoid(model.base_logit()[feature]):.1%}"
            axis.set_title(f"+{evidence[feature]:.1f} nats: {state}", fontsize=9, color=INK, loc="left")
            print(f"  feature {feature} ({'small' if small else 'broad'}): {evidence[feature]:.2f} nats, {state}, "
                  f"map at guess {inside[feature]:.2f}, trust {model.log_trust[feature].exp():.2f}", flush=True)
    top = 1 - 0.32 / figure.get_figheight()
    figure.text(0.01, top, f"How Bayes' rule located six held-out photos ({args.run})", fontsize=14, color=INK, weight="bold", va="center")
    second = top - 0.42 / figure.get_figheight()
    figure.text(0.01, second, "Blue on the world map: posterior over places (log scale, above 0.1%). Right: the features giving the most evidence for the guess, their maps in blue "
                "(small maps zoomed in on the guess).\nA gate far below its usual rate is evidence for places outside its map. Nats are relative to the average place; 'net' sums all features, including those against the guess.", fontsize=9.5, color=MUTED, va="center")
    handles = [plt.Line2D([], [], marker="X", color="none", markerfacecolor=TRUE, markeredgecolor="white", markersize=10, label="true location"),
               plt.Line2D([], [], marker="o", color="none", markerfacecolor="none", markeredgecolor=GUESS, markeredgewidth=1.8, markersize=10, label="guess")]
    figure.legend(handles=handles, loc="upper right", ncols=2, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 1))
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"explain-{args.run.replace('/', '-')}-photos{args.seed}.png"
    figure.savefig(path, dpi=130)
    print(f"\nsaved {path}", flush=True)


if __name__ == "__main__":
    main()
