"""Build one offline HTML page to look through a GeoSAE's maps and its Bayes guesses on a random sample of held-out photos.

    CUDA_VISIBLE_DEVICES="" JOB=<id> CPUS=4 bash run.sh build_site build_site.py

The page holds street photos, so it is only written to scratch: never into the repo, never uploaded. The sample is uniform over
data.test inside each contributor group; nothing is filtered or replaced. The page itself is site_template.html, with data filled in.
"""

import argparse
import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import SphericalVoronoi

from common import OUTPUT, Data, location_scores, nearest_cell, nearest_place  # first: makes the older folders importable
from continents import NAMES, points_to_continent
from explain import COUNTRIES
from grow_maps import BLUR_KM
from index_shards import INDEX, SHARDS
from metrics import hard_map
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells
from robustness import load_run
from synthetic import to_unit

RUN, SEED = "final_s20j/maps_joint_seed20", 20
PER_GROUP, RANDOM_MAPS, SAMPLE_SEED = 150, 60, 0
FOR, AGAINST, FOR_TRUTH = 6, 3, 3  # features listed per photo
HANDFUL = 6  # photos shown per map
WIDTH, SOUTH, NORTH = 480, -58, 80  # broad maps are drawn on a Web Mercator grid, so the browser can place them without resampling
SITE = OUTPUT / "figures_with_photos" / "site" / "index.html"


def mercator(latitude):
    return np.log(np.tan(np.pi / 4 + np.radians(latitude) / 2))


def broad_images(model):
    """Each broad map as a PNG of its values, 0 to 1, in 32 steps."""
    top, bottom = mercator(NORTH), mercator(SOUTH)
    height = round((top - bottom) / (2 * np.pi) * WIDTH)
    rows = np.degrees(2 * np.arctan(np.exp(top - (np.arange(height) + 0.5) / height * (top - bottom))) - np.pi / 2)
    longitude, latitude = np.meshgrid((np.arange(WIDTH) + 0.5) / WIDTH * 360 - 180, rows)
    points = to_unit(torch.from_numpy(latitude.ravel()), torch.from_numpy(longitude.ravel())).float()
    values = torch.cat([model.maps(batch, BLUR_KM) for batch in points.split(4096)]).numpy()
    images = []
    for column in (values * 31).round().astype("uint8").T:
        image = Image.fromarray(column.reshape(height, WIDTH), mode="P")
        image.putpalette(np.repeat(np.arange(256).clip(max=31) * 255 // 31, 3).astype("uint8").tobytes())
        images.append(encode(image, "PNG", optimize=True, bits=5))
    return images


def cell_outlines(centers):
    """The exact outline of every k-means cell as [lon, lat, lon, lat, ...]. A cell is all points nearest to one center."""
    voronoi = SphericalVoronoi(centers.double().numpy() / np.linalg.norm(centers.double().numpy(), axis=1, keepdims=True), threshold=1e-9)
    voronoi.sort_vertices_of_regions()
    outlines = []
    for region in voronoi.regions:
        corners = voronoi.vertices[region]
        ring = []
        for first, second in zip(corners, np.roll(corners, -1, axis=0)):
            # Straight lines on the sphere are curves on the map: add a point about every degree.
            steps = max(1, int(np.degrees(np.arccos(np.clip(first @ second, -1, 1)))))
            for share in np.arange(steps) / steps:
                ring.append(first * (1 - share) + second * share)
        ring = np.array(ring)
        longitude = np.degrees(np.unwrap(np.arctan2(ring[:, 1], ring[:, 0])))  # no jumps at 180 degrees
        latitude = np.degrees(np.arcsin(np.clip(ring[:, 2] / np.linalg.norm(ring, axis=1), -1, 1)))
        closing = np.degrees(np.unwrap(np.radians([longitude[-1], longitude[0]])))[1]
        if abs(closing - longitude[0]) > 180:  # the ring goes once around a pole: close it along the map's edge
            edge = 89 * np.sign(latitude.mean())
            longitude, latitude = np.append(longitude, [closing, closing, longitude[0]]), np.append(latitude, [latitude[0], edge, edge])
        longitude -= 360 * np.round(longitude.mean() / 360)
        outlines.append(np.stack([longitude, latitude], 1).round(3).ravel().tolist())
    return outlines


def encode(image, kind, **options):
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return base64.b64encode(buffer.getvalue()).decode()


def read_photos(ids, width, quality):
    """{id: base64 JPEG, or None if it can't be read}. One bounded read per photo, by its offset in the train tars."""
    index = pd.read_parquet(INDEX, filters=[("id", "in", [str(i) for i in ids])]).set_index("id")

    def read(photo_id):
        if str(photo_id) not in index.index:
            return None
        place = index.loc[str(photo_id)]
        with open(SHARDS / f"{place['shard']}.tar", "rb") as file:
            content = os.pread(file.fileno(), int(place["size"]), int(place["offset"]))
        try:  # a broken photo must be shown as broken, not replaced
            image = Image.open(io.BytesIO(content)).convert("RGB")
        except OSError:
            return None
        image.thumbnail((width, 2 * width), Image.LANCZOS)
        return encode(image, "JPEG", quality=quality, optimize=True)

    with ThreadPoolExecutor(4) as pool:
        photos = dict(zip(ids, pool.map(read, ids)))
    print(f"read {len(photos):,} photos, {sum(p is None for p in photos.values())} unreadable", flush=True)
    return photos


def load_countries():
    """[name, ring, ring, ...] per country, and {two-letter code: name}."""
    shapes, names = [], {}
    for country in json.loads(COUNTRIES.read_text())["features"]:
        shape, properties = country["geometry"], country["properties"]
        polygons = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        shapes.append([np.array(ring)[:, :2].round(2).ravel().tolist() for polygon in polygons for ring in polygon])
        names[properties["ISO_A2_EH"]] = properties["NAME_LONG"]
    return shapes, names


def place_name(region, country, names):
    region, country = str(region).split("_")[0], str(country)
    country = names.get(country, country)
    return country if region == "nan" else f"{region}, {country}"


def clean(number, digits=3):
    return float(f"{number:.{digits}g}")


def summary(error, right):
    return {"n": len(error), "GeoScore": (5000 * (-error / 1492.7).exp()).mean().item(), "median": error.median().item(), "within250": (error < 250).float().mean().item(),
            "within750": (error < 750).float().mean().item(), "country": right.float().mean().item()}


def draw_range(error, count, draws=4000):
    """Where 95% of the mean GeoScores of random samples of this size fall: how far off a fair sample could be."""
    points = 5000 * np.exp(-error.numpy() / 1492.7)
    means = points[np.random.default_rng(1).integers(len(points), size=(draws, count))].mean(1)
    return np.percentile(means, [2.5, 97.5]).tolist()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SITE)
    args = parser.parse_args()
    assert torch.get_float32_matmul_precision() == "highest" and "scratch" in str(args.out.resolve())
    torch.set_num_threads(3)
    nearest_cell.__defaults__ = (8192,)
    data = Data(device="cpu", people_seed=SEED)
    score_batch, held, model = load_run(RUN, data)
    places, sae, broad = data.places, model.sae, len(model.maps.center)
    features, metadata = len(sae.decoder), data.held_metadata
    rng = np.random.default_rng(SAMPLE_SEED)

    result, error = location_scores(score_batch, data.test, data, return_errors=True)
    right, new = data.right_country.clone(), torch.from_numpy(~np.isin(data.held_creator, data.train_creator))
    new_test = new[data.test]
    recorded = pd.read_csv(OUTPUT / f"{RUN.split('/')[0]}-part0.csv").query("variant == 'maps joint'").iloc[0]
    groups = {"new": summary(error[new_test], right[new_test]), "familiar": summary(error[~new_test], right[~new_test])}
    for mine, column in [(result["GeoScore"], "GeoScore"), (groups["new"]["GeoScore"], "new person GeoScore"), (groups["familiar"]["GeoScore"], "known person GeoScore")]:
        print(f"{column}: {mine:.2f} here, {recorded[column]:.2f} after training", flush=True)
        assert abs(mine - recorded[column]) < 1

    # The sample: positions in data.test, uniform inside each group, in random order.
    chosen = [torch.from_numpy(rng.choice(mask.nonzero().ravel().numpy(), PER_GROUP, replace=False)) for mask in [new_test, ~new_test]]
    for name, part, mask in zip(groups, chosen, [new_test, ~new_test]):
        groups[name] = {"full": groups[name], "sample": summary(error[part], right[part]), "range": draw_range(error[mask], PER_GROUP)}
        print(name, json.dumps(groups[name]), flush=True)
    chosen = torch.cat(chosen)[torch.from_numpy(rng.permutation(2 * PER_GROUP))]
    rows = data.test[chosen]

    place_values = model.map_values(places.points)
    average_map = places.log_prior.exp() @ place_values
    logits = torch.cat([sae.gate_logits(sae.normalize(batch.float())) for batch in held.split(4096)])
    gates, base, trust = torch.sigmoid(logits), model.base_logit(), model.log_trust.exp()
    posterior = model.place_scores(logits[rows], place_values, places.log_prior).softmax(1)
    guess, true_place = posterior.argmax(1), nearest_place(data.held_points[rows], places)
    assert torch.equal(guess, torch.cat([score_batch(batch).argmax(1) for batch in rows.split(2048)]))
    # A feature's evidence for a place, in nats, compared with the average place under the prior.
    strength = trust * (logits[rows] - base)
    evidence_guess, evidence_true = (strength * (place_values[where] - average_map) for where in [guess, true_place])
    # float64, because near 1 a float32 cosine only resolves about 2 km.
    unit = lambda table: to_unit(*(torch.tensor(table[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"]))
    nearest_km = EARTH_RADIUS_KM * torch.cat([(batch @ unit(data.train_metadata).T).amax(1) for batch in unit(metadata.iloc[rows.numpy()]).split(128)]).clamp(max=1).arccos()

    exact_km = EARTH_RADIUS_KM * (unit(metadata.iloc[rows.numpy()]) * places.points[guess].double()).sum(1).clamp(-1, 1).arccos()
    assert (exact_km - error[chosen]).abs().max() < 5

    shapes, names = load_countries()
    train = data.train_metadata.assign(place=places.train_place.numpy())
    train["name"] = [place_name(r, c, names) for r, c in zip(train["unique_region"], train["unique_country"])]
    most_common = train.groupby("place")["name"].agg(lambda column: column.value_counts().index[0])
    degrees = lambda points: torch.rad2deg(torch.stack([torch.atan2(points[:, 1], points[:, 0]), points[:, 2].clamp(-1, 1).asin()], 1)).numpy().round(3).tolist()

    photos, used = [], set()
    for i, row in enumerate(rows.tolist()):
        for_guess, against = evidence_guess[i].topk(FOR), (-evidence_guess[i]).topk(AGAINST)
        lists = {"for": for_guess.indices.tolist(), "against": [f for f, v in zip(against.indices.tolist(), against.values) if v > 0], "truth": []}
        if guess[i] != true_place[i]:
            # What spoke most for the true place rather than the guess.
            lists["truth"] = (evidence_true[i] - evidence_guess[i]).topk(FOR_TRUTH).indices.tolist()
        listed = {f: [f, clean(gates[row, f]), clean(evidence_guess[i, f], 4), clean(evidence_true[i, f], 4)] for f in sum(lists.values(), [])}
        used |= set(listed)
        info, likely = metadata.iloc[row], (posterior[i] > 5e-4).nonzero().ravel()
        near = places.points @ places.points[guess[i]] > np.cos(250 / EARTH_RADIUS_KM)
        photos.append({
            "id": str(info["id"]), "new": bool(new[row]), "km": clean(exact_km[i], 4), "at": [round(info["longitude"], 4), round(info["latitude"], 4)],
            "where": place_name(info["unique_region"], info["unique_country"], names), "country": names.get(info["unique_country"], str(info["unique_country"])),
            "continent": NAMES[points_to_continent(data.held_points[row][None]).item()], "nearestKm": clean(nearest_km[i]), "guess": guess[i].item(), "true": true_place[i].item(),
            "pGuess": clean(posterior[i, guess[i]], 4), "pTrue": clean(posterior[i, true_place[i]], 4), "pNear": clean(posterior[i][near].sum(), 4),
            "posterior": [[p, clean(posterior[i, p], 3)] for p in likely[posterior[i, likely].argsort(descending=True)].tolist()],
            # Sums over all features, [broad, small]: with the log priors these reproduce log(P(guess) / P(true place)).
            "sumGuess": [clean(evidence_guess[i, :broad].sum(), 5), clean(evidence_guess[i, broad:].sum(), 5)], "sumTrue": [clean(evidence_true[i, :broad].sum(), 5), clean(evidence_true[i, broad:].sum(), 5)],
            "lists": lists, "features": list(listed.values())})

    # Maps on the page: everything listed above, and random ones.
    random_maps = set(rng.choice(broad, RANDOM_MAPS, replace=False).tolist()) | set((broad + rng.choice(features - broad, RANDOM_MAPS, replace=False)).tolist())
    shown = sorted(used | random_maps)
    print(f"{len(shown)} maps on the page: {sum(f < broad for f in used)} broad and {sum(f >= broad for f in used)} small used by the sample", flush=True)
    # Shares of the Earth from 200,000 even points. Only the broad maps need them in pieces: 15 polygons each.
    earth = fibonacci_cells(200_000, "cpu")
    area = torch.cat([sum(model.maps(b, BLUR_KM).sum(0) for b in earth[::10].split(4096)) / len(earth[::10]), sum(model.small(b).sum(0) for b in earth.split(8192)) / len(earth)]) * 5.101e8
    held_values = torch.cat([model.map_values(batch) for batch in data.held_points.split(4096)])
    inside, on = hard_map(held_values).numpy(), (gates > 0.5).numpy()
    # Which regions a map covers, judged by the training photos in it: a random 60,000 are plenty for broad maps.
    subset = torch.from_numpy(rng.choice(len(data.train_points), 60_000, replace=False))
    broad_weight = torch.cat([model.maps(batch, BLUR_KM) for batch in data.train_points[subset].split(4096)]).numpy()
    subset_country = train["unique_country"].iloc[subset.numpy()].map(lambda code: names.get(code, str(code))).to_numpy()
    country_code, country_list = pd.factorize(subset_country)
    small_member = torch.cat([model.small(batch).bool() for batch in data.train_points.split(8192)]).numpy()

    outlines = sum((cell_outlines(part) for part in model.small.centers.split(model.small.levels)), [])
    images, maps, wanted = broad_images(model), {}, set()
    for f in shown:
        gate, home, is_on = gates[:, f].numpy(), inside[:, f], on[:, f]
        if is_on.sum() >= HANDFUL:
            rule, candidates = "on", is_on.nonzero()[0]
        else:
            rule, candidates = "top", np.argsort(-gate)[: len(gate) // 100]
        handful = rng.choice(candidates, HANDFUL, replace=False).tolist()
        wanted |= set(handful)
        if f < broad:
            share = np.bincount(country_code, broad_weight[:, f], len(country_list))
            label = [[country_list[c], clean(share[c] / share.sum())] for c in np.argsort(-share)[:4]]
        else:
            counts = train["name"][small_member[:, f - broad]].value_counts(normalize=True)
            label = [[name, clean(share)] for name, share in counts.head(3).items()]
        average = lambda values, mask: clean(values[mask].mean()) if mask.any() else None
        maps[f] = {"broad": f < broad, "random": f in random_maps, "used": f in used, "level": None if f < broad else model.small.levels[0 if f - broad < model.small.levels[0] else 1],
                   "usual": clean(torch.sigmoid(base[f])), "trust": clean(trust[f]), "km2": clean(area[f]), "label": label, "nInside": int(home.sum()), "onInside": average(is_on, home), "onOutside": average(is_on, ~home),
                   "gateInside": average(gate, home), "gateOutside": average(gate, ~home), "nOn": int(is_on.sum()), "homeWhenOn": average(home, is_on),
                   "rule": rule, "photos": [[r, clean(gate[r]), bool(home[r])] for r in handful], "png" if f < broad else "outline": images[f] if f < broad else outlines[f - broad]}

    sample_images = read_photos([p["id"] for p in photos], 480, 62)
    for photo in photos:
        photo["jpg"] = sample_images[photo["id"]]
    wanted = sorted(wanted)
    small_images = read_photos([str(metadata["id"].iloc[r]) for r in wanted], 150, 50)
    in_sample = {row: i for i, row in enumerate(rows.tolist())}
    extras = {r: {"jpg": small_images[str(metadata["id"].iloc[r])], "where": place_name(metadata["unique_region"].iloc[r], metadata["unique_country"].iloc[r], names), "new": bool(new[r]), "sample": in_sample.get(r)} for r in wanted}
    page = {"run": RUN, "groups": groups, "features": features, "broad": broad, "levels": list(model.small.levels), "held": len(held), "test": len(data.test), "trainPhotos": len(data.train),
            "usedMaps": len(used), "randomMaps": RANDOM_MAPS, "photos": photos, "maps": maps, "extras": extras, "land": shapes, "north": NORTH, "south": SOUTH,
            "places": [[*where, most_common[p], clean(prior, 5)] for p, (where, prior) in enumerate(zip(degrees(places.points), places.log_prior.tolist()))]}
    text = json.dumps(page, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")  # so that no text can end the script tag
    template = (Path(__file__).parent / "site_template.html").read_text()
    assert template.count("__DATA__") == 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.replace("__DATA__", text))
    print(f"saved {args.out}, {args.out.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
