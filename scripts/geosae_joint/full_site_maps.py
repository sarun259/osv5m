"""The photos and maps of the full run's website: why each photo was placed where it was, and how each map behaves. Used by full_site.py."""

import numpy as np
import pandas as pd
import torch

from full_data import ENCODINGS  # first: makes the older folders importable
from build_site import NORTH, SOUTH, broad_images, cell_outlines, clean, load_countries, place_name
from continents import NAMES, points_to_continent
from grow_maps import BLUR_KM
from joint import load_geo_model
from metrics import hard_map
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell
from synthetic import to_unit

EARTH_KM2 = 5.101e8


class PlaceNames:
    """Names for places and photos, from the training photos in each place."""

    def __init__(self, data):
        self.data, self.north, self.south = data, NORTH, SOUTH
        self.shapes, self.countries = load_countries()
        table = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["unique_region", "unique_country"])
        print(f"train photos without a country: {table['unique_country'].isna().sum()}", flush=True)
        self.country = table["unique_country"].map(lambda code: self.countries.get(code, str(code))).to_numpy()
        pairs = table.fillna("nan").astype(str).groupby(["unique_region", "unique_country"], sort=False)
        # A missing region is named "nan", which place_name leaves out. Left missing, groupby would drop the photo.
        self.code, self.names = pairs.ngroup().to_numpy(), [place_name(r, c, self.countries) for r, c in pairs.size().index]
        place = nearest_cell(data.points, data.places.points, 8192).cpu().numpy()
        counts = pd.DataFrame({"place": place, "code": self.code}).value_counts().reset_index()  # most common first
        first = counts.drop_duplicates("place").set_index("place")["code"]
        # A place is the mean of its photos, so all of them can be nearer to a neighboring place. Then it is named after the photo nearest to it.
        lonely = np.setdiff1d(np.arange(len(data.places)), first.index)
        nearest_photo = {i: self.code[(data.points @ data.places.points[i]).argmax().item()] for i in lonely.tolist()}
        print(f"places without a nearest photo of their own: {len(lonely)}", flush=True)
        self.of_place = [self.names[nearest_photo[i] if i in nearest_photo else first[i]] for i in range(len(data.places))]

    def places(self):
        """[longitude, latitude, name, log prior] per place."""
        points = self.data.places.points.double().cpu().numpy()
        longitude, latitude = np.degrees(np.arctan2(points[:, 1], points[:, 0])), np.degrees(np.arcsin(points[:, 2].clip(-1, 1)))
        return [[round(a, 3), round(b, 3), name, clean(p, 5)] for a, b, name, p in zip(longitude.tolist(), latitude.tolist(), self.of_place, self.data.places.log_prior.tolist())]

    def of_label(self, label):
        """A test photo's own place name. A missing label is an empty text in test.csv."""
        return place_name(label["unique_region"] or "nan", label["unique_country"] or "unknown country", self.countries)


def unit_points(labels):
    return to_unit(*(torch.tensor(labels[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"])).cuda()


@torch.no_grad()
def describe_photos(scored, names, numbers_listed):
    """One dictionary per sampled photo, in the order of the sample, and the maps they mention. "guess" is ours at T=2, the main one."""
    number_for, number_against, number_truth = numbers_listed
    data, model, labels = scored["data"], scored["ours"].scorer.model, scored["labels"]
    places, broad = data.places, len(model.maps.center)
    rows = torch.from_numpy(np.concatenate(list(scored["sample"].values()))).cuda()
    points = unit_points(labels)[rows]
    logits, base, trust = scored["logits"][rows].double(), model.base_logit().double(), model.log_trust.exp().double()
    values, log_prior = model.map_values(places.points).double(), places.log_prior.double()
    average_map = log_prior.exp() @ values
    # A feature's evidence for a place, in nats, compared with the average place under the prior. Together with the prior it is the posterior.
    strength = trust * (logits - base)
    evidence = lambda where: strength * (values[where] - average_map)
    rebuilt = (strength @ (values - average_map).T + log_prior).log_softmax(1)
    log_posterior = scored["posterior"]["ours"][rows].double()
    likely_enough = log_posterior > np.log(1e-6)
    print(f"CHECK evidence + prior against the model's posterior: log P differs by at most {(rebuilt - log_posterior)[likely_enough].abs().max():.5f} where P > 1e-6, "
          f"P by at most {(rebuilt.exp() - log_posterior.exp()).abs().max():.6f}", flush=True)
    posterior, softmax = log_posterior.exp(), scored["posterior"]["softmax"][rows].exp()
    guess, true_place = scored["guesses"]["ours T=2"][rows], (points @ places.points.double().T).argmax(1)
    at_guess, at_truth = evidence(guess), evidence(true_place)

    drawn = data.points[data.draws.unique().cuda()].double()
    # float64, because near 1 a float32 cosine only resolves about 2 km.
    nearest = EARTH_RADIUS_KM * torch.stack([(drawn @ point).amax() for point in points]).clamp(max=1).arccos()
    usual = scored["expected"]["ours"][scored["gate_rows"]]
    group_of = np.repeat(list(scored["sample"]), [len(part) for part in scored["sample"].values()])

    photos, used = [], set()
    for i, row in enumerate(rows.tolist()):
        for_guess, against, info = at_guess[i].topk(number_for), (-at_guess[i]).topk(number_against), labels.iloc[row]
        lists = {"for": for_guess.indices.tolist(), "against": [f for f, v in zip(against.indices.tolist(), against.values) if v > 0], "truth": []}
        if guess[i] != true_place[i]:
            lists["truth"] = (at_truth[i] - at_guess[i]).topk(number_truth).indices.tolist()
        listed = dict.fromkeys(sum(lists.values(), []))
        used |= set(listed)
        gate = torch.sigmoid(logits[i])
        likely = (posterior[i] > 5e-4).nonzero().ravel()
        likely = likely[posterior[i, likely].argsort(descending=True)]
        sums = lambda part: [clean(part[:broad].sum(), 6), clean(part[broad:].sum(), 6)]
        expected = scored["expected"]["ours"][row]
        photos.append({
            "id": str(info["id"]), "group": str(group_of[i]), "known": bool(scored["known"][row]), "at": [round(info["longitude"], 4), round(info["latitude"], 4)],
            "where": names.of_label(info), "country": names.countries.get(info["unique_country"], info["unique_country"] or "unknown country"), "continent": NAMES[points_to_continent(points[i][None].float()).item()],
            "nearestKm": clean(nearest[i]), "guess": guess[i].item(), "true": true_place[i].item(),
            "guesses": {name: guesses[row].item() for name, guesses in scored["guesses"].items()}, "published": scored["degrees"]["published"][row][::-1].round(4).tolist(),
            "km": {name: clean(km[row], 5) for name, km in scored["km"].items()}, "expected": round(float(expected)), "expectedSoftmax": round(float(scored["expected"]["softmax"][row])),
            "known%": round(100 * float((usual < expected).mean()), 1),
            "posterior": [[p, clean(posterior[i, p], 3), clean(softmax[i, p], 3)] for p in likely.tolist()],
            "p": {str(p): [clean(posterior[i, p], 3), clean(softmax[i, p], 3)] for p in {true_place[i].item(), *(guesses[row].item() for guesses in scored["guesses"].values())}},
            "softmaxTop": [[p.item(), clean(v, 3)] for v, p in zip(*softmax[i].topk(6))],
            "sumGuess": sums(at_guess[i]), "sumTrue": sums(at_truth[i]), "lists": lists,
            "features": [[f, clean(gate[f]), clean(at_guess[i, f], 4), clean(at_truth[i, f], 4)] for f in listed]})
    return photos, used


@torch.no_grad()
def describe_maps(scored, names, used, random_maps, random, handful):
    """{map: its picture, size and trust, and how its gate behaves on the random gate photos}, and the example photos to read."""
    data, model = scored["data"], scored["ours"].scorer.model
    broad, features, levels = len(model.maps.center), len(model.sae.decoder), model.small.levels
    # Shares of the Earth from even points. The broad maps need them in smaller pieces: 15 polygons each.
    earth, coarse = fibonacci_cells(200_000, "cuda"), fibonacci_cells(20_000, "cuda")
    area = EARTH_KM2 * torch.cat([sum(model.maps(b, BLUR_KM).sum(0) for b in coarse.split(2048)) / len(coarse), sum(model.small(b).sum(0) for b in earth.split(8192)) / len(earth)]).cpu()
    rows = scored["gate_rows"]
    member = torch.cat([model.map_values(batch) for batch in unit_points(scored["labels"])[rows].float().split(2048)])
    inside, gates = hard_map(member).cpu().numpy(), torch.sigmoid(scored["logits"][rows]).cpu().numpy()
    on, base, trust = gates > 0.5, torch.sigmoid(model.base_logit()).cpu(), model.log_trust.exp().cpu()

    # Which countries a broad map covers: 60,000 random training draws, weighted by the map. For a small cell: all its training photos.
    subset = data.statistics_rows[torch.from_numpy(random.choice(len(data.statistics_rows), 60_000, replace=False))]
    weight = torch.cat([model.maps(batch, BLUR_KM) for batch in data.points[subset.cuda()].split(2048)]).cpu().numpy()
    country_code, country_list = pd.factorize(names.country[subset.numpy()])
    level_cells = [torch.cat([nearest_cell(batch, centers) for batch in data.points.split(200_000)]).cpu().numpy() for centers in model.small.centers.split(levels)]
    small_names = [pd.DataFrame({"cell": cell, "code": names.code}).value_counts() for cell in level_cells]

    processor_model = load_geo_model({name: value.cpu() for name, value in model.state_dict().items()}, "cpu", list(levels))
    images, outlines = broad_images(processor_model), sum((cell_outlines(part.cpu()) for part in model.small.centers.split(levels)), [])
    average = lambda values, mask: clean(values[mask].mean()) if mask.any() else None
    maps, wanted = {}, set()
    for f in sorted(used | random_maps):
        gate, home, is_on = gates[:, f], inside[:, f], on[:, f]
        if is_on.sum() >= handful:
            rule, candidates = "on", is_on.nonzero()[0]
        else:
            rule, candidates = "top", np.argsort(-gate)[: len(gate) // 100]
        examples = random.choice(candidates, handful, replace=False).tolist()
        wanted |= {int(rows[r]) for r in examples}
        if f < broad:
            share = np.bincount(country_code, weight[:, f], len(country_list))
            level, label = None, [[country_list[c], clean(share[c] / share.sum())] for c in np.argsort(-share)[:4]]
        else:
            level = 0 if f - broad < levels[0] else 1
            cell = f - broad - (levels[0] if level else 0)
            counts = small_names[level].get(cell, pd.Series(dtype=int))
            label = [[names.names[code], clean(n / counts.sum())] for code, n in counts.head(3).items()]
        maps[f] = {"broad": f < broad, "random": f in random_maps, "used": f in used, "level": None if level is None else levels[level], "usual": clean(base[f]), "trust": clean(trust[f]), "km2": clean(area[f]), "label": label,
                   "nInside": int(home.sum()), "onInside": average(is_on, home), "onOutside": average(is_on, ~home), "gateInside": average(gate, home), "gateOutside": average(gate, ~home),
                   "nOn": int(is_on.sum()), "homeWhenOn": average(home, is_on), "rule": rule, "photos": [[int(rows[r]), clean(gate[r]), bool(home[r])] for r in examples],
                   "png" if f < broad else "outline": images[f] if f < broad else outlines[f - broad]}
    print(f"{len(maps)} maps on the page: {sum(f < broad for f in used)} broad and {sum(f >= broad for f in used)} small used by the sample", flush=True)
    return maps, wanted
