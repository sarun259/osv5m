"""Hedged guesses: choose a point that is good on average over the whole posterior, not just the most likely cell.

    guess = argmax over candidates c of  sum over places y of  P(y)^(1/T) * exp(-distance(c, y) / L)

L sets how much a near miss counts. L -> 0 is the usual argmax. L = 1492.7 km maximizes the expected GeoScore. L -> infinity
minimizes the mean distance, which is the geometric median (exp(-d/L) becomes 1 - d/L). T > 1 flattens an overconfident posterior.
Every guess is the location of a training cell, so it can't be in the sea. A weighted mean on the sphere can: see sphere_mean.

This file holds the shared parts. hedge_fit.py chooses settings on seed 10, hedge_test.py applies them to seeds 20-22.
"""

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, OUTPUT, Data, distance_km, nearest_place  # first: makes the older folders importable
from joint import load_geo_model
from polygon_regions import EARTH_RADIUS_KM
from synthetic import to_unit

GEOSCORE_KM = 1492.7
TEMPERATURES = [0.7, 1.0, 1.4, 1.7, 2.0, 2.4, 2.8, 4.0, 5.6, 8.0]
LENGTHS = [0, 50, 100, 200, 400, 750, GEOSCORE_KM, 3000, 6000, 12000, np.inf]  # km; 0 is argmax, inf the geometric median
RUNS = {"maps": "final_s{seed}j/maps_joint_seed{seed}", "maps more": "final_s{seed}m/maps_joint_more_seed{seed}",
        "softmax": "final_s{seed}t/softmax_tuned_seed{seed}", "softmax more": "final_s{seed}m/softmax_tuned_more_seed{seed}"}
DEVELOPMENT_RUNS = {"maps": "people2/joint_seed10", "softmax": "people2/softmax_tuned_seed10"}


class Evidence:
    """The parts of a model's log posterior for all held-out photos: {name: (photos, places)}. Their sum + log prior is the posterior."""

    @torch.no_grad()
    def __init__(self, run, data):
        saved = torch.load(OUTPUT / f"{run}.pt", map_location=data.device, weights_only=True)
        own_encodings = OUTPUT / f"{run}-encodings.pt"
        assert own_encodings.exists() == ("encoder" in saved)
        held = (torch.load(own_encodings, map_location="cpu", weights_only=True, mmap=True)["held"].to(data.device) if own_encodings.exists() else data.held).float()
        assert len(held) == len(data.held)
        state, self.log_prior = saved["model"], data.places.log_prior
        if saved["config"]["head"] == "softmax":
            self.parts = {"head": (held - state["input_mean"]) / state["input_scale"] @ state["weight"].T + state["bias"]}
            return
        model = load_geo_model(state, data.device, saved["levels"])
        values, sae = model.map_values(data.places.points), model.sae
        logits = torch.cat([sae.gate_logits(sae.normalize(batch)) for batch in held.split(4096)])
        strength = (logits - model.base_logit()) * model.log_trust.exp()
        sizes = [len(model.maps.center), *model.small.levels]
        assert sum(sizes) == strength.shape[1]
        self.parts = {name: s @ v.T for name, s, v in zip(["broad", "medium", "small"], strength.split(sizes, 1), values.split(sizes, 1))}

    def log_posterior(self, rows, scale=1.0, scales=None):
        """scale multiplies everything (1/T). scales: a separate factor per part and for "prior", instead."""
        scales = scales or dict.fromkeys([*self.parts, "prior"], scale)
        return (sum(scales[name] * part[rows] for name, part in self.parts.items()) + scales["prior"] * self.log_prior).log_softmax(1)


def kilometers_between(first, second):
    """All pairs. In float64: between nearby points a float32 cosine is off by up to 4 km, enough to change some hedged guesses."""
    first, second = (torch.nn.functional.normalize(points.double(), dim=1) for points in [first, second])
    return (EARTH_RADIUS_KM * (first @ second.T).clamp(-1, 1).arccos()).float()


def kernel(kilometers, length):
    """How good a guess is at each distance. For infinite length, only the order of the guesses matters."""
    return -kilometers / 1e4 if np.isinf(length) else (-kilometers / length).exp()


def hedged(probability, kernels, batch_size=4096):
    """Best candidate per photo. kernels: (places, candidates), or None for argmax."""
    if kernels is None:
        return probability.argmax(1)
    return torch.cat([(batch @ kernels).argmax(1) for batch in probability.split(batch_size)])


def sphere_mean(probability, points, k):
    """The naive average: the weighted mean of the k most likely places, pushed back onto the sphere."""
    top = probability.topk(min(k, len(points)), dim=1)
    return torch.nn.functional.normalize((top.values[..., None] * points[top.indices]).sum(1), dim=1)


def sweep(evidence, rows, places, temperatures=TEMPERATURES, lengths=LENGTHS):
    """Guessed place for every photo and setting: (photos, temperatures, lengths)."""
    apart = kilometers_between(places.points, places.points)
    kernels = [kernel(apart, length) if length else None for length in lengths]
    guesses = []
    for temperature in temperatures:
        probability = evidence.log_posterior(rows, 1 / temperature).exp()
        guesses.append(torch.stack([hedged(probability, k) for k in kernels], 1))
    return torch.stack(guesses, 1)


def true_kilometers(data, rows):
    """(photos, places) distance from each photo to each possible guess."""
    return kilometers_between(held_points(data)[rows], data.places.points)


def held_points(data):
    table = data.held_metadata
    return to_unit(*(torch.tensor(table[c].to_numpy(), dtype=torch.float64) for c in ["latitude", "longitude"])).to(data.device)


def score(kilometers):
    return 5000 * (-kilometers / GEOSCORE_KM).exp()


def photo_groups(data, seed, exclude_seed=None):
    """"new", "familiar" or "" per held-out photo, by the same rules as final_compare.score_seed."""
    left_out = lambda creators, s: pd.util.hash_array(creators.astype("int64") + s) % 5 == 0
    extra = pd.read_parquet(OUTPUT / "extra_photos.parquet", columns=["creator_id"])["creator_id"].astype("float64").fillna(0).to_numpy()
    known = np.isin(data.held_creator, data.train_creator)
    only_extra = ~known & np.isin(data.held_creator, extra[~left_out(extra, seed)])
    is_test = np.zeros(len(data.held), bool)
    is_test[data.test.cpu().numpy()] = True
    group = np.select([~known & ~only_extra, known & is_test], ["new", "familiar"], "")
    group[data.held_creator == 0] = ""  # contributor not recorded
    if exclude_seed is not None:
        everyone = pd.read_parquet(GEOSAE / "data/train_extra.parquet", columns=["creator_id"])["creator_id"].to_numpy()
        seen = left_out(data.held_creator, exclude_seed) | ~np.isin(data.held_creator, everyone)
        group[(group == "new") & seen] = ""
    return group


def summaries(evidence, rows, places):
    """What a learned hedge gets to see: numbers that describe the shape of the posterior. (photos, features), and their names."""
    apart = kilometers_between(places.points, places.points)
    results = []
    entropy = lambda log_p: -(log_p.exp() * log_p).sum(1)
    for batch in rows.split(2048):
        log_p = evidence.log_posterior(batch)
        p, columns = log_p.exp(), {}
        top = p.topk(5, dim=1)
        mode = top.indices[:, 0]
        columns |= {"entropy": entropy(log_p), "log top": log_p.amax(1), "log top 5": top.values.sum(1).log(), "log effective places": -p.square().sum(1).log()}
        for radius in [250, 1000, 2500]:
            nearby = p @ (apart < radius).float()
            columns[f"mass {radius} km of mode"] = nearby.gather(1, mode[:, None])[:, 0]
            columns[f"best mass within {radius} km"] = nearby.amax(1)
        for temperature in [2, 4]:
            columns[f"entropy at T={temperature}"] = entropy(evidence.log_posterior(batch, 1 / temperature))
        for length in [400, GEOSCORE_KM, np.inf]:
            utility = p @ kernel(apart, length)
            columns[f"utility {length}"] = utility.amax(1)
            # How far does hedging move the guess?
            columns[f"log move {length}"] = apart[mode, utility.argmax(1)].log1p()
        columns["log prior of mode"] = places.log_prior[mode]
        if "broad" in evidence.parts:
            alone = {"broad": {"broad": 1, "medium": 0, "small": 0, "prior": 1}, "cells": {"broad": 0, "medium": 1, "small": 1, "prior": 1}}
            alone = {name: evidence.log_posterior(batch, scales=scales) for name, scales in alone.items()}
            columns |= {f"entropy {name}": entropy(log_q) for name, log_q in alone.items()}
            columns["log km between broad and cells"] = apart[alone["broad"].argmax(1), alone["cells"].argmax(1)].log1p()
            columns["broad's mass near mode"] = (alone["broad"].exp() * (apart[mode] < 1000)).sum(1)
            columns["cells' mass near mode"] = (alone["cells"].exp() * (apart[mode] < 1000)).sum(1)
        results.append(torch.stack(list(columns.values()), 1))
    return torch.cat(results), list(columns)


def nearest_training_km(guess_points, data):
    """Distance from each guess to the nearest training photo."""
    return EARTH_RADIUS_KM * torch.cat([(batch @ data.train_points.T).amax(1) for batch in guess_points.split(512)]).clamp(max=1).arccos()


def describe(guess_points, evidence, rows, data):
    """One row per photo with everything that gets reported. guess_points: (photos, 3), anywhere on Earth."""
    places = data.places
    kilometers = distance_km(torch.nn.functional.normalize(guess_points.double(), dim=1), held_points(data)[rows])
    near_mass = torch.cat([(evidence.log_posterior(r).exp() * (kilometers_between(g, places.points) < 500)).sum(1) for g, r in zip(guess_points.split(4096), rows.split(4096))])
    return pd.DataFrame({"km": kilometers.cpu().numpy(), "points": score(kilometers).cpu().numpy(),
                         "country": (places.country[nearest_place(guess_points, places)] == data.held_country[rows]).cpu().numpy(),
                         "mass within 500 km": near_mass.cpu().numpy(), "far from photos": (nearest_training_km(guess_points, data) > 200).cpu().numpy(),
                         # The model itself puts under 5% within 500 km: a compromise between regions, not a region.
                         "in between": (near_mass < 0.05).cpu().numpy()})


def summarize(photos):
    km = photos["km"]
    result = {"photos": len(photos), "GeoScore": photos["points"].mean(), "per person": photos.groupby("person")["points"].mean().mean(), "median km": km.median(), "mean km": km.mean()}
    result |= {f"<{limit} km": (km < limit).mean() for limit in [100, 250, 750]} | {">2500 km": (km > 2500).mean(), "country": photos["country"].mean()}
    return result | {name: photos[name].mean() for name in ["far from photos", "in between"]}
