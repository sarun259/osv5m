"""Guesses that may land anywhere on Earth, the sea included, and what they are good for.

A rule turns a posterior into a point. It is written as a tuple, so that rules can be chosen on seed 10, saved, and applied unchanged:

    ("best", kind, size, T, where)  the point c that maximizes sum_y P(y)^(1/T) * u(distance(c, y)). where: "cells" or "anywhere". The kinds of u:
                                    exp     exp(-d / size)             size 1492.7 is the expected GeoScore
                                    power   -d^size                    1: geometric median, 2: the mean, near 0: the biggest cell, large: the middle of the range
                                    within  1 if d < size, else 0      (with a soft edge)
                                    gauss   exp(-d^2 / 2 size^2)       the top of a cluster; clusters only merge if they are closer than about 2 * size
    ("mean", kind, size, T)         weighted mean on the sphere of the top `size` cells, or of the fewest cells that hold a share `size`
    ("cluster", size, T)            the ball of radius `size` with the most probability, then the mean inside that ball only
    ("shrink", target, alpha)       from the T = 2 expected-GeoScore cell, a share alpha of the way to the posterior's mean, median or a fixed point
    ("fixed", x, y, z)              the same point for every photo
"""

import numpy as np
import torch
from torch.nn.functional import normalize

from hedge import GEOSCORE_KM, Evidence, kilometers_between, sphere_mean
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells

BASELINE = ("best", "exp", GEOSCORE_KM, 2.0, "cells")
ARGMAX = ("mean", "top", 1, 1.0)
EDGE_KM = 50  # softness of a threshold: the photos of a cell are spread around its center
# Every score is per photo and higher is better, so that gains read the same way. RMS is reported as the root of its mean.
SCORES = {"GeoScore": lambda km: 5000 * np.exp(-km / GEOSCORE_KM), "mean km": lambda km: -km, "mean square km": lambda km: -(km / 1000) ** 2, "<750 km": lambda km: 100.0 * (km < 750),
          "<2500 km": lambda km: 100.0 * (km < 2500), "<5000 km": lambda km: 100.0 * (km < 5000)}


def usefulness(kilometers, kind, size):
    if kind == "exp":
        return (-kilometers / size).exp()
    if kind == "power":
        return -(kilometers / 1000).clamp(min=1e-6) ** size
    if kind == "within":
        return ((size - kilometers) / EDGE_KM).sigmoid()
    if kind == "gauss":
        return (-0.5 * (kilometers / size) ** 2).exp()
    raise ValueError(kind)


class Searcher:
    """Finds the best point for many photos: first all candidates of a global grid, then smaller and smaller steps around the winner."""

    def __init__(self, places, device="cuda"):
        self.places = normalize(places.points.double(), dim=1)
        everywhere = torch.cat([self.places, normalize(fibonacci_cells(20_000, device).double(), dim=1)])  # every 160 km
        self.candidates = {"cells": self.places, "anywhere": everywhere}
        self.kilometers = {name: kilometers_between(self.places, points) for name, points in self.candidates.items()}

    def best(self, probability, kind, size, where):
        """Returns (points, whether each photo's posterior was better served off the cells is up to the caller)."""
        values = usefulness(self.kilometers[where], kind, size)
        start = torch.cat([(batch @ values).argmax(1) for batch in probability.split(2048)])
        points = self.candidates[where][start]
        return points if where == "cells" else torch.cat([self.refine(p, batch, kind, size) for p, batch in zip(points.split(512), probability.split(512))])

    def expected(self, points, probability, kind, size):
        """Expected usefulness of (photos, options, 3) points. Only the 400 most likely cells of each photo count, to save memory."""
        top = probability.topk(400, dim=1)
        cosine = torch.einsum("pox,pcx->poc", points, self.places[top.indices]).clamp(-1, 1)
        return (usefulness(EARTH_RADIUS_KM * cosine.arccos(), kind, size) * top.values[:, None]).sum(2)

    def refine(self, points, probability, kind, size):
        for step in [80, 80, 40, 40, 20, 20, 10]:
            pole = torch.where(points[:, 2:].abs() < 0.9, torch.tensor([[0.0, 0.0, 1.0]], device="cuda", dtype=torch.float64), torch.tensor([[1.0, 0.0, 0.0]], device="cuda", dtype=torch.float64))
            east = normalize(torch.linalg.cross(pole, points), dim=1)
            north = torch.linalg.cross(points, east)
            angle = torch.arange(8, device="cuda", dtype=torch.float64) * torch.pi / 4
            offsets = (angle.cos()[None, :, None] * east[:, None] + angle.sin()[None, :, None] * north[:, None]) * step / EARTH_RADIUS_KM
            options = torch.cat([points[:, None], normalize(points[:, None] + offsets, dim=2)], 1)
            points = options[torch.arange(len(points), device="cuda"), self.expected(options, probability, kind, size).argmax(1)]
        return points


class Rules:
    """Applies rules to one model's posterior of some photos, keeping what several rules share."""

    def __init__(self, evidence, rows, places, searcher=None):
        self.evidence, self.rows, self.searcher = evidence, rows, searcher or Searcher(places)
        self.saved = {}

    def probability(self, temperature):
        if temperature not in self.saved:
            self.saved[temperature] = self.evidence.log_posterior(self.rows, 1 / temperature).exp()
        return self.saved[temperature]

    def __call__(self, rule):
        places, (family, *options) = self.searcher.places, rule
        if family == "best":
            kind, size, temperature, where = options
            return self.searcher.best(self.probability(temperature), kind, size, where)
        if family == "mean":
            kind, size, temperature = options
            probability = self.probability(temperature).double()
            if kind == "share":
                ordered = probability.sort(1, descending=True)
                keep = ordered.values.cumsum(1) - ordered.values < size
                probability = torch.zeros_like(probability).scatter_(1, ordered.indices, ordered.values * keep)
                size = len(places)
            return torch.cat([sphere_mean(batch, places, size) for batch in probability.split(2048)])
        if family == "cluster":
            size, temperature = options
            near, probability = (self.searcher.kilometers["cells"] < size).float(), self.probability(temperature)
            center = torch.cat([(batch @ near).argmax(1) for batch in probability.split(2048)])
            return normalize((probability * near[center]).double() @ places, dim=1)
        if family == "shrink":
            target, alpha = options
            goals = {"mean": ("mean", "share", 1.0, 2.0), "median": ("best", "power", 1, 2.0, "anywhere")}
            return normalize((1 - alpha) * self(BASELINE) + alpha * (self(goals[target]) if isinstance(target, str) else self(target)), dim=1)
        if family == "fixed":
            return torch.tensor(options, device="cuda", dtype=torch.float64).expand(len(self.rows), 3)
        raise ValueError(rule)


def error_km(points, truth):
    return (EARTH_RADIUS_KM * (normalize(points.double(), dim=1) * truth).sum(1).clamp(-1, 1).arccos()).cpu().numpy()


class EvidenceWithGates(Evidence):
    """Also keeps how sure the surest small gate is, compared with its usual rate: near 0 if no small map recognizes the photo."""

    def __init__(self, run, data):
        super().__init__(run, data)
        from common import OUTPUT
        from joint import load_geo_model
        saved = torch.load(OUTPUT / f"{run}.pt", map_location=data.device, weights_only=True)
        held = torch.load(OUTPUT / f"{run}-encodings.pt", map_location="cpu", weights_only=True, mmap=True)["held"].to(data.device).float()
        with torch.no_grad():
            model = load_geo_model(saved["model"], data.device, saved["levels"])
            broad = len(model.maps.center)
            self.small_gate = torch.cat([model.sae.gate_logits(model.sae.normalize(batch))[:, broad:].amax(1) for batch in held.split(4096)]).sigmoid()


def information(evidence, rows, searcher):
    """How much the model claims to know, without looking at the truth. {name: (photos,)}, higher always means more information."""
    log_p, log_flat = evidence.log_posterior(rows), evidence.log_posterior(rows, 0.5)
    nearness = usefulness(searcher.kilometers["cells"], "exp", GEOSCORE_KM)
    result = {"expected GeoScore": 5000 * (log_flat.exp() @ nearness).amax(1), "minus entropy": (log_flat.exp() * log_flat).sum(1),
              # How far the posterior moved from the prior, in nats.
              "nats from prior": (log_p.exp() * (log_p - evidence.log_prior)).sum(1), "surest small gate": evidence.small_gate[rows]}
    return {name: value.cpu().numpy() for name, value in result.items()}
