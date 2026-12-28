"""Learned hedges: a small network reads the shape of the posterior and decides how to hedge this photo. Two kinds.

Picker:  chooses one of the (T, L) settings of the sweep. Trained on the exact GeoScore every setting would have got for each photo,
         by maximizing sum over settings of probability(setting | photo) * GeoScore(setting, photo).
Blender: predicts a separate 1/T for each kind of evidence, and mixing weights over kernels of several lengths L. Trained on
         the expected GeoScore, with the final argmax over candidates softened so that there is a gradient. Or it is trained on
         the likelihood of the true place alone, which makes it a calibrator, and its guess then uses the GeoScore kernel.
With constant inputs a Blender is a global hedge: one 1/T per kind of evidence for all photos.
"""

import numpy as np
import torch
from torch import nn

from hedge import GEOSCORE_KM, kernel, kilometers_between, score

BLEND_LENGTHS = [50, 200, 750, GEOSCORE_KM, 6000]


def network(inputs, hidden, outputs, device):
    layers = [nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, outputs)] if hidden else [nn.Linear(inputs, outputs)]
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers).to(device)


class Standardize(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("mean", features.mean(0))
        self.register_buffer("scale", features.std(0).clamp(min=1e-4))

    def forward(self, features):  # clamped, because familiar people or another model can be outside the range seen here
        return ((features - self.mean) / self.scale).clamp(-4, 4)


def fit_picker(features, points, weights=None, hidden=0, steps=600, decay=0.1, seed=0, learning_rate=3e-3):
    """points: (photos, settings) GeoScore of each setting. weights: how often to draw each photo. Returns features -> chosen setting."""
    torch.manual_seed(seed)
    standardize = Standardize(features)
    net = network(features.shape[1], hidden, points.shape[1], features.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=decay)
    # Only differences between settings matter, so remove each photo's own difficulty.
    gain = (points - points.mean(1, keepdim=True)) / 1000
    for step in range(steps):
        rows = torch.randint(len(features), (2048,), device=features.device) if weights is None else torch.multinomial(weights, 2048, replacement=True)
        choice = net(standardize(features[rows])).softmax(1)
        loss = -(choice * gain[rows]).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    net.eval()
    return lambda x: net(standardize(x)).argmax(1)


class Blender(nn.Module):
    def __init__(self, features, places, parts, hidden=0, constant=False):
        super().__init__()
        self.parts, self.constant, self.calibrator = [*parts, "prior"], constant, False
        self.standardize = Standardize(features)
        self.net = network(features.shape[1], hidden, len(self.parts) + len(BLEND_LENGTHS), features.device)
        self.start = nn.Parameter(torch.zeros(len(self.parts) + len(BLEND_LENGTHS), device=features.device))
        self.start.data[: len(self.parts)] = -np.log(2)  # T = 2
        apart = kilometers_between(places.points, places.points)
        self.register_buffer("kernels", torch.stack([kernel(apart, length) for length in BLEND_LENGTHS]))
        self.log_prior = places.log_prior

    def settings(self, features):
        """(photos, parts) factors 1/T, and (photos, lengths) mixing weights."""
        raw = self.start + (0 if self.constant else self.net(self.standardize(features)))
        raw = raw.expand(len(features), -1)
        return raw[:, : len(self.parts)].exp(), raw[:, len(self.parts):].softmax(1)

    def log_posterior(self, evidence, rows, features):
        factor, _ = self.settings(features)
        total = sum(factor[:, i, None] * evidence.parts[name][rows] for i, name in enumerate(self.parts[:-1]))
        return (total + factor[:, -1, None] * self.log_prior).log_softmax(1)

    def utilities(self, evidence, rows, features):
        probability, (_, mix) = self.log_posterior(evidence, rows, features).exp(), self.settings(features)
        if self.calibrator:
            return probability @ self.kernels[BLEND_LENGTHS.index(GEOSCORE_KM)]
        return sum(mix[:, i, None] * (probability @ k) for i, k in enumerate(self.kernels))

    @torch.no_grad()
    def guess(self, evidence, rows, features):
        return torch.cat([self.utilities(evidence, r, f).argmax(1) for r, f in zip(rows.split(2048), features.split(2048))])


def fit_blender(evidence, rows, features, kilometers, own_place, places, hidden=0, constant=False, likelihood=0.0, steps=400, decay=0.1, sharpness=30.0, seed=0, learning_rate=3e-3):
    """kilometers: (photos, places) from the true locations. likelihood: weight of -log P(true place); 1 means nothing else."""
    torch.manual_seed(seed)
    model = Blender(features, places, evidence.parts, hidden, constant)
    model.calibrator = likelihood == 1
    optimizer = torch.optim.AdamW([{"params": [model.start], "weight_decay": 0.0, "lr": 1e-2}, {"params": model.net.parameters()}], lr=learning_rate, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, 2 * (steps - step) / steps))
    for step in range(steps):
        batch = torch.randint(len(rows), (1024,), device=rows.device)
        loss = 0
        if likelihood < 1:
            utility = model.utilities(evidence, rows[batch], features[batch])
            best = utility.amax(1, keepdim=True)
            # In units of the photo's own spread. Without this, a lower T would win just by making the soft argmax harder.
            soft_guess = (sharpness * (utility - best) / (best - utility.median(1, keepdim=True).values).detach()).softmax(1)
            loss = -(1 - likelihood) * (soft_guess * score(kilometers[batch])).sum(1).mean() / 1000
        if likelihood > 0:
            loss = loss + likelihood * nn.functional.nll_loss(model.log_posterior(evidence, rows[batch], features[batch]), own_place[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()
