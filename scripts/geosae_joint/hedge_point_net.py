"""A small network that outputs a point: a blend of several hedged guesses plus an offset of its own, so it may land anywhere."""

import torch
from torch import nn
from torch.nn.functional import normalize

from hedge import GEOSCORE_KM, summaries
from hedge_anywhere import ARGMAX, BASELINE
from hedge_learn import Standardize, network
from polygon_regions import EARTH_RADIUS_KM

# The guesses it can blend, from bold to cautious.
KEY_RULES = [ARGMAX, BASELINE, ("best", "power", 0.5, 2.8, "anywhere"), ("best", "power", 1, 2.0, "anywhere"), ("best", "within", 2500, 2.0, "anywhere"), ("best", "power", 2, 2.0, "anywhere"), ("best", "power", 2, 4.0, "anywhere")]
SMOOTH_SCORES = {"GeoScore": lambda km: (-km / GEOSCORE_KM).exp(), "mean km": lambda km: -km / 3000, "mean square km": lambda km: -(km / 5000) ** 2}


def net_inputs(rules, places, extra=None):
    """(inputs, key points): the shape of the posterior, and where the key guesses are."""
    shape, _ = summaries(rules.evidence, rules.rows, places)
    keys = torch.stack([rules(rule) for rule in KEY_RULES], 1)
    apart = EARTH_RADIUS_KM * torch.einsum("pkx,pjx->pkj", keys, keys).clamp(-1, 1).arccos()
    parts = [shape, keys.flatten(1).float(), (apart[:, 1] / 1000).float()] + ([] if extra is None else [extra])
    return torch.cat(parts, 1), keys


class PointNet(nn.Module):
    def __init__(self, inputs, first_key, hidden=64, free=True):
        super().__init__()
        self.standardize, self.net, self.free = Standardize(inputs), network(inputs.shape[1], hidden, len(KEY_RULES) + 3, inputs.device), free
        self.start = nn.Parameter(4.0 * nn.functional.one_hot(torch.tensor(first_key), len(KEY_RULES)).float().to(inputs.device))

    def forward(self, inputs, keys):
        raw = self.net(self.standardize(inputs))
        weights = (self.start + raw[:, :-3]).softmax(1).double()
        point = (weights[:, :, None] * keys).sum(1)
        return normalize(point + raw[:, -3:].double() if self.free else point, dim=1)


def fit_point_net(inputs, keys, truth, score_name, free=True, steps=600, seed=0, decay=0.3):
    """Maximizes the score of the point itself. Starts from the key guess that does best on the training photos."""
    torch.manual_seed(seed)
    value = SMOOTH_SCORES[score_name]
    kilometers = lambda points, where: EARTH_RADIUS_KM * (points * where).sum(-1).clamp(-1 + 1e-12, 1 - 1e-12).arccos()
    first = value(kilometers(keys, truth[:, None])).mean(0).argmax().item()
    model = PointNet(inputs, first, free=free)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, 2 * (steps - step) / steps))
    for step in range(steps):
        rows = torch.randint(len(inputs), (1024,), device=inputs.device)
        loss = -value(kilometers(model(inputs[rows], keys[rows]), truth[rows])).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()
