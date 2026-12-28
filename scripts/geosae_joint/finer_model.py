"""What finer places need beyond full_model.py: exact short distances in the targets, and guesses in one or two stages."""

import torch

import full_model
from full_data import FULL_RUN  # noqa: F401  first: makes the older folders importable
from hedge import GEOSCORE_KM
from polygon_regions import EARTH_RADIUS_KM

TEMPERATURES = [0.5, 0.7, 1.0, 1.2, 1.4, 1.7, 2.0, 2.4]
TWO_STAGE = [(region, within) for region in [1.0, 1.4, 2.0, 2.4] for within in [0.7, 1.0, 1.4, 2.0] if region != within]


def kilometers(first, second, batch_size=4096):
    """All pairs, computed in float64 from the chord, stored as float32."""
    unit = lambda points: torch.nn.functional.normalize(points.double(), dim=1)
    first, second = unit(first), unit(second)
    # |a - b|^2 = 2 - 2ab. In float64 its rounding error is below 0.2 m for points on Earth.
    return torch.cat([(2 * EARTH_RADIUS_KM * ((2 - 2 * batch @ second.T).clamp(min=0).sqrt() / 2).clamp(max=1).arcsin()).float() for batch in first.split(batch_size)])


def pair_kilometers(first, second):
    unit = lambda points: torch.nn.functional.normalize(points.double(), dim=1)
    return 2 * EARTH_RADIUS_KM * ((unit(first) - unit(second)).norm(dim=1) / 2).clamp(max=1).arcsin()


def soft_place_targets(points, places, smooth_km):
    """As in joint.py, but exact between neighboring places. smooth_km 0: only the nearest place counts."""
    apart = kilometers(points, places.points)
    if smooth_km == 0:
        return torch.nn.functional.one_hot(apart.argmin(1), len(places)).float()
    return (-apart / smooth_km + places.log_prior).softmax(dim=1)


def sum_over_maps(model, small_map_of_place):
    """Replaces model.place_scores by the same sum, faster. Per level a place lies in one small map only, so its evidence is looked up, not multiplied out.

    small_map_of_place: (levels, places) column numbers among all features.
    """
    broad = len(model.maps.center)

    def place_scores(logits, place_values, log_prior):
        evidence = (logits - model.base_logit()) * model.log_trust.exp()
        return evidence[:, :broad] @ place_values[:, :broad].T + sum(evidence[:, columns] for columns in small_map_of_place) + log_prior
    model.place_scores = place_scores


class Trainer(full_model.Trainer):
    """full_model.Trainer, with the faster sum."""

    def __init__(self, data, config, steps, **options):
        super().__init__(data, config, steps, **options)
        if config.head == "maps":
            assert not config.disks and self.place_small.sum(1).eq(len(config.cells)).all()
            first = [config.num_broad + sum(config.cells[:level]) for level in range(len(config.cells))]
            columns = torch.stack([part.argmax(1) + start for part, start in zip(self.place_small.split(list(config.cells), 1), first)])
            sum_over_maps(self.model, columns)
            self.place_small = self.place_small[:, :0]  # map_losses appends it to the broad maps' values


full_model.soft_place_targets = soft_place_targets  # Trainer.step looks it up there


class Guesser:
    """Turns log posteriors into guessed places. Rules: "argmax", "T=1.4", or "T=2/1": region flattened by 2, place inside its region by 1.

    All but argmax choose the place with the best expected GeoScore.
    """

    def __init__(self, places):
        self.places = places
        self.nearness = kilometers(places.points, places.points).div_(-GEOSCORE_KM).exp_()

    @torch.no_grad()
    def __call__(self, scores, rule):
        if rule == "argmax":
            return scores.argmax(1)
        temperatures = [float(t) for t in rule.removeprefix("T=").split("/")]
        if len(temperatures) == 1:
            return self.best((scores / temperatures[0]).softmax(1))
        flat_region, flat_within = temperatures
        region, count = self.places.region, int(self.places.region.max()) + 1
        probability = scores.softmax(1)
        add = lambda values: torch.zeros(len(values), count, device=values.device).index_add_(1, region, values)
        regions = add(probability).clamp(min=1e-30).pow(1 / flat_region)
        within = (scores / flat_within).softmax(1)
        return self.best((regions / regions.sum(1, keepdim=True))[:, region] * within / add(within).clamp(min=1e-30)[:, region])

    def best(self, probability):
        assert probability.isfinite().all()
        return torch.cat([(batch @ self.nearness).argmax(1) for batch in probability.split(1024)])


RULES = ["argmax", *(f"T={t:g}" for t in TEMPERATURES), *(f"T={a:g}/{b:g}" for a, b in TWO_STAGE)]
