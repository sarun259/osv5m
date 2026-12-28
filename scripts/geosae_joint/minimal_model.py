"""The GeoSAE of full_model.py on frozen encodings, plus optional losses that should make its learned maps minimal.

With the default options the losses are the current ones: rebuild, rebuild from maps, match the maps, Bayes location loss.
Every sum over features is divided by 256 instead of 1,024, because everything here is a quarter of the real size.
"""

import math
import time
from dataclasses import dataclass

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, normalize, one_hot, softplus

from common import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell  # first: makes the older folders importable
from continents import NAMES, points_to_continent
from geo_sae import NUM_CELLS, CellActivations, GateSAE
from grow_maps import BLUR_KM
from joint import GeoModel, soft_cross_entropy, soft_place_targets
from level_maps import LevelPolygons
from many_small import ManyConfig, Surroundings, make_small_maps, map_statistics
from polygon_regions import OFF_KM

CORNERS, WIDTH = 8, 256
OFF_LEVEL = -7.0


@dataclass
class MinConfig:
    num_broad: int = 128
    cells: tuple = (96, 384)
    regions: int = 15
    k: int = 128
    steps: int = 1500
    batch_size: int = 2048
    seed: int = 0
    map_weight: float = 1.0
    # Idea A, sparsity. Each is the weight of a penalty.
    gate_l1: float = 0.0  # gates on per photo
    broad_k: int = 0  # rebuild with at most this many learned-map features per photo. 0: only the overall limit k
    area: float = 0.0  # share of land inside a map
    count: float = 0.0  # number of regions of a map, each counted by its level
    # Idea A, consistency: a region pays rent if "gate on" means something else there than in the feature's main region
    rent: float = 0.0
    agree: float = 0.5  # no rent from this cosine up
    # Idea B: part of the map loss compares the inside of a map only with nearby photos.
    local: str = "none"  # "country": the rule of the small maps (Surroundings). "ring": photos up to ring_km outside the map's edge
    local_share: float = 0.5
    ring_km: float = 300.0
    ring_zero: bool = True  # in the ring the gate's target is 0, not the map's fading value
    # Other changes to the map loss
    inside_weight: float = 1.0  # cost of "off inside the map", relative to "on outside it"
    honest: bool = False  # the gate still has to match the map, but the map has to match how often the gate is on
    # "leak": the gate need not say whether the photo is inside the map. It only has to be on less often outside than inside (see leak()), so a
    # feature may be absent from most photos of its region. The map is fitted to how often the gate is on.
    match: str = "target"
    warmup: float = 0.0  # share of training without any map losses, which then grow over the next fifth
    from_maps_weight: float = 1.0  # rebuilding the encoding from the maps alone
    location_weight: float = 0.1
    # relocate() turns a region off by giving it a radius of 1 km. With its soft edge of 250 km, it still adds up to half its level around its center.
    # True: its level goes to about 0 as well.
    really_off: bool = False
    from_truth: bool = False  # diagnosis only: start at the true directions and regions, to see whether the losses keep them
    split: bool = False  # every 100 steps, a disagreeing group of regions moves to a feature of its own


def region_shapes(points, center, heading, radius):
    """PolygonRegions.signed_km as a plain function, so that one compiled version serves every model. radius: (features, regions, corners) in km."""
    center = normalize(center, dim=-1)
    east = normalize(heading - (heading * center).sum(-1, keepdim=True) * center, dim=-1)
    north = torch.linalg.cross(center, east)
    shape = (len(points), *center.shape[:2])
    along_center, along_east, along_north = (points @ v.reshape(-1, 3).T for v in [center, east, north])
    distance = EARTH_RADIUS_KM * torch.atan2((along_east.square() + along_north.square() + 1e-12).sqrt(), along_center)
    step = 2 * math.pi / CORNERS
    bearing = torch.atan2(along_north, along_east + 1e-12) % (2 * math.pi)
    corner = (bearing.detach() / step).long().clamp(max=CORNERS - 1)
    past = bearing - corner * step
    flat = radius.reshape(-1, CORNERS).T  # (corners, features * regions)
    first, second = flat.gather(0, corner), flat.gather(0, (corner + 1) % CORNERS)
    edge = first * second * math.sin(step) / (first * past.sin() + second * (step - past).sin())
    return (edge - distance).view(shape)


compiled_shapes = torch.compile(region_shapes)


def draw(maps, points):
    """Returns (map values, value of every region, distance to the map's edge in km). The distance is positive inside.

    Only regions with a level over half of the map's highest level count for the edge, as in the drawn map (hard_map).
    """
    radius = maps.corner_km()
    signed = compiled_shapes(points, maps.center, maps.heading, radius)
    level = torch.sigmoid(maps.level_logit)
    values = level * torch.sigmoid(signed / maps.log_falloff.exp().clamp(50.0, 1500.0))
    with torch.no_grad():
        exists = radius.mean(-1) > 20
        highest = (level * exists).amax(1, keepdim=True)
        active = exists & (level > highest / 2)
        edge = torch.where(active, signed, -1e5)
    return 1 - (1 - values).prod(-1), values, edge


def mismatch(logits, target, weight, group, inside_weight=1.0, floor=1e-2):
    """Cross-entropy of gate and target divided by what a gate ignoring the photo would get, per feature. 1: useless, 0: perfect.

    weight: (photos, features) or None. group: "ignoring the photo" still knows the photo's group (its continent), or None.
    """
    wrong = binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=logits.new_tensor(inside_weight))
    weight = torch.ones_like(logits) if weight is None else weight
    total = weight.sum(0).clamp(min=1e-6)
    member = one_hot(group, len(NAMES)).float() if group is not None else torch.ones(len(logits), 1, device=logits.device)
    size = member.T @ weight
    share = ((member.T @ (weight * target)) / size.clamp(min=1e-6)).clamp(1e-4, 1 - 1e-4)
    # Best constant answer when inside photos count inside_weight, and its cost. For inside_weight = 1 that is the entropy.
    constant = inside_weight * share / (inside_weight * share + 1 - share)
    entropy = -(inside_weight * share * constant.log() + (1 - share) * (1 - constant).log())
    return (weight * wrong).sum(0) / total / ((size * entropy).sum(0) / total).clamp(min=floor)


def leak(gates, inside, outside):
    """2 * rate outside / (rate outside + rate inside), per feature. 0: never on outside, 1: on equally often.

    A ratio, so turning a gate down everywhere gains nothing. inside, outside: (photos, features) weights.
    """
    rate_in = (gates * inside).sum(0) / inside.sum(0).clamp(min=1e-3)
    rate_out = (gates * outside).sum(0) / outside.sum(0).clamp(min=1e-3)
    return 2 * rate_out / (rate_out + rate_in + 1e-4)


class RegionMeaning:
    """What "gate on" means in each region: mean encoding of on photos minus mean encoding of off photos of the same region.

    Both means are over one region, so its country and landscape cancel. Encodings are whitened, so that common variation (countries,
    scenes) doesn't dominate the cosine.
    """

    def __init__(self, features, regions, encodings, device, keep=0.98):
        self.keep, self.shape = keep, (features, regions)
        covariance = torch.cov(encodings.T).double()
        size = len(covariance)
        covariance = 0.95 * covariance + 0.05 * covariance.diagonal().mean() * torch.eye(size, device=device, dtype=torch.float64)
        values, vectors = torch.linalg.eigh(covariance)
        self.whiten = (vectors * values.rsqrt() @ vectors.T).float()
        self.on, self.all = torch.zeros(2, features * regions, size, device=device)
        self.count_on, self.count_all = torch.zeros(2, features * regions, device=device)

    def add(self, x, gates, inside):
        """inside: (photos, features, regions) bool."""
        inside = inside.flatten(1).float()
        on = inside * gates.repeat_interleave(self.shape[1], 1)
        x = x @ self.whiten
        for total, new in [(self.on, on.T @ x), (self.all, inside.T @ x), (self.count_on, on.sum(0)), (self.count_all, inside.sum(0))]:
            total.mul_(self.keep).add_(new)

    def forget(self, moved):
        feature, region = moved
        row = feature * self.shape[1] + region
        for total in [self.on, self.all, self.count_on, self.count_all]:
            total[row] = 0

    def agreement(self, least=30):
        """(features, regions): cosine with the feature's main region, 1 where there is too little to go on. Also the directions and the main region.

        The main region is the one that agrees with the most on photos.
        """
        off_count = self.count_all - self.count_on
        direction = self.on / self.count_on.clamp(min=1)[:, None] - (self.all - self.on) / off_count.clamp(min=1)[:, None]
        known = (self.count_on >= least) & (off_count >= least)
        direction = (normalize(direction, dim=1) * known[:, None]).view(*self.shape, -1)
        cosine = direction @ direction.transpose(1, 2)
        mass = (self.count_on * known).view(self.shape)
        main = (cosine.clamp(min=0) @ mass[..., None])[..., 0].argmax(1)
        agree = cosine[torch.arange(self.shape[0], device=main.device), main]
        return torch.where(known.view(self.shape), agree, 1.0), direction, main


def new_model(made, config):
    train = ~made.is_held
    points, x = made.points[train], made.encodings[train]
    small = make_small_maps(points, ManyConfig(cells=config.cells, seed=config.seed))
    sae = GateSAE(x.shape[1], config.num_broad + len(small.centers), config.k, tied=True).to(made.device)
    sae.input_mean.copy_(x.mean(0))
    sae.input_scale.copy_(x.var(0).mean().sqrt())
    starts = points[torch.randint(len(points), (config.num_broad, config.regions), device=made.device)]
    maps = LevelPolygons(config.num_broad, config.regions, CORNERS, starts, 800.0, 2500.0).to(made.device)
    if config.from_truth:
        start_at_truth(sae, maps, made)
    return GeoModel(sae, maps, small, 0.05, 0.5)


@torch.no_grad()
def start_at_truth(sae, maps, made):
    features = min(len(maps.center), made.world.features)
    sae.decoder[:features] = made.directions[:features]
    # A present feature adds 1 / input_scale along its direction, so its gate logit starts at about 3, and at -3 without it.
    sae.log_gain[:features], sae.encoder_bias[:features] = (6 * sae.input_scale).log(), -3.0
    sae.log_size[:features] = -sae.input_scale.log()
    maps.log_radius[:features], maps.level_logit[:features] = math.log(OFF_KM), OFF_LEVEL
    for g in range(features):
        places = (made.owner == g).nonzero().ravel()
        maps.center[g, : len(places)] = made.centers[places]
        maps.log_radius[g, : len(places)] = made.radius[places].log()[:, None]
        maps.level_logit[g, : len(places)] = made.rate[g].logit()
        maps.log_falloff[g, : len(places)] = made.fade_km[g].clamp(min=50).log()


class Places:
    """Candidate answers of the location loss: 320 km cells with training photos, at the mean of their photos."""

    def __init__(self, points):
        _, place, photos = nearest_cell(points, fibonacci_cells(NUM_CELLS, points.device)).unique(return_inverse=True, return_counts=True)
        self.points = normalize(torch.zeros(len(photos), 3, device=points.device).index_add_(0, place, points), dim=1)
        self.log_prior = (photos / photos.sum()).log()


def split_features(model, meaning, optimizer, agree):
    """Where some regions disagree with a feature's main region, move them to the most redundant feature, which starts from their own meaning."""
    agreement, direction, main = meaning.agreement()
    mass = meaning.count_on.view(meaning.shape)
    odd = agreement < agree
    minority = (mass * odd).sum(1)
    maps, sae = model.maps, model.sae
    # Most redundant: decoder direction closest to another feature's, or a feature whose gate is hardly ever on.
    broad = len(main)
    cosine = (sae.decoder[:broad] @ sae.decoder[:broad].T).fill_diagonal_(0)
    spare = torch.where(mass.sum(1) < 0.2 * mass.sum(1).median(), 2.0, cosine.amax(1)).argsort(descending=True).tolist()
    done = 0
    for f in minority.argsort(descending=True)[:4].tolist():  # few at a time, as each needs a while to settle
        rows = odd[f].nonzero().ravel()
        target = next((s for s in spare if s != f), None)
        if minority[f] < 0.15 * mass[f].sum() or target is None:
            continue
        spare.remove(target)
        for name in ["center", "heading", "log_radius", "level_logit", "log_falloff"]:
            values = getattr(maps, name).data
            values[target] = values[f]
        keep = torch.ones(meaning.shape[1], dtype=torch.bool, device=main.device)
        keep[rows] = False
        maps.log_radius.data[target, keep], maps.log_radius.data[f, rows] = math.log(OFF_KM), math.log(OFF_KM)
        # The whitened mean difference, whitened once more, is Fisher's linear detector.
        start = normalize((direction[f, rows] * mass[f, rows, None]).sum(0) @ meaning.whiten, dim=0)
        sae.decoder.data[target] = start
        for name in ["log_gain", "encoder_bias", "log_size"]:
            getattr(sae, name).data[target] = getattr(sae, name).data[f]
        for parameter in [*maps.parameters(), *sae.parameters()]:
            if parameter in optimizer.state and len(parameter) >= broad:
                for name in ["exp_avg", "exp_avg_sq"]:
                    optimizer.state[parameter][name][[f, target]] = 0
        every = torch.arange(meaning.shape[1], device=main.device)
        meaning.forget((torch.full_like(every, f), every)), meaning.forget((torch.full_like(every, target), every))
        done += 1
    return done
