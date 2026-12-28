"""Train an encoder's last blocks, a GeoSAE and its maps together, with Bayes' rule on the maps in the loss.

  L_f(photo)  gate logit of feature f: is this photo inside map f?
  m_f(place)  the feature's map, 0 to 1. b_f = logit(share of training photos inside map f)
  log P(place | photo) = log prior(place) + sum_f w_f m_f(place) (L_f(photo) - b_f) + constant

w_f >= 0 says how far to trust feature f: independent features would have w_f = 1, near-copies must share.

loss = reconstruction + map mismatch + reconstruction from maps          (the existing GeoSAE, many_small.train_many)
     + location_weight * -log P(true place | photo)
     + drift_weight * |encoding - original CLIP encoding|^2              (only when the encoder is trained)

Cost per step: maps at (batch + 2,897 places) points, and a (batch x features) @ (features x places) product, 2e10 operations.
"""

import math
import time
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from common import nearest_place  # first: makes the older folders importable
from grow_maps import BLUR_KM
from level_maps import LevelPolygons
from many_small import ManyConfig, SmallMaps, Surroundings, make_small_maps, map_statistics
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell
from trainer import MAP_LEARNING_RATE, map_share_within_continents

from continents import points_to_continent
from geo_sae import NUM_CELLS, CellActivations, GateSAE


@dataclass
class JointConfig:
    head: str = "maps"  # "maps": Bayes on the GeoSAE's maps. "softmax": a free linear layer from the encoding to places, no SAE
    location_weight: float = 0.1
    map_weight: float = 1.0
    reconstruction_weight: float = 1.0
    # Location loss weight of a photo: (photos the same person has in that place) ** -people_power. 0: all equal, 1: all people
    # equal. Above 0, memorizing one busy contributor's roads or camera pays less.
    people_power: float = 0.0
    learn_maps: bool = True  # False: broad maps stay at their random start
    location_shapes_maps: bool = True  # False: the location loss trains gates and trust, but can't redraw maps to suit itself
    start_trust: float = 0.05  # initial w_f of broad maps, which overlap a lot
    start_trust_small: float = 0.5  # and of small ones. Both from fitting w_f to finished models in posthoc.py
    learn_base: bool = False  # also learn a correction to b_f, for gates that are systematically over- or underconfident
    smooth_km: float = 30.0  # nearby places count as partly right, with weight exp(-distance / smooth_km)
    num_broad: int = 512
    disks: tuple = ((250, 1536),)
    cells: tuple = ()  # small maps from k-means cells: how many, per level
    k: int = 512
    train_blocks: int = 0  # how many of the encoder's last blocks to train. 0 uses saved encodings
    encoder_lr: float = 2e-5
    drift_weight: float = 0.0
    epochs: float = 30
    batch_size: int = 4096
    learning_rate: float = 1e-3
    head_decay: float = 1.0  # AdamW weight decay, only for the softmax head
    warm: bool = False  # starting from a trained model: no ramp, no moving of map regions
    seed: int = 0


class GeoModel(nn.Module):
    """Gates, maps and trust. `encoder` is None when encodings are given directly."""

    def __init__(self, sae, maps, small, start_trust=1.0, start_trust_small=1.0):
        super().__init__()
        self.sae, self.maps, self.small = sae, maps, small
        features = len(sae.decoder)
        self.log_trust = nn.Parameter(torch.full((features,), math.log(start_trust_small), device=sae.decoder.device))
        self.log_trust.data[: len(maps.center)] = math.log(start_trust)
        self.base_shift = nn.Parameter(torch.zeros(features, device=sae.decoder.device))
        self.register_buffer("inside_share", torch.full((features,), 0.03, device=sae.decoder.device))

    def base_logit(self):
        return self.inside_share.clamp(1e-5, 1 - 1e-5).logit() + self.base_shift

    def map_values(self, points):
        return torch.cat([self.maps(points, BLUR_KM), self.small(points)], dim=1)

    def place_scores(self, logits, place_values, log_prior):
        evidence = (logits - self.base_logit()) * self.log_trust.exp()
        return evidence @ place_values.T + log_prior

    @torch.no_grad()
    def measure_inside_share(self, points):
        self.inside_share.copy_(sum(self.map_values(b).sum(0) for b in points.split(4096)) / len(points))


def soft_place_targets(points, places, smooth_km):
    """(photos, places), rows sum to 1. Weighted by the prior, so dense areas aren't favored for having more places nearby."""
    kilometers = EARTH_RADIUS_KM * (points @ places.points.T).clamp(-1, 1).arccos()
    return (-kilometers / smooth_km + places.log_prior).softmax(dim=1)


def soft_cross_entropy(scores, targets, weights):
    return -((targets * scores.log_softmax(dim=1)).sum(1) * weights).mean()


def new_geo_model(config, encodings, points):
    device = points.device
    small = make_small_maps(points, ManyConfig(disks=config.disks, cells=config.cells, seed=config.seed))
    sae = GateSAE(encodings.shape[1], config.num_broad + len(small.centers), config.k, tied=True).to(device)
    sample = encodings[torch.randperm(len(encodings), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(dim=0))
    sae.input_scale.copy_(sample.var(dim=0).mean().sqrt())
    maps = LevelPolygons(config.num_broad, 15, 8, points[torch.randint(len(points), (config.num_broad, 15), device=device)], 800.0, 2500.0).to(device)
    return GeoModel(sae, maps, small, config.start_trust, config.start_trust_small)


def load_geo_model(state, device, levels):
    """Rebuild a GeoModel from its state_dict."""
    state = {k: v.to(device) for k, v in state.items()}
    features, dims = state["sae.decoder"].shape
    broad = len(state["maps.center"])
    small = SmallMaps(state["small.centers"], state["small.radius_km"], levels)
    maps = LevelPolygons(broad, 15, 8, state["maps.center"], 800.0, 2500.0).to(device)
    model = GeoModel(GateSAE(dims, features, 512, tied=True).to(device), maps, small)
    model.load_state_dict(state)
    return model


def train_joint(data, config, encodings=None, start=None, encoder=None, token_batches=None, log=print):
    """Returns (GeoModel or linear layer, encoder). `encodings` replaces the original CLIP ones, for all of data.pool.

    token_batches(cache rows, batch_size): iterator of (cache rows, hidden states), needed when the encoder is trained.
    Batches are drawn from data.pool. Fixed statistics (map sizes, entropies) use the training photos.
    """
    torch.manual_seed(config.seed)
    device, points, places = data.device, data.train_points, data.places
    original = data.pool if encodings is None else encodings
    pool_points, pool_country = data.pool_points, data.pool_country
    batches = len(points) // config.batch_size
    steps = int(config.epochs * batches)
    tuned = config.train_blocks > 0

    if config.head == "softmax":
        mean, scale = original[::4].float().mean(0), original[::4].float().std(0).clamp(min=1e-3)
        head = nn.Linear(original.shape[1], len(places), device=device) if start is None else start
        nn.init.zeros_(head.weight) if start is None else None
        head.register_buffer("input_mean", mean) if start is None else None
        head.register_buffer("input_scale", scale) if start is None else None
        model, groups = head, [{"params": [head.weight], "lr": config.learning_rate, "weight_decay": config.head_decay}, {"params": [head.bias], "lr": config.learning_rate}]
    else:
        model = new_geo_model(config, original, points) if start is None else start
        sae, maps, small, broad = model.sae, model.maps, model.small, len(model.maps.center)
        model.measure_inside_share(points)
        continent, cells = points_to_continent(pool_points), fibonacci_cells(NUM_CELLS, device)
        image_cell, statistics = nearest_cell(pool_points, cells), CellActivations(NUM_CELLS, broad, device)
        surroundings = Surroundings(small, points, data.train_country)
        world_entropy, compared_share, local_entropy, _ = map_statistics(small, surroundings, points, data.train_country, continent[: len(points)] if len(pool_points) == len(points) else points_to_continent(points))
        compiled = torch.compile(maps.forward)
        factor = config.learning_rate / 1e-3
        groups = [{"params": list(sae.parameters()), "lr": config.learning_rate}, {"params": [model.log_trust], "lr": 5 * config.learning_rate}]
        if config.learn_base:
            groups.append({"params": [model.base_shift], "lr": 5 * config.learning_rate})
        if config.learn_maps:
            groups.append({"params": list(maps.parameters()), "lr": MAP_LEARNING_RATE["levels"] * factor})
        place_small = small(places.points)
    if tuned:
        groups.append({"params": [p for p in encoder.parameters() if p.requires_grad], "lr": config.encoder_lr})
    optimizer = torch.optim.AdamW(groups, eps=1e-8, weight_decay=0.0)
    warmup = 200 if tuned else 1  # a pretrained encoder is easily damaged by Adam's large first steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (step + 1) / warmup, (steps - step) / ((0.8 if tuned else 0.2) * steps)))

    photo_weight = data.crowding() ** -config.people_power
    photo_weight = photo_weight / photo_weight.mean()

    def batches_of_rows():
        while True:
            yield from data.epoch_rows()[: batches * config.batch_size].split(config.batch_size)

    row_batches = batches_of_rows()
    if tuned:
        schedule = [next(row_batches) for _ in range(steps)]
        hidden_states = token_batches(data.token_rows[torch.cat(schedule).cpu()], config.batch_size)
        source = ((rows, hidden) for rows, (_, hidden) in zip(schedule, hidden_states))
    else:
        source = ((rows, None) for rows in row_batches)
    begin, last = time.time(), time.time()
    for step, (rows, hidden) in zip(range(steps), source):
        encoding = encoder(hidden) if tuned else original[rows].float()
        targets = soft_place_targets(pool_points[rows], places, config.smooth_km)
        parts = {}
        if config.head == "softmax":
            normalized = (encoding - model.input_mean) / model.input_scale
            parts["location"] = soft_cross_entropy(model(normalized) + places.log_prior, targets, photo_weight[rows])
            loss = parts["location"]
            scale = model.input_scale
        else:
            where, normalized = pool_points[rows], sae.normalize(encoding)
            scale = sae.input_scale
            logits, size = sae.gate_logits(normalized), sae.log_size.exp()
            gates = torch.sigmoid(logits)
            # The encoding is a fixed target here. Otherwise the encoder could lower the error by dropping whatever is hard
            # to reconstruct.
            target = normalized.detach()
            strengths, indices = (gates * size).topk(config.k, dim=1)
            parts["unexplained"] = (target - sae.decode(strengths, indices)).square().mean()
            statistics.add(image_cell[rows], gates[:, :broad].detach())
            if config.learn_maps and not config.warm and step % 100 == 0 and 0 < step < 0.7 * steps:
                moved = maps.relocate(cells, statistics.images, statistics.mean(), None, BLUR_KM)
                for parameter in maps.parameters():
                    for name in ["exp_avg", "exp_avg_sq"]:
                        optimizer.state[parameter][name][moved] = 0
            drawn, drawn_places = compiled(torch.cat([where, places.points]), BLUR_KM).split([len(rows), len(places)])
            member = small(where)
            broad_match = map_share_within_continents(logits[:, :broad], drawn, continent[rows])
            wrong = binary_cross_entropy_with_logits(logits[:, broad:], member, reduction="none")
            counts = surroundings(where, pool_country[rows], member)
            small_match = 0.5 * wrong.mean(0) / world_entropy.clamp(min=2e-3) + 0.5 * (wrong * counts).mean(0) / compared_share / local_entropy.clamp(min=2e-2)
            parts["mismatch"] = (broad_match.sum() + small_match.sum()) / 1024
            parts["from maps"] = (target - (size * torch.cat([drawn, member], 1)) @ sae.decoder).square().mean()
            with torch.no_grad():
                model.inside_share[:broad].lerp_(drawn.mean(0), 0.02)
            if not config.location_shapes_maps:
                drawn_places = drawn_places.detach()
            scores = model.place_scores(logits, torch.cat([drawn_places, place_small], 1), places.log_prior)
            parts["location"] = soft_cross_entropy(scores, targets, photo_weight[rows])
            ramp = 1 if config.warm else min(1, step / (0.2 * steps))
            loss = (config.reconstruction_weight * (parts["unexplained"] + ramp * parts["from maps"]) + ramp * config.map_weight * parts["mismatch"]
                    + ramp * config.location_weight * parts["location"] + 1e-3 * maps.roughness())
        if tuned:
            parts["drift"] = ((encoding - data.pool[rows].float()) / scale).square().mean()
            loss = loss + config.drift_weight * parts["drift"]
        optimizer.zero_grad()
        loss.backward()
        if tuned:
            nn.utils.clip_grad_norm_([p for p in encoder.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()
        if config.head == "maps":
            with torch.no_grad():
                sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))
        if time.time() - last > 30 or step + 1 == steps or step == 20:
            last = time.time()
            assert all(value.isfinite() for value in parts.values()), parts
            log(f"    step {step + 1}/{steps} " + ", ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
                + f", {last - begin:.0f} s, {(last - begin) / (step + 1) * (steps - step - 1):.0f} s left", flush=True)
    if config.head == "maps":
        model.measure_inside_share(points)
    return model, encoder
