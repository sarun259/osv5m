"""The GeoSAE with a chosen number of regions per broad map, an optional hard cap on region size, and optional equal weight for places.

Same losses as joint.train_joint with a frozen encoder. That function has 15 regions built in, so its loop is repeated here.
"""

import math
import time
from dataclasses import dataclass

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, one_hot

from common import EARTH_RADIUS_KM  # first: makes the older folders importable
import level_maps
from continents import NAMES, points_to_continent
from geo_sae import NUM_CELLS, CellActivations, GateSAE
from grow_maps import BLUR_KM
from joint import GeoModel, JointConfig, soft_cross_entropy, soft_place_targets
from level_maps import LevelPolygons
from many_small import ManyConfig, SmallMaps, Surroundings, make_small_maps, map_statistics
from polygon_regions import CANDIDATE_RADII_KM, OFF_KM, fibonacci_cells, nearest_cell
from trainer import MAP_LEARNING_RATE

CORNERS = 8


@dataclass
class TwoConfig(JointConfig):
    cells: tuple = (384, 1536)
    disks: tuple = ()
    people_power: float = 0.5
    regions: int = 2
    cap: float = 0.0  # largest region, in million km2. 0: no cap
    balance: bool = False  # in the map loss, every 320 km cell counts the same instead of every photo
    relocate: bool = True


@torch.no_grad()
def apply_cap(maps, cap_km2):
    """Shrink every polygon over the cap to the cap, and keep its edge narrow enough that blur can't get around it.

    Done after each step instead of inside the formula: there, a polygon at the cap would get no gradient to become smaller.
    """
    radius = maps.corner_km()
    # Triangles between neighboring corners. The flat area is a little larger than the one on the globe, so this errs on the small side.
    area = 0.5 * math.sin(2 * math.pi / CORNERS) * (radius * radius.roll(1, -1)).sum(-1)
    scale = (cap_km2 / area).clamp(max=1).sqrt()
    maps.log_radius.copy_((radius * scale[..., None]).clamp(min=OFF_KM).log())
    maps.log_falloff.copy_(torch.minimum(maps.log_falloff, (maps.corner_km().mean(-1) / 4).clamp(min=50).log()))


def weighted_map_share(gate_logits, maps, continent, weights):
    """trainer.map_share_within_continents with a weight per photo (mean 1)."""
    wrong = binary_cross_entropy_with_logits(gate_logits, maps, reduction="none")
    cross_entropy = (weights[:, None] * wrong).mean(0)
    member = one_hot(continent, len(NAMES)).float() * weights[:, None]
    images = member.sum(0).clamp(min=1e-3)
    share = (member.T @ maps / images[:, None]).clamp(1e-4, 1 - 1e-4)
    entropy = -(share * share.log() + (1 - share) * (1 - share).log())
    return cross_entropy / (images @ entropy / len(maps)).clamp(min=1e-2)


def build(sae, small, start_points, config):
    maps = LevelPolygons(*start_points.shape[:2], CORNERS, start_points, 800.0, 2500.0).to(start_points.device)
    return GeoModel(sae, maps, small, config.start_trust, config.start_trust_small)


def load_two(path, device="cuda"):
    saved = torch.load(path, map_location=device, weights_only=True)
    state, config = saved["model"], TwoConfig(**saved["config"])
    small = SmallMaps(state["small.centers"], state["small.radius_km"], list(config.cells))
    features, dims = state["sae.decoder"].shape
    model = build(GateSAE(dims, features, config.k, tied=True).to(device), small, state["maps.center"], config)
    model.load_state_dict(state)
    return model, config


def train_two(data, config, log=print):
    torch.manual_seed(config.seed)
    device, points, places, encodings, broad = data.device, data.train_points, data.places, data.train, config.num_broad
    batches = len(points) // config.batch_size
    steps = int(config.epochs * batches)
    small = make_small_maps(points, ManyConfig(disks=config.disks, cells=config.cells, seed=config.seed))
    sae = GateSAE(encodings.shape[1], broad + len(small.centers), config.k, tied=True).to(device)
    sample = encodings[torch.randperm(len(encodings), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(0))
    sae.input_scale.copy_(sample.var(0).mean().sqrt())
    model = build(sae, small, points[torch.randint(len(points), (broad, config.regions), device=device)], config)
    maps, cap_km2 = model.maps, config.cap * 1e6
    # relocate() proposes disks of these sizes. Proposals above the cap would be shrunk afterwards, away from what they were chosen for.
    largest = math.sqrt(cap_km2 / math.pi)
    level_maps.CANDIDATE_RADII_KM = [0.4 * largest, 0.65 * largest, largest] if cap_km2 else CANDIDATE_RADII_KM
    if cap_km2:
        apply_cap(maps, cap_km2)
    model.measure_inside_share(points)
    continent, cells = points_to_continent(points), fibonacci_cells(NUM_CELLS, device)
    image_cell, statistics = nearest_cell(points, cells), CellActivations(NUM_CELLS, broad, device)
    surroundings = Surroundings(small, points, data.train_country)
    world_entropy, compared_share, local_entropy, _ = map_statistics(small, surroundings, points, data.train_country, continent)
    compiled, place_small = torch.compile(maps.forward), small(places.points)
    optimizer = torch.optim.AdamW([{"params": list(sae.parameters()), "lr": config.learning_rate}, {"params": [model.log_trust], "lr": 5 * config.learning_rate},
                                   {"params": list(maps.parameters()), "lr": MAP_LEARNING_RATE["levels"]}], eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (steps - step) / (0.2 * steps)))
    photo_weight = data.crowding() ** -config.people_power
    photo_weight = photo_weight / photo_weight.mean()
    map_weight = torch.ones(len(points), device=device)
    if config.balance:
        map_weight = 1 / image_cell.bincount(minlength=NUM_CELLS)[image_cell].float()
        map_weight = (map_weight / map_weight.mean()).clamp(max=10)  # else a cell with one photo outweighs a batch
        map_weight = map_weight / map_weight.mean()
    begin, last = time.time(), time.time()
    for step in range(steps):
        if step % batches == 0:
            order = data.epoch_rows()
        rows = order[(step % batches) * config.batch_size : (step % batches + 1) * config.batch_size]
        where, target = points[rows], sae.normalize(encodings[rows].float())
        logits, size = sae.gate_logits(target), sae.log_size.exp()
        gates = torch.sigmoid(logits)
        strengths, indices = (gates * size).topk(config.k, dim=1)
        parts = {"unexplained": (target - sae.decode(strengths, indices)).square().mean()}
        weight = map_weight[rows]
        # CellActivations.add, with weights.
        statistics.images.mul_(statistics.keep).index_add_(0, image_cell[rows], weight)
        statistics.sums.mul_(statistics.keep).index_add_(0, image_cell[rows], gates[:, :broad].detach() * weight[:, None])
        if config.relocate and step % 100 == 0 and 0 < step < 0.7 * steps:
            moved = maps.relocate(cells, statistics.images, statistics.mean(), None, BLUR_KM)
            for parameter in maps.parameters():
                for name in ["exp_avg", "exp_avg_sq"]:
                    optimizer.state[parameter][name][moved] = 0
            if cap_km2:
                apply_cap(maps, cap_km2)
        drawn, drawn_places = compiled(torch.cat([where, places.points]), BLUR_KM).split([len(rows), len(places)])
        member = small(where)
        broad_match = weighted_map_share(logits[:, :broad], drawn, continent[rows], weight)
        wrong = binary_cross_entropy_with_logits(logits[:, broad:], member, reduction="none")
        counts = surroundings(where, data.train_country[rows], member)
        small_match = 0.5 * wrong.mean(0) / world_entropy.clamp(min=2e-3) + 0.5 * (wrong * counts).mean(0) / compared_share / local_entropy.clamp(min=2e-2)
        parts["mismatch"] = (broad_match.sum() + small_match.sum()) / 1024
        parts["from maps"] = (target - (size * torch.cat([drawn, member], 1)) @ sae.decoder).square().mean()
        with torch.no_grad():
            model.inside_share[:broad].lerp_(drawn.mean(0), 0.02)
        scores = model.place_scores(logits, torch.cat([drawn_places, place_small], 1), places.log_prior)
        parts["location"] = soft_cross_entropy(scores, soft_place_targets(where, places, config.smooth_km), photo_weight[rows])
        ramp = min(1, step / (0.2 * steps))
        loss = parts["unexplained"] + ramp * (parts["from maps"] + config.map_weight * parts["mismatch"] + config.location_weight * parts["location"]) + 1e-3 * maps.roughness()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))
        if cap_km2:
            apply_cap(maps, cap_km2)
        if time.time() - last > 30 or step + 1 == steps or step == 20:
            last = time.time()
            assert all(value.isfinite() for value in parts.values()), parts
            log(f"    step {step + 1}/{steps} " + ", ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
                + f", broad mismatch {broad_match.mean().item():.3f}, {last - begin:.0f} s, {(last - begin) / (step + 1) * (steps - step - 1):.0f} s left", flush=True)
    model.measure_inside_share(points)
    return model
