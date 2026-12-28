"""GeoSAE whose maps start small and locked, and may later grow only to places where the feature already works.

  1. Lock: every feature gets one small disk, spread evenly over places with photos. Only the feature learns.
  2. Grow: a map gains a disk wherever its feature is on nearly as often as at home ("guarded"), or is trained freely as
     in the usual model ("free"), or never changes ("never").
  3. Settle: the features are trained against the final maps.

With lock_scope "home", a feature is first scored only on its home continent. Otherwise a feature for Arizona's desert is
taught to stay off in the Sahara before its map has had a chance to include it.
"""

import math
import time
from dataclasses import dataclass

import torch

import map_report  # noqa: F401  makes scripts/geosae_location importable
from level_maps import LevelPolygons
from metrics import map_values
from trainer import MAP_LEARNING_RATE

from continents import NAMES, points_to_continent
from geo_sae import NUM_CELLS, CellActivations, GateSAE
from polygon_regions import OFF_KM, fibonacci_cells, nearest_cell

BLUR_KM = 75.0  # LevelPolygons with smooth edges ignore it


@dataclass
class GrowConfig:
    num_features: int = 1024
    k: int = 512
    num_regions: int = 15
    start_km: float = 250.0
    num_broad: int = 0  # the first features start broad and are trained freely throughout, as in the usual model
    # Small features only: share of the map loss that compares the spot just with the rest of its own country. Recognizing the
    # country then earns nothing in that part.
    local_share: float = 0.0
    growth: str = "guarded"  # guarded, free, never
    lock_scope: str = "home"  # home, world
    lock_until: float = 0.4  # shares of training
    grow_until: float = 0.7
    grow_ratio: float = 0.7  # a new place needs this share of the on-rate at home
    min_home_rate: float = 0.3  # features that don't work at home may not grow
    geo_weight: float = 1.0
    region_weight: float = 1.0
    size_weight: float = 0.0
    epochs: int = 30
    batch_size: int = 4096
    learning_rate: float = 1e-3
    seed: int = 0


def spread_places(places, count, generator):
    """Farthest-point sampling: each new place is the one farthest from all chosen so far, so they cover the land evenly."""
    chosen = [torch.randint(len(places), (1,), generator=generator).item()]
    closeness = places @ places[chosen[0]]
    for _ in range(count - 1):
        chosen.append(closeness.argmin().item())
        closeness = torch.maximum(closeness, places @ places[chosen[-1]])
    return places[chosen]


def scoped_map_mismatch(logits, maps, continent, scope):
    """map_share_within_continents, counting only the continents in `scope`, a (continents, features) 0/1 table."""
    member = torch.nn.functional.one_hot(continent, len(NAMES)).float()
    images = member.sum(0)
    wrong = torch.nn.functional.binary_cross_entropy_with_logits(logits, maps, reduction="none")
    share = (member.T @ maps / images.clamp(min=1)[:, None]).clamp(1e-4, 1 - 1e-4)
    entropy = -(share * share.log() + (1 - share) * (1 - share).log())
    total = (images[:, None] * entropy * scope).sum(0) / len(maps)
    return (wrong * scope[continent]).mean(0) / total.clamp(min=1e-2)


def weighted_map_mismatch(logits, maps, counts):
    """Cross-entropy with the map over the images where `counts` is 1, divided by the map's own entropy over them."""
    images = counts.sum(0).clamp(min=1)
    wrong = torch.nn.functional.binary_cross_entropy_with_logits(logits, maps, reduction="none")
    share = ((maps * counts).sum(0) / images).clamp(1e-4, 1 - 1e-4)
    entropy = -(share * share.log() + (1 - share) * (1 - share).log())
    # The floor keeps a batch with hardly any home photos from dominating.
    return (wrong * counts).sum(0) / images / entropy.clamp(min=0.05)


def local_surroundings(points, country, start, start_km, near_km=1000.0, min_share=0.3):
    """Which images each spot is compared with: a function of image rows giving a (rows, spots) 0/1 table.

    Its own country, or everything within near_km where the spot fills most of the country (Kuwait has no "rest").
    """
    closeness = lambda batch: batch @ start.T
    inside = torch.zeros(int(country.max()) + 1, len(start), device=points.device)
    for rows in torch.arange(len(points), device=points.device).split(16384):
        inside.index_add_(0, country[rows], (closeness(points[rows]) > math.cos(start_km / 6371.0)).float())
    home_country = inside.argmax(0)
    size = country.bincount(minlength=len(inside)).float()[home_country]
    by_distance = size - inside.amax(0) < min_share * size
    def compare(rows):
        close = closeness(points[rows])
        same = country[rows][:, None] == home_country
        return (torch.where(by_distance, close > math.cos(near_km / 6371.0), same) | (close > math.cos(start_km / 6371.0))).float()
    return compare, by_distance


@torch.no_grad()
def grow(maps, statistics, cells, home, config, min_images=30):
    """Give each map at most one new disk, at the place outside it where its feature is on most. Returns how many grew."""
    # Each cell counts only its own photos. Averaging in neighbors made empty sea next to a feature's home look promising.
    images = statistics.images
    rate = statistics.mean()
    # The on-rate at the feature's first disk, always, so that the standard can't slip as the map grows.
    home_rate = rate[home, torch.arange(len(home), device=home.device)]
    free = maps.corner_km().mean(-1) < 10 * OFF_KM
    allowed = (images[:, None] >= min_images) & (map_values(maps, cells) < 0.4)
    best_rate, best_cell = torch.where(allowed, rate, -1.0).max(dim=0)
    grows = (best_rate >= config.grow_ratio * home_rate) & (home_rate >= config.min_home_rate) & free.any(1)
    grows[: config.num_broad] = False
    feature = grows.nonzero().ravel()
    add_disk(maps, feature, free[feature].float().argmax(1), cells[best_cell[feature]], config.start_km)
    return len(feature)


@torch.no_grad()
def add_disk(maps, feature, slot, center, kilometers):
    maps.center[feature, slot] = center
    maps.log_radius[feature, slot] = math.log(kilometers)
    maps.level_logit[feature, slot] = 3.0  # 0.95
    maps.log_falloff[feature, slot] = math.log(50.0)


def train_growing(encodings, points, config, country=None, log=print):
    """country: an integer per image, only needed for local_share."""
    torch.manual_seed(config.seed)
    device = encodings.device
    sae = GateSAE(encodings.shape[1], config.num_features, config.k, tied=True).to(device)
    sample = encodings[torch.randperm(len(encodings), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(dim=0))
    sae.input_scale.copy_(sample.var(dim=0).mean().sqrt())
    cells = fibonacci_cells(NUM_CELLS, device)
    image_cell, continent = nearest_cell(points, cells), points_to_continent(points)
    fine = fibonacci_cells(20_000, device)
    places, photos = nearest_cell(points, fine).unique(return_counts=True)
    start = spread_places(fine[places[photos >= 20]], config.num_features, torch.Generator().manual_seed(config.seed))
    maps = LevelPolygons(config.num_features, config.num_regions, 8, start[:, None].repeat(1, config.num_regions, 1), OFF_KM, 2500.0).to(device)
    with torch.no_grad():  # LevelPolygons starts all regions alike, so first switch them off, then add one disk
        maps.log_radius.fill_(math.log(OFF_KM))
    everyone = torch.arange(config.num_features, device=device)
    add_disk(maps, everyone, torch.zeros_like(everyone), start, config.start_km)
    if config.num_broad:
        usual = LevelPolygons(config.num_broad, config.num_regions, 8, points[torch.randint(len(points), (config.num_broad, config.num_regions), device=device)], 800.0, 2500.0).to(device)
        with torch.no_grad():
            for whole, part in zip(maps.parameters(), usual.parameters()):
                whole[:config.num_broad] = part
    # The home cell is the one with most images inside the disk's middle, as the nearest cell can be empty sea.
    occupied = image_cell.unique()
    home = occupied[nearest_cell(start, cells[occupied])]
    home_scope = torch.nn.functional.one_hot(points_to_continent(start), len(NAMES)).float().T
    world = torch.ones_like(home_scope)
    home_scope[:, :config.num_broad] = 1

    if config.local_share:
        compare, by_distance = local_surroundings(points, country, start[config.num_broad :], config.start_km)
        log(f"    {by_distance.sum()} of {len(by_distance)} spots are compared by distance instead of country", flush=True)

    statistics = CellActivations(NUM_CELLS, config.num_features, device)
    batches = len(encodings) // config.batch_size
    steps = config.epochs * batches
    lock_end, grow_end = int(config.lock_until * steps), int(config.grow_until * steps)
    groups = [{"params": list(sae.parameters()), "lr": config.learning_rate}, {"params": list(maps.parameters()), "lr": MAP_LEARNING_RATE["levels"]}]
    optimizer = torch.optim.Adam(groups, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (steps - step) / (0.2 * steps)))
    maps.requires_grad_(False)
    compiled = torch.compile(maps.forward)  # about 12 times faster; agrees to about 3e-5

    @torch.no_grad()
    def image_targets():
        """Locked maps give each image a fixed target, so look it up instead of computing it again every step."""
        return torch.cat([compiled(batch, BLUR_KM).half() for batch in points.split(4096)])

    targets = image_targets()
    amplitude, begin, grown = torch.ones(config.num_features, device=device), time.time(), 0
    for step in range(steps):
        if step % batches == 0:
            order = torch.randperm(len(encodings), device=device)
        rows = order[(step % batches) * config.batch_size : (step % batches + 1) * config.batch_size]
        normalized = sae.normalize(encodings[rows].float())
        logits, size = sae.gate_logits(normalized), sae.log_size.exp()
        gates = torch.sigmoid(logits)
        strengths, indices = (gates * size).topk(config.k, dim=1)
        reconstruction = (normalized - sae.decode(strengths, indices)).square().mean()
        statistics.add(image_cell[rows], gates.detach())
        all_free = config.growth == "free" and step >= lock_end
        free = all_free or config.num_broad > 0
        still_locked = 0 if all_free else config.num_features - config.num_broad
        if free:
            maps.requires_grad_(True)
            if step % 100 == 0 and 0 < step < grow_end:
                before = [parameter.detach().clone() for parameter in maps.parameters()]
                moved = maps.relocate(cells, statistics.images, statistics.mean(), amplitude, BLUR_KM)
                if still_locked:
                    with torch.no_grad():
                        for parameter, old in zip(maps.parameters(), before):
                            parameter[config.num_broad :] = old[config.num_broad :]
                for parameter in maps.parameters():
                    if parameter in optimizer.state:
                        for name in ["exp_avg", "exp_avg_sq"]:
                            optimizer.state[parameter][name][moved] = 0
        # 50 steps let the statistics catch up with the changed target.
        if config.growth == "guarded" and lock_end <= step < grow_end and step % 50 == 0:
            grown += grow(maps, statistics, cells, home, config)
            if not free:
                targets = image_targets()
        values = compiled(points[rows], BLUR_KM) if free else targets[rows].float()
        scope = home_scope if config.lock_scope == "home" and step < lock_end else world
        if config.lock_scope == "home" and config.growth == "guarded" and lock_end <= step < grow_end:
            # While growing, a feature isn't yet punished on continents its map hasn't reached, or it would forget them.
            scope = home_scope
        ramp = min(1, step / (0.2 * steps))
        match = scoped_map_mismatch(logits, values, continent[rows], scope)
        if config.local_share:
            local = weighted_map_mismatch(logits[:, config.num_broad :], values[:, config.num_broad :], compare(rows))
            match = torch.cat([match[: config.num_broad], (1 - config.local_share) * match[config.num_broad :] + config.local_share * local])
        loss = reconstruction + ramp * config.geo_weight * match.mean()
        loss = loss + ramp * config.region_weight * (normalized - (size * values) @ sae.decoder).square().mean()
        if free:
            loss = loss + ramp * config.size_weight * values.mean() + 1e-3 * maps.roughness()
        optimizer.zero_grad()
        loss.backward()
        if free and still_locked:
            for parameter in maps.parameters():  # Adam doesn't move an entry whose gradient has always been 0
                parameter.grad[config.num_broad :] = 0
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))
        if (step + 1) % (steps // 5) == 0:
            elapsed = time.time() - begin
            log(f"    step {step + 1}/{steps}, unexplained {reconstruction.item():.3f}, map mismatch {match.mean().item():.3f}, map size {values.mean().item():.4f}, "
                f"disks added {grown}, {elapsed:.0f} s, {elapsed / (step + 1) * (steps - step - 1):.0f} s left", flush=True)
    maps.requires_grad_(True)
    return sae, maps
