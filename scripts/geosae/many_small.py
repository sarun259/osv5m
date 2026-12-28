"""GeoSAE with some broad, trained maps and many small fixed ones: disks of several sizes, or cells that tile the photos.

A small feature's map never changes. Half of its loss compares its spot with the rest of its country, half with the world.
"""

import math
import time
from dataclasses import dataclass

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, normalize, one_hot

from grow_maps import BLUR_KM, spread_places  # first: makes the other folders importable
from level_maps import LevelPolygons
from trainer import MAP_LEARNING_RATE, map_share_within_continents

from continents import NAMES, points_to_continent
from geo_sae import NUM_CELLS, CellActivations, GateSAE
from polygon_regions import EARTH_RADIUS_KM, fibonacci_cells, nearest_cell

NEAR_KM = 1000.0


@dataclass
class ManyConfig:
    num_broad: int = 512
    disks: tuple = ()  # (radius in km, how many) pairs
    cells: tuple = ()  # numbers of cells, one per level
    min_photos: int = 50
    k: int = 512
    local_share: float = 0.5
    epochs: int = 30
    batch_size: int = 4096
    learning_rate: float = 1e-3
    seed: int = 0


class SmallMaps(torch.nn.Module):
    """Fixed 0/1 maps. Columns: the disks in order, then every level's cells."""

    def __init__(self, centers, radius_km, levels):
        super().__init__()
        self.register_buffer("centers", centers)
        self.register_buffer("radius_km", radius_km)  # 0 for a cell
        self.levels = levels

    def forward(self, points):
        closeness = points @ self.centers.T
        disks = len(self.radius_km) - sum(self.levels)
        columns = [(closeness[:, :disks] > (self.radius_km[:disks] / EARTH_RADIUS_KM).cos()).float()]
        for part in closeness[:, disks:].split(self.levels, dim=1) if self.levels else []:
            columns.append(one_hot(part.argmax(1), part.shape[1]).float())  # each photo is in the nearest center's cell
        return torch.cat(columns, dim=1)


def cluster_places(points, count, steps=20):
    """k-means on the sphere. Cells get smaller where there are more photos."""
    centers = points[torch.randperm(len(points), device=points.device)[:count]]
    for _ in range(steps):
        nearest = nearest_cell(points, centers)
        total = torch.zeros_like(centers).index_add_(0, nearest, points)
        # A center that lost all its photos keeps its place.
        centers = torch.where(total.norm(dim=1, keepdim=True) > 0, normalize(total, dim=1), centers)
    return centers


def make_small_maps(points, config):
    generator = torch.Generator().manual_seed(config.seed)
    candidates = points[torch.randperm(len(points), generator=generator)[:60_000].to(points.device)]
    centers, radius = [], []
    for kilometers, count in config.disks:
        cut = math.cos(kilometers / EARTH_RADIUS_KM)
        photos = torch.cat([(batch @ points.T > cut).sum(1) for batch in candidates.split(1024)])
        good = candidates[photos >= config.min_photos]
        assert len(good) >= count, f"only {len(good)} places have {config.min_photos} photos within {kilometers} km"
        centers.append(spread_places(good, count, generator))
        radius += [float(kilometers)] * count
    for count in config.cells:
        centers.append(cluster_places(points, count))
        radius += [0.0] * count
    return SmallMaps(torch.cat(centers), torch.tensor(radius, device=points.device), list(config.cells)).to(points.device)


class Surroundings:
    """Which photos each small map is compared with: its own country, or NEAR_KM around it if it fills most of the country."""

    def __init__(self, small, points, country, min_rest=0.3):
        inside = torch.zeros(int(country.max()) + 1, len(small.centers), device=points.device)
        for rows in torch.arange(len(points), device=points.device).split(16384):
            inside.index_add_(0, country[rows], small(points[rows]))
        self.home = inside.argmax(0)
        size = country.bincount(minlength=len(inside)).float()[self.home]
        self.by_distance = size - inside.amax(0) < min_rest * size
        self.small = small

    def __call__(self, points, country, member):
        near = points @ self.small.centers.T > math.cos(NEAR_KM / EARTH_RADIUS_KM)
        return (torch.where(self.by_distance, near, country[:, None] == self.home) | (member > 0)).float()


def binary_entropy(share):
    share = share.clamp(1e-6, 1 - 1e-6)
    return -(share * share.log() + (1 - share) * (1 - share).log())


@torch.no_grad()
def map_statistics(small, surroundings, points, country, continent):
    """Per map, over all training photos: entropy within continents, share of photos it is compared with, entropy there.

    Fixed maps allow exact values. Estimated per batch, a map with 50 photos would swing between none and several.
    """
    member_sum = torch.zeros(len(NAMES), len(small.centers), device=points.device)
    compared, inside = torch.zeros(2, len(small.centers), device=points.device)
    for rows in torch.arange(len(points), device=points.device).split(8192):
        member = small(points[rows])
        member_sum.index_add_(0, continent[rows], member)
        compared += surroundings(points[rows], country[rows], member).sum(0)
        inside += member.sum(0)
    images = continent.bincount(minlength=len(NAMES)).float()[:, None]
    world = (images * binary_entropy(member_sum / images.clamp(min=1))).sum(0) / len(points)
    return world, compared / len(points), binary_entropy(inside / compared), inside


def train_many(encodings, points, config, country, log=print):
    """Returns (sae, broad maps, small maps). Features are ordered broad first."""
    torch.manual_seed(config.seed)
    device, broad = encodings.device, config.num_broad
    small = make_small_maps(points, config)
    features = broad + len(small.centers)
    sae = GateSAE(encodings.shape[1], features, config.k, tied=True).to(device)
    sample = encodings[torch.randperm(len(encodings), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(dim=0))
    sae.input_scale.copy_(sample.var(dim=0).mean().sqrt())
    cells, continent = fibonacci_cells(NUM_CELLS, device), points_to_continent(points)
    image_cell = nearest_cell(points, cells)
    maps = LevelPolygons(broad, 15, 8, points[torch.randint(len(points), (broad, 15), device=device)], 800.0, 2500.0).to(device)
    compiled, statistics = torch.compile(maps.forward), CellActivations(NUM_CELLS, broad, device)
    surroundings = Surroundings(small, points, country)
    world_entropy, compared_share, local_entropy, photos = map_statistics(small, surroundings, points, country, continent)
    log(f"    {features} features; photos per small map, 5/50/95%: {photos.quantile(torch.tensor([.05, .5, .95], device=device)).int().tolist()}; "
        f"{surroundings.by_distance.sum()} compared by distance", flush=True)

    batches = len(encodings) // config.batch_size
    steps, begin = config.epochs * batches, time.time()
    optimizer = torch.optim.Adam([{"params": list(sae.parameters()), "lr": config.learning_rate}, {"params": list(maps.parameters()), "lr": MAP_LEARNING_RATE["levels"]}], eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (steps - step) / (0.2 * steps)))
    for step in range(steps):
        if step % batches == 0:
            order = torch.randperm(len(encodings), device=device)
        rows = order[(step % batches) * config.batch_size : (step % batches + 1) * config.batch_size]
        where, normalized = points[rows], sae.normalize(encodings[rows].float())
        logits, size = sae.gate_logits(normalized), sae.log_size.exp()
        gates = torch.sigmoid(logits)
        strengths, indices = (gates * size).topk(config.k, dim=1)
        reconstruction = (normalized - sae.decode(strengths, indices)).square().mean()
        statistics.add(image_cell[rows], gates[:, :broad].detach())
        if step % 100 == 0 and 0 < step < 0.7 * steps:
            moved = maps.relocate(cells, statistics.images, statistics.mean(), None, BLUR_KM)
            for parameter in maps.parameters():
                for name in ["exp_avg", "exp_avg_sq"]:
                    optimizer.state[parameter][name][moved] = 0
        drawn, member = compiled(where, BLUR_KM), small(where)
        broad_match = map_share_within_continents(logits[:, :broad], drawn, continent[rows])
        wrong = binary_cross_entropy_with_logits(logits[:, broad:], member, reduction="none")
        counts = surroundings(where, country[rows], member)
        # The floors limit how much a map with very few photos can weigh.
        world_match = wrong.mean(0) / world_entropy.clamp(min=2e-3)
        local_match = (wrong * counts).mean(0) / compared_share / local_entropy.clamp(min=2e-2)
        small_match = (1 - config.local_share) * world_match + config.local_share * local_match
        ramp = min(1, step / (0.2 * steps))
        # Divided by 1,024 whatever the width, so that each feature feels the same pressure from its map in every model.
        match = (broad_match.sum() + small_match.sum()) / 1024
        from_maps = (normalized - (size * torch.cat([drawn, member], 1)) @ sae.decoder).square().mean()
        loss = reconstruction + ramp * (match + from_maps) + 1e-3 * maps.roughness()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))
        if (step + 1) % (steps // 3) == 0:
            elapsed = time.time() - begin
            log(f"    step {step + 1}/{steps}, unexplained {reconstruction.item():.3f}, broad mismatch {broad_match.mean().item():.3f}, world {world_match.mean().item():.3f}, "
                f"local {local_match.mean().item():.3f}, {elapsed:.0f} s, {elapsed / (step + 1) * (steps - step - 1):.0f} s left", flush=True)
    return sae, maps, small
