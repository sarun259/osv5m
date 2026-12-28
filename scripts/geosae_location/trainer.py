"""One training loop for every map family, following train() in scripts/geosae/geo_sae.py with gated, tied features.

loss = reconstruction + geo_weight * (map uncertainty left by the image) + region_weight * reconstruction from maps
     + size_weight * map size + boundary_weight * boundary length + overlap_weight * region overlap
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geosae"))

from continents import NAMES, points_to_continent
from geo_sae import NUM_CELLS, CellActivations, GateSAE, unexplained_map_share
from level_maps import LevelPolygons, on_uncertainty_left_by_place, shared_map_penalty
from map_families import Caps, CellMap, ConvexPolygons, FourierMap
from polygon_regions import PolygonRegions, fibonacci_cells, nearest_cell


@dataclass
class MapConfig:
    family: str = "polygons"  # polygons, levels, caps, convex, cells, fourier, mlp
    free_levels: bool = True  # only for levels
    smooth_edges: bool = True  # only for levels
    # "target": the image must match the map. "information": the map must predict when the feature is on.
    match: str = "target"
    inside_weight: float = 1.0  # only for "target": cost of being off inside the map, relative to on outside it
    distinct_weight: float = 0.0  # penalty for features sharing a map
    num_features: int = 256
    k: int = 128
    num_regions: int = 5
    geo_weight: float = 1.0
    region_weight: float = 1.0
    size_weight: float = 0.0
    boundary_weight: float = 0.0
    overlap_weight: float = 0.0
    # Score the map's match with the image inside each continent, so telling continents apart earns nothing.
    per_continent_loss: bool = False
    # Give each feature the same number of regions on every continent to start with.
    spread_start: bool = False
    learn_maps: bool = True
    epochs: int = 20
    batch_size: int = 4096
    learning_rate: float = 1e-3
    seed: int = 0


MAP_LEARNING_RATE = {"levels": 5e-3, "polygons": 5e-3, "caps": 5e-3, "convex": 5e-3, "cells": 5e-2, "fourier": 1e-2, "mlp": 1e-3}


def cell_edges(cells):
    """Pairs of neighboring cells: each cell with its 6 nearest."""
    neighbors = (cells @ cells.T).topk(7, dim=1).indices[:, 1:]
    first = torch.arange(len(cells), device=cells.device).repeat_interleave(6)
    pairs = torch.stack([first, neighbors.ravel()], dim=1).sort(dim=1).values
    return pairs.unique(dim=0)


def make_maps(config, points, cells, continent):
    shape = (config.num_features, config.num_regions)
    if config.spread_start:
        # Region r starts on continent r mod 6, at the location of a random image there.
        starts = torch.stack([(rows := (continent == r % len(NAMES)).nonzero().ravel())[torch.randint(len(rows), shape[:1], device=points.device)]
                              for r in range(config.num_regions)], dim=1)
        starts = points[starts]
    else:
        starts = points[torch.randint(len(points), shape, device=points.device)]
    union = {"polygons": (PolygonRegions, 8), "caps": (Caps, 1), "convex": (ConvexPolygons, 6)}
    if config.family in union:
        kind, corners = union[config.family]
        return kind(*shape, corners, starts, 800.0, 2500.0).to(points.device)
    if config.family == "levels":
        return LevelPolygons(*shape, 8, starts, 800.0, 2500.0, free_levels=config.free_levels, smooth_edges=config.smooth_edges)
    if config.family == "cells":
        return CellMap(config.num_features, cells, starts, 800.0).to(points.device)
    return FourierMap(config.num_features, points.device, hidden=256 if config.family == "mlp" else 0)


def map_share_within_continents(gate_logits, maps, continent):
    """unexplained_map_share, but the map's entropy is measured inside each continent and then averaged over images.

    A map that is all of Europe has no uncertainty inside any continent, so matching it is worth nothing.
    """
    cross_entropy = torch.nn.functional.binary_cross_entropy_with_logits(gate_logits, maps, reduction="none").mean(dim=0)
    member = torch.nn.functional.one_hot(continent, len(NAMES)).float()
    images = member.sum(0).clamp(min=1)
    share = (member.T @ maps / images[:, None]).clamp(1e-4, 1 - 1e-4)
    entropy = -(share * share.log() + (1 - share) * (1 - share).log())
    return cross_entropy / (images @ entropy / len(maps)).clamp(min=1e-2)


def train(encodings, points, config, log=print):
    """Returns (sae, maps). encodings: (images, dims), points: (images, 3) unit vectors, both on the training device."""
    torch.manual_seed(config.seed)
    device = encodings.device
    sae = GateSAE(encodings.shape[1], config.num_features, config.k, tied=True).to(device)
    sample = encodings[torch.randperm(len(encodings), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(dim=0))
    sae.input_scale.copy_(sample.var(dim=0).mean().sqrt())
    cells = fibonacci_cells(NUM_CELLS, device)
    image_cell, continent, edges = nearest_cell(points, cells), points_to_continent(points), cell_edges(cells)
    maps = make_maps(config, points, cells, continent)
    is_union = isinstance(maps, PolygonRegions)
    compiled = torch.compile(maps.forward) if device.type == "cuda" and is_union else maps
    statistics = CellActivations(NUM_CELLS, config.num_features, device)
    amplitude = torch.ones(config.num_features, device=device)

    batches = max(1, len(encodings) // config.batch_size)
    total_steps = config.epochs * batches
    groups = [{"params": list(sae.parameters()), "lr": config.learning_rate}]
    if config.learn_maps:
        groups.append({"params": list(maps.parameters()), "lr": MAP_LEARNING_RATE[config.family]})
    optimizer = torch.optim.Adam(groups, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (total_steps - step) / (0.2 * total_steps)))
    start_time = time.time()
    for step in range(total_steps):
        if step % batches == 0:
            order = torch.randperm(len(encodings), device=device)
        rows = order[(step % batches) * config.batch_size : (step % batches + 1) * config.batch_size]
        progress = step / total_steps
        normalized = sae.normalize(encodings[rows].float())
        logits, size = sae.gate_logits(normalized), sae.log_size.exp()
        gates = torch.sigmoid(logits)
        strengths, indices = (gates * size).topk(config.k, dim=1)
        reconstruction = (normalized - sae.decode(strengths, indices)).square().mean()

        blur_km = 400.0 * (75.0 / 400.0) ** min(1, progress / 0.8)
        if config.inside_weight == 1:
            statistics.add(image_cell[rows], gates.detach())
        else:  # what including each image in the map would save, rescaled as in scripts/geosae/geo_sae.py
            softplus = torch.nn.functional.softplus
            statistics.add(image_cell[rows], (softplus(logits) - config.inside_weight * softplus(-logits)).detach())
        if is_union and config.learn_maps and step % 100 == 0 and 0 < progress < 0.7:
            if config.inside_weight == 1:
                moved = maps.relocate(cells, statistics.images, statistics.mean(), amplitude, blur_km)
            else:
                moved = maps.relocate(cells, statistics.images, (statistics.mean() + 1) / 2, torch.ones_like(amplitude), blur_km)
            for parameter in maps.parameters():
                if parameter in optimizer.state and parameter.shape[1] == config.num_regions:  # not for a level shared by regions
                    for name in ["exp_avg", "exp_avg_sq"]:
                        optimizer.state[parameter][name][moved] = 0
        values = compiled(points[rows], blur_km)
        with torch.no_grad():
            amplitude.lerp_((gates * values).sum(0) / values.square().sum(0).clamp(min=1e-3), 0.05 if step > 20 else 0.5)
        ramp = min(1, progress / 0.2)
        if config.match == "information":
            match = on_uncertainty_left_by_place(gates, values, continent[rows] if config.per_continent_loss else None)
        elif config.per_continent_loss:
            match = map_share_within_continents(logits, values, continent[rows])
        else:
            match = unexplained_map_share(logits, values, config.inside_weight)
        loss = reconstruction + ramp * config.geo_weight * match.mean() + ramp * config.size_weight * values.mean()
        if config.region_weight:
            loss = loss + ramp * config.region_weight * (normalized - (size * values) @ sae.decoder).square().mean()
        if config.learn_maps and is_union:
            loss = loss + 1e-3 * maps.roughness()
        if config.learn_maps and config.boundary_weight:
            on_cells = maps(cells, blur_km)
            # Total variation: how much the map changes between neighboring cells, a stand-in for boundary length.
            # Per edge, and divided by the map's size, so that small maps aren't simply cheaper than large ones.
            change = (on_cells[edges[:, 0]] - on_cells[edges[:, 1]]).abs().mean(dim=0)
            loss = loss + ramp * config.boundary_weight * (change / on_cells.mean(dim=0).clamp(min=1e-3)).mean()
        if config.learn_maps and config.overlap_weight and is_union:
            each = maps.region_values(points[rows[:1024]], blur_km)
            # Total membership beyond the first region: 0 where at most one region covers the image.
            loss = loss + ramp * config.overlap_weight * (each.sum(-1) - 1).clamp(min=0).mean() / each.mean().detach().clamp(min=1e-3)
        if config.learn_maps and config.distinct_weight:
            loss = loss + ramp * config.distinct_weight * shared_map_penalty(values)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))
        if (step + 1) % max(1, total_steps // 3) == 0:
            elapsed = time.time() - start_time
            log(f"    step {step + 1}/{total_steps}, unexplained {reconstruction.item():.3f}, map mismatch {match.mean().item():.3f}, "
                f"map size {values.mean().item():.3f}, {elapsed:.0f} s, {elapsed / (step + 1) * (total_steps - step - 1):.0f} s left", flush=True)
    return sae, maps
