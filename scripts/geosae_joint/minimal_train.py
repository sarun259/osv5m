"""Training loop for minimal_model.py, and the reference: an ordinary SAE whose features get maps afterwards."""

import time

import torch

from minimal_model import (BLUR_KM, NUM_CELLS, OFF_LEVEL, WIDTH, CellActivations, GeoModel, LevelPolygons, Places, RegionMeaning, Surroundings, draw, fibonacci_cells, leak, map_statistics, mismatch,
                           nearest_cell, new_model, points_to_continent, soft_cross_entropy, soft_place_targets, softplus, split_features)
from geo_sae import Config
from geo_sae import train as train_ordinary
from level_maps import on_uncertainty_left_by_place


def broad_mismatch(config, logits, drawn, to_edge, continent, country, home):
    """Disagreement of gates and learned maps, per map. to_edge: distance to the drawn map's edge in km, positive inside. home: see below, updated here."""
    inside, gates = to_edge > 0, torch.sigmoid(logits)
    if config.local == "country":
        home.mul_(0.98).index_add_(0, country, inside.float())
        near = (home > 0.05 * home.sum(0))[country] & ~inside  # a map's countries: those with at least 5% of its photos
    else:
        near = ~inside & (to_edge > -config.ring_km)
    enough = near.sum(0) >= 5  # else no neighbors in this batch, e.g. for an island
    if config.match == "leak":
        match = leak(gates, inside.float(), (~inside).float())
        local = leak(gates, inside.float(), near.float())
    else:
        target = drawn.detach() if config.honest else drawn
        match = mismatch(logits, target, None, continent, config.inside_weight)
        if config.local != "none":
            weight = (near | inside).float()
            if config.local == "ring":  # inside and ring count the same, however many photos each has
                weight = inside / inside.sum(0).clamp(min=1) + near / near.sum(0).clamp(min=1)
            local = mismatch(logits, torch.where(near, 0.0, target) if config.ring_zero else target, weight, None, config.inside_weight, floor=2e-2)
    if config.local != "none":
        match = (1 - config.local_share) * match + config.local_share * torch.where(enough, local, match)
    if config.honest or config.match == "leak":
        match = match + on_uncertainty_left_by_place(gates.detach(), drawn, continent)
    return match


def train(made, config, log=print):
    torch.manual_seed(config.seed)
    device, keep = made.device, ~made.is_held
    points, country, x = made.points[keep], made.country[keep], made.encodings[keep]
    model, places, broad = new_model(made, config), Places(points), config.num_broad
    sae, maps, small = model.sae, model.maps, model.small
    model.measure_inside_share(points)
    continent, cells = points_to_continent(points), fibonacci_cells(NUM_CELLS, device)
    image_cell, statistics = nearest_cell(points, cells), CellActivations(NUM_CELLS, broad, device)
    surroundings = Surroundings(small, points, country)
    world_entropy, compared_share, local_entropy, _ = map_statistics(small, surroundings, points, country, continent)
    place_small, member_all = small(places.points), small(points)
    needs_meaning = config.rent > 0 or config.split
    meaning = RegionMeaning(broad, config.regions, sae.normalize(x), device) if needs_meaning else None
    home = torch.zeros(int(country.max()) + 1, broad, device=device)  # inside photos of every map per country, fading
    optimizer = torch.optim.AdamW([{"params": list(sae.parameters()), "lr": 1e-3}, {"params": [model.log_trust], "lr": 5e-3}, {"params": list(maps.parameters()), "lr": 5e-3}], eps=1e-8, weight_decay=0.0)
    steps, batches = config.steps, len(points) // config.batch_size
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (steps - step) / (0.2 * steps)))
    begin, splits = time.time(), 0
    for step in range(steps):
        if step % batches == 0:
            order = torch.randperm(len(points), device=device)
        rows = order[(step % batches) * config.batch_size : (step % batches + 1) * config.batch_size]
        where, target, member = points[rows], sae.normalize(x[rows]), member_all[rows]
        logits, size = sae.gate_logits(target), sae.log_size.exp()
        gates = torch.sigmoid(logits)
        strength = gates * size
        if config.broad_k:
            kept = torch.zeros_like(strength[:, :broad]).scatter_(1, strength[:, :broad].topk(config.broad_k, dim=1).indices, 1.0)
            strength = torch.cat([strength[:, :broad] * kept, strength[:, broad:]], 1)
        strengths, indices = strength.topk(config.k, dim=1)
        unexplained = (target - sae.decode(strengths, indices)).square().mean()
        statistics.add(image_cell[rows], gates[:, :broad].detach())
        if step % 100 == 0 and 0 < step < 0.7 * steps:
            moved = maps.relocate(cells, statistics.images, statistics.mean(), None, BLUR_KM)
            if config.really_off:
                off = maps.corner_km().mean(-1) < 20
                maps.level_logit.data[off] = OFF_LEVEL
                moved = tuple(torch.cat([a, b]) for a, b in zip(moved, off.nonzero(as_tuple=True)))
            for parameter in maps.parameters():
                for name in ["exp_avg", "exp_avg_sq"]:
                    optimizer.state[parameter][name][moved] = 0
            if needs_meaning:
                meaning.forget(moved)
        if config.split and step % 100 == 50 and 0.2 * steps < step < 0.7 * steps:
            splits += split_features(model, meaning, optimizer, config.agree)

        drawn_all, regions, edge = draw(maps, torch.cat([where, places.points]))
        drawn, drawn_places = drawn_all.split([len(rows), len(places.points)])
        regions, edge = regions[: len(rows)], edge[: len(rows)]
        match = broad_mismatch(config, logits[:, :broad], drawn, edge.amax(2), continent[rows], country[rows], home)
        wrong = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, broad:], member, reduction="none")
        counts = surroundings(where, country[rows], member)
        small_match = 0.5 * wrong.mean(0) / world_entropy.clamp(min=2e-3) + 0.5 * (wrong * counts).mean(0) / compared_share / local_entropy.clamp(min=2e-2)
        from_maps = (target - (size * torch.cat([drawn, member], 1)) @ sae.decoder).square().mean()
        with torch.no_grad():
            model.inside_share[:broad].lerp_(drawn.mean(0), 0.02)
        scores = model.place_scores(logits, torch.cat([drawn_places, place_small], 1), places.log_prior)
        location = soft_cross_entropy(scores, soft_place_targets(where, places, 30.0), torch.ones(len(rows), device=device))

        extra = torch.zeros((), device=device)
        if config.gate_l1:
            extra = extra + config.gate_l1 * gates[:, :broad].mean(0).sum()
        if config.area:
            anywhere = made.earth[torch.randint(len(made.earth), (1024,), device=device)]
            extra = extra + config.area * draw(maps, anywhere)[0].mean(0).sum()
        if config.count:
            extra = extra + config.count * (torch.sigmoid(maps.level_logit) * (maps.corner_km().mean(-1) > 20)).sum()
        if needs_meaning:
            with torch.no_grad():
                meaning.add(target, gates[:, :broad], edge > 0)
                agreement = meaning.agreement()[0]
            if config.rent and step > (0.2 + config.warmup) * steps:
                owed = (config.agree - agreement).clamp(min=0) / config.agree
                # Relative to the map's size, so that small and large maps feel it the same.
                extra = extra + config.rent * (owed * regions.mean(0) / drawn.mean(0).detach().clamp(min=1e-3)[:, None]).sum()
        ramp = min(1, max(0, step / steps - config.warmup) / 0.2)
        loss = unexplained + ramp * (config.from_maps_weight * from_maps + (config.map_weight * match.sum() + small_match.sum() + extra) / WIDTH + config.location_weight * location) + 1e-3 * maps.roughness()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))
        if (step + 1) % (steps // 2) == 0:
            assert loss.isfinite()
            log(f"    step {step + 1}/{steps}, unexplained {unexplained.item():.3f}, from maps {from_maps.item():.3f}, broad mismatch {match.mean().item():.3f}, location {location.item():.2f}, "
                f"map size {drawn.mean().item():.3f}, extra {extra.item():.2f}, splits {splits}, {time.time() - begin:.0f} s", flush=True)
    model.measure_inside_share(points)
    return model


def train_sae_then_maps(made, config, k=16, steps=800, log=print):
    """An ordinary TopK SAE with as many features. Then every feature gets the map that best predicts where it is on, and the num_broad features whose
    maps predict best are kept as the "broad maps". Returns an object with what minimal_measure.py needs."""
    keep = ~made.is_held
    points, x = made.points[keep], made.encodings[keep]
    features = config.num_broad + sum(config.cells)
    sae, _ = train_ordinary(x, points, Config(num_features=features, k=k, epochs=max(1, config.steps * config.batch_size // len(x)), seed=config.seed), log=lambda *a, **b: None)
    cells = fibonacci_cells(NUM_CELLS, made.device)
    image_cell, continent = nearest_cell(points, cells), points_to_continent(points)
    starts = points[torch.randint(len(points), (features, config.regions), device=made.device)]
    maps = LevelPolygons(features, config.regions, 8, starts, 800.0, 2500.0).to(made.device)
    optimizer = torch.optim.Adam(maps.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (steps - step) / (0.5 * steps)))
    statistics, left = CellActivations(NUM_CELLS, features, made.device), torch.ones(features, device=made.device)
    for step in range(steps):
        rows = torch.randint(len(points), (2048,), device=made.device)
        with torch.no_grad():
            strengths, indices = sae.encode(x[rows])
            on = torch.zeros(len(rows), features, device=made.device).scatter_(1, indices, (strengths > 0).float())
        statistics.add(image_cell[rows], on)
        if step % 50 == 0 and 0 < step < 0.6 * steps:
            maps.relocate(cells, statistics.images, statistics.mean(), None, BLUR_KM)
        match = on_uncertainty_left_by_place(on, draw(maps, points[rows])[0], continent[rows])
        loss = match.sum() / WIDTH + 1e-3 * maps.roughness()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        left.lerp_(match.detach(), 0.02)
    chosen = left.argsort()[: config.num_broad]
    log(f"    ordinary SAE, share of the on/off uncertainty left by the map: median {left.median().item():.2f}, chosen {left[chosen].median().item():.2f}", flush=True)
    kept = LevelPolygons(config.num_broad, config.regions, 8, starts[chosen], 800.0, 2500.0).to(made.device)
    kept.load_state_dict({name: value[chosen] for name, value in maps.state_dict().items()})
    return SaeWithMaps(sae, kept, chosen)


class SaeWithMaps:
    def __init__(self, sae, maps, chosen):
        self.sae, self.maps, self.chosen = sae, maps, chosen
