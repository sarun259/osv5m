"""How redundant are the full run's broad and small maps? Train photos only: people left out of training, and photos trained on.

1. Overlap: how many maps have a near-copy (IoU > 0.5), and do the copies' gates also agree?
2. Removal: drop maps, refit the trust weights on trained-on photos, and score. What can be dropped for free is redundant.
"""

import numpy as np
import pandas as pd
import torch

from full_data import FULL_RUN, FullData  # first: makes the older folders importable
from full_evaluate import OurModel
from full_photos import FrozenBlocks, photo_parts
from full_train import kilometers_between_pairs
from hedge import GEOSCORE_KM, hedged, kernel, kilometers_between, score
from joint import soft_cross_entropy, soft_place_targets
from metrics import hard_map
from pathlib import Path
from polygon_regions import fibonacci_cells, nearest_cell

SHARDS = Path.home() / "orcd/scratch/osv5m-wds/train"
FIT, SCORED = 24_000, 8_000


def overlap(inside):
    """IoU of every pair of columns, 0 on the diagonal."""
    inside = inside.float()
    both = inside.T @ inside
    size = inside.sum(0)
    return (both / (size[:, None] + size - both).clamp(min=1)).fill_diagonal_(0)


def without_copies(iou, size, limit):
    """Biggest map first, keep a map only if it isn't a near-copy of one already kept."""
    kept = torch.zeros(len(iou), dtype=torch.bool, device=iou.device)
    for f in size.argsort(descending=True).tolist():
        kept[f] = not (iou[f][kept] > limit).any()
    return kept


@torch.no_grad()
def gate_logits(ours, rows, data):
    frozen, sae, parts = FrozenBlocks().cuda(), ours.scorer.model.sae, []
    for number, (_, pixels) in enumerate(photo_parts(rows, data.photo_index, SHARDS, workers=7)):
        parts.append(sae.gate_logits(sae.normalize(ours.encoder(frozen(pixels)))).float())
        if number % 20 == 0:
            print(f"encoded {number * 256:,}/{len(rows):,}", flush=True)
    return torch.cat(parts)


def refit(evidence, values, targets, log_prior, log_trust, keep):
    """Trust of the kept maps, starting from the trained one. The gates and maps stay as they are."""
    weights = log_trust[keep].clone().requires_grad_()
    optimizer, x, v = torch.optim.Adam([weights], lr=0.03), evidence[:, keep], values[:, keep].T
    ones, generator = torch.ones(2048, device=x.device), torch.Generator().manual_seed(0)
    for epoch in range(15):
        for group in optimizer.param_groups:
            group["lr"] = 0.03 * (1 - epoch / 15)
        for batch in torch.randperm(len(x), generator=generator)[: len(x) // 2048 * 2048].view(-1, 2048).cuda():
            loss = soft_cross_entropy((x[batch] * weights.exp()) @ v + log_prior, targets[batch], ones)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return weights.detach()


def main():
    data = FullData()
    ours = OurModel("maps", data)
    model, places = ours.scorer.model, data.places
    broad, small = len(model.maps.center), model.small.levels
    features = broad + sum(small)
    kind = {"broad": slice(0, broad), "384 cells": slice(broad, broad + small[0]), "1,536 cells": slice(broad + small[0], features)}

    # 1. Overlap, on the pieces of the Earth (about 110 km wide) that have training photos.
    earth = fibonacci_cells(40_000, "cuda")
    land = earth[nearest_cell(data.train_points, earth).unique()]
    with torch.no_grad():
        values_land = torch.cat([model.map_values(b) for b in land.split(2048)])
    inside = torch.cat([hard_map(values_land[:, :broad]), values_land[:, broad:] > 0.5], 1)
    size = inside.sum(0)
    print(f"\n{len(land):,} pieces of land with photos. Cells in pieces (median): " + ", ".join(f"{k} {size[v].median():.0f}" for k, v in kind.items()))

    rows_new = data.monitor_rows[torch.randperm(len(data.monitor_rows), generator=torch.Generator().manual_seed(2))[:SCORED]]
    # Fit and scoring photos follow the training draws, so take them from the draws themselves.
    draws = data.draws[torch.randperm(len(data.draws), generator=torch.Generator().manual_seed(4))[: 2 * (FIT + SCORED)]].unique()
    draws = draws[torch.randperm(len(draws), generator=torch.Generator().manual_seed(5))[: FIT + SCORED]]
    rows = torch.cat([rows_new, draws])
    order = rows.argsort()  # neighbors in a tar are read together
    logits = torch.empty(len(rows), features, device="cuda")
    logits[order.cuda()] = gate_logits(ours, rows[order], data)
    groups = {"new": slice(0, len(rows_new)), "trained on": slice(len(rows_new), len(rows_new) + SCORED), "fit": slice(len(rows_new) + SCORED, len(rows))}

    gates = torch.sigmoid(logits[: groups["fit"].start])
    standard = (gates - gates.mean(0)) / gates.std(0).clamp(min=1e-6)
    correlation = (standard.T @ standard / len(gates)).fill_diagonal_(0)
    direction = torch.nn.functional.normalize(model.sae.decoder.detach(), dim=1)
    print("\nWithin one kind of map: nearest other map")
    for name, part in kind.items():
        iou = overlap(inside[:, part])
        closest, partner = iou.max(1)
        copies = closest > 0.5
        corr, cosine = correlation[part, part], (direction[part] @ direction[part].T).fill_diagonal_(0)
        own = torch.arange(len(iou), device="cuda")
        line = f"{name}: near-copy {copies.float().mean():.1%}, median nearest IoU {closest.median():.3f}, left without copies {without_copies(iou, size[part], 0.5).sum()} of {len(iou)}"
        line += f" (IoU 0.3: {without_copies(iou, size[part], 0.3).sum()}), highest gate correlation with another: median {corr.amax(1).median():.2f}, over 0.7 {(corr.amax(1) > 0.7).float().mean():.1%}, over 0.9 {(corr.amax(1) > 0.9).float().mean():.1%}"
        spectrum = torch.linalg.eigvalsh(corr + torch.eye(len(corr), device="cuda")).clamp(min=0)
        line += f", effective number of gates {(spectrum.sum() ** 2 / spectrum.square().sum()):.0f}, directions for 90% of gate variance {int((spectrum.flip(0).cumsum(0) / spectrum.sum() < 0.9).sum()) + 1}"
        if copies.any():
            line += f"\n    near-copies: gate correlation with the copy, median {corr[own, partner][copies].median():.2f}, decoder cosine {cosine[own, partner][copies].median():.2f}"
        print(line, flush=True)
    both = inside[:, kind["384 cells"]].float().T @ inside[:, kind["1,536 cells"]].float()
    big_enough = size[kind["1,536 cells"]] > 0
    held = (both.amax(0) / size[kind["1,536 cells"]].clamp(min=1))[big_enough]
    print(f"1,536 cells: median {held.median():.0%} of a small cell lies in one of the 384 cells. Best gate correlation with a 384 cell: "
          f"median {correlation[kind['1,536 cells'], kind['384 cells']].amax(1).median():.2f}")
    print(f"broad maps' best gate correlation with any small one: median {correlation[:broad, broad:].amax(1).median():.2f}", flush=True)
    trust = model.log_trust.exp().detach()
    print("share of a kind's total trust held by its top 10%: " + ", ".join(f"{k} {trust[v].sort(descending=True).values[: len(trust[v]) // 10].sum() / trust[v].sum():.0%}" for k, v in kind.items()))

    # 2. Removal.
    values = model.map_values(places.points).detach()
    evidence, log_trust = (logits - model.base_logit()).detach(), model.log_trust.detach()
    points = data.points[rows.cuda()]
    targets = torch.cat([soft_place_targets(b, places, 30.0) for b in points[groups["fit"]].split(2048)])
    kernels = kernel(kilometers_between(places.points, places.points), GEOSCORE_KM)
    everything = torch.ones(features, dtype=torch.bool, device="cuda")
    broad_iou, choices = overlap(inside[:, :broad]), {"all maps": everything}

    def drop(name, part, kept):
        choices[name] = everything.clone()
        choices[name][part] = kept
    drop("no broad", kind["broad"], False)
    drop("no 384 cells", kind["384 cells"], False)
    drop("no 1,536 cells", kind["1,536 cells"], False)
    drop("no small", slice(broad, features), False)
    for limit in [0.5, 0.3]:
        kept = without_copies(broad_iou, size[:broad], limit)
        drop(f"broad without copies (IoU {limit}): {kept.sum()} left", kind["broad"], kept)
    for seed in range(2):
        generator = torch.Generator().manual_seed(seed)
        for count in [256, 128, 64]:
            drop(f"random {count} broad, draw {seed}", kind["broad"], (torch.randperm(broad, generator=generator) < count).cuda())
        drop(f"random half of the 1,536 cells, draw {seed}", kind["1,536 cells"], (torch.randperm(small[1], generator=generator) < small[1] // 2).cuda())
    for count in [128, 64]:
        drop(f"{count} most trusted broad", kind["broad"], trust[:broad].argsort(descending=True).argsort() < count)

    table = []
    for name, keep in choices.items():
        for how, weights in {"refit": refit(evidence[groups["fit"]], values, targets, places.log_prior, log_trust, keep), "as trained": log_trust[keep]}.items():
            result = {"maps": name, "trust": how}
            for group in ["new", "trained on"]:
                scores = (evidence[groups[group]][:, keep] * weights.exp()) @ values[:, keep].T + places.log_prior
                for label, kernel_used in {"argmax": None, "T=1": kernels}.items():
                    guess = hedged(scores.softmax(1), kernel_used)
                    result[f"{group} {label}"] = score(kilometers_between_pairs(places.points[guess], points[groups[group]])).mean().item()
            table.append(result)
            print({k: round(v) if isinstance(v, float) else v for k, v in result.items()}, flush=True)
    table = pd.DataFrame(table)
    table.to_csv(FULL_RUN / "redundancy_check.csv", index=False)
    print(table.round(0).to_string())


if __name__ == "__main__":
    assert torch.get_float32_matmul_precision() == "highest"
    main()
