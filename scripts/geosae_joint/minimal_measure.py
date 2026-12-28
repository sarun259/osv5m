"""Scores of learned maps against the true features of minimal_world.py. Definitions: MINIMAL_MAPS.md. Photos: held-out contributors unless noted."""

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch.nn.functional import normalize

from minimal_model import BLUR_KM, EARTH_RADIUS_KM, Places, draw, nearest_cell, points_to_continent
from metrics import hard_map

BAND_KM, SPACING_KM, MAJOR = 200.0, 113.0, 0.1  # MAJOR: a component counts if it holds 10% of its map's photos


def pieces(inside, neighbors):
    """inside: (cells, maps) bool. Component number of every cell in every map, -1 outside and for components under 3 cells."""
    first, second = neighbors
    label = np.full(inside.shape, -1)
    for f, column in enumerate(inside.cpu().numpy().T):
        kept = column[first] & column[second]
        parts = connected_components(coo_matrix((np.ones(kept.sum()), (first[kept], second[kept])), shape=(len(column),) * 2), directed=False)[1]
        big = np.flatnonzero(np.bincount(parts, weights=column) >= 3)
        renumber = np.full(parts.max() + 1, -1)
        renumber[big] = np.arange(len(big))
        label[column, f] = renumber[parts[column]]
    return torch.from_numpy(label).to(inside.device)


def auc(scores, positive):
    """Chance that a positive outscores a negative, for every column of scores and one label."""
    ranks = scores.argsort(0).argsort(0).double() + 1
    n = positive.sum()
    return ((ranks[positive].sum(0) - n * (n + 1) / 2) / (n * (~positive).sum()).clamp(min=1)).float()


def correlations(gate, truth):
    """Correlation of one column with many."""
    gate, truth = gate - gate.mean(), truth - truth.mean(0)
    return gate @ truth / (gate.norm() * truth.norm(dim=0)).clamp(min=1e-6)


class Truth:
    """What stays the same for all models of one world."""

    def __init__(self, made):
        self.made, held = made, made.is_held
        self.earth, self.points, self.x = made.earth, made.points[held], made.encodings[held]
        self.present, self.continent = made.presence[held].float(), points_to_continent(self.points)
        self.cell = nearest_cell(self.points, self.earth, 8192)
        self.train_cell = nearest_cell(made.points[~held], self.earth, 8192)
        self.photos = self.train_cell.bincount(minlength=len(self.earth)).float()
        self.region_cells = made.regions(self.earth)
        self.region = self.region_cells[self.cell]
        cosine = self.earth @ self.earth.T
        self.km = EARTH_RADIUS_KM * cosine.clamp(-1, 1).arccos()
        self.neighbors = (self.km < 1.6 * SPACING_KM).nonzero().T.cpu().numpy()
        self.region_label = pieces(self.region_cells, self.neighbors)
        self.places = Places(made.points[~held])
        x = made.encodings[~held]
        covariance = torch.cov(x.T)
        covariance = 0.95 * covariance + 0.05 * covariance.diagonal().mean() * torch.eye(len(covariance), device=x.device)
        self.inverse = torch.linalg.inv(covariance)
        values, vectors = torch.linalg.eigh(covariance)
        self.whiten = vectors * values.rsqrt() @ vectors.T
        self.sums = torch.zeros(len(self.earth), x.shape[1], device=x.device).index_add_(0, self.train_cell, x)

    def to_border(self, inside_cells):
        """Km from every cell to the nearest cell on the other side of the map's edge. Sea doesn't count as outside."""
        return torch.where(inside_cells, self.km[:, ~inside_cells].amin(1) if (~inside_cells).any() else 1e5, self.km[:, inside_cells].amin(1))


def gates_of(model, x, broad):
    """(photos, maps): the yes/no confidence, and a score for ranking."""
    if hasattr(model, "chosen"):
        dense = torch.cat([torch.zeros(len(b), len(model.sae.decoder), device=b.device).scatter_(1, *reversed(model.sae.encode(b))) for b in x.split(8192)])[:, model.chosen]
        return (dense > 0).float(), dense
    logits = torch.cat([model.sae.gate_logits(model.sae.normalize(b))[:, :broad] for b in x.split(8192)])
    return torch.sigmoid(logits), logits


@torch.no_grad()
def measure(model, truth, broad=128):
    """Returns (summary, one row per map). Per-map values are NaN where they can't be measured."""
    t, made = truth, truth.made
    gates, scores = gates_of(model, t.x, broad)
    cells = hard_map(torch.cat([draw(model.maps, b)[0] for b in t.earth.split(4096)]))
    label = pieces(cells, t.neighbors)
    cells = label >= 0
    inside, photo_label = cells[t.cell], label[t.cell]
    both = inside.float().T @ t.region.float()
    size, true_size = inside.float().sum(0), t.region.float().sum(0)
    iou = both / (size[:, None] + true_size - both).clamp(min=1)
    precision = both / size.clamp(min=1)[:, None]
    area_precision = cells.float().T @ t.region_cells.float() / cells.float().sum(0).clamp(min=1)[:, None]
    match = iou.argmax(1)
    rows = []
    for f in range(broad):
        if size[f] < 20 or cells[:, f].float().mean() > 0.6:  # nothing drawn, or most of the world
            rows.append({"map": f, "empty": size[f].item() < 20, "world": size[f].item() >= 20})
            continue
        g = match[f].item()
        row = {"map": f, "empty": False, "world": False, "feature": g, "purity": precision[f, g].item(), "purity by area": area_precision[f, g].item(), "photo share": (size[f] / len(inside)).item()}
        counts = photo_label[inside[:, f], f].bincount()
        major = (counts >= max(15, MAJOR * size[f].item())).nonzero().ravel().tolist()
        row["components"] = len(major)
        cover, meanings, weights = [], [], []
        for c in major:
            here = photo_label[:, f] == c
            cover.append(t.region[here].float().mean(0))
            meanings.append(correlations(gates[here, f], t.present[here]))
            weights.append(here.sum().item())
        if major:
            cover, meanings, weights = torch.stack(cover), torch.stack(meanings), torch.tensor(weights, device=inside.device).float()
            if len(major) > 1:
                row["OR"] = float(not (cover > 0.5).all(0).any())  # no single feature holds most of every component
            # The gate picks out photos with feature g inside this component better than photos with any other feature.
            row["meaning"] = ((meanings.argmax(1) == g).float() @ weights / weights.sum()).item()
        # Completeness: share of g's true places of which the map covers at least half of the cells.
        parts = t.region_label[:, g]
        found = [(cells[parts == p, f].float().mean() >= 0.5).float().item() for p in range(int(parts.max()) + 1)]
        row["completeness"], row["true places"] = np.mean(found) if found else float("nan"), len(found)
        # Edges.
        distance = t.to_border(cells[:, f])
        near = distance[t.cell] < BAND_KM
        just_in, just_out = near & inside[:, f], near & ~inside[:, f]
        if min(just_in.sum(), just_out.sum()) >= 15:
            rate_in, rate_out = t.present[just_in, g].mean().item(), t.present[just_out, g].mean().item()
            row["edge precision"] = (rate_in - rate_out) / max(rate_in, rate_out, 0.02)
            gate_in, gate_out = gates[just_in, f].mean().item(), gates[just_out, f].mean().item()
            row["gate edge"] = (gate_in - gate_out) / max(gate_in, gate_out, 1e-3)  # needs no truth
        row["edge error km"] = t.to_border(t.region_cells[:, g])[distance < 1.6 * SPACING_KM].median().item()
        row["gate in"], row["gate out"] = gates[inside[:, f], f].mean().item(), gates[~inside[:, f], f].mean().item()
        row["gate-map AUC"] = auc(scores[:, f : f + 1], inside[:, f]).item()
        row |= without_truth(model, t, f, cells, label, photo_label, gates, major, counts)
        rows.append(row)
    return summarize(model, t, rows, iou, gates, scores, inside, broad), rows


def without_truth(model, t, f, cells, label, photo_label, gates, major, counts):
    """Two purity measures that real data allows. transfer: a detector learned in one component is tested in another (as in TWO_REGIONS.md).
    same meaning: cosine between components of (photos with the gate on) - (photos with it off)."""
    parts, far = [], t.continent
    for c in sorted(major, key=lambda c: -counts[c])[:3]:
        here_cells = label[:, f] == c
        ring_cells = ~cells[:, f] & (t.km[:, here_cells].amin(1) < 1000)
        n_in, n_out = t.photos[here_cells].sum(), t.photos[ring_cells].sum()
        here, ring = photo_label[:, f] == c, ring_cells[t.cell]
        if min(here.sum(), ring.sum()) < 20 or min(n_in, n_out) < 40:
            continue
        detector = t.inverse @ (t.sums[here_cells].sum(0) / n_in - t.sums[ring_cells].sum(0) / n_out)
        g, x = gates[here, f], t.x[here]
        on_off = (g @ x / g.sum().clamp(min=1e-3) - (1 - g) @ x / (1 - g).sum().clamp(min=1e-3)) @ t.whiten
        parts.append((detector, here, ring, normalize(on_off, dim=0)))
    transfer, home, meaning = [], [], []
    for i, (detector, here, ring, direction) in enumerate(parts):
        for j, (other, there, ring_there, other_direction) in enumerate(parts):
            rows = there | ring_there
            value = auc((t.x[rows] @ detector)[:, None], there[rows]).item()
            (home if i == j else transfer).append(value)
            if i < j:
                meaning.append((direction @ other_direction).item())
    return {"transfer AUC": np.mean(transfer) if transfer else np.nan, "home AUC": np.mean(home) if home else np.nan, "same meaning": np.mean(meaning) if meaning else np.nan}


def summarize(model, t, rows, iou, gates, scores, inside, broad):
    mean = lambda name: float(np.nanmean([r.get(name, np.nan) for r in rows] + [np.nan])) if any(name in r and r[name] == r[name] for r in rows) else float("nan")
    names = ["purity", "purity by area", "OR", "meaning", "completeness", "edge precision", "edge error km", "components", "photo share", "gate in", "gate out", "gate-map AUC", "transfer AUC", "home AUC",
             "same meaning", "gate edge"]
    result = {name: mean(name) for name in names} | {"empty": np.mean([r["empty"] for r in rows]), "world": np.mean([r["world"] for r in rows])}
    exists = (t.region_label.amax(0) >= 0).nonzero().ravel()
    maps, features = linear_sum_assignment(-iou[:, exists].cpu().numpy())
    features = exists[torch.from_numpy(features).to(iou.device)].tolist()
    matched = iou[maps, features]
    # Averaged over all true features, or over all maps if there are more features than maps.
    result["recovery IoU"], result["found, IoU 0.5"] = matched.mean().item(), (matched >= 0.5).float().mean().item()
    result["recovery AUC"] = np.mean([auc(scores[:, f : f + 1], t.present[:, g] > 0).item() for f, g in zip(maps, features)])
    result["best AUC"] = torch.stack([auc(scores, t.present[:, g] > 0).amax() for g in exists.tolist()]).mean().item()  # any map may serve any feature
    decoder = model.sae.decoder[model.chosen] if hasattr(model, "chosen") else model.sae.decoder[:broad]
    result["direction cosine"] = (normalize(decoder[maps], dim=1) * t.made.directions[features]).sum(1).mean().item()
    many = [i for i, g in enumerate(features) if t.region_label[:, g].max() >= 1]
    result["multi-place IoU"] = matched[many].mean().item() if many else float("nan")
    overlap = inside.float().T @ inside.float()
    size = inside.float().sum(0)
    copies = (overlap / (size[:, None] + size - overlap).clamp(min=1)).fill_diagonal_(0).amax(1)
    result["near-copies"] = (copies > 0.5).float().mean().item()
    result["gates on"] = (gates > 0.5).float().sum(1).mean().item()
    wrong = sum((b - model.sae.reconstruct(b)).square().sum() for b in t.x.split(8192))
    result["variance explained"] = (1 - wrong / (t.x - t.made.encodings[~t.made.is_held].mean(0)).square().sum()).item()
    if hasattr(model, "log_trust"):
        values, errors = model.map_values(t.places.points), []
        for b, where in zip(t.x.split(4096), t.points.split(4096)):
            guess = t.places.points[model.place_scores(model.sae.gate_logits(model.sae.normalize(b)), values, t.places.log_prior).argmax(1)]
            errors.append(EARTH_RADIUS_KM * (guess * where).sum(1).clamp(-1, 1).arccos())
        result["GeoScore"] = (5000 * (-torch.cat(errors) / 1492.7).exp()).mean().item()
    return result
