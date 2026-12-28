"""Everything measured about one model with broad maps: size and place of its maps, and how its gates do on photos by left-out contributors.

Definitions: TWO_REGIONS.md. Bootstraps resample contributors (Poisson weights, the same person has the same weights in every model and seed).
Row 0 of every bootstrap is the plain estimate.
"""

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, nearest_place  # first: makes the older folders importable
from concepts import climate_classes
from continents import MIN_IMAGES, NAMES, points_to_continent, within_continent_area
from hedge import GEOSCORE_KM, hedged, kernel, kilometers_between, score
from map_report import make_areas
from metrics import distinct_maps, hard_map, within_continent_overlap
from polygon_regions import nearest_cell
from real import load_split
from run_real import SCORED
from scoring import average_precision_table
from two_earth import CELLS, cosine_of

BOOTSTRAPS, TESTED_FEATURES, TESTED_COMPONENTS = 200, 512, 6
MIN_PHOTOS, MIN_PEOPLE, NEAR_KM, APART_KM, NULLS = 20, 3, 1000, 1500, 20


def weighted_scores(scores, positive, weights):
    """AUC and average precision of one score for one label, for each row of weights (bootstraps, photos)."""
    order = scores.argsort(descending=True)
    hit, w = positive[order].float(), weights[:, order]
    hits, misses = w * hit, w * (1 - hit)
    # A positive wins against the negatives ranked below it.
    above = misses.cumsum(1)
    positives, negatives = hits.sum(1).clamp(min=1e-6), above[:, -1].clamp(min=1e-6)
    area = 1 - (hits * above).sum(1) / positives / negatives
    precision = (hits * hits.cumsum(1) / w.cumsum(1).clamp(min=1e-6)).sum(1) / positives
    return area, precision


def all_areas(scores, positive):
    """AUC of every column of scores for one label."""
    ranks = scores.argsort(0).argsort(0).double() + 1
    n = positive.sum()
    return ((ranks[positive].sum(0) - n * (n + 1) / 2) / (n * (~positive).sum())).float()


def overlap(inside):
    inside = inside.float()
    both, size = inside.T @ inside, inside.sum(0)
    return (both / (size[:, None] + size - both).clamp(min=1)).fill_diagonal_(0)


class Bench:
    """Photos by left-out people: held-out ones, and what they have in the training file, which this fold never trains on."""

    def __init__(self, data, earth, seed, exclude_seed=None):
        self.data, self.earth, device = data, earth, data.device
        folder = GEOSAE / "data"
        encodings, points, labels, names, metadata = load_split(folder, "train", "cpu")
        creator = pd.read_parquet(folder / "train_extra.parquet")["creator_id"].fillna(0).to_numpy()
        fold = lambda ids, s: pd.util.hash_array(ids.astype("int64") + s) % 5 == 0
        held_new, train_new = fold(data.held_creator, seed), fold(creator, seed)
        if exclude_seed is not None:
            held_new, train_new = held_new & ~fold(data.held_creator, exclude_seed), train_new & ~fold(creator, exclude_seed)
        assert not np.isin(creator[train_new], data.train_creator).any()
        familiar = ~fold(data.held_creator, seed)
        rows = torch.from_numpy(np.flatnonzero(train_new))
        held = torch.from_numpy(held_new).to(device)
        self.new = torch.cat([data.held[held].float(), encodings[rows].to(device).float()])
        self.points = torch.cat([data.held_points[held], points[rows].to(device)])
        self.creator = np.concatenate([data.held_creator[held_new], creator[train_new]])
        self.is_test = torch.zeros(len(data.held), dtype=torch.bool, device=device)
        self.is_test[data.test] = True
        self.is_test = torch.cat([self.is_test[held], torch.zeros(len(rows), dtype=torch.bool, device=device)])  # location scores: as in earlier tables
        self.continent, self.cell = points_to_continent(self.points), nearest_cell(self.points, earth.cells, 8192)
        self.familiar = torch.from_numpy(np.flatnonzero(familiar)).to(device)
        # Weights: one Poisson(1) draw per person and bootstrap.
        people = np.unique(np.concatenate([creator, data.held_creator]))
        drawn = np.random.default_rng(0).poisson(1.0, (BOOTSTRAPS, len(people)))
        weights = np.concatenate([np.ones((1, len(people))), drawn]).astype("float32")[:, np.searchsorted(people, self.creator)]
        self.weights = torch.from_numpy(weights).to(device)
        self.person = torch.from_numpy(np.unique(self.creator, return_inverse=True)[1]).to(device)
        print(f"{len(self.new):,} photos by {len(np.unique(self.creator)):,} left-out people, {self.is_test.sum():,} of them for location; {len(self.familiar):,} by familiar people to pick features", flush=True)

        both = pd.concat([data.held_metadata.iloc[np.flatnonzero(familiar)], data.held_metadata.iloc[np.flatnonzero(held_new)], metadata.iloc[rows.numpy()]], ignore_index=True)
        split = len(self.familiar)
        self.familiar_continent = points_to_continent(data.held_points[self.familiar])
        climate = climate_classes(both["latitude"].to_numpy(), both["longitude"].to_numpy(), GEOSAE / "external/koppen/Koeppen-Geiger-ASCII.txt")
        areas = make_areas(both, climate, torch.cat([self.familiar_continent, self.continent]).cpu().numpy())
        table = pd.read_csv(GEOSAE / "map_report/areas.csv")
        self.area_names = [n for n in table.loc[table["probe AP"] >= 0.6, "area"] if n in areas]
        truth = torch.stack([torch.from_numpy(areas[n]).to(device) for n in self.area_names], 1)
        enough = (truth[:split].sum(0) >= 20) & (truth[split:].sum(0) >= 20)
        self.area_names = [n for n, e in zip(self.area_names, enough.tolist()) if e]
        self.truth_familiar, self.truth_new = truth[:split][:, enough], truth[split:][:, enough]
        columns = [names.index(n) for n in SCORED]
        self.climate_familiar = data.held_labels[self.familiar][:, columns]
        self.climate_new = torch.cat([data.held_labels[held][:, columns], labels[rows][:, columns].to(device)])

        # Photo encodings summed per cell: the mean over any set of cells is then one matrix product.
        encodings = data.train
        self.mean = encodings[::4].float().mean(0)
        self.sums, self.counts = torch.zeros(CELLS, encodings.shape[1], device=device), earth.photos
        covariance = torch.zeros(encodings.shape[1], encodings.shape[1], device=device, dtype=torch.float64)
        for start in range(0, len(encodings), 16384):
            block = encodings[start : start + 16384].float() - self.mean
            self.sums.index_add_(0, earth.train_cell[start : start + 16384], block)
            covariance += (block.T @ block).double()
        covariance /= len(encodings)
        # A linear probe in closed form (Fisher's discriminant), with 5% shrinkage toward a round covariance.
        covariance = 0.95 * covariance + 0.05 * covariance.diagonal().mean() * torch.eye(len(covariance), device=device, dtype=torch.float64)
        self.inverse = torch.linalg.inv(covariance).float()
        self.kernels = kernel(kilometers_between(data.places.points, data.places.points), GEOSCORE_KM)

    # ---------------------------------------------------------------- location and reconstruction

    def location(self, model):
        data, rows, sae = self.data, self.is_test.nonzero().ravel(), model.sae
        values, errors = model.map_values(data.places.points), {"GeoScore": [], "GeoScore T=1": []}
        for batch in rows.split(4096):
            posterior = model.place_scores(sae.gate_logits(sae.normalize(self.new[batch])), values, data.places.log_prior).softmax(1)
            for name, used in [("GeoScore", None), ("GeoScore T=1", self.kernels)]:
                guess = data.places.points[hedged(posterior, used)].double()
                kilometers = 6371 * (guess * self.points[batch].double()).sum(1).clamp(-1, 1).arccos()
                errors[name].append(score(kilometers).float())
        w = self.weights[:, rows]
        return {name: w @ torch.cat(parts) / w.sum(1) for name, parts in errors.items()}

    def variance(self, model):
        wrong, total = [], []
        for batch in self.new.split(8192):
            truth = model.sae.normalize(batch)
            wrong.append((model.sae.decode(*model.sae.encode(batch)) - truth).square().sum(1))
            total.append(truth.square().sum(1))  # the mean is about 0 after normalizing
        return {"variance explained": 1 - self.weights @ torch.cat(wrong) / (self.weights @ torch.cat(total))}

    # ---------------------------------------------------------------- maps

    def geometry(self, drawn, values, pieces):
        """One row per map and one per component. values: the soft map in every cell."""
        e, maps, components = self.earth, [], []
        dense = e.us | e.europe
        land_share = e.land / e.land.sum()
        for f, parts in enumerate(pieces):
            column, soft = drawn[:, f], values[:, f]
            row = {"map": f, "components": parts.shape[1], "million km2": (e.land[column].sum() / 1e6).item(), "photo share": (e.photos[column].sum() / e.photos.sum()).item(),
                   "all-photo share": (e.all_photos[column].sum() / e.all_photos.sum()).item(), "land share": land_share[column].sum().item(),
                   "dense share": (e.land[column & dense].sum() / e.land[column].sum().clamp(min=1)).item(),
                   "US share": (e.land[column & e.us].sum() / e.land[e.us].sum()).item(), "Europe share": (e.land[column & e.europe].sum() / e.land[e.europe].sum()).item(),
                   "hidden": 1 - ((soft * e.photos)[column].sum() / (soft * e.photos).sum().clamp(min=1e-6)).item()}
            for c in range(parts.shape[1]):
                cells = torch.from_numpy(parts[:, c]).to(drawn.device)
                by_continent = torch.zeros(len(NAMES), device=drawn.device).index_add_(0, e.continent[cells], e.land[cells])
                home = int(by_continent.argmax())
                area, share = by_continent.sum().item() / 1e6, (by_continent[home] / e.continent_land[home]).item()
                center = torch.nn.functional.normalize(e.cells[cells].sum(0), dim=0).tolist()
                components.append({"map": f, "component": c, "million km2": area, "continent": NAMES[home], "continent share": share, "photo share": (e.photos[cells].sum() / e.photos.sum()).item(),
                                   "specific": area <= 2 and share <= 0.2, "blob": area > 4 or share > 0.4, "x": center[0], "y": center[1], "z": center[2]})
            maps.append(row)
        return pd.DataFrame(maps), pd.DataFrame(components)

    def gate_map_agreement(self, logits, drawn):
        """Per map: AUC and AP lift of the gate against the drawn map, inside each continent, averaged over continents. Then the mean over maps."""
        inside, areas, lifts, counts = drawn[self.cell], [], [], []
        rows_of = [(self.continent == n).nonzero().ravel() for n in range(len(NAMES))]
        for f in range(logits.shape[1]):
            area, lift = [], []
            for rows in rows_of:
                positive = inside[rows, f]
                if min(positive.sum(), (~positive).sum()) < MIN_IMAGES:
                    continue
                w = self.weights[:, rows]
                a, p = weighted_scores(logits[rows, f], positive, w)
                base = w @ positive.float() / w.sum(1).clamp(min=1)
                area.append(a), lift.append((p - base) / (1 - base))
            counts.append(len(area))
            if area:
                areas.append(torch.stack(area).mean(0)), lifts.append(torch.stack(lift).mean(0))
        areas, lifts = torch.stack(areas), torch.stack(lifts)
        return {"gate-map AUC": areas.mean(0), "gate-map AP lift": lifts.mean(0)}, np.array(counts)

    def concepts(self, model, broad):
        """Best broad feature per concept, picked on familiar people's photos and scored on left-out people's."""
        familiar, sae = self.data.held[self.familiar], model.sae
        gate = lambda x: torch.cat([sae.gate_logits(sae.normalize(b.float()))[:, :broad] for b in x.split(8192)])
        old, new = gate(familiar), gate(self.new)
        values = lambda points: torch.cat([model.maps(b, 75.0) for b in points.split(4096)])
        old_map, new_map = hard_map(values(self.data.held_points[self.familiar])), hard_map(values(self.points))
        boots = {}
        # Climates worldwide: agreement inside each continent, as in scripts/geosae_location/metrics.score_model.
        area = 2 * within_continent_area(old, self.climate_familiar, self.familiar_continent).nanmean(0) - 1
        iou = within_continent_overlap(old_map, self.climate_familiar, self.familiar_continent).nanmean(0)
        chosen = ((area + iou) / 2).argmax(0)
        by_precision = average_precision_table(old, self.climate_familiar).argmax(0)
        aucs, ious = [], []
        for c, f in enumerate(chosen.tolist()):
            found_a, found_i = [], []
            for n in range(len(NAMES)):
                rows = (self.continent == n).nonzero().ravel()
                truth, w = self.climate_new[rows, c], self.weights[:, rows]
                if min(truth.sum(), (~truth).sum()) < MIN_IMAGES:
                    continue
                found_a.append(weighted_scores(new[rows, f], truth, w)[0])
                drawn = new_map[rows, f]
                found_i.append(w @ (drawn & truth).float() / (w @ (drawn | truth).float()).clamp(min=1))
            aucs.append(torch.stack(found_a).mean(0)), ious.append(torch.stack(found_i).mean(0))
        boots["climate AUC"], boots["climate map IoU"] = torch.stack(aucs).mean(0), torch.stack(ious).mean(0)
        boots["climate AP"] = torch.stack([weighted_scores(new[:, f], self.climate_new[:, c], self.weights)[1] for c, f in enumerate(by_precision.tolist())]).mean(0)
        # Smaller named areas.
        by_gate = average_precision_table(old, self.truth_familiar).argmax(0)
        first, second = old_map.float(), self.truth_familiar.float()
        both = first.T @ second
        by_map = (both / (first.sum(0)[:, None] + second.sum(0) - both).clamp(min=1)).argmax(0)
        precision = torch.stack([weighted_scores(new[:, f], self.truth_new[:, c], self.weights)[1] for c, f in enumerate(by_gate.tolist())])
        ious = torch.stack([self.weights @ (new_map[:, f] & self.truth_new[:, c]).float() / (self.weights @ (new_map[:, f] | self.truth_new[:, c]).float()).clamp(min=1) for c, f in enumerate(by_map.tolist())])
        boots |= {"area AP": precision.mean(0), "area map IoU": ious.mean(0), "areas found by gate": (precision >= 0.5).float().sum(0), "areas found by map": (ious >= 0.5).float().sum(0)}
        table = pd.DataFrame({"area": self.area_names, "AP": precision[:, 0].cpu(), "IoU": ious[:, 0].cpu(), "gate feature": by_gate.cpu(), "map feature": by_map.cpu()})
        return boots, table, new

    # ---------------------------------------------------------------- pairs

    def pairs(self, logits, drawn, pieces, components, seed):
        """logits, drawn, pieces: of the tested maps only. Returns (component table with detection, pair table)."""
        e, random = self.earth, np.random.default_rng(seed)
        kept, masks = [], []
        for f, parts in enumerate(pieces):
            choice = np.sort(random.permutation(parts.shape[1])[:TESTED_COMPONENTS])
            kept += [(f, c) for c in choice]
            masks.append(parts[:, choice])
        table = pd.DataFrame(kept, columns=["map", "component"]).merge(components, on=["map", "component"], how="left", validate="one_to_one")
        masks = torch.from_numpy(np.concatenate(masks, 1)).to(logits.device)
        feature = torch.from_numpy(table["map"].to_numpy()).to(logits.device)
        home = torch.tensor([NAMES.index(c) for c in table["continent"]], device=logits.device)
        # Surroundings: outside the drawn map, on the same continent, within 1,000 km of some cell of the component.
        around = torch.zeros_like(masks)
        for t in range(masks.shape[1]):
            around[:, t] = ((e.cells @ e.cells[masks[:, t]].T).amax(1) > cosine_of(NEAR_KM)) & ~drawn[:, feature[t]] & (e.continent == home[t])
        side = lambda m: (m.float().T @ self.sums) / (m.float().T @ self.counts).clamp(min=1)[:, None]
        probes = (side(masks) - side(around)) @ self.inverse  # one per component
        seen = self.new - self.mean
        trained = ((masks.float().T @ self.counts) >= MIN_PHOTOS) & ((around.float().T @ self.counts) >= MIN_PHOTOS)
        count = len(table)
        transfer, gates = torch.full((count, count), float("nan"), device=logits.device), torch.full((logits.shape[1], count), float("nan"), device=logits.device)
        testable, detected, low = np.zeros(count, bool), np.full(count, np.nan), np.full(count, np.nan)
        for t in range(count):
            rows = ((masks[:, t] | around[:, t])[self.cell]).nonzero().ravel()
            positive = masks[:, t][self.cell[rows]]
            if min(positive.sum(), (~positive).sum()) < MIN_PHOTOS or min(len(self.person[rows][p].unique()) for p in [positive, ~positive]) < MIN_PEOPLE or not trained[t]:
                continue
            testable[t] = True
            transfer[:, t] = all_areas(seen[rows] @ probes.T, positive)
            gates[:, t] = all_areas(logits[rows], positive)
            area = weighted_scores(logits[rows, feature[t]], positive, self.weights[:, rows])[0]
            detected[t], low[t] = area[0].item(), area[1:].quantile(0.05).item()
        table["testable"], table["gate AUC"], table["gate AUC low"] = testable, detected, low
        table["detected"] = testable & (detected >= 0.60) & (low > 0.5)
        # Floor: a random other gate on the same component. Same AUC rule, but without the resampling.
        other = torch.from_numpy(random.integers(1, logits.shape[1], count)).to(logits.device)
        table["other gate AUC"] = gates[(feature + other) % logits.shape[1], torch.arange(count, device=logits.device)].cpu().numpy()
        table["probe AUC at home"] = transfer.diagonal().cpu().numpy()

        centers, transfer = table[["x", "y", "z"]].to_numpy(), transfer.cpu().numpy()
        near = centers @ centers.T > cosine_of(APART_KM)
        shared = (masks.float().T @ masks.float() > 0).cpu().numpy()
        continent, owner, rows = home.cpu().numpy(), table["map"].to_numpy(), []
        for f in range(len(pieces)):
            own = np.flatnonzero((owner == f) & testable)
            if len(own) < 2:
                continue
            a, b = random.choice(own, 2, replace=False)
            row = {"map": f, "a": a, "b": b, "km": 6371 * np.arccos(np.clip(centers[a] @ centers[b], -1, 1)), "same continent": continent[a] == continent[b], "real": table["detected"][a] and table["detected"][b]}
            if not near[a, b]:
                nulls = np.flatnonzero(testable & (owner != f) & (continent == continent[b]) & ~near[a] & ~shared[a] & ~shared[b])
                if len(nulls) >= NULLS // 2:
                    nulls = random.permutation(nulls)[:NULLS]
                    row["transfer"] = (transfer[a, b] + transfer[b, a]) / 2
                    null = (transfer[a, nulls] + transfer[nulls, a]) / 2
                    row |= {"null mean": null.mean(), "null 90%": np.quantile(null, 0.9), "null passes": np.mean(null >= 0.6)}
                    row["shares a cue"] = row["transfer"] >= 0.6 and row["transfer"] > row["null 90%"]
            rows.append(row)
        columns = ["map", "a", "b", "km", "same continent", "real", "transfer", "null mean", "null 90%", "null passes", "shares a cue"]
        return table, pd.DataFrame(rows, columns=columns)


@torch.no_grad()
def measure(bench, model, seed):
    """Returns (dict of plain numbers, {name: bootstrap row}, tables)."""
    broad, earth = len(model.maps.center), bench.earth
    values = torch.cat([model.maps(b, 75.0) for b in earth.cells.split(4096)])
    drawn = hard_map(values)
    pieces = earth.pieces(drawn)
    maps, components = bench.geometry(drawn, values, pieces)
    boots = bench.location(model) | bench.variance(model)
    more, areas, logits = bench.concepts(model, broad)
    boots |= more
    alive = np.flatnonzero(maps["components"] > 0)
    tested = np.sort(np.random.default_rng(seed).permutation(alive)[:TESTED_FEATURES])
    logits, part = logits[:, tested], drawn[:, tested]
    agreement, continents = bench.gate_map_agreement(logits, part)
    boots |= agreement
    renumbered = components.assign(map=components["map"].map({f: i for i, f in enumerate(tested)})).dropna(subset="map").astype({"map": int})
    tests, pairs = bench.pairs(logits, part, [pieces[f] for f in tested], renumbered, seed)
    for table in [tests, pairs]:
        table["map"] = tested[table["map"]]

    # Redundancy, on cells with photos.
    seen = drawn[earth.photos > 0][:, alive]
    iou = overlap(seen)
    left = torch.zeros(len(alive), dtype=torch.bool, device=iou.device)
    for f in seen.sum(0).argsort(descending=True).tolist():  # biggest first
        left[f] = not (iou[f][left] > 0.5).any()
    gate = torch.sigmoid(logits)
    gate = (gate - gate.mean(0)) / gate.std(0).clamp(min=1e-6)
    share = lambda condition: float(np.mean(condition))
    live, far = maps.iloc[alive], pairs.dropna(subset="transfer")
    numbers = {
        "maps": broad, "empty maps": broad - len(alive), "components, median": live["components"].median(), "components, 90%": live["components"].quantile(0.9), "components, most": live["components"].max(), "share with 2+": share(live["components"] >= 2),
        "map million km2": live["million km2"].median(), "component million km2": components["million km2"].median(), "component, 90%": components["million km2"].quantile(0.9), "largest component": components["million km2"].max(),
        "specific components": components["specific"].mean(), "blobs": components["blob"].mean(), "maps with a blob": components.groupby("map")["blob"].any().mean(), "maps all specific": components.groupby("map")["specific"].all().mean(),
        "US-and-Europe maps": share((live["US share"] > 0.25) & (live["Europe share"] > 0.25)), "mostly dense": share(live["dense share"] > 0.5), "photo share": live["photo share"].median(),
        "photo density": (live["photo share"] / live["land share"]).median(), "all-photo density": (live["all-photo share"] / live["land share"]).median(), "hidden": live["hidden"].median(), "largest continent share": components.groupby("map")["continent share"].max().median(),
        "near-copies": (iou.amax(1) > 0.5).float().mean().item(), "left without copies": int(left.sum()), "distinct maps": distinct_maps(seen), "effective gates": (gate.shape[1] ** 2 / (gate.T @ gate / len(gate)).square().sum()).item(),
        "land covered 1+": (earth.land[drawn.any(1)].sum() / earth.land.sum()).item(),
        "testable components": tests["testable"].mean(), "detected": tests.loc[tests["testable"], "detected"].mean(), "component gate AUC": tests["gate AUC"].median(), "other gate passes": (tests.loc[tests["testable"], "other gate AUC"] >= 0.6).mean(),
        "pairs tested": len(pairs), "real pairs": pairs["real"].astype(float).mean(), "pairs on one continent": pairs["same continent"].astype(float).mean(), "far pairs": len(far), "shares a cue": far["shares a cue"].astype(float).mean(),
        "transfer AUC": far["transfer"].mean(), "null transfer AUC": far["null mean"].mean(), "null passes 0.6": far["null passes"].mean(), "probe AUC at home": tests["probe AUC at home"].median(),
        "real and shared": (far["real"].astype(bool) & far["shares a cue"].astype(bool)).mean(), "continents measured": continents.mean(), "trust broad": model.log_trust[:broad].exp().median().item()}
    return numbers, {k: v.cpu().numpy() for k, v in boots.items()}, {"maps": maps, "components": components, "tests": tests, "pairs": pairs, "areas": areas}
