"""Scores for a model with image-only codes and maps, against known concepts.

Primary score, fixed before any run: for every concept, choose the one feature with the best worldwide score on the
selection half, and report its worldwide score on the other half. The worldwide score is the mean of
  2 * AUC - 1  of the code (image-only) inside each continent, averaged over continents, and
  IoU          of the map with the true map inside each continent, averaged over continents.
Both are 0 for a useless feature and 1 for a perfect one. A feature for Arabia alone gets credit on one continent only.
"""

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from continents import MIN_IMAGES, NAMES, within_continent_area
from polygon_regions import EARTH_RADIUS_KM, nearest_cell
from scoring import average_precision_table


def continent_mean(table):
    """Average over the first axis, skipping continents where the concept can't be measured."""
    return table.nanmean(dim=0)


def within_continent_overlap(inside, labels, continent):
    """IoU of every map with every concept inside each continent: (continents, maps, concepts), NaN if too few images."""
    result = torch.full((len(NAMES), inside.shape[1], labels.shape[1]), float("nan"), device=inside.device)
    for number in range(len(NAMES)):
        rows = continent == number
        first, second = inside[rows].float(), labels[rows].float()
        both = first.T @ second
        either = first.sum(0)[:, None] + second.sum(0) - both
        usable = (second.sum(0) >= MIN_IMAGES) & ((1 - second).sum(0) >= MIN_IMAGES)
        result[number] = torch.where(usable, both / either.clamp(min=1), float("nan"))
    return result


def worldwide_table(codes, inside, labels, continent):
    area = 2 * continent_mean(within_continent_area(codes, labels, continent)) - 1
    overlap = continent_mean(within_continent_overlap(inside, labels, continent))
    return area, overlap


def count_pieces(inside_cells, cells, spacing_km=320.0):
    """Connected pieces of each hard map, given on the cells that contain images. Cells within 1.6 spacings are joined."""
    near = (cells @ cells.T) > np.cos(1.6 * spacing_km / EARTH_RADIUS_KM)
    first, second = near.nonzero().cpu().numpy().T
    pieces = []
    for column in inside_cells.cpu().numpy().T:
        kept = column[first] & column[second]
        graph = coo_matrix((np.ones(kept.sum()), (first[kept], second[kept])), shape=(len(column), len(column)))
        labels = connected_components(graph, directed=False)[1]
        pieces.append(len(np.unique(labels[column])))
    return np.array(pieces)


def keep_largest_pieces(table, points, cells, most, spacing_km=320.0):
    """Drop all but the `most` connected pieces holding the most images, from maps given as (cells, features) bool.

    Uses training locations only. Cells without images can't hold a piece's images, and are dropped.
    """
    near = ((cells @ cells.T) > np.cos(1.6 * spacing_km / EARTH_RADIUS_KM)).nonzero().cpu().numpy().T
    images = nearest_cell(points, cells).bincount(minlength=len(cells)).cpu().numpy()
    occupied = images > 0
    result = np.zeros(table.shape, dtype=bool)
    for feature, column in enumerate(table.cpu().numpy().T):
        column = column & occupied
        kept = column[near[0]] & column[near[1]]
        graph = coo_matrix((np.ones(kept.sum()), (near[0][kept], near[1][kept])), shape=(len(column), len(column)))
        piece = connected_components(graph, directed=False)[1]
        weight = np.bincount(piece, weights=images * column)
        result[:, feature] = column & np.isin(piece, np.argsort(-weight)[:most])
    return torch.from_numpy(result).to(table.device)


@torch.no_grad()
def map_values(maps, points, batch_size=4096, final_blur_km=75.0):
    return torch.cat([maps(batch, final_blur_km) for batch in points.split(batch_size)])


def hard_map(values):
    """Inside means above half of the map's own peak. For yes/no maps the peak is 1, so this is the usual 0.5 cut.

    A map that never reaches 0.05 is counted as empty.
    """
    peak = values.amax(dim=0)
    return (values > peak / 2) & (peak > 0.05)


def distinct_maps(inside):
    """Effective number of different maps: (sum of eigenvalues)^2 / sum of eigenvalues^2 of the maps' correlations.

    Equals the number of maps if all are unrelated, and 1 if all are the same. Empty maps don't count.
    """
    member = inside[:, inside.any(0) & ~inside.all(0)].float()
    standard = (member - member.mean(0)) / member.std(0)
    correlation = standard.T @ standard / len(member)
    return (len(correlation) ** 2 / correlation.square().sum()).item()


def linear_scores(sae, encodings, batch_size=8192):
    """Encoder direction * encoding, with no ReLU, sigmoid or TopK, so that no model is held back by ties."""
    weights = sae.decoder if getattr(sae, "tied", False) else sae.encoder
    return torch.cat([sae.normalize(batch.float()) @ weights.T for batch in encodings.split(batch_size)])


def two_level_maps(codes, points, cells):
    """The best map for a feature that has none: split cells by mean activation into the two levels that fit it best.

    For each feature, tries every cut in the sorted cell means and keeps the one with the smallest squared error,
    counting each cell by its images (Otsu's method). Returns a (cells, features) bool table.
    """
    cell = nearest_cell(points, cells)
    images = cell.bincount(minlength=len(cells)).float()
    means = torch.zeros(len(cells), codes.shape[1], device=codes.device).index_add_(0, cell, codes) / images.clamp(min=1)[:, None]
    ordered, order = means.sort(dim=0, descending=True)
    weight = images[order]
    above = weight.cumsum(0)
    above_sum = (weight * ordered).cumsum(0)
    below = above[-1] - above
    # Between-group variance is largest where within-group squared error is smallest.
    gap = above_sum / above.clamp(min=1) - (above_sum[-1] - above_sum) / below.clamp(min=1)
    best = (above * below * gap.square()).argmax(dim=0)
    return means >= ordered.gather(0, best[None])


def score_model(codes, inside, labels, continent, select, points, cells, values=None):
    """One dict of scores. codes and inside: (images, features), labels: (images, concepts), all held out."""
    area, overlap = worldwide_table(codes[select], inside[select], labels[select], continent[select])
    chosen = ((area + overlap) / 2).argmax(dim=0)
    fresh = ~select
    area, overlap = worldwide_table(codes[fresh][:, chosen], inside[fresh][:, chosen], labels[fresh], continent[fresh])
    area, overlap = area.diagonal(), overlap.diagonal()
    each = (area + overlap) / 2

    # How the earlier experiments chose features: by plain average precision. Do those maps cover the whole concept?
    by_precision = average_precision_table(codes[select], labels[select]).argmax(dim=0)
    precision = average_precision_table(codes[fresh][:, by_precision], labels[fresh]).diagonal()
    recall = torch.full((len(NAMES), labels.shape[1]), float("nan"), device=codes.device)
    for number in range(len(NAMES)):
        rows = continent == number
        positives = labels[rows].float().sum(0)
        found = (inside[rows][:, by_precision] & labels[rows]).float().sum(0)
        recall[number] = torch.where(positives >= MIN_IMAGES, found / positives, float("nan"))
    covered = torch.where(recall.isnan(), recall, (recall >= 0.25).float()).nanmean(0)

    cell = nearest_cell(points, cells)
    occupied = cell.bincount(minlength=len(cells)) >= 5
    # A cell is inside a map if most of its images are.
    share = torch.zeros(len(cells), inside.shape[1], device=codes.device).index_add_(0, cell, inside.float())
    share = share / cell.bincount(minlength=len(cells)).clamp(min=1)[:, None]
    pieces = count_pieces(share[occupied] > 0.5, cells[occupied])
    # Threshold-free version of the map score: does the map value rank places inside the concept above others?
    values = inside.float() if values is None else values
    map_area = continent_mean(within_continent_area(values[fresh][:, chosen], labels[fresh], continent[fresh])).diagonal()
    return {"primary": each.mean().item(), "within_AUC": (area.mean().item() + 1) / 2, "within_IoU": overlap.mean().item(), "map_AUC": map_area.mean().item(), "distinct": distinct_maps(inside),
            "AP": precision.mean().item(), "continents_covered": covered.mean().item(), "pieces": float(np.median(pieces)),
            "pieces_90th": float(np.quantile(pieces, 0.9)), "map_size": inside.float().mean(0).median().item(),
            "chosen_pieces": float(np.median(pieces[chosen.cpu().numpy()]))}, each
