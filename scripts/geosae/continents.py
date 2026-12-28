"""Scoring concepts inside each continent, and removing continent identity from the encodings.

A feature that fires only in Arabia detects "desert" well overall, if many desert images come from there, but it can't tell
desert from non-desert within Australia. Scoring each continent separately and averaging shows the difference.
"""

import torch

from concepts import CLIMATES

NAMES = ["north america", "south america", "europe", "africa", "asia", "oceania"]
MIN_IMAGES = 40


def continent_index(latitude, longitude):
    """Approximate continent (an index into NAMES) from coordinates. Rough at borders such as the Urals and Sinai."""
    index = torch.full_like(latitude, NAMES.index("asia"), dtype=torch.long)
    # Later lines overrule earlier ones.
    index[(longitude > -20) & (longitude < 35) & (latitude < 36)] = NAMES.index("africa")
    index[(longitude >= 35) & (longitude < 52) & (latitude < 12.5)] = NAMES.index("africa")
    index[(longitude > -30) & (longitude < 45) & (latitude >= 36)] = NAMES.index("europe")
    index[(longitude > -12) & (longitude < 11) & (latitude > 35) & (latitude < 37.3) & (longitude > 0)] = NAMES.index("africa")
    index[(longitude < -30) & (latitude > 13)] = NAMES.index("north america")
    index[(longitude < -30) & (latitude <= 13)] = NAMES.index("south america")
    index[(longitude > 110) & (latitude < -10)] = NAMES.index("oceania")
    return index


def points_to_continent(points):
    return continent_index(torch.rad2deg(points[:, 2].clamp(-1, 1).asin()), torch.rad2deg(torch.atan2(points[:, 1], points[:, 0])))


def within_continent_area(scores, labels, continent, chunk=256):
    """ROC area of every feature for every label inside each continent: (continents, features, labels), NaN if too few images.

    The area is the chance that a random image with the label outscores a random one without it: 0.5 is chance.
    """
    result = torch.full((len(NAMES), scores.shape[1], labels.shape[1]), float("nan"), device=scores.device)
    for number in range(len(NAMES)):
        rows = (continent == number).nonzero().ravel()
        rows = rows[torch.randperm(len(rows), device=rows.device)]  # random order among tied scores, worth 1/2 on average
        label = labels[rows].double()
        positives, negatives = label.sum(0), (1 - label).sum(0)
        usable = (positives >= MIN_IMAGES) & (negatives >= MIN_IMAGES)
        if not usable.any():
            continue
        for start in range(0, scores.shape[1], chunk):
            block = scores[rows, start : start + chunk]
            ranks = torch.empty_like(block, dtype=torch.double)
            ranks.scatter_(0, block.argsort(dim=0, stable=True), torch.arange(1, len(rows) + 1, device=rows.device).double()[:, None].expand_as(ranks))
            # Mann-Whitney: the positives' rank sum, minus its smallest possible value, counts pairs won.
            area = (ranks.T @ label - positives * (positives + 1) / 2) / (positives * negatives)
            result[number, start : start + chunk] = torch.where(usable, area, float("nan")).float()
    return result


def best_worldwide_features(scores, labels, label_names, continent, select):
    """For each climate found on 2+ continents, pick the feature with the best continent average, and score it on fresh images.

    Returns {concept: {"feature", "mean", <continent>: area}}.
    """
    columns = [c for c, name in enumerate(label_names) if name in CLIMATES]
    picked = within_continent_area(scores[select], labels[select][:, columns], continent[select])
    table = {}
    for position, column in enumerate(columns):
        measured = ~picked[:, 0, position].isnan()
        if measured.sum() < 2:
            continue
        feature = picked[measured][:, :, position].mean(0).argmax().item()
        fresh = within_continent_area(scores[~select][:, [feature]], labels[~select][:, [column]], continent[~select])[:, 0, 0]
        table[label_names[column]] = {"feature": feature, "mean": fresh[measured].nanmean().item(),
                                      **{NAMES[i]: fresh[i].item() for i in measured.nonzero().ravel().tolist()}}
    return table


def continent_eraser(encodings, continent):
    """LEACE (Belrose et al. 2023): the smallest linear edit after which no linear model can predict the continent.

    Returns a function on encodings. It needs no location when applied, so image-only use still works.
    """
    x = encodings.double()
    z = torch.nn.functional.one_hot(continent, len(NAMES)).double()
    mean = x.mean(0)
    x, z = x - mean, z - z.mean(0)
    covariance, cross = x.T @ x / len(x), x.T @ z / len(x)
    values, vectors = torch.linalg.eigh(covariance)
    root = values.clamp(min=values.max() * 1e-8).sqrt()
    whiten, unwhiten = vectors / root @ vectors.T, vectors * root @ vectors.T
    # In whitened coordinates, the directions correlated with the continent. Rank is at most continents - 1.
    left, size, _ = torch.linalg.svd(whiten @ cross, full_matrices=False)
    left = left[:, size > 1e-6]
    edit = (unwhiten @ left @ left.T @ whiten).float()
    mean = mean.float()
    return lambda batch: batch.float() - (batch.float() - mean) @ edit.T
