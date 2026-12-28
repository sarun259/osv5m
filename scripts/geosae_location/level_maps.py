"""Smooth, simple maps with levels: a few polygons, each with its own height and edge width, falling to 0 elsewhere.

A level is read as P(feature on | place): 0.3 means that about 30% of images from there turn the feature on.
"""

import math

import torch
from torch import nn

from continents import NAMES
from polygon_regions import CANDIDATE_RADII_KM, EARTH_RADIUS_KM, OFF_KM, PolygonRegions

START_LEVEL, START_FALLOFF_KM = 0.5, 250.0
NEARLY_ZERO = 0.01  # P(on) far outside every region


class LevelPolygons(PolygonRegions):
    """free_levels: every region has its own height, otherwise one height per feature.
    smooth_edges: every region has its own learned edge width, otherwise the usual blur that shrinks during training."""

    def __init__(self, *arguments, free_levels=True, smooth_edges=True):
        super().__init__(*arguments)
        self.smooth_edges = smooth_edges
        features, regions = self.center.shape[:2]
        # Broadcasting a last axis of 1 is what ties a feature's levels together.
        self.level_logit = nn.Parameter(torch.zeros(features, regions if free_levels else 1, device=self.center.device))
        if smooth_edges:
            self.log_falloff = nn.Parameter(torch.full((features, regions), START_FALLOFF_KM, device=self.center.device).log())

    def region_values(self, points, blur_km):
        falloff_km = self.log_falloff.exp().clamp(50.0, 1500.0) if self.smooth_edges else blur_km
        return torch.sigmoid(self.level_logit) * torch.sigmoid(self.signed_km(points) / falloff_km)

    @torch.no_grad()
    def relocate(self, cells, images, mean_activation, amplitude, blur_km, min_gain_share=0.01, margin=1.2):
        """Move each feature's least useful region to where a new one, at its own best level, would help most.

        The parent class values every place against one shared level, so it can't see a region at level 0.2 next to one at
        0.9. Here a new disk is fitted to what the current map gets wrong (matching pursuit). With residual r and n images
        per cell, the best extra level on a disk is sum(n r) / sum(n), which lowers the squared error by
        sum(n r)^2 / sum(n).
        """
        outside = 1 - self.region_values(cells, blur_km)  # (cells, features, regions)
        current = 1 - outside.prod(dim=-1)
        residual = mean_activation - current
        weight = images[:, None]
        num_regions = outside.shape[-1]
        # How much the squared error would rise without each region.
        rise = torch.stack([(weight * ((mean_activation - 1 + outside[..., [s for s in range(num_regions) if s != r]].prod(dim=-1)).square()
                                       - residual.square())).sum(dim=0) for r in range(num_regions)], dim=1)
        weakest_rise, weakest = rise.min(dim=1)

        cosine = cells @ cells.T
        best_gain = torch.full_like(weakest_rise, -1.0)
        best_cell, best_km, best_level = weakest.clone(), best_gain.clone(), best_gain.clone()
        for km in CANDIDATE_RADII_KM:
            disk = (cosine >= math.cos(km / EARTH_RADIUS_KM)).float()
            count = (disk @ weight).clamp(min=1)
            missing = (disk @ (weight * residual)).clamp(min=0)  # only places where the map is too low
            gain, cell = (missing.square() / count).max(dim=0)
            level = (disk @ (weight * mean_activation) / count).gather(0, cell[None])[0]
            better = gain > best_gain
            best_gain, best_cell = torch.where(better, gain, best_gain), torch.where(better, cell, best_cell)
            best_km, best_level = torch.where(better, float(km), best_km), torch.where(better, level, best_level)

        spread = (weight * (mean_activation - (weight * mean_activation).sum(0) / weight.sum()).square()).sum(dim=0)
        move = (best_gain > margin * weakest_rise.clamp(min=0)) & (best_gain > min_gain_share * spread)
        switch_off = ~move & (weakest_rise <= 0)
        feature = torch.arange(len(weakest), device=cells.device)
        to, slot = feature[move], weakest[move]
        self.center[to, slot] = cells[best_cell[move]]
        self.log_radius[to, slot] = best_km[move].log()[:, None]
        if self.level_logit.shape[1] > 1:
            self.level_logit[to, slot] = best_level[move].clamp(0.05, 0.95).logit()
        if self.smooth_edges:
            self.log_falloff[to, slot] = math.log(START_FALLOFF_KM)
        self.log_radius[feature[switch_off], weakest[switch_off]] = math.log(OFF_KM)
        changed = move | switch_off
        return feature[changed], weakest[changed]


def on_uncertainty_left_by_place(gates, maps, continent=None):
    """Per feature: H(on | place) / H(on), where the map predicts P(on | place). 1: place says nothing, 0: settles it.

    The roles are swapped compared with unexplained_map_share: there the map is the target and the image must match it,
    so a map level of 0.3 could never be met. Here the best map level is simply the share of images that are on.
    Since the cross-entropy is at least the true H(on | place), 1 - this is a lower bound on the information that place
    carries about the feature, as a share of the feature's own entropy. A constant map gives exactly 1, never less.

    With `continent`, H(on) is replaced by H(on | continent), so telling continents apart earns nothing.
    """
    maps = maps.clamp(NEARLY_ZERO, 1 - NEARLY_ZERO)
    cross_entropy = -(gates * maps.log() + (1 - gates) * (1 - maps).log()).mean(dim=0)
    if continent is None:
        share, weight = gates.mean(dim=0, keepdim=True), gates.new_ones(1)
    else:
        member = nn.functional.one_hot(continent, len(NAMES)).float()
        images = member.sum(0).clamp(min=1)
        share, weight = member.T @ gates / images[:, None], images / len(gates)
    share = share.clamp(1e-4, 1 - 1e-4)
    entropy = -(weight @ (share * share.log() + (1 - share) * (1 - share).log()))
    # A feature that is never on has no entropy to explain. The floor makes it cost its cross-entropy instead of 0/0.
    return cross_entropy / entropy.clamp(min=1e-2)


def shared_map_penalty(maps):
    """Mean squared correlation between different features' maps over the batch: 0 if all maps are unrelated."""
    # Adding inside the root keeps the gradient finite for a map that is constant over the batch.
    standard = (maps - maps.mean(dim=0)) / (maps.var(dim=0) + 1e-6).sqrt()
    correlation = standard.T @ standard / len(maps)
    features = len(correlation)
    return (correlation.square().sum() - correlation.diagonal().square().sum()) / (features * (features - 1))
