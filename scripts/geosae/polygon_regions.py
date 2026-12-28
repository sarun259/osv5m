"""The location network: each feature's map is high inside at most R simple polygons on the globe, low outside.

A polygon is a center plus V corner distances at evenly spaced compass bearings, so it is star-shaped: it can be
non-convex, but never crosses itself or has holes. Edges are straight in the azimuthal projection around the center.
"""

import math

import torch
from torch import nn

EARTH_RADIUS_KM = 6371.0
OFF_KM = 1.0  # a polygon shrunk to this size contains no images, so the feature has one region fewer
CANDIDATE_RADII_KM = [250, 500, 1000, 1800]


def fibonacci_cells(count, device):
    """Centers of `count` nearly equal-area cells covering the sphere."""
    index = torch.arange(count, device=device, dtype=torch.float64) + 0.5
    z = 1 - 2 * index / count
    longitude = math.pi * (1 + 5**0.5) * index
    ring = (1 - z**2).sqrt()
    return torch.stack([ring * longitude.cos(), ring * longitude.sin(), z], dim=1).float()


def nearest_cell(points, cells, batch_size=65536):
    return torch.cat([(batch @ cells.T).argmax(dim=1) for batch in points.split(batch_size)])


class PolygonRegions(nn.Module):
    def __init__(self, num_features, num_regions, num_corners, start_points, start_radius_km, max_radius_km):
        """start_points: (num_features, num_regions, 3) unit vectors."""
        super().__init__()
        self.num_corners, self.max_radius_km = num_corners, max_radius_km
        self.center = nn.Parameter(start_points.clone())
        # A second vector that, made perpendicular to the center, says which way bearing 0 points. Using
        # north instead would make bearings jump at the poles.
        self.heading = nn.Parameter(torch.randn_like(start_points))
        shape = (num_features, num_regions, num_corners)
        self.log_radius = nn.Parameter(torch.full(shape, math.log(start_radius_km), device=start_points.device))

    def corner_km(self):
        return self.log_radius.exp().clamp(OFF_KM, self.max_radius_km)

    def signed_km(self, points):
        """Distance to the polygon's edge along the ray from its center, positive inside: (points, features, regions)."""
        center = nn.functional.normalize(self.center, dim=-1)
        east = nn.functional.normalize(self.heading - (self.heading * center).sum(-1, keepdim=True) * center, dim=-1)
        north = torch.linalg.cross(center, east)
        flat = lambda vectors: (points @ vectors.reshape(-1, 3).T).view(len(points), *vectors.shape[:2])
        along_center, along_east, along_north = flat(center), flat(east), flat(north)
        # atan2 stays accurate for tiny distances, where arccos(along_center) has infinite slope.
        off_center = (along_east.square() + along_north.square() + 1e-12).sqrt()
        distance_km = EARTH_RADIUS_KM * torch.atan2(off_center, along_center)

        # The ray at this bearing leaves the polygon between corners i and i+1, which are `step` apart.
        step = 2 * math.pi / self.num_corners
        bearing = torch.atan2(along_north, along_east + 1e-12) % (2 * math.pi)
        corner = (bearing.detach() / step).long().clamp(max=self.num_corners - 1)
        past_corner = bearing - corner * step
        radius = self.corner_km()
        feature = torch.arange(radius.shape[0], device=points.device)[None, :, None]
        region = torch.arange(radius.shape[1], device=points.device)[None, None, :]
        first, second = radius[feature, region, corner], radius[feature, region, (corner + 1) % self.num_corners]
        # Polar equation of the straight line joining the two corners (law of sines). At past_corner = 0 it
        # gives `first`, at past_corner = step it gives `second`.
        edge_km = first * second * math.sin(step) / (first * past_corner.sin() + second * (step - past_corner).sin())
        return edge_km - distance_km

    def region_values(self, points, blur_km):
        return torch.sigmoid(self.signed_km(points) / blur_km)

    def forward(self, points, blur_km):
        """Soft union of the polygons: 1 minus the chance of being outside all of them. (points, features)"""
        return 1 - (1 - self.region_values(points, blur_km)).prod(dim=-1)

    @torch.no_grad()
    def inside(self, points, batch_size=4096):
        """The hard yes/no map that all evaluation uses."""
        return torch.cat([(self.signed_km(batch) > 0).any(dim=-1) for batch in points.split(batch_size)])

    def roughness(self):
        """Penalizes neighboring corners at very different distances, which would make spiky shapes."""
        return (self.log_radius - self.log_radius.roll(1, dims=-1)).square().mean()

    @torch.no_grad()
    def relocate(self, cells, images, mean_activation, amplitude, blur_km, min_gain_share=0.03, margin=1.5):
        """Move each feature's least useful polygon to where a new one would explain most. Returns moved (feature, region).

        Gradients only reach a polygon's edge, so it can never jump to another continent on its own.
        Predicting `a` instead of 0 for n images with mean activation M lowers the squared error by
        n * a * (2M - a). Summed over cells, that is what a polygon is worth.

        images: (cells,), mean_activation: (cells, features), amplitude: (features,).
        """
        worth = images[:, None] * amplitude * (2 * mean_activation - amplitude)
        outside = 1 - self.region_values(cells, blur_km)  # (cells, features, regions)
        outside_all = outside.prod(dim=-1)
        num_regions = outside.shape[-1]
        lost_without = torch.stack([
            (worth * (outside[..., [s for s in range(num_regions) if s != r]].prod(dim=-1) - outside_all)).sum(dim=0)
            for r in range(num_regions)], dim=1)  # (features, regions)
        weakest_worth, weakest = lost_without.min(dim=1)

        # Worth of a new disk around every cell, counting only what the current polygons miss.
        missed = worth * outside_all
        cosine = cells @ cells.T
        gains = torch.stack([(cosine >= math.cos(km / EARTH_RADIUS_KM)).float() @ missed for km in CANDIDATE_RADII_KM])
        best_gain, best = gains.flatten(0, 1).max(dim=0)
        radius_index, cell = best // len(cells), best % len(cells)

        useful_total = (worth * (1 - outside_all)).sum(dim=0).clamp(min=0)
        move = (best_gain > margin * weakest_worth.clamp(min=0)) & (best_gain > min_gain_share * useful_total) & (best_gain > 0)
        switch_off = ~move & (weakest_worth <= 0)
        radii = torch.tensor(CANDIDATE_RADII_KM, device=cells.device, dtype=torch.float32)
        feature = torch.arange(len(weakest), device=cells.device)
        self.center[feature[move], weakest[move]] = cells[cell[move]]
        self.log_radius[feature[move], weakest[move]] = radii[radius_index[move]].log()[:, None]
        self.log_radius[feature[switch_off], weakest[switch_off]] = math.log(OFF_KM)
        changed = move | switch_off
        return feature[changed], weakest[changed]
