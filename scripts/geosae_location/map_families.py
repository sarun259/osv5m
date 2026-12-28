"""Different families of learned maps, all with the same interface as PolygonRegions.

forward(points, blur_km) gives soft values in [0, 1] of shape (points, features). inside(points) gives the hard map.
The "union" families are unions of regions, and share the relocation step. The "free" families can take any shape,
so they rely on a boundary-length penalty (see trainer.py) to stay compact.
"""

import math

import torch
from torch import nn

from polygon_regions import EARTH_RADIUS_KM, PolygonRegions, nearest_cell


class Caps(PolygonRegions):
    """Union of disks: a polygon with one "corner" distance used in every direction."""

    def signed_km(self, points):
        center = nn.functional.normalize(self.center, dim=-1)
        cosine = (points @ center.reshape(-1, 3).T).view(len(points), *center.shape[:2])
        return self.corner_km()[..., 0] - EARTH_RADIUS_KM * cosine.clamp(-1 + 1e-6, 1 - 1e-6).arccos()


class ConvexPolygons(PolygonRegions):
    """Union of convex polygons. Each is what remains after cutting with num_corners straight lines around a center."""

    def signed_km(self, points):
        center = nn.functional.normalize(self.center, dim=-1)
        east = nn.functional.normalize(self.heading - (self.heading * center).sum(-1, keepdim=True) * center, dim=-1)
        north = torch.linalg.cross(center, east)
        flat = lambda vectors: (points @ vectors.reshape(-1, 3).T).view(len(points), *vectors.shape[:2])
        along_center, along_east, along_north = flat(center), flat(east), flat(north)
        off_center = (along_east.square() + along_north.square() + 1e-12).sqrt()
        # Flat map around the center in which distances from the center are true: (east_km, north_km).
        scale = EARTH_RADIUS_KM * torch.atan2(off_center, along_center) / off_center
        bearing = torch.arange(self.num_corners, device=points.device) * 2 * math.pi / self.num_corners
        cut_km = self.corner_km()
        inside = None
        for side in range(self.num_corners):
            # Distance to this cutting line, positive on the center's side. Inside means positive for all lines.
            margin = cut_km[..., side] - scale * (along_east * math.cos(bearing[side]) + along_north * math.sin(bearing[side]))
            inside = margin if inside is None else torch.minimum(inside, margin)
        return inside


class FreeMap(nn.Module):
    """Base for maps given directly by logits, positive inside."""

    def forward(self, points, blur_km):
        return torch.sigmoid(self.logits(points))

    @torch.no_grad()
    def inside(self, points, batch_size=16384):
        return torch.cat([self.logits(batch) > 0 for batch in points.split(batch_size)])


class CellMap(FreeMap):
    """One free number per feature and 320 km cell."""

    def __init__(self, num_features, cells, start_points, start_radius_km):
        super().__init__()
        self.register_buffer("cells", cells)
        # Start from the same random disks as the union families.
        nearest = torch.einsum("cd,frd->cfr", cells, start_points).amax(dim=-1)
        self.cell_logits = nn.Parameter(torch.where(nearest > math.cos(start_radius_km / EARTH_RADIUS_KM), 1.0, -1.0))

    def logits(self, points):
        return self.cell_logits[nearest_cell(points, self.cells)]


class FourierMap(FreeMap):
    """Smooth functions of location: a weighted sum of random waves. With hidden > 0, a small neural network on them."""

    def __init__(self, num_features, device, waves=512, length_km=1500.0, hidden=0):
        super().__init__()
        self.register_buffer("frequency", torch.randn(3, waves, device=device) * EARTH_RADIUS_KM / length_km)
        self.register_buffer("phase", 2 * math.pi * torch.rand(waves, device=device))
        if hidden:
            self.network = nn.Sequential(nn.Linear(waves, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, num_features)).to(device)
        else:
            self.network = nn.Linear(waves, num_features).to(device)
        last = self.network[-1] if hidden else self.network
        # Outputs start with spread about 1 around -1.3, so each map starts on roughly 10% of the globe.
        nn.init.normal_(last.weight, std=1.0 if not hidden else 0.5)
        nn.init.constant_(last.bias, -1.3)

    def logits(self, points):
        waves = torch.cos(points @ self.frequency + self.phase) * math.sqrt(2 / len(self.phase))
        return self.network(waves)
