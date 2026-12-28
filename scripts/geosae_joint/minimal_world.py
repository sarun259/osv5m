"""Made-up encodings with known features, to test whether a GeoSAE's maps are pure (one feature) and have tight edges.

Real: photo locations, countries and contributors (train split). Made up: everything the encoding says.

encoding = sum over true features present in the photo (strength * direction)      <- what maps should find
         + continent, country and smooth functions of location                     <- let a model recognize a place without any feature
         + the contributor's own look and camera                                   <- the same, but useless for new people
         + scenes that have nothing to do with location + noise

A true feature has 1-5 separate places. Inside, only a share `rate` of photos shows it. Everything is about a quarter of the real problem's size:
256 dimensions, 128 learned maps, 96 + 384 fixed cells, against 1,024, 512 and 384 + 1,536.
"""

import math
from dataclasses import dataclass

import pandas as pd
import torch
from torch.nn.functional import normalize

from common import EARTH_RADIUS_KM, GEOSAE, fibonacci_cells, nearest_cell  # first: makes the older folders importable
from benchmark import smooth_field
from continents import NAMES, points_to_continent
from synthetic import to_unit

DIMS, SCENES, CAMERAS, SMOOTH = 256, 60, 12, 24


@dataclass
class World:
    features: int = 128  # true features. The SAE has 128 learned maps
    trap_share: float = 0.5  # share of features that come in pairs of different features with alike directions
    trap_cosines: tuple = (0.0, 0.3, 0.6)
    variation: float = 0.4  # how different a feature looks on each continent. Cosine between two continents: 1 / (1 + variation^2)
    stray: float = 0.01  # rate of a feature far outside its places
    fading: float = 0.5  # share of features whose rate fades out over 150-400 km instead of ending within about 20 km
    country: float = 0.5  # strengths of the place and person signals. A feature has strength 1
    continent: float = 0.7
    smooth: float = 0.15
    person: float = 0.6
    camera: float = 0.4
    unclear: float = 0.0  # place signals are multiplied by unclear..unclear + 1.2, evenly, per photo. Lower: more photos that look like anywhere
    noise: float = 0.06
    photos: int = 150_000
    seed: int = 0


WORLDS = {
    "easy": dict(variation=0.0, stray=0.0, trap_cosines=(0.0,), country=0.35, person=0.4),
    "medium": dict(),
    "hard": dict(variation=0.7, stray=0.03, country=0.7, person=0.9, trap_cosines=(0.3, 0.6)),
    "many": dict(features=256),  # twice as many features as maps: merging two of them saves a map
    "few": dict(features=64),
}


class Made:
    """The world's photos and truth. Photos by a random fifth of the contributors are held out."""

    def __init__(self, world, device="cuda"):
        self.world, self.device = world, torch.device(device)
        torch.manual_seed(5000 + world.seed)
        folder = GEOSAE / "data"
        table = pd.read_parquet(folder / "train_metadata.parquet", columns=["latitude", "longitude", "unique_country"])
        creator = pd.read_parquet(folder / "train_extra.parquet", columns=["creator_id"])["creator_id"].fillna(0)
        rows = torch.randperm(len(table))[: world.photos].numpy()
        everywhere = to_unit(*(torch.tensor(table[c].to_numpy(), device=device) for c in ["latitude", "longitude"])).float()
        self.points = everywhere[torch.from_numpy(rows).to(device)]
        self.country = torch.from_numpy(pd.factorize(table["unique_country"].fillna("?").iloc[rows])[0]).to(device)
        self.person = torch.from_numpy(pd.factorize(creator.iloc[rows])[0]).to(device)
        out = torch.rand(int(self.person.max()) + 1, device=device) < 0.2
        self.is_held = out[self.person]
        # Land, in pieces 110 km wide: where any real photo is within about 110 km.
        earth = fibonacci_cells(40_000, device)
        self.earth = earth[torch.cat([(b @ everywhere[::4].T).amax(1) > math.cos(110 / EARTH_RADIUS_KM) for b in earth.split(1024)])]
        self._place_features()
        self._encode()

    # ---------------------------------------------------------------- true features: where

    def _place_features(self):
        world, device, points = self.world, self.device, self.points
        self.centers, self.radius, self.owner, waves = [], [], [], []
        train = points[~self.is_held]
        pair_overlap = 0
        for g in range(world.features):
            mate = g - 1 if g % 2 == 1 and g < world.trap_share * world.features else None
            wanted, own = int(torch.randint(1, 6, ())), []
            for attempt in range(200):
                if len(own) == wanted:
                    break
                # Half the places are where photos are common, half anywhere on land.
                pool = train if torch.rand(()) < 0.5 else self.earth
                center, radius = pool[torch.randint(len(pool), ())], 250 * 5 ** torch.rand(()).item()  # 250-1,250 km
                # A third of the trap pairs share one area, where both occur. Elsewhere they are apart.
                if mate is not None and not own and mate % 3 == 0 and attempt == 0:
                    center = self.centers[self.owner.index(mate)]
                    pair_overlap += 1
                elif mate is not None:
                    others = [i for i, o in enumerate(self.owner) if o == mate]
                    if any(self._km(center, self.centers[i]) < radius + self.radius[i] + 300 for i in others):
                        continue
                if any(self._km(center, c) < radius + r + 600 for c, r in own):
                    continue
                inside = (train @ center > math.cos(radius / EARTH_RADIUS_KM)).float().mean().item()
                if not 0.0005 < inside < 0.08:  # at least 60 training photos
                    continue
                own.append((center, radius))
            for center, radius in own:
                self.centers.append(center), self.radius.append(radius), self.owner.append(g), waves.append(torch.randn(3, device=device) * 10)
        self.centers, self.radius = torch.stack(self.centers), torch.tensor(self.radius, device=device)
        self.owner, self.waves = torch.tensor(self.owner, device=device), torch.stack(waves)
        self.rate = 0.2 + 0.6 * torch.rand(world.features, device=device)
        fades = torch.rand(world.features, device=device) < world.fading
        self.fade_km = torch.where(fades, 150 + 250 * torch.rand(world.features, device=device), 20.0)

    @staticmethod
    def _km(a, b):
        return EARTH_RADIUS_KM * (a @ b).clamp(-1, 1).arccos().item()

    def signed_km(self, points):
        """Distance to each true place's wavy edge, positive inside: (points, places)."""
        kilometers = EARTH_RADIUS_KM * (points @ self.centers.T).clamp(-1, 1).arccos()
        return self.radius * (1 + 0.25 * torch.sin(points @ self.waves.T)) - kilometers

    def regions(self, points):
        """(points, features) bool: inside the feature's true region, i.e. where its rate is over half its peak."""
        return torch.cat([self._any((self.signed_km(b) > 0).float()) > 0 for b in points.split(16384)])

    def _any(self, values):
        """Largest value over the places of each feature."""
        result = torch.zeros(len(values), self.world.features, device=self.device)
        return result.scatter_reduce_(1, self.owner.expand(len(values), -1), values, "amax")

    # ---------------------------------------------------------------- encodings

    def _encode(self):
        world, device, points, photos = self.world, self.device, self.points, len(self.points)
        direction = lambda *shape: normalize(torch.randn(*shape, DIMS, device=device), dim=-1)
        self.directions = direction(world.features)
        self.trap_cosine = torch.full((world.features,), float("nan"), device=device)
        for number, g in enumerate(range(1, int(world.trap_share * world.features), 2)):
            cosine = world.trap_cosines[number % len(world.trap_cosines)]
            fresh = self.directions[g] - (self.directions[g] @ self.directions[g - 1]) * self.directions[g - 1]
            self.directions[g] = cosine * self.directions[g - 1] + math.sqrt(1 - cosine**2) * normalize(fresh, dim=0)
            self.trap_cosine[g - 1 : g + 1] = cosine
        continent = points_to_continent(points)
        inside = torch.cat([self._any(torch.sigmoid(self.signed_km(b) / self.fade_km[self.owner])) for b in points.split(16384)])
        self.presence = torch.rand_like(inside) < world.stray + (1 - world.stray) * self.rate * inside
        strength = self.presence * (1 + 0.3 * torch.randn_like(inside)).clamp(min=0.2)

        clarity = world.unclear + 1.2 * torch.rand(photos, 1, device=device)  # how recognizable the place is differs from photo to photo
        smooth = torch.stack([smooth_field(points, 2000) for _ in range(SMOOTH)], 1)
        x = clarity * (world.continent * direction(len(NAMES))[continent] + world.country * direction(int(self.country.max()) + 1)[self.country]
                       + world.smooth * smooth @ direction(SMOOTH))
        people = int(self.person.max()) + 1
        x += world.person * direction(people)[self.person] + world.camera * direction(CAMERAS)[torch.randint(CAMERAS, (people,), device=device)[self.person]]
        local = direction(len(NAMES), world.features)
        for number in range(len(NAMES)):  # the same feature looks somewhat different on each continent
            rows = continent == number
            x[rows] += strength[rows] @ normalize(self.directions + world.variation * local[number], dim=-1)
        scene_rate = 0.03 + 0.09 * torch.rand(SCENES, device=device)
        x += (torch.bernoulli(scene_rate.expand(photos, -1)) * (1 + 0.3 * torch.randn(photos, SCENES, device=device)).clamp(min=0.2)) @ direction(SCENES)
        self.encodings = x + world.noise * torch.randn_like(x)

    def describe(self):
        places = self.owner.bincount(minlength=self.world.features).float()
        region = self.regions(self.points)
        return {"photos": int((~self.is_held).sum()), "held-out photos": int(self.is_held.sum()), "places per feature": places.mean().item(),
                "features with 2+ places": (places > 1).float().mean().item(), "features with none": int((places == 0).sum()),
                "photo share of a region, median": region.float().mean(0).median().item(), "features present per photo": self.presence.float().sum(1).mean().item()}
