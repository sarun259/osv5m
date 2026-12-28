"""The Earth in 40,000 equal cells (about 110 km wide): land, continents, the US and Europe, where the photos are, and components of drawn maps."""

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import EARTH_RADIUS_KM, GEOSAE  # first: makes the older folders importable
from continents import NAMES, points_to_continent
from full_data import ENCODINGS
from polygon_regions import fibonacci_cells, nearest_cell
from synthetic import to_unit

CELLS = 40_000
SPACING_KM = (4 * np.pi * EARTH_RADIUS_KM**2 / CELLS) ** 0.5
CELL_KM2 = SPACING_KM**2
MIN_CELLS = 3


def cosine_of(kilometers):
    return float(np.cos(kilometers / EARTH_RADIUS_KM))


class Earth:
    def __init__(self, data):
        device = data.device
        self.cells = fibonacci_cells(CELLS, device)
        self.continent = points_to_continent(self.cells)
        # Land area per cell, from 0.5 degree squares of the climate grid. Such a square is (55.6 km)^2 * cos(latitude).
        table = pd.read_csv(GEOSAE / "external/koppen/Koeppen-Geiger-ASCII.txt", sep=r"\s+")
        table = table[table["Lat"] > -60]
        latitude, longitude = (torch.tensor(table[c].to_numpy(), device=device) for c in ["Lat", "Lon"])
        cell = nearest_cell(to_unit(latitude, longitude).float(), self.cells, 8192)
        square = (np.pi * EARTH_RADIUS_KM / 360) ** 2 * torch.deg2rad(latitude).cos()
        self.land = torch.zeros(CELLS, device=device).index_add_(0, cell, square.float())
        # A cell's country is that of the nearest training photo. Used only to tell the US from Canada and Mexico.
        nearest = nearest_cell(self.cells, data.train_points, 2048)
        names = data.train_metadata["unique_country"].fillna("?").to_numpy()[nearest.cpu().numpy()]
        north = torch.rad2deg(self.cells[:, 2].asin())
        self.us = torch.from_numpy(names == "US").to(device) & (north < 50) & (north > 24) & (self.continent == NAMES.index("north america"))
        self.europe = self.continent == NAMES.index("europe")
        self.train_cell = nearest_cell(data.train_points, self.cells, 8192)
        self.photos = self.train_cell.bincount(minlength=CELLS).float()  # balanced training photos
        every = pd.read_parquet(ENCODINGS / "train_metadata.parquet", columns=["latitude", "longitude"])
        every = to_unit(*(torch.tensor(every[c].to_numpy(), device=device) for c in every)).float()
        self.all_photos = nearest_cell(every, self.cells, 8192).bincount(minlength=CELLS).float()  # all 4.9 million
        pairs = []
        for start in range(0, CELLS, 4000):
            first, second = (self.cells[start : start + 4000] @ self.cells.T > cosine_of(1.6 * SPACING_KM)).nonzero().T
            pairs.append(torch.stack([first + start, second]))
        self.neighbors = torch.cat(pairs, 1).cpu().numpy()
        self.continent_land = torch.zeros(len(NAMES), device=device).index_add_(0, self.continent, self.land)
        print(f"land {self.land.sum() / 1e6:.0f} million km2; US {self.land[self.us].sum() / 1e6:.1f}, Europe {self.land[self.europe].sum() / 1e6:.1f}; "
              f"both hold {self.land[self.us | self.europe].sum() / self.land.sum():.1%} of land, {self.photos[self.us | self.europe].sum() / self.photos.sum():.1%} of balanced "
              f"and {self.all_photos[self.us | self.europe].sum() / self.all_photos.sum():.1%} of all photos", flush=True)

    def pieces(self, drawn):
        """drawn: (cells, maps) bool. Returns a list with one (cells, components) bool array per map, largest land area first."""
        first, second = self.neighbors
        land, result = self.land.cpu().numpy(), []
        for column in drawn.cpu().numpy().T:
            kept = column[first] & column[second]
            graph = coo_matrix((np.ones(kept.sum(), dtype=bool), (first[kept], second[kept])), shape=(CELLS, CELLS))
            label = connected_components(graph, directed=False)[1]
            size, area = np.bincount(label, weights=column), np.bincount(label, weights=land * column)
            good = np.flatnonzero((size >= MIN_CELLS) & (area > 0))
            good = good[np.argsort(-area[good])]
            result.append(np.stack([(label == g) & column for g in good], 1) if len(good) else np.zeros((CELLS, 0), dtype=bool))
        return result
