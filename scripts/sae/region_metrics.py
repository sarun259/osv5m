"""Measure how regional a set of images is. A set is an array of row numbers into the evaluation images.

These are the measures from scripts/analysis (map neighbors, centroid distance, spread, cluster coverage,
country lists), rewritten for small sets: an SAE feature is active for well under 1% of images, so cutting
at the median makes no sense, and all pairwise distances would not fit in memory.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

for folder in ["analysis", "encoding"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / folder))

from analyze_cuts import great_circle_km, to_unit_vectors

NUM_NEIGHBORS = 10
RADII_KM = [250, 1000]
CLUSTER_COUNTS = [1, 3, 5, 10]
MAX_PAIRWISE = 2000  # larger sets are subsampled where all pairwise distances are needed
NUM_BACKGROUND = 5000


class RegionMetrics:
    def __init__(self, metadata, rng):
        self.rng = rng
        self.num_images = len(metadata)
        self.unit_vectors = to_unit_vectors(metadata["latitude"].to_numpy(), metadata["longitude"].to_numpy())
        # Straight-line distance between unit vectors grows with distance along the surface, so an
        # ordinary 3D tree finds the correct nearest images on the globe.
        self.tree = cKDTree(self.unit_vectors)
        # Every image is its own nearest neighbor, except at duplicate coordinates, so remove it by row
        # number. If duplicates pushed it out of the list, drop the farthest one instead.
        found = self.tree.query(self.unit_vectors, k=NUM_NEIGHBORS + 1, workers=-1)[1]
        is_self = found == np.arange(self.num_images)[:, None]
        is_self[~is_self.any(axis=1), -1] = True
        self.neighbors = found[~is_self].reshape(self.num_images, NUM_NEIGHBORS)
        self.background = rng.choice(self.num_images, min(NUM_BACKGROUND, self.num_images), replace=False)
        sample = self.unit_vectors[self.background]
        self.mean_distance = self.mean_pairwise_km(sample)
        self.places = {}
        for level in ["unique_country", "unique_region"]:
            index, names = pd.factorize(metadata[level].fillna("unknown"))
            self.places[level] = (index, names, np.bincount(index) / self.num_images)

    @staticmethod
    def mean_pairwise_km(vectors):
        distance = great_circle_km(vectors @ vectors.T)
        np.fill_diagonal(distance, 0)
        return distance.sum() / (len(vectors) * (len(vectors) - 1))

    def nearest_images(self, center, count):
        return np.atleast_1d(self.tree.query(self.unit_vectors[center], k=count)[1])

    def cluster_coverage(self, members, background):
        """Share of members, and of non-members, within a radius of the set's top cluster centers.

        Greedy maximum coverage: repeatedly take the member whose disk holds the most members not yet
        covered. This is within 1 - 1/e = 63% of the best possible choice of disks (finding that is NP-hard).
        """
        vectors = self.unit_vectors[members]
        distance = great_circle_km(vectors @ vectors.T)
        np.fill_diagonal(distance, 0)
        background_distance = great_circle_km(vectors @ self.unit_vectors[background].T)
        coverage = {}
        for radius_km in RADII_KM:
            in_disk = distance <= radius_km
            covered = np.zeros(len(members), dtype=bool)
            background_covered = np.zeros(len(background), dtype=bool)
            for count in range(1, max(CLUSTER_COUNTS) + 1):
                center = in_disk[:, ~covered].sum(axis=1).argmax()
                covered |= in_disk[center]
                background_covered |= background_distance[center] <= radius_km
                if count in CLUSTER_COUNTS:
                    coverage[f"in_{count}x{radius_km}km"] = covered.mean()
                    coverage[f"out_{count}x{radius_km}km"] = background_covered.mean()
        return coverage

    def describe(self, members, level, count=5):
        """The set's most common places: share of the set, and how many times the usual share that is."""
        index, names, usual_share = self.places[level]
        share = np.bincount(index[members], minlength=len(names)) / len(members)
        top = np.argsort(-share)[:count]
        text = " | ".join(f"{names[i]} {share[i]:.0%} ({share[i] / usual_share[i]:.0f}x)" for i in top if share[i] > 0)
        return text, int((np.cumsum(np.sort(share)[::-1]) < 0.8).sum() + 1)

    def statistics(self, members):
        is_member = np.zeros(self.num_images, dtype=bool)
        is_member[members] = True
        share_of_images = len(members) / self.num_images
        neighbor_share = is_member[self.neighbors[members]].mean()

        # Average the 3D unit vectors rather than latitude and longitude, which break at 180 degrees.
        sum_in = self.unit_vectors[members].sum(axis=0)
        sum_out = self.unit_vectors.sum(axis=0) - sum_in
        cosine = sum_in @ sum_out / (np.linalg.norm(sum_in) * np.linalg.norm(sum_out))

        some_members = members if len(members) <= MAX_PAIRWISE else self.rng.choice(members, MAX_PAIRWISE, replace=False)
        countries, countries_for_80 = self.describe(members, "unique_country")
        return {
            "images": len(members),
            # Chance is the set's share of all images, so the lift is 1 for a set unrelated to location.
            "neighbor_share": neighbor_share,
            "neighbor_lift": neighbor_share / share_of_images,
            "centroid_distance_km": float(great_circle_km(cosine)),
            "spread_ratio": self.mean_pairwise_km(self.unit_vectors[some_members]) / self.mean_distance,
            **self.cluster_coverage(some_members, self.background[~is_member[self.background]]),
            "countries_for_80_percent": countries_for_80,
            "countries": countries,
            "regions": self.describe(members, "unique_region")[0],
        }
