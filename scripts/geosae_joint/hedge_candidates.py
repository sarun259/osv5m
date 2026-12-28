"""Does it matter which points may be guessed? Seed 10's new people only, with T = 2.4 and the GeoScore kernel."""

import pandas as pd
import torch

from common import Data, nearest_cell  # first
from hedge import DEVELOPMENT_RUNS, GEOSCORE_KM, Evidence, describe, hedged, kernel, kilometers_between, photo_groups, summarize
from polygon_regions import fibonacci_cells


def main():
    data = Data(people_seed=10)
    evidence, places = Evidence(DEVELOPMENT_RUNS["maps"], data), data.places
    rows = torch.from_numpy((photo_groups(data, 10) == "new").nonzero()[0]).cuda()
    probability = evidence.log_posterior(rows, 1 / 2.4).exp()
    # 50 km cells with training photos, each represented by the mean of its photos.
    occupied, member = nearest_cell(data.train_points, fibonacci_cells(200_000, data.device), 1024).unique(return_inverse=True)
    fine = torch.nn.functional.normalize(torch.zeros(len(occupied), 3, device="cuda").index_add_(0, member, data.train_points), dim=1)
    candidates = {"places (160 km grid)": places.points, "finer grid (50 km), only where there are photos": fine, "anywhere on Earth, sea included (160 km grid)": fibonacci_cells(20_000, data.device)}
    table = {}
    for name, points in candidates.items():
        guess = points[hedged(probability, kernel(kilometers_between(places.points, points), GEOSCORE_KM))]
        table[f"{name}: {len(points):,}"] = summarize(describe(guess, evidence, rows, data).assign(person=data.held_creator[rows.cpu().numpy()]))
    print(pd.DataFrame(table).T.round(3).to_string())


if __name__ == "__main__":
    main()
