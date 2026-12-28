"""When does a point between the masses beat the best mass, for GeoScore? Toy cases, then real posteriors of seed 10's new people."""

import numpy as np
import pandas as pd
import torch

from common import Data  # first
from hedge import DEVELOPMENT_RUNS, GEOSCORE_KM, Evidence, photo_groups
from hedge_anywhere import Searcher, usefulness
from scipy.optimize import brentq


def main():
    print("Two masses: along the line between them exp(-x/L) is convex, so the best point is always an end. 50:50, best point on the line, share of the way:")
    for apart in [200, 1000, 5000]:
        x = np.linspace(0, apart, 2001)
        value = 0.5 * np.exp(-x / GEOSCORE_KM) + 0.5 * np.exp(-(apart - x) / GEOSCORE_KM)
        print(f"  {apart} km apart: {x[value.argmax()] / apart:.2f}; GeoScore at an end {5000 * value[0]:.0f}, in the middle {5000 * value[1000]:.0f}")
    print("n equal masses on a circle (flat Earth): the center wins for GeoScore if the circle's radius is below")
    for n in [3, 4, 5, 6, 8, 12, 24, 100]:
        chords = lambda r: 2 * r * np.sin(np.pi * np.arange(n) / n)
        gain = lambda r: np.exp(-r / GEOSCORE_KM) - np.exp(-chords(r) / GEOSCORE_KM).mean()
        print(f"  n = {n}: {brentq(gain, 1, 9000) if gain(9000) < 0 else np.inf:.0f} km (neighbors {2 * np.sin(np.pi / n) * (brentq(gain, 1, 9000) if gain(9000) < 0 else np.nan):.0f} km apart)")

    data = Data(people_seed=10)
    evidence, searcher = Evidence(DEVELOPMENT_RUNS["maps"], data), Searcher(data.places)
    rows = torch.from_numpy((photo_groups(data, 10) == "new").nonzero()[0]).cuda()
    table = []
    for temperature in [1.0, 2.0, 2.4, 4.0]:
        probability = evidence.log_posterior(rows, 1 / temperature).exp()
        for name, kind, size in [("GeoScore", "exp", GEOSCORE_KM), ("mean km", "power", 1), ("mean square km", "power", 2), ("<750 km", "within", 750), ("<2500 km", "within", 2500), ("<5000 km", "within", 5000)]:
            points = {where: searcher.best(probability, kind, size, where) for where in ["cells", "anywhere"]}
            value = {where: torch.cat([searcher.expected(p[:, None], q, kind, size)[:, 0] for p, q in zip(points[where].split(512), probability.split(512))]) for where in points}
            gain = (value["anywhere"] - value["cells"]) * {"exp": 5000, "power": 1000 if size == 1 else 1, "within": 100}[kind]
            far = torch.cat([(batch @ searcher.places.T).amax(1) for batch in points["anywhere"].split(2048)]) < np.cos(200 / 6371)
            moved = 6371 * (points["cells"] * points["anywhere"]).sum(1).clamp(-1, 1).arccos()
            table.append({"T": temperature, "goal": name, "expected gain from leaving the cells": gain.mean().item(), "off cells by >200 km": far.double().mean().item(), "moved >500 km": (moved > 500).double().mean().item(), "expected gain of those off cells": gain[far].mean().item()})
    print("\nReal posteriors: the model's own expected score, best point anywhere against best cell\n" + pd.DataFrame(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
