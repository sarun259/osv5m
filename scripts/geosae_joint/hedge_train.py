"""Does it help to put the hedged guess into the training loss? Frozen encoder, seed 10 only.

    JOB=<id> bash run.sh hedge_train hedge_train.py

Adds to the Bayes loss: -weight * expected GeoScore / 5000 of a softened hedged guess (T = 2, GeoScore kernel). Every variant is scored
with argmax and with its own best global hedge, so a gain is not just a gain in calibration.
"""

import dataclasses
import time

import pandas as pd
import torch

import joint
from common import OUTPUT, Data  # first
from hedge import GEOSCORE_KM, LENGTHS, TEMPERATURES, Evidence, kernel, kilometers_between, photo_groups, score, sweep, true_kilometers

VARIANTS = {"plain": (0, {}), "score loss 3": (3, {}), "score loss 10": (10, {}), "targets smoothed over 200 km": (0, {"smooth_km": 200.0})}


def score_loss(places, weight, temperature=2.0, sharpness=30.0):
    """A replacement for joint.soft_cross_entropy, which gets the scores of all places and the soft targets."""
    nearness, plain = kernel(kilometers_between(places.points, places.points), GEOSCORE_KM), joint.soft_cross_entropy

    def loss(scores, targets, weights):
        utility = (scores / temperature).softmax(1) @ nearness
        best = utility.amax(1, keepdim=True)
        soft_guess = (sharpness * (utility - best) / (best - utility.median(1, keepdim=True).values).detach()).softmax(1)
        return plain(scores, targets, weights) - weight * ((soft_guess * (targets @ nearness)).sum(1) * weights).mean()
    return loss


def main():
    data, plain, begin = Data(people_seed=10), joint.soft_cross_entropy, time.time()
    (OUTPUT / "hedge_train").mkdir(exist_ok=True)
    group, results = photo_groups(data, 10), []
    for name, (weight, options) in VARIANTS.items():
        config = joint.JointConfig(seed=10, disks=(), cells=(384, 1536), people_power=0.5, **options)
        joint.soft_cross_entropy = score_loss(data.places, weight) if weight else plain
        model, _ = joint.train_joint(data, config)
        run = f"hedge_train/{name.replace(' ', '_')}_seed10"
        torch.save({"model": model.state_dict(), "levels": list(model.small.levels), "config": dataclasses.asdict(config), "variant": name, "options": {}, "seed": 10}, OUTPUT / f"{run}.pt")
        evidence, row = Evidence(run, data), {"variant": name}
        for who in ["new", "familiar"]:
            rows = torch.from_numpy((group == who).nonzero()[0]).cuda()
            points = score(true_kilometers(data, rows).gather(1, sweep(evidence, rows, data.places).flatten(1))).mean(0).view(len(TEMPERATURES), len(LENGTHS))
            t, l = divmod(points.argmax().item(), len(LENGTHS))
            row |= {f"{who} argmax": points[0, 0].item(), f"{who} T=2, GeoScore kernel": points[TEMPERATURES.index(2.0), LENGTHS.index(GEOSCORE_KM)].item(), f"{who} best": points.max().item(), f"{who} best at": f"T={TEMPERATURES[t]}, L={LENGTHS[l]:.0f}"}
        results.append(row)
        pd.DataFrame(results).to_csv(OUTPUT / "hedge_train.csv", index=False)
        print(pd.DataFrame([row]).T.to_string(header=False), f"\n{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
