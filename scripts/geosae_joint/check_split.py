from common import *
import numpy as np
for seed in [None, 10, 20]:
    d = Data(people_seed=seed)
    r = d.epoch_rows(); assert len(r) == len(d.train) == len(r.unique()) and (d.pool_cell[r].bincount(minlength=5000) == d.cell_quota).all()
    new = ~np.isin(d.held_creator, d.train_creator)

    near = torch.cat([(b @ d.train_points.T).amax(1) for b in d.held_points.split(1024)]).clamp(-1, 1).arccos() * EARTH_RADIUS_KM  # distance from each held-out photo to the nearest training photo
    print(seed, len(d.train), "places", len(d.places), "unfamiliar held-out", new.sum(), "nearest training photo km, familiar/unfamiliar:", np.median(near.cpu()[~new]).round(2), np.median(near.cpu()[new]).round(2), "people", len(np.unique(d.held_creator[new])))
