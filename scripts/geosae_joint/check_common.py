from common import *
d = Data(); print(len(d.train), len(d.held), len(d.tuning), len(d.test), "places", len(d.places))
own = nearest_place(d.held_points, d.places); print("best possible", location_scores(lambda r: torch.nn.functional.one_hot(own[r], len(d.places)).float()*50, d.test, d))
