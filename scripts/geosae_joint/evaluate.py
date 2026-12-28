"""Everything measured about one trained model: where it puts photos, and what its features mean."""

import numpy as np
import pandas as pd
import torch

from common import GEOSAE, location_scores  # first: makes the older folders importable
from concepts import climate_classes
from continents import points_to_continent
from geo_sae import NUM_CELLS
from map_report import make_areas
from metrics import hard_map, linear_scores, score_model
from polygon_regions import fibonacci_cells
from run_many import own_spot_table
from run_real import SCORED
from scoring import average_precision_table


class Evaluator:
    """Holds the held-out labels. Feature scores pick the best feature on half the held-out photos and score it on the rest."""

    def __init__(self, data):
        self.data, device = data, data.device
        self.labels = data.held_labels[:, [data.label_names.index(name) for name in SCORED]]
        self.select = torch.rand(len(data.held), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
        self.continent = points_to_continent(data.held_points)
        metadata = data.held_metadata
        climate = climate_classes(metadata["latitude"].to_numpy(), metadata["longitude"].to_numpy(), GEOSAE / "external/koppen/Koeppen-Geiger-ASCII.txt")
        areas, table = make_areas(metadata, climate, self.continent.cpu().numpy()), pd.read_csv(GEOSAE / "map_report/areas.csv")
        table = table[table["probe AP"] >= 0.6]
        self.truth = torch.stack([torch.from_numpy(areas[name]).to(device) for name in table["area"]], 1)
        self.is_small = torch.tensor((table["train share"] < 0.004).to_numpy(), device=device)
        # Photos by people with no training photo at all: no camera or car seen in training can help on these.
        self.new_person = torch.from_numpy(~np.isin(data.held_creator, data.train_creator)).to(device)
        nearest = torch.cat([(batch @ data.train_points.T).amax(1) for batch in data.held_points.split(1024)])
        self.near_training = nearest > np.cos(10 / 6371)  # a training photo within 10 km (cosines resolve about 3 km)

    def location(self, score_batch):
        result, error = location_scores(score_batch, self.data.test, self.data, return_errors=True)
        right = self.data.right_country
        new = self.new_person[self.data.test]
        points = 5000 * (-error / 1492.7).exp()
        near = self.near_training[self.data.test]
        groups = {"unfamiliar near": new & near, "unfamiliar far": new & ~near}
        result |= {f"{name} GeoScore": points[rows].mean().item() for name, rows in groups.items()}
        result |= {"new person <250 km": (error[new] < 250).float().mean().item(), "new person country": right[new].float().mean().item()}
        return result | {"new person km": error[new].median().item(), "new person GeoScore": points[new].mean().item(), "known person GeoScore": points[~new].mean().item()}

    @torch.no_grad()
    def softmax(self, head, held):
        return self.location(lambda rows: head((held[rows].float() - head.input_mean) / head.input_scale) + self.data.places.log_prior)

    @torch.no_grad()
    def geo_model(self, model, held, features=True):
        """held: this model's own encodings of the held-out photos."""
        data, sae = self.data, model.sae
        place_values = model.map_values(data.places.points)
        logits = lambda rows: sae.gate_logits(sae.normalize(held[rows].float()))
        result = self.location(lambda rows: model.place_scores(logits(rows), place_values, data.places.log_prior))
        # How well do the gates rebuild their own encoding, and the original one?
        rebuilt, own, original = [], [], []
        for batch, clip in zip(held.split(8192), data.held.split(8192)):
            rebuilt.append(sae.decode(*sae.encode(batch.float())))
            own.append(sae.normalize(batch.float()))
            original.append(sae.normalize(clip.float()))
        rebuilt, own, original = map(torch.cat, [rebuilt, own, original])
        share = lambda truth: 1 - ((rebuilt - truth).square().sum() / (truth - truth.mean(0)).square().sum()).item()
        result |= {"var_expl": share(own), "var_expl of CLIP": share(original), "drift": ((own - original).square().sum() / (original - original.mean(0)).square().sum()).item()}
        trust = model.log_trust.exp()
        broad = len(model.maps.center)
        result |= {"trust broad": trust[:broad].median().item(), "trust small": trust[broad:].median().item() if len(trust) > broad else float("nan")}
        if not features:
            return result
        scores, values = linear_scores(sae, held), torch.cat([model.map_values(b) for b in data.held_points.split(4096)])
        inside = hard_map(values)
        table, _ = score_model(scores, inside, self.labels, self.continent, self.select, data.held_points, fibonacci_cells(NUM_CELLS, data.device), values)
        chosen = average_precision_table(scores[self.select], self.truth[self.select]).argmax(0)
        precision = average_precision_table(scores[~self.select][:, chosen], self.truth[~self.select]).diagonal()
        result |= {"primary": table["primary"], "climate AP": table["AP"], "map IoU": table["within_IoU"], "pieces": table["pieces"], "distinct": table["distinct"], "map size": table["map_size"],
                   "small AP": precision[self.is_small].median().item(), "larger AP": precision[~self.is_small].median().item()}
        # Do gates switch on where their map says? Balanced IoU of (gate on) with (inside map), median over broad features.
        on = torch.cat([(logits(rows)[:, :broad] > 0) for rows in torch.arange(len(held), device=data.device).split(8192)])
        both = (on & inside[:, :broad]).sum(0).float()
        result["broad gate-map IoU"] = (both / (on | inside[:, :broad]).sum(0).clamp(min=1)).median().item()
        own_table = own_spot_table(sae, model.small, broad, held, data.held_points, data.held_country, data.train_points, data.train_country)
        result |= {"own AUC": own_table["AUC"].median(), "on at home": own_table["on at home"].median(), "home when on": own_table["home when on"].median()}
        return result
