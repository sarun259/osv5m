"""The faster sum over maps gives the same scores and gradients as GeoModel.place_scores, on one model: python finer_check.py"""

import torch

from finer_data import FinerData  # first
from finer_model import Trainer
from joint import GeoModel, JointConfig

data = FinerData("dev", "160,100,50:200")
encodings, results = data.encodings(), []
config = JointConfig(people_power=0.5, disks=(), cells=(384, 1536))
trainer = Trainer(data, config, 1000, sample=encodings[data.statistics_rows[:200_000]].cuda(), weight_rows=data.draws.cuda())
model, places = trainer.model, data.places
encoding = encodings[data.draws[:4096]].cuda().float()
target = torch.arange(4096, device="cuda") % len(places)
for place_scores in [model.place_scores, lambda *arguments: GeoModel.place_scores(model, *arguments)]:
    model.zero_grad()
    scores = place_scores(model.sae.gate_logits(model.sae.normalize(encoding)), model.map_values(places.points), places.log_prior)
    torch.nn.functional.cross_entropy(scores, target).backward()
    results.append((scores.detach(), model.sae.decoder.grad.clone(), model.maps.center.grad.clone(), model.log_trust.grad.clone()))
for name, a, b in zip(["scores", "decoder gradient", "map gradient", "trust gradient"], *results):
    difference = ((a - b).norm() / b.norm()).item()
    print(f"{name}: relative difference {difference:.1e}", flush=True)
    assert difference < 1e-4
