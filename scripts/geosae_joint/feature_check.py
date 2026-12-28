"""Do features keep their meaning on photos by people who were left out of training?

For each concept (9 climates and similar; 147 countries, provinces and plant areas) the best feature is picked on familiar
people's held-out photos and scored by average precision on unfamiliar people's. AP depends on how common a concept is, and the
unfamiliar photos are the same for every model of a seed, so compare models within a seed only.
"""

import sys

import numpy as np
import pandas as pd
import torch

from common import OUTPUT, Data  # first
from evaluate import Evaluator
from joint import load_geo_model
from metrics import linear_scores
from scoring import average_precision_table

MODELS = {"maps frozen": "f", "maps frozen, no Bayes loss": "f", "maps joint": "j", "maps joint, no Bayes loss": "j", "maps after softmax tuning": "j", "maps frozen, more": "m", "maps joint, more": "m"}
rows = []
for seed in map(int, sys.argv[1:]):
    data = Data(people_seed=seed)
    evaluator = Evaluator(data)
    new = evaluator.new_person
    for name, letter in MODELS.items():
        path = OUTPUT / f"final_s{seed}{letter}" / f"{name.replace(' ', '_').replace(',', '')}_seed{seed}.pt"
        if not path.exists():
            print("missing", path.name)
            continue
        saved = torch.load(path, map_location="cuda", weights_only=True)
        encoded = path.with_name(path.stem + "-encodings.pt") if "encoder" in saved else OUTPUT / f"final_s{seed}t/softmax_tuned_seed{seed}-encodings.pt" if "after" in name else None
        held = torch.load(encoded, map_location="cuda", weights_only=True)["held"] if encoded else data.held
        model = load_geo_model(saved["model"], "cuda", saved["levels"])
        with torch.no_grad():
            scores = linear_scores(model.sae, held)
            row = {"model": name, "seed": seed}
            small = {"climate": None, "small places": evaluator.is_small, "larger places": ~evaluator.is_small}
            for kind, columns in small.items():
                truth = evaluator.labels.bool() if columns is None else evaluator.truth[:, columns]
                truth = truth[:, truth[new].sum(0) >= 20]  # enough unfamiliar photos to score
                chosen = average_precision_table(scores[~new], truth[~new]).argmax(0)
                precision = average_precision_table(scores[new][:, chosen], truth[new]).diagonal()
                row |= {f"{kind} AP": precision.mean().item() if columns is None else precision.median().item(), f"{kind} n": truth.shape[1], f"{kind} base": truth[new].float().mean(0).median().item()}
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUTPUT / f"feature_check_{"_".join(sys.argv[1:])}.csv", index=False)
table = pd.DataFrame(rows)
print(table.round(3).to_string())
print(table.groupby("model", sort=False).mean(numeric_only=True).round(3).to_string())
