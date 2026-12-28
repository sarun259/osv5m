"""What the full run's website shows, recomputed for a random sample of the SCORED test photos. Used by full_site.py.

The sample was fixed before any outcome was looked at: ids sorted, seed 0, 200 of all scored photos, then 100 of the remaining ones whose
contributor has no training photos. GATE_PHOTOS more random scored photos measure how often each map turns on. Reserved photos are never read.
"""

import numpy as np
import pandas as pd
import torch

from full_data import FULL_RUN, FullData  # first: makes the older folders importable
from full_evaluate import TEST_ZIPS, OurModel, PublishedModel, check_not_reserved, test_photos
from full_photos import FrozenBlocks, photo_parts
from full_report import kilometers
from full_split import RESERVED_IDS, SCORED_IDS
from hedge import hedged

GROUPS = {"all": 200, "new": 100}
GATE_PHOTOS, SAMPLE_SEED = 8000, 0
VARIANTS = ["T=2", "T=1", "argmax"]


def choose_photos():
    """{group: ids in random order}, and the ids that measure the gates. Reads ids and contributor status only, never a guess or an error."""
    table = pd.read_parquet(FULL_RUN / "test/maps.parquet", columns=["id", "known_contributor"]).sort_values("id")
    assert set(table["id"]) == set(pd.read_parquet(SCORED_IDS)["id"])
    ids, random = table["id"].to_numpy(), np.random.default_rng(SAMPLE_SEED)
    first = random.choice(ids, GROUPS["all"], replace=False)
    others = ids[~table["known_contributor"].to_numpy() & ~np.isin(ids, first)]
    sample = {"all": first, "new": random.choice(others, GROUPS["new"], replace=False)}
    gates = random.choice(ids[~np.isin(ids, np.concatenate(list(sample.values())))], GATE_PHOTOS, replace=False)
    assert not set(np.concatenate([*sample.values(), gates])) & set(pd.read_parquet(RESERVED_IDS)["id"])
    return sample, gates


@torch.no_grad()
def score_photos():
    sample, gate_ids = choose_photos()
    data = FullData()
    ours, softmax, published = OurModel("maps", data), OurModel("softmax", data), PublishedModel()
    _, photo_index, labels = test_photos()
    row_of = pd.Series(np.arange(len(labels)), index=labels["id"])
    sample_ids = np.concatenate(list(sample.values()))
    rows = np.sort(row_of[np.concatenate([sample_ids, gate_ids])].to_numpy())
    labels_used = labels.iloc[rows].reset_index(drop=True)
    check_not_reserved(labels_used)
    assert labels_used["id"].isin(set(pd.read_parquet(SCORED_IDS)["id"])).all()

    frozen, sae, parts = FrozenBlocks().cuda(), ours.scorer.model.sae, {"logits": [], "ours": [], "softmax": [], "published": []}
    for number, (_, pixels) in enumerate(photo_parts(torch.from_numpy(rows), photo_index, TEST_ZIPS, workers=6)):
        hidden = frozen(pixels)
        encoding = ours.encoder(hidden)
        parts["logits"].append(sae.gate_logits(sae.normalize(encoding)))
        parts["ours"].append(ours.scorer(encoding))
        parts["softmax"].append(softmax.scorer(softmax.encoder(hidden)))
        parts["published"].append(published(pixels, hidden)["own"].double())
        if number % 8 == 0:
            print(f"scored {min(len(rows), 256 * (number + 1)):,}/{len(rows):,} photos", flush=True)
    parts = {name: torch.cat(part) for name, part in parts.items()}

    guesses, usefulness = {}, {}
    for name, model in {"ours": ours, "softmax": softmax}.items():
        flat = {t: (parts[name] / t).softmax(1) for t in [1, 2]}
        guesses |= {f"{name} T=2": hedged(flat[2], model.kernel), f"{name} T=1": hedged(flat[1], model.kernel), f"{name} argmax": flat[1].argmax(1)}
        # The GeoScore the model itself expects from its T=2 guess. Low means that it knows little.
        usefulness[name] = 5000 * (flat[2] @ model.kernel).amax(1)
    degrees = {name: ours.place_degrees[guess].cpu().numpy() for name, guess in guesses.items()} | {"published": parts["published"].cpu().numpy()}
    truth = labels_used[["latitude", "longitude"]].to_numpy()
    compare_with_saved(labels_used, degrees, truth, np.isin(labels_used["id"], sample_ids))
    position = pd.Series(np.arange(len(rows)), index=labels_used["id"])
    return {"data": data, "ours": ours, "labels": labels_used, "index": {k: (v[rows] if k in ["shard", "offset", "size"] else v) for k, v in photo_index.items()},
            "sample": {group: position[ids].to_numpy() for group, ids in sample.items()}, "gate_rows": position[gate_ids].to_numpy(), "known": pd.read_parquet(FULL_RUN / "test/maps.parquet", columns=["id", "known_contributor"]).set_index("id")["known_contributor"].loc[labels_used["id"]].to_numpy(), "logits": parts["logits"],
            "posterior": {name: parts[name].log_softmax(1) for name in ["ours", "softmax"]}, "guesses": guesses, "degrees": degrees,
            "km": {name: kilometers(guess, truth) for name, guess in degrees.items()}, "expected": {k: v.cpu().numpy() for k, v in usefulness.items()}}


def saved_guess(name):
    """(file, variant) of a guess in test/*.parquet."""
    model, *variant = name.split(" ")
    return {"ours": "maps"}.get(model, model), variant[0] if variant else "own"


def compare_with_saved(labels, degrees, truth, sampled):
    """The recomputed guesses against those the evaluation saved."""
    tables = {file: pd.read_parquet(FULL_RUN / f"test/{file}.parquet").set_index("id").loc[labels["id"]] for file in ["maps", "softmax", "published"]}
    for name, guess in degrees.items():
        file, variant = saved_guess(name)
        table = tables[file]
        assert (table[["latitude", "longitude"]].to_numpy() == truth).all()
        saved = table[[f"{variant} latitude", f"{variant} longitude"]].to_numpy()
        moved, off = kilometers(guess, saved), np.abs(kilometers(guess, truth) - kilometers(saved, truth))
        print(f"CHECK {name}: largest move of a guess {moved[sampled].max():.4f} km and of an error {off[sampled].max():.4f} km on the {sampled.sum()} sampled photos; "
              f"on the {(~sampled).sum():,} others {(moved[~sampled] > 1).sum()} guesses moved by over 1 km", flush=True)
