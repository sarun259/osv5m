"""The full run's training (full_train.py, unchanged) with other places and maps: python finer_train.py <name in finer_specs.json> --shards <folder> [options of full_train.py]

A spec says: split ("dev" leaves out the development photos, "full" is last night's sampling), head, places, and any JointConfig settings.
Everything goes to finer_run/<name>/. The first start saves the spec and the places there; later starts must match them.
"""

import json
import sys
from pathlib import Path

import torch

import full_train
from full_data import SavedPlaces
from finer_data import FINER_RUN, FinerData
import finer_model  # exact distances in the targets

SPECS = Path(__file__).resolve().parent / "finer_specs.json"


def load_places(name, device="cuda"):
    saved = torch.load(FINER_RUN / name / "places.pt", weights_only=True, map_location=device)
    places = SavedPlaces(saved["points"], saved["log_prior"])
    places.region = saved["region"]
    return places


def main():
    name = sys.argv.pop(1)
    spec = json.loads(SPECS.read_text())[name]
    settings = {k: v for k, v in spec.items() if k not in ("split", "places", "head")}
    folder = FINER_RUN / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "finished.txt").exists():
        print("already finished", flush=True)
        return
    if (folder / "spec.json").exists():
        assert json.loads((folder / "spec.json").read_text()) == spec, "the spec changed since this run started"
    (folder / "spec.json").write_text(json.dumps(spec, indent=1))

    def load_data():
        data = FinerData(spec["split"], spec["places"])
        parts = {"points": data.places.points, "log_prior": data.places.log_prior, "region": data.places.region}
        if (folder / "places.pt").exists():
            before = torch.load(folder / "places.pt", weights_only=True, map_location="cuda")
            assert all(torch.equal(before[k], v) for k, v in parts.items()), "the places changed since this run started"
        full_train.save(parts, folder / "places.pt")
        return data

    # full_train.main reads these names from its own module.
    full_train.FULL_RUN, full_train.FullData, full_train.Trainer = FINER_RUN, load_data, finer_model.Trainer
    first, joint = full_train.CONFIGS[spec["head"]]
    joint = joint | {k: v for k, v in settings.items() if k in joint}  # such as drift_weight, which only the joint stage has
    full_train.CONFIGS = {spec["head"]: (first, joint)}
    full_train.SHARED = full_train.SHARED | {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items() if k not in joint}
    sys.argv += ["--head", spec["head"], "--name", name]
    full_train.main()


if __name__ == "__main__":
    main()
