"""Scores the finer models: full_evaluate.py's photos, checks and decoding, with other places. FINER_PLAN.md fixes what is computed.

    python finer_evaluate.py dev <run> --shards <local train tars>    development photos, all rules; saves finer_run/confirm/<label> s<seed>.parquet
    python finer_evaluate.py score --photos test --models <runs>      the scored half of the test photos, once per run
    python finer_evaluate.py score --photos monitor --shards <...>    the same on photos by the full run's left-out contributors, to test this script
    python finer_evaluate.py report --photos test|monitor

finer_rules.json holds the rule chosen for each run on development photos.
"""

import argparse
import json
from pathlib import Path

import torch

import full_evaluate  # first: makes the older folders importable
from finer_data import FINER_RUN, FinerData
from finer_model import Guesser
from finer_report import write_finer_report
from finer_screen import dev_rows, evaluate
from finer_train import load_places
from full_data import FULL_RUN
from full_model import Scorer, rebuild_model
from full_photos import FrozenBlocks, photo_parts
from joint import JointConfig
from tokens import LastBlocks

RULES_FILE = Path(__file__).resolve().parent / "finer_rules.json"


class FinerModel:
    """Same interface as full_evaluate.OurModel, for score()."""

    def __init__(self, name, data):
        saved = torch.load(FINER_RUN / name / "last.pt", map_location="cuda", weights_only=True)
        self.places = load_places(name)
        config = JointConfig(**saved["config"])
        self.scorer = Scorer(rebuild_model(config, saved["model"], torch.device("cuda")), self.places)
        self.encoder = LastBlocks(config.train_blocks).cuda().eval()
        self.encoder.load_state_dict(saved["encoder"])
        self.guesser, self.place_degrees = Guesser(self.places), full_evaluate.degrees(self.places.points)
        rules = json.loads(RULES_FILE.read_text())
        self.rules = {"chosen": rules.get(name, "T=2"), "T=2": "T=2", "T=1": "T=1", "argmax": "argmax"}
        self.note = f"{saved['step']} of {saved['steps']} steps, {saved['photos_seen']:,} photos, saved {saved['saved']}, {len(self.places):,} places, chosen rule {self.rules['chosen']}"

    @torch.no_grad()
    def scores(self, hidden):
        return self.scorer(self.encoder(hidden))

    def __call__(self, pixels, hidden):
        scores = self.scores(hidden)
        if not scores.isfinite().all():
            raise FloatingPointError("scores are not finite")
        return {name: self.place_degrees[self.guesser(scores, rule)] for name, rule in self.rules.items()}


def score_dev(name, shards, workers):
    spec, model, frozen = json.loads((FINER_RUN / name / "spec.json").read_text()), FinerModel(name, None), FrozenBlocks().cuda()
    data = FinerData("dev", spec["places"])
    assert spec["split"] == "dev" and torch.equal(data.places.points, model.places.points)
    rows, encodings = dev_rows(data), []
    with torch.no_grad():
        for _, pixels in photo_parts(rows, data.photo_index, shards, workers):
            encodings.append(model.encoder(frozen(pixels)))
    encodings = torch.cat(encodings)
    position = torch.full((len(data.exact),), -1)
    position[rows] = torch.arange(len(rows))
    table = evaluate(data, lambda batch: model.scorer(encodings[position[batch].cuda()]), rows, getattr(model.scorer.model, "small", None))
    (FINER_RUN / "confirm").mkdir(exist_ok=True)
    table.to_parquet(FINER_RUN / "confirm" / f"{name.removesuffix('_s' + str(spec.get('seed', 0)))} s{spec.get('seed', 0)}.parquet")
    print(f"scored {len(rows):,} development photos with {name}: {model.note}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["dev", "score", "report"])
    parser.add_argument("run", nargs="?")
    parser.add_argument("--photos", choices=["monitor", "test"])
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--out", help="folder inside finer_run/; default: <photos>")
    parser.add_argument("--shards", type=Path)
    parser.add_argument("--limit", type=int, help="only for tests")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    assert torch.get_float32_matmul_precision() == "highest"
    if args.action == "dev":
        score_dev(args.run, args.shards, args.workers)
        raise SystemExit
    assert args.photos == "monitor" or not args.limit, "test photos are scored once"
    folder = FINER_RUN / (args.out or args.photos)
    folder.mkdir(exist_ok=True)
    if args.action == "score":
        for name in args.models:
            spec = json.loads((FINER_RUN / name / "spec.json").read_text())
            assert args.photos == "monitor" or (spec["split"] == "full" and (FINER_RUN / name / "last.pt").exists())
            assert args.photos == "monitor" or name in json.loads(RULES_FILE.read_text()), "choose the rule on development photos first"
        full_evaluate.OurModel, args.checkpoint = FinerModel, None
        full_evaluate.score(args, folder)  # refuses reserved photos, skips models that have scored already
    else:
        write_finer_report(folder, args.photos, FULL_RUN / "test")
