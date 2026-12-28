"""Train and measure variants: python two_run.py --specs two_specs.json --seeds 10 [--part 0 --parts 2]. Finished ones are skipped, so a requeued job continues.

Writes two_regions/runs/<variant>_s<seed>{.pt, .json, .npz, -<table>.parquet}. About 2 minutes to train and 2 to measure on an L40S.
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import OUTPUT, Data  # first: makes the older folders importable
from two_earth import Earth
from two_measure import Bench, measure
from two_model import TwoConfig, load_two, train_two

RUNS = OUTPUT / "two_regions/runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    assert torch.get_float32_matmul_precision() == "highest"
    RUNS.mkdir(parents=True, exist_ok=True)
    specs, loaded = json.loads(args.specs.read_text()), None
    for seed, name in [(s, n) for s in args.seeds for n in (args.only or specs)][args.part :: args.parts]:
        stem = RUNS / f"{name}_s{seed}"
        if Path(f"{stem}.json").exists():
            continue
        if loaded != seed:
            data = Data(people_seed=seed)
            bench, loaded = Bench(data, Earth(data), seed, None if seed == 10 else 10), seed
        config, begin = TwoConfig(seed=seed, **{k: tuple(v) if k == "cells" else v for k, v in specs[name].items()}), time.time()
        print(f"start {name}, seed {seed}: {specs[name]}", flush=True)
        if Path(f"{stem}.pt").exists():
            model = load_two(f"{stem}.pt")[0]
        else:
            model = train_two(data, config)
            torch.save({"model": model.state_dict(), "config": dataclasses.asdict(config)}, f"{stem}.pt")
        trained = time.time()
        numbers, boots, tables = measure(bench, model, seed)
        np.savez(f"{stem}.npz", **boots)
        for table, frame in tables.items():
            frame.to_parquet(f"{stem}-{table}.parquet")
        numbers = {"variant": name, "seed": seed} | {k: float(v[0]) for k, v in boots.items()} | {k: float(v) for k, v in numbers.items()} | {"train min": (trained - begin) / 60, "measure min": (time.time() - trained) / 60}
        Path(f"{stem}.json").write_text(json.dumps(numbers))
        print(", ".join(f"{k} {v:.3g}" for k, v in numbers.items() if k != "variant"), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
