"""Train and measure variants on made-up worlds. Finished runs are skipped.

A run's time goes into 1,500 steps of (4,096 photos + 1,100 places) x (128 maps x 15 regions), about 10 million polygon distances per step.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from minimal_measure import Truth, measure
from minimal_model import MinConfig
from minimal_train import train, train_sae_then_maps
from minimal_world import WORLDS, Made, World

OUTPUT = Path.home() / "orcd/scratch/osv5m-geosae/joint/minimal_maps"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="results go to <name>/")
    parser.add_argument("--variants", type=Path, required=True, help="JSON {name: MinConfig options}, or {\"ordinary\": k} for the ordinary SAE")
    parser.add_argument("--worlds", nargs="+", default=["medium"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--world_options", type=json.loads, default={})
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep", action="store_true", help="save the maps for figures")
    options = parser.parse_args()
    folder = OUTPUT / options.name
    folder.mkdir(parents=True, exist_ok=True)
    variants = json.loads(options.variants.read_text())
    # Every process takes a block of neighboring runs, so that it seldom has to make a new world.
    jobs = [(w, s, v) for w in options.worlds for s in options.seeds for v in variants]
    jobs = jobs[len(jobs) * options.part // options.parts : len(jobs) * (options.part + 1) // options.parts]
    current = None
    for number, (name, seed, variant) in enumerate(jobs):
        settings = variants[variant]
        if not (folder / f"{name}-{seed}-{variant}.json").exists():
            if current != (name, seed):
                made, truth, current = None, None, (name, seed)
                made = Made(World(**(WORLDS[name] | options.world_options | {"seed": seed})), options.device)
                truth = Truth(made)
                print(f"world {name} seed {seed}, run {number + 1}/{len(jobs)}: " + ", ".join(f"{k} {v:.3g}" for k, v in made.describe().items()), flush=True)
            begin = time.time()
            if "ordinary" in settings:
                model = train_sae_then_maps(made, MinConfig(seed=seed), settings["ordinary"])
            else:
                model = train(made, MinConfig(seed=seed, **settings))
            seconds = time.time() - begin
            summary, rows = measure(model, truth)
            summary = {"world": name, "seed": seed, "variant": variant} | summary | {"world-wide maps": summary["world"], "seconds": seconds}
            pd.DataFrame(rows).to_csv(folder / f"{name}-{seed}-{variant}.csv", index=False)
            if options.keep:
                torch.save({"maps": model.maps.state_dict(), "regions": model.maps.center.shape[1]}, folder / f"{name}-{seed}-{variant}.pt")
            (folder / f"{name}-{seed}-{variant}.json").write_text(json.dumps(summary))
            print(f"  {variant}: " + ", ".join(f"{k} {summary[k]:.3g}" for k in ["purity", "OR", "meaning", "completeness", "edge precision", "recovery IoU", "near-copies", "variance explained", "transfer AUC", "seconds"]), flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    assert torch.get_float32_matmul_precision() == "highest"
    main()
