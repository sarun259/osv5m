"""Train and score variants: python run_joint.py --variants v.json --name tune1 --seeds 10 [--part 0 --parts 2]

A variant is JointConfig options, plus: "start": name of a saved run to start from ("{seed}" is filled in), "encodings": name of a
saved run with a trained encoder whose encodings are used. Saves <name>/<variant>_seed<s>.pt and appends to <name>-part<p>.csv.
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import pandas as pd
import torch

from common import OUTPUT, Data  # first
from evaluate import Evaluator
from joint import JointConfig, load_geo_model, train_joint


def save_name(variant, seed):
    return f"{variant.replace(' ', '_').replace(',', '')}_seed{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--seeds", type=int, nargs="+", default=[10])
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--no_features", action="store_true", help="only score locations")
    parser.add_argument("--people", action="store_true", help="leave a fifth of the contributors out of training")
    parser.add_argument("--save_train", action="store_true", help="also save a tuned encoder's training encodings")
    args = parser.parse_args()
    # "high" would allow TF32, whose errors of about 1e-3 in a cosine are hundreds of km between nearby places.
    assert torch.get_float32_matmul_precision() == "highest"
    folder = OUTPUT / args.name
    folder.mkdir(exist_ok=True)
    results, loaded = [], None
    variants = json.loads(args.variants.read_text())
    names = args.only or [n for n in variants if not n.startswith("_")]
    for seed, name in [(s, n) for s in args.seeds for n in names][args.part :: args.parts]:
        options = dict(variants[name])
        start, encodings = (options.pop(key, None) for key in ["start", "encodings"])
        extra = options.pop("extra", False)
        config = JointConfig(seed=seed, **{k: tuple(map(tuple, v)) if k == "disks" else tuple(v) if k == "cells" else v for k, v in options.items()})
        # With --people, each seed leaves out its own fifth of the contributors.
        if loaded != (needed := (seed if args.people else None, extra)):
            data = evaluator = None
            torch.cuda.empty_cache()
            data = Data(people_seed=needed[0], extra=extra)
            evaluator, loaded = Evaluator(data), needed
            print(f"{len(data.train):,} training photos, {len(data.pool):,} in the pool; {evaluator.new_person[data.test].float().mean():.1%} of test photos are by people absent from training", flush=True)
        print(f"start {name}, seed {seed}: {config}", flush=True)
        begin = time.time()
        train_encodings, held = data.pool, data.held
        if encodings:
            saved = torch.load(OUTPUT / f"{encodings.format(seed=seed)}-encodings.pt", map_location=data.device, weights_only=True)
            train_encodings, held = saved["train"], saved["held"]
        encoder = token_batches = model = None
        if start:
            saved = torch.load(OUTPUT / f"{start.format(seed=seed)}.pt", map_location=data.device, weights_only=True)
            levels, saved = saved["levels"], saved["model"]
            if config.head == "maps":
                model = load_geo_model(saved, data.device, levels)
            else:
                model = torch.nn.Linear(train_encodings.shape[1], len(data.places), device=data.device)
                for buffer in ["input_mean", "input_scale"]:
                    model.register_buffer(buffer, saved[buffer])
                model.load_state_dict(saved)
        if config.train_blocks:
            from tokens import LastBlocks, TokenBatches
            encoder = LastBlocks(config.train_blocks, save_memory=config.train_blocks == 2).to(data.device)
            token_batches = lambda rows, size: iter(TokenBatches(rows, size, shuffle=False))
        model, encoder = train_joint(data, config, train_encodings, model, encoder, token_batches)
        path = folder / f"{save_name(name, seed)}.pt"
        torch.save({"model": model.state_dict(), "levels": list(model.small.levels) if config.head == "maps" else [], "config": dataclasses.asdict(config), "variant": name, "options": variants[name], "seed": seed}
                   | ({"encoder": {k: v for k, v in encoder.state_dict().items()}} if encoder else {}), path)
        if encoder:
            held = encode(encoder, data.held_token_rows, data)
        row = {"variant": name, "seed": seed}
        row |= evaluator.softmax(model, held) if config.head == "softmax" else evaluator.geo_model(model, held, features=not args.no_features)
        row["minutes"] = (time.time() - begin) / 60
        results.append(row)
        pd.DataFrame(results).to_csv(OUTPUT / f"{args.name}-part{args.part}.csv", index=False)
        print(pd.DataFrame([row]).round(3).T.to_string(header=False), flush=True)
        if encoder:  # written last: only some later runs need it
            torch.save({"held": held.half(), **({"train": encode(encoder, data.token_rows, data).half()} if args.save_train else {})}, folder / f"{save_name(name, seed)}-encodings.pt")
        del model, encoder
        torch.cuda.empty_cache()


@torch.no_grad()
def encode(encoder, rows, data):
    from tokens import TokenBatches
    result, done = torch.empty(len(rows), 1024, device=data.device), 0
    for batch, hidden in TokenBatches(rows, 2048, shuffle=False, seed=0, epochs=1):
        result[done : done + len(batch)] = encoder(hidden).float()
        done += len(batch)
    return result


if __name__ == "__main__":
    main()
