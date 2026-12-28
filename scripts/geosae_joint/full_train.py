"""The full run's training: python full_train.py --head maps --shards <local tar folder> --name maps

1. GeoSAE (or softmax) on the saved encodings, encoder frozen: about 10 minutes, saved as stage1.pt.
2. Everything together with CLIP's last two blocks, one pass over prepared.pt's draws. Checkpoints every SAVE_MINUTES to last.pt.
Start it again to continue from last.pt. It returns at once if finished.txt exists. If time is short it saves and stops without error.

Time: 9.2 M photos at about 600 per second. Memory: 20-30 GB on the GPU, 10 GB of encodings plus pixel buffers in main memory.
"""

import argparse
import json
import os
import signal
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from full_data import FULL_RUN, FullData  # first: makes the older folders importable
from full_model import Scorer, Trainer, rebuild_model
from full_photos import FrozenBlocks, hidden_batches, photo_parts
from hedge import GEOSCORE_KM, hedged, kernel, kilometers_between, score
from joint import JointConfig
from tokens import LastBlocks

SAVE_MINUTES = 20
SHARED = {"people_power": 0.5, "disks": (), "cells": (384, 1536), "seed": 0}
JOINT = {"batch_size": 2048, "learning_rate": 3e-4, "encoder_lr": 1e-4, "drift_weight": 0.3, "train_blocks": 2, "warm": True}
CONFIGS = {"maps": ({}, JOINT), "softmax": ({"head": "softmax", "head_decay": 0.3}, {"head": "softmax", "head_decay": 0.3} | JOINT)}


def save(state, path):
    """Renamed into place, so a job killed while writing leaves the previous file intact."""
    torch.save(state, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)


class Monitor:
    """Scores photos by left-out contributors, and as many trained-on photos, to notice failures. Nothing is chosen with it."""

    def __init__(self, data, args, frozen, path):
        self.data, self.path = data, path
        random = torch.Generator().manual_seed(1)
        pick = lambda rows: rows[torch.randperm(len(rows), generator=random)[: args.monitor_photos]].sort().values
        self.rows = {"new people": pick(data.monitor_rows), "trained on": pick(data.draws[: len(data.draws) // 20])}
        rows = torch.cat(list(self.rows.values()))
        self.pixels = [pixels for _, pixels in photo_parts(rows, data.photo_index, args.shards, args.workers)]
        self.frozen, self.original = frozen, None
        self.apart = kilometers_between(data.places.points, data.places.points)
        self.history = pd.read_csv(path).to_dict("records") if path.exists() else []

    @torch.no_grad()
    def __call__(self, model, encoder, step):
        scorer = Scorer(model, self.data.places)
        scores = torch.cat([scorer(encoder(self.frozen(pixels))) for pixels in self.pixels])
        start = 0
        for name, rows in self.rows.items():
            part, start = scores[start : start + len(rows)], start + len(rows)
            result = {"step": step, "photos": name}
            for label, scale, kernels in [("argmax", 1, None), ("T=1", 1, kernel(self.apart, GEOSCORE_KM)), ("T=2", 0.5, kernel(self.apart, GEOSCORE_KM))]:
                guess = hedged((part * scale).softmax(1), kernels)
                kilometers = kilometers_between_pairs(self.data.places.points[guess], self.data.points[rows.to(guess.device)])
                result[f"GeoScore {label}"] = score(kilometers).mean().item()
            result["median km T=2"] = kilometers.median().item()
            self.history.append(result)
            print("    monitor " + json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in result.items()}), flush=True)
        pd.DataFrame(self.history).to_csv(self.path, index=False)


def kilometers_between_pairs(first, second):
    first, second = (torch.nn.functional.normalize(points.double(), dim=1) for points in [first, second])
    return 6371.0 * 2 * ((first - second).norm(dim=1) / 2).clamp(max=1).arcsin()  # chord length: exact for near and far points


def report(trainer, parts, photos_per_second, seconds_left):
    values = ", ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
    print(f"    step {trainer.step_number}/{trainer.steps} {values}, {photos_per_second:,.0f} photos/s, {seconds_left / 60:.0f} min left, "
          f"{torch.cuda.max_memory_allocated() / 1e9:.0f} GB, {time.strftime('%H:%M:%S')}", flush=True)


def train_frozen(data, encodings, options, args, log_seconds=20):
    config = JointConfig(**SHARED, **options)
    steps = args.stage1_steps or len(data.draws) // config.batch_size
    sample = encodings[data.statistics_rows[:200_000]].cuda()
    trainer = Trainer(data, config, steps, sample=sample, weight_rows=data.draws.cuda())
    print(f"stage 1, frozen encoder: {config}", flush=True)
    start = last = time.time()
    for rows in data.draws.split(config.batch_size)[:steps]:
        parts = trainer.step(rows.cuda(), encodings[rows].cuda())
        if time.time() - last > log_seconds or trainer.step_number in (1, steps):
            last = time.time()
            rate = trainer.step_number * config.batch_size / (last - start)
            report(trainer, parts, rate, (steps - trainer.step_number) * config.batch_size / rate)
    return {"model": trainer.model.state_dict(), "config": asdict(config)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", choices=CONFIGS, required=True)
    parser.add_argument("--name", required=True, help="output folder inside full_run/")
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--stop_at", type=float, default=float("inf"), help="unix time by which to have saved and stopped")
    parser.add_argument("--monitor_every", type=int, default=250)
    parser.add_argument("--monitor_photos", type=int, default=4096)
    parser.add_argument("--log_every", type=int, default=25)
    # Only for tests:
    parser.add_argument("--steps", type=int, help="length of the joint stage, including its learning rate schedule")
    parser.add_argument("--stage1_steps", type=int)
    parser.add_argument("--die_at", type=int, help="kill this process without warning after this step")
    parser.add_argument("--save_every", type=int, help="save every so many steps instead of by time")
    args = parser.parse_args()
    # "high" would allow TF32, whose errors in a cosine are hundreds of km between nearby places.
    assert torch.get_float32_matmul_precision() == "highest"
    folder = FULL_RUN / args.name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "finished.txt").exists():
        print("already finished", flush=True)
        return
    asked_to_stop = []
    signal.signal(signal.SIGTERM, lambda *_: asked_to_stop.append(True))

    data, first_options, joint_options = FullData(), *CONFIGS[args.head]
    encodings = data.encodings()
    print(f"loaded data, {len(data.places)} places, {len(data.draws):,} draws", flush=True)
    if not (folder / "stage1.pt").exists():
        save(train_frozen(data, encodings, first_options, args), folder / "stage1.pt")
    config = JointConfig(**SHARED, **joint_options)
    steps = args.steps or len(data.draws) // config.batch_size
    model = rebuild_model(config, torch.load(folder / "stage1.pt", map_location="cuda", weights_only=True)["model"], data.device)
    encoder, frozen = LastBlocks(config.train_blocks, save_memory=True).cuda(), FrozenBlocks().cuda()
    trainer = Trainer(data, config, steps, model=model, encoder=encoder, weight_rows=data.draws.cuda())
    checkpoint = folder / "last.pt"
    if checkpoint.exists():
        trainer.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
        print(f"resumed at step {trainer.step_number}", flush=True)
    monitor = Monitor(data, args, frozen, folder / "monitor.csv")
    if trainer.step_number == 0:
        monitor(model, encoder, 0)
    print(f"stage 2, joint: {config}, {steps} steps", flush=True)

    def save_checkpoint():
        started = time.time()
        save(trainer.state_dict() | {"config": asdict(config), "photos_seen": trainer.step_number * config.batch_size, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, checkpoint)
        print(f"    saved step {trainer.step_number} in {time.time() - started:.0f} s", flush=True)

    first_step, start, last_save = trainer.step_number, time.time(), time.time()
    draws = data.draws[: steps * config.batch_size]
    parts_per_batch = config.batch_size // 256
    batches = hidden_batches(photo_parts(draws, data.photo_index, args.shards, args.workers, first_step * parts_per_batch), frozen, config.batch_size)
    for rows, hidden in batches:
        parts = trainer.step(rows, encodings[rows.cpu()].cuda(), hidden)
        done = trainer.step_number
        if done % args.log_every == 0 or done - first_step in (1, 5) or done == steps:
            rate = (done - first_step) * config.batch_size / (time.time() - start)
            report(trainer, parts, rate, (steps - done) * config.batch_size / rate)
        if done % args.monitor_every == 0 or done == steps:
            monitor(model, encoder, done)
        if args.die_at == done:
            os.kill(os.getpid(), signal.SIGKILL)
        stopping = bool(asked_to_stop) or time.time() > args.stop_at
        due = done % args.save_every == 0 if args.save_every else time.time() - last_save > 60 * SAVE_MINUTES
        if due or stopping or done == steps:
            save_checkpoint()
            last_save = time.time()
        if stopping and done < steps:
            print("stopping early; start again to continue", flush=True)
            os._exit(0)  # the loader's workers would otherwise be waited for
    assert trainer.step_number == steps
    (folder / "finished.txt").write_text(f"{steps} steps, {steps * config.batch_size} photos, {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print("finished", flush=True)


if __name__ == "__main__":
    main()
