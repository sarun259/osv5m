"""Locate photos with Bayes' rule on a trained GeoSAE's own maps, and see where location information is lost.

If gate f estimates P(photo is inside map f) = sigmoid(L_f), its likelihood ratio (inside : outside) is exp(L_f - b_f), where
b_f = logit(share of training photos inside map f). With independent features and a map m_f(place) = P(inside | place),
  log P(place | photo) = log prior(place) + sum_f log(1 + m_f(place) (exp(L_f - b_f) - 1)) + const   ("mixture" form),
and m_f (L_f - b_f) is the same thing wherever m_f is 0 or 1. The weight w discounts evidence that features share.
"""

import argparse
import time
from collections import defaultdict

from common import GEOSAE, OUTPUT, Data, location_scores, nearest_place  # first: makes the older folders importable

import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from level_maps import LevelPolygons
from many_small import SmallMaps

from geo_sae import GateSAE

MODELS = GEOSAE / "many" / "final-models"
VARIANTS = ["disks_250_x1536", "disks_250_x1536_SHUFFLED", "disks_250_x512", "cells_x1536", "mixed_sizes_x1536"]
WEIGHTS = torch.logspace(-3, 0.25, 40).tolist()
SMALLEST_SHARE = 1e-5  # 4 photos. Only broad maps that are switched off everywhere can be below it


def load_model(path, dimensions, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    sae = GateSAE(dimensions, len(saved["sae"]["decoder"]), 512, tied=True).to(device)
    sae.load_state_dict(saved["sae"])
    small = SmallMaps(saved["small"]["centers"], saved["small"]["radius_km"], saved["levels"])
    broad = len(sae.decoder) - len(small.centers)
    maps = LevelPolygons(broad, 15, 8, torch.zeros(broad, 15, 3, device=device), 800.0, 2500.0).to(device)
    maps.load_state_dict(saved["maps"])
    return sae, lambda points: torch.cat([maps(points, 75.0), small(points)], 1), broad


class Fixed:
    """Everything the rules need from one model: gate logits of all photos, maps at the places, share of photos inside."""

    @torch.no_grad()
    def __init__(self, path, data):
        sae, all_maps, self.broad = load_model(path, data.train.shape[1], data.device)
        logits = lambda encodings: torch.cat([sae.gate_logits(sae.normalize(b.float())).half() for b in encodings.split(16384)])
        self.train, self.held = logits(data.train), logits(data.held)
        features, places = self.train.shape[1], data.places
        self.at_mean_point = torch.cat([all_maps(b) for b in places.points.split(2048)])
        total = torch.zeros(len(places), features, device=data.device)
        for points, place in zip(data.train_points.split(4096), places.train_place.split(4096)):
            total.index_add_(0, place, all_maps(points))
        photos = places.train_place.bincount(minlength=len(places))[:, None]
        self.averaged = total / photos
        self.share = total.sum(0) / len(data.train)
        self.bias = self.share.clamp(SMALLEST_SHARE, 1 - SMALLEST_SHARE).logit()
        self.gate_share = torch.stack([b.float().sigmoid().sum(0) for b in self.train.split(16384)]).sum(0) / len(data.train)


def tuning_nats(score_batch, data):
    rows = data.tuning.split(2048)
    return sum(cross_entropy(score_batch(b).float(), t, reduction="sum").item() for b, t in zip(rows, data.tuning_place.split(2048))) / len(data.tuning)


@torch.no_grad()
def tune_weight(evidence, data):
    """evidence(held-out rows) -> (photos, places) sum over features. Returns the w with the lowest nats on tuning photos."""
    parts = [evidence(rows) for rows in data.tuning.split(2048)]
    nats = [sum(cross_entropy(data.places.log_prior + w * part, target, reduction="sum").item() for part, target in zip(parts, data.tuning_place.split(2048))) for w in WEIGHTS]
    best = min(range(len(WEIGHTS)), key=nats.__getitem__)
    assert 0 < best < len(WEIGHTS) - 1 or min(nats) > 0.99 * nats[0], "best w is at the edge of the grid"
    return WEIGHTS[best]


@torch.no_grad()
def tune_two_weights(first, second, data):
    first, second, best = first(data.tuning), second(data.tuning), (float("inf"),)
    for v in [0.0] + WEIGHTS[::3]:
        for w in [0.0] + WEIGHTS[::3]:
            best = min(best, (cross_entropy(data.places.log_prior + v * first + w * second, data.tuning_place).item(), v, w))
    return best[1:]


def fit(scores, parameters, inputs, held_inputs, data, learning_rate, decay=0.0, epochs=12, batch_size=4096, at_least_zero=None, name=""):
    """Minimizes cross-entropy to the true place over training photos; keeps the step that is best on tuning photos."""
    for p in parameters:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=decay)
    batches = len(inputs) // batch_size
    steps, best, kept, history = epochs * batches, float("inf"), None, []
    generator = torch.Generator(data.device).manual_seed(0)
    for step in range(steps + 1):
        if step % (batches // 2) == 0:
            with torch.no_grad():
                nats = tuning_nats(lambda rows: scores(held_inputs(rows)), data)
            history.append(round(nats, 3))
            if nats < best:
                best, kept, kept_step = nats, [p.detach().clone() for p in parameters], step
            elif nats > best + 0.05:
                break
        if step == steps:
            break
        if step % batches == 0:
            order = torch.randperm(len(inputs), device=data.device, generator=generator)
        rows = order[(step % batches) * batch_size:(step % batches + 1) * batch_size]
        optimizer.param_groups[0]["lr"] = learning_rate * min(1, 1.02 - step / steps) if step > steps / 2 else learning_rate
        loss = cross_entropy(scores(inputs[rows].float()), data.places.train_place[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if at_least_zero is not None:
            with torch.no_grad():
                at_least_zero.clamp_(min=0)
    with torch.no_grad():
        for p, value in zip(parameters, kept):
            p.copy_(value)
            p.requires_grad_(False)
    print(f"    fit {name}: tuning nats {history[0]} -> {best:.3f} at step {kept_step}/{steps}; last {history[-3:]}, train batch {loss.item():.3f}", flush=True)
    return best


def fit_softmax(inputs, held, data, decays, name):
    """Softmax regression on standardized inputs. The first model picks the weight decay on tuning photos, for all models."""
    sample = inputs[:: len(inputs) // 100_000].float()
    mean, scale = sample.mean(0), sample.std(0).clamp(min=1e-3)
    best = (float("inf"),)
    for decay in decays[name]:
        weight = torch.zeros(len(data.places), inputs.shape[1], device=data.device)
        offset = data.places.log_prior.clone()
        scores = lambda x: ((x - mean) / scale) @ weight.T + offset
        nats = fit(scores, [weight, offset], inputs, lambda rows: held[rows].float(), data, 1e-3, decay, name=f"{name}, decay {decay}")
        if nats < best[0]:
            best = (nats, decay, weight, offset)
    _, decay, weight, offset = best
    decays[name] = [decay]
    return (lambda rows: ((held[rows].float() - mean) / scale) @ weight.T + offset), {"decay": decay}


def rules_for(model, data, variant, decays):
    """Yields (rule, score function, settings)."""
    prior = data.places.log_prior
    everything = slice(None)

    def linear(maps, bias, features=everything):
        return lambda rows: (model.held[rows][:, features].float() - bias[features]) @ maps[:, features].T

    def scored(evidence, w):
        return lambda rows: prior + w * evidence(rows)

    choices = {"mean point": model.at_mean_point, "averaged": model.averaged}
    tuned = {}
    for name, maps in choices.items():
        w = tune_weight(linear(maps, model.bias), data)
        tuned[name] = (tuning_nats(scored(linear(maps, model.bias), w), data), w)
    chosen = min(tuned, key=lambda name: tuned[name][0])
    print(f"    map at a place (tuning nats, w): {tuned} -> {chosen}", flush=True)
    maps, note = choices[chosen], {"map at place": chosen}
    for name in choices:
        if name != chosen:
            yield f"d, map {name}", scored(linear(choices[name], model.bias), tuned[name][1]), {"map at place": name, "w": tuned[name][1]}

    inside = (maps > 0.5).float()
    # Many places tie. The tiny prior term breaks ties towards places with more photos. Its nats mean nothing.
    yield "a count of on maps", lambda rows: (model.held[rows] > 0).float() @ inside.T + 1e-3 * prior, note
    zero = torch.zeros_like(model.bias)
    yield "b uncorrected, w=1", scored(linear(maps, zero), 1), note
    yield "c corrected, w=1", scored(linear(maps, model.bias), 1), note
    w = tuned[chosen][1]
    yield "d corrected, tuned w", scored(linear(maps, model.bias), w), note | {"w": w}
    e = tune_weight(linear(maps, zero), data)
    yield "e uncorrected, tuned w", scored(linear(maps, zero), e), note | {"w": e}
    # Half of a small map's loss is about its own country, so its gate need not be calibrated to the share of the whole world.
    gate_bias = model.gate_share.clamp(SMALLEST_SHARE, 1 - SMALLEST_SHARE).logit()
    v = tune_weight(linear(maps, gate_bias), data)
    yield "d, b from mean gate", scored(linear(maps, gate_bias), v), note | {"w": v}
    parts = {"broad": slice(0, model.broad), "small": slice(model.broad, None)}
    first, second = (linear(maps, model.bias, part) for part in parts.values())
    pair = tune_two_weights(first, second, data)
    yield "d, w per kind", lambda rows: prior + pair[0] * first(rows) + pair[1] * second(rows), note | {"w broad": pair[0], "w small": pair[1]}

    def per_feature(features, start, with_offset, name):
        weight, offset = torch.full_like(model.bias[features], start), prior.clone()
        scores = lambda x: ((x[:, features] - model.bias[features]) * weight) @ maps[:, features].T + offset
        fit(scores, [weight, offset] if with_offset else [weight], model.train, lambda rows: model.held[rows].float(), data, 5e-3, epochs=12, at_least_zero=weight, name=name)
        return (lambda rows: scores(model.held[rows].float())), weight

    score, weight = per_feature(everything, w, False, "w_f")
    yield "f fitted w_f", score, note | describe(weight, model.broad)
    model.fitted = weight
    score, weight = per_feature(everything, w, True, "w_f and place offsets")
    yield "f + free place offsets", score, note | describe(weight, model.broad)
    if variant == "disks_250_x1536":
        for name, part in parts.items():
            u = tune_weight(linear(maps, model.bias, part), data)
            yield f"d, {name} maps only", scored(linear(maps, model.bias, part), u), note | {"w": u}
            yield f"f, {name} maps only", per_feature(part, u, False, f"w_f, {name}")[0], note

    def mixture(rows):
        result = []
        for some in rows.split(32):
            ratio = (model.held[some].float() - model.bias).clamp(-40, 40).exp()
            total = torch.zeros(len(some), len(maps), device=maps.device)
            for r, m in zip(ratio.split(512, 1), maps.split(512, 1)):
                total += torch.einsum("pf,cf->pcf", r - 1, m).add_(1).clamp_(min=1e-12).log_().sum(2)
            result.append(total)
        return torch.cat(result)
    subset = data.test[torch.randperm(len(data.test), generator=torch.Generator().manual_seed(1))[:5000].sort().values.to(data.device)]
    u = tune_weight(mixture, data)
    yield "g mixture, tuned w (5,000)", scored(mixture, u), note | {"w": u, "rows": subset}
    yield "d on the same 5,000", scored(linear(maps, model.bias), w), note | {"w": w, "rows": subset}

    score, settings = fit_softmax(model.train, model.held, data, decays, "softmax from logits")
    yield "h softmax from gate logits", score, settings
    # 2,048 logits are a full-rank linear function of 1,024 encoding values, so h can equal softmax on the raw encodings
    # whatever the features mean. The gates themselves (0 to 1) are the fairer ceiling.
    score, settings = fit_softmax(model.train.float().sigmoid_().half(), model.held.float().sigmoid(), data, decays, "softmax from gates")
    yield "h2 softmax from gates", score, settings


def describe(weight, broad):
    result = {}
    for name, part in [("broad", weight[:broad]), ("small", weight[broad:])]:
        for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
            result[f"w {name} {q:.0%}"] = part.quantile(q).item()
        result[f"w {name} zero"] = (part < 1e-5).float().mean().item()
        result[f"w {name} mean"] = part.mean().item()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22])
    parser.add_argument("--decays", type=float, nargs="+", default=[1.0, 2.5, 5.0])
    parser.add_argument("--output", default="posthoc")
    parser.add_argument("--skip_reference", action="store_true")
    args = parser.parse_args()
    # Never allow TF32 here: its precision of about 1e-3 makes nearest_cell pick wrong places on a 160 km grid.
    assert torch.get_float32_matmul_precision() == "highest"
    begin, data, rows, decays = time.time(), Data(), [], defaultdict(lambda: args.decays)
    data.tuning_place = nearest_place(data.held_points[data.tuning], data.places)
    print(f"data ready, {time.time() - begin:.0f} s", flush=True)

    def record(variant, seed, rule, score, settings):
        settings = dict(settings)
        photos = settings.pop("rows", data.test)
        rows.append({"variant": variant, "seed": seed, "rule": rule, **location_scores(score, photos, data), "tuning nats": tuning_nats(score, data), **settings})
        pd.DataFrame(rows).to_csv(OUTPUT / f"{args.output}.csv", index=False)
        r = rows[-1]
        print(f"  {time.time() - begin:5.0f} s  {rule:28s} {r['median km']:6.0f} km  GeoScore {r['GeoScore']:.0f}  country {r['country']:.3f}  nats {r['nats']:.3f}  {({k: v for k, v in settings.items() if k in ['w', 'w broad', 'w small', 'decay']})}", flush=True)

    if not args.skip_reference:
        record("none", 0, "prior only", lambda b: data.places.log_prior.expand(len(b), -1), {})
        record("none", 0, "softmax from raw encodings", *fit_softmax(data.train, data.held, data, decays, "softmax from encodings"))
    for seed in args.seeds:
        for variant in args.variants:
            print(f"{variant}, seed {seed}", flush=True)
            model = Fixed(MODELS / f"{variant}_seed{seed}.pt", data)
            print(f"    b_f clamped: {(model.share < SMALLEST_SHARE).sum().item()} maps; b_f 5/50/95%: {model.bias.quantile(torch.tensor([.05, .5, .95], device=data.device)).tolist()}; "
                  f"mean gate / share inside, broad and small medians: {(model.gate_share / model.share)[:model.broad].median():.2f}, {(model.gate_share / model.share)[model.broad:].median():.2f}; "
                  f"GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            for rule, score, settings in rules_for(model, data, variant, decays):
                record(variant, seed, rule, score, settings)
            torch.save({"w_f": model.fitted.cpu(), "b_f": model.bias.cpu(), "share": model.share.cpu(), "gate share": model.gate_share.cpu(), "broad": model.broad},
                       OUTPUT / f"{args.output}-weights-{variant}_seed{seed}.pt")
            del model
    print(f"done in {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
