"""The training step of the full run. The same losses as joint.train_joint, but in a form that can be saved and resumed at any step.

check_full.py compares the two step by step.
"""

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

import common  # noqa: F401  first: makes the older folders importable
from continents import points_to_continent
from geo_sae import NUM_CELLS, CellActivations
from grow_maps import BLUR_KM
from joint import load_geo_model, new_geo_model, soft_cross_entropy, soft_place_targets
from many_small import Surroundings, map_statistics
from polygon_regions import fibonacci_cells, nearest_cell
from trainer import MAP_LEARNING_RATE, map_share_within_continents


def new_softmax(sample, num_places):
    head = nn.Linear(sample.shape[1], num_places, device=sample.device)
    nn.init.zeros_(head.weight)
    head.register_buffer("input_mean", sample.mean(0))
    head.register_buffer("input_scale", sample.std(0).clamp(min=1e-3))
    return head


def rebuild_model(config, state, device):
    if config.head == "maps":
        return load_geo_model(state, device, list(config.cells))
    places, dims = state["weight"].shape
    head = nn.Linear(dims, places, device=device)
    for name in ["input_mean", "input_scale"]:
        head.register_buffer(name, state[name].to(device))
    head.load_state_dict(state)
    return head


class Scorer:
    """Log posterior over places from an encoding, up to a constant. The maps are drawn once, so don't keep one during training."""

    @torch.no_grad()
    def __init__(self, model, places):
        self.model, self.places = model, places
        self.place_values = model.map_values(places.points) if hasattr(model, "sae") else None

    @torch.no_grad()
    def __call__(self, encoding):
        if self.place_values is None:
            return self.model((encoding - self.model.input_mean) / self.model.input_scale) + self.places.log_prior
        return self.model.place_scores(self.model.sae.gate_logits(self.model.sae.normalize(encoding)), self.place_values, self.places.log_prior)


class Trainer:
    """data needs: points, country, places, train_points, train_country, crowding (all per photo or for the fixed statistics)."""

    def __init__(self, data, config, steps, model=None, encoder=None, sample=None, weight_rows=None):
        """model None: start a new one from `sample`, encodings of the photos behind data.train_points. weight_rows: photos over which weights average 1."""
        torch.manual_seed(config.seed)
        self.data, self.config, self.steps, self.encoder, self.step_number = data, config, steps, encoder, 0
        device, points = data.device, data.train_points
        weight = data.crowding ** -config.people_power
        self.photo_weight = weight / weight[weight_rows].mean()
        is_new = model is None
        if config.head == "softmax":
            self.model = model = new_softmax(sample[::4].float(), len(data.places)) if is_new else model
            groups = [{"params": [model.weight], "lr": config.learning_rate, "weight_decay": config.head_decay}, {"params": [model.bias], "lr": config.learning_rate}]
        else:
            self.model = model = new_geo_model(config, sample, points) if is_new else model
            model.measure_inside_share(points)
            self.cells, self.statistics = fibonacci_cells(NUM_CELLS, device), CellActivations(NUM_CELLS, config.num_broad, device)
            self.surroundings = Surroundings(model.small, points, data.train_country)
            self.world_entropy, self.compared_share, self.local_entropy, _ = map_statistics(model.small, self.surroundings, points, data.train_country, points_to_continent(points))
            self.draw_maps, self.place_small = torch.compile(model.maps.forward), model.small(data.places.points)
            groups = [{"params": list(model.sae.parameters()), "lr": config.learning_rate}, {"params": [model.log_trust], "lr": 5 * config.learning_rate},
                      {"params": list(model.maps.parameters()), "lr": MAP_LEARNING_RATE["levels"] * config.learning_rate / 1e-3}]
        if encoder:
            self.encoder_parameters = [p for p in encoder.parameters() if p.requires_grad]
            groups.append({"params": self.encoder_parameters, "lr": config.encoder_lr})
        self.optimizer = torch.optim.AdamW(groups, eps=1e-8, weight_decay=0.0)
        warmup, decay = (200, 0.8) if encoder else (1, 0.2)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: min(1, (step + 1) / warmup, (steps - step) / (decay * steps)))

    def state_dict(self):
        state = {"step": self.step_number, "steps": self.steps, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                 "random": torch.get_rng_state(), "random_gpu": torch.cuda.get_rng_state()}
        if self.encoder:
            state["encoder"] = self.encoder.state_dict()
        if self.config.head == "maps":
            state["statistics"] = {"images": self.statistics.images, "sums": self.statistics.sums}
        return state

    def load_state_dict(self, state):
        assert state["steps"] == self.steps, "the learning rate schedule was made for another length"
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.encoder:
            self.encoder.load_state_dict(state["encoder"])
        if self.config.head == "maps":
            self.statistics.images.copy_(state["statistics"]["images"])
            self.statistics.sums.copy_(state["statistics"]["sums"])
        torch.set_rng_state(state["random"].cpu())
        torch.cuda.set_rng_state(state["random_gpu"].cpu())
        self.step_number = state["step"]

    def step(self, rows, original, hidden=None):
        """One optimizer step. rows: photo numbers. original: their CLIP encodings. hidden: block 22 inputs, if the encoder is trained."""
        data, config, places = self.data, self.config, self.data.places
        original = original.float()
        encoding = self.encoder(hidden) if self.encoder else original
        targets, parts = soft_place_targets(data.points[rows], places, config.smooth_km), {}
        if config.head == "softmax":
            scale = self.model.input_scale
            parts["location"] = soft_cross_entropy(self.model((encoding - self.model.input_mean) / scale) + places.log_prior, targets, self.photo_weight[rows])
            loss = parts["location"]
        else:
            loss = self.map_losses(parts, rows, encoding, targets)
            scale = self.model.sae.input_scale
        if self.encoder:
            parts["drift"] = ((encoding - original) / scale).square().mean()
            loss = loss + config.drift_weight * parts["drift"]
        # Checked at every step, before the weights change, so a saved checkpoint is never damaged.
        if not loss.isfinite():
            raise FloatingPointError(f"step {self.step_number}: loss is not finite: {parts}")
        self.optimizer.zero_grad()
        loss.backward()
        if self.encoder:
            norm = nn.utils.clip_grad_norm_(self.encoder_parameters, 1.0)
            if not norm.isfinite():
                raise FloatingPointError(f"step {self.step_number}: encoder gradient is not finite")
        self.optimizer.step()
        self.scheduler.step()
        if config.head == "maps":
            with torch.no_grad():
                self.model.sae.decoder.div_(self.model.sae.decoder.norm(dim=1, keepdim=True))
        self.step_number += 1
        return {name: value.detach() for name, value in parts.items()}

    def map_losses(self, parts, rows, encoding, targets):
        config, places, model, step = self.config, self.data.places, self.model, self.step_number
        sae, maps, broad = model.sae, model.maps, config.num_broad
        where, normalized = self.data.points[rows], sae.normalize(encoding)
        logits, size = sae.gate_logits(normalized), sae.log_size.exp()
        gates = torch.sigmoid(logits)
        # The encoding is a fixed target here. Otherwise the encoder could lower the error by dropping whatever is hard to reconstruct.
        target = normalized.detach()
        strengths, indices = (gates * size).topk(config.k, dim=1)
        parts["unexplained"] = (target - sae.decode(strengths, indices)).square().mean()
        self.statistics.add(nearest_cell(where, self.cells), gates[:, :broad].detach())
        if not config.warm and step % 100 == 0 and 0 < step < 0.7 * self.steps:
            moved = maps.relocate(self.cells, self.statistics.images, self.statistics.mean(), None, BLUR_KM)
            for parameter in maps.parameters():
                for name in ["exp_avg", "exp_avg_sq"]:
                    self.optimizer.state[parameter][name][moved] = 0
        drawn, drawn_places = self.draw_maps(torch.cat([where, places.points]), BLUR_KM).split([len(rows), len(places)])
        member = model.small(where)
        broad_match = map_share_within_continents(logits[:, :broad], drawn, points_to_continent(where))
        wrong = binary_cross_entropy_with_logits(logits[:, broad:], member, reduction="none")
        counts = self.surroundings(where, self.data.country[rows], member)
        small_match = 0.5 * wrong.mean(0) / self.world_entropy.clamp(min=2e-3) + 0.5 * (wrong * counts).mean(0) / self.compared_share / self.local_entropy.clamp(min=2e-2)
        parts["mismatch"] = (broad_match.sum() + small_match.sum()) / 1024
        parts["from maps"] = (target - (size * torch.cat([drawn, member], 1)) @ sae.decoder).square().mean()
        with torch.no_grad():
            model.inside_share[:broad].lerp_(drawn.mean(0), 0.02)
        scores = model.place_scores(logits, torch.cat([drawn_places, self.place_small], 1), places.log_prior)
        parts["location"] = soft_cross_entropy(scores, targets, self.photo_weight[rows])
        ramp = 1 if config.warm else min(1, step / (0.2 * self.steps))
        return (config.reconstruction_weight * (parts["unexplained"] + ramp * parts["from maps"]) + ramp * config.map_weight * parts["mismatch"]
                + ramp * config.location_weight * parts["location"] + 1e-3 * maps.roughness())
