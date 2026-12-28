"""Train an SAE whose features must also match maps made of a few polygons.

loss = |x - decode(topk(z))|^2 + geo_weight * |z - a * map(location)|^2 + region_weight * |x - decode(a * map(location))|^2

z comes from the encoding alone, and location is only used in the loss, so a trained model needs no location.
geo_weight = region_weight = 0 is exactly the ordinary TopK SAE, so both are trained by the same code.
Both squared errors are sums over their coordinates divided by the encoding size. Decoder directions have length 1,
so the two are in the same units and geo_weight = 1 means an activation error costs as much as the encoding error it causes.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sae"))

from polygon_regions import PolygonRegions, fibonacci_cells, nearest_cell
from sae import TopKSAE
from train_sae import AUXILIARY_WEIGHT, auxiliary_loss

NUM_CELLS = 5000  # about 320 km across


class GateSAE(TopKSAE):
    """Each feature's strength is (probability that the image lies in the feature's map) * (one learned size).

    An ordinary feature can take any positive value. A gate can only say "in" or "out", with a confidence, which is
    what a yes/no map asks for, and it lets the map loss be cross-entropy instead of squared error.
    """

    def __init__(self, input_dim, num_features, k, tied=False):
        """tied: detect a feature by the same direction that it adds to the encoding.

        With a free encoder, a feature can learn to detect any union of places, however unrelated, because these
        encodings are good at telling places apart. Tied, a map's regions must all share the feature's one direction.
        """
        super().__init__(input_dim, num_features, k)
        if tied:
            self.log_gain = nn.Parameter(torch.zeros(num_features))
            del self.encoder
        self.tied = tied
        self.log_size = nn.Parameter(torch.zeros(num_features))
        nn.init.constant_(self.encoder_bias, -3.0)  # start mostly "out", as maps cover a small share of images

    def gate_logits(self, normalized):
        weights = self.decoder * self.log_gain.exp()[:, None] if self.tied else self.encoder
        return normalized @ weights.T + self.encoder_bias

    def activations(self, normalized):
        return torch.sigmoid(self.gate_logits(normalized)) * self.log_size.exp()


def make_sae(input_dim, config):
    if config.gated:
        return GateSAE(input_dim, config.num_features, config.k, config.tied)
    return TopKSAE(input_dim, config.num_features, config.k)


def unexplained_map_share(gate_logits, maps, inside_weight=1.0):
    """Per feature: cross-entropy of the image's gate against the map, divided by the map's own entropy.

    1 means the image says nothing about being inside the map, 0 means it settles it. Without the division, a map
    covering nothing or everything would be the easiest to match, and maps would collapse to that.

    inside_weight < 1 makes "off inside the map" a smaller mistake than "on outside it", since a photo from a desert
    need not show any desert.
    """
    cross_entropy = nn.functional.binary_cross_entropy_with_logits(
        gate_logits, maps, reduction="none", pos_weight=gate_logits.new_tensor(inside_weight)).mean(dim=0)
    share = maps.mean(dim=0).clamp(1e-4, 1 - 1e-4)
    # The best that a gate ignoring the image could do: always answer `constant`. With inside_weight = 1 that is the
    # map's share of images, and the cost below is the map's entropy.
    constant = inside_weight * share / (inside_weight * share + 1 - share)
    entropy = -(inside_weight * share * constant.log() + (1 - share) * (1 - constant).log())
    return cross_entropy / entropy


@dataclass
class Config:
    num_features: int = 1024
    k: int = 32
    geo_weight: float = 0.0
    region_weight: float = 0.0
    num_regions: int = 5
    num_corners: int = 8
    max_radius_km: float = 2500.0
    start_radius_km: float = 800.0
    blur_start_km: float = 400.0
    blur_end_km: float = 75.0
    # "mean": a is the average activation inside the map. "strength": a is the feature's typical strength when
    # it fires, so a map only pays off where the feature fires for more than half the images.
    amplitude: str = "mean"
    # Use GateSAE and unexplained_map_share, averaged over features, as the map loss.
    gated: bool = False
    tied: bool = False  # only for gated
    # Only for gated: how much being off inside the map counts, relative to being on outside it.
    inside_weight: float = 1.0
    # Cost of map size: this times the average share of images inside a map. It takes the place of a sparsity
    # penalty, because an image activates about as many gates as there are maps containing it.
    size_weight: float = 0.0
    # The same for actual area: this times the average share of the globe's surface inside a map. Unlike size_weight,
    # it also charges for oceans and empty land, where there are no images.
    area_weight: float = 0.0
    warmup_share: float = 0.0  # share of training as an ordinary SAE before the maps are introduced
    ramp_share: float = 0.2
    learn_regions: bool = True
    relocate_every: int = 100
    epochs: int = 10
    batch_size: int = 4096
    learning_rate: float = 1e-3
    region_learning_rate: float = 5e-3
    seed: int = 0


class CellActivations:
    """Running mean activation of every feature in every cell, with older batches fading out."""

    def __init__(self, num_cells, num_features, device, keep=0.99):
        self.keep = keep
        self.images = torch.zeros(num_cells, device=device)
        self.sums = torch.zeros(num_cells, num_features, device=device)

    def add(self, cells, activations):
        self.images.mul_(self.keep).index_add_(0, cells, torch.ones(len(cells), device=cells.device))
        self.sums.mul_(self.keep).index_add_(0, cells, activations)

    def mean(self):
        return self.sums / self.images.clamp(min=1e-6)[:, None]


def fit_regions_to_frozen_activations(activation_function, encodings, points, config, steps=1500):
    """Give an already trained SAE the best maps we can, without changing it. The fair comparison for its features."""
    return train(encodings, points, config, frozen_activations=activation_function, max_steps=steps)[1]


def train(encodings, points, config, frozen_activations=None, max_steps=None, log=print):
    """encodings: (images, dims), points: (images, 3) unit vectors, both on the training device. Returns (sae, regions)."""
    torch.manual_seed(config.seed)
    device = encodings.device
    sae = make_sae(encodings.shape[1], config).to(device)
    sample = encodings[torch.randperm(len(encodings), device=device)[:200_000]].float()
    sae.input_mean.copy_(sample.mean(dim=0))
    sae.input_scale.copy_(sample.var(dim=0).mean().sqrt())

    cells = fibonacci_cells(NUM_CELLS, device)
    image_cell = nearest_cell(points, cells)
    # Start polygons at the locations of random images, so none starts in an empty ocean.
    starts = points[torch.randint(len(points), (config.num_features, config.num_regions), device=device)]
    regions = PolygonRegions(config.num_features, config.num_regions, config.num_corners, starts,
                             config.start_radius_km, config.max_radius_km).to(device)
    compiled_regions = torch.compile(regions.forward) if device.type == "cuda" else regions  # 12x faster
    statistics = CellActivations(NUM_CELLS, config.num_features, device)
    amplitude = torch.ones(config.num_features, device=device)

    batches_per_epoch = max(1, len(encodings) // config.batch_size)
    total_steps = max_steps or config.epochs * batches_per_epoch
    use_maps = config.geo_weight > 0 or config.region_weight > 0 or frozen_activations is not None
    groups = [{"params": list(sae.parameters()), "lr": config.learning_rate}]
    if config.learn_regions and use_maps:
        groups.append({"params": list(regions.parameters()), "lr": config.region_learning_rate})
    optimizer = torch.optim.Adam(groups, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (total_steps - step) / (0.2 * total_steps)))
    batches_since_active = torch.zeros(config.num_features, device=device)
    order, start_time = None, time.time()

    for step in range(total_steps):
        batch_index = step % batches_per_epoch
        if batch_index == 0:
            order = torch.randperm(len(encodings), device=device)
        rows = order[batch_index * config.batch_size : (batch_index + 1) * config.batch_size]
        progress = step / total_steps
        loss = torch.zeros((), device=device)

        if frozen_activations is None:
            normalized = sae.normalize(encodings[rows].float())
            activations = sae.activations(normalized)
            strengths, indices = activations.topk(config.k, dim=1)
            residual = normalized - sae.decode(strengths, indices)
            reconstruction_loss = residual.square().mean()
            loss = loss + reconstruction_loss
            batches_since_active += 1
            batches_since_active[indices[strengths > 0]] = 0
            is_dead = batches_since_active > min(batches_per_epoch, 200)
            if is_dead.any():
                loss = loss + AUXILIARY_WEIGHT * auxiliary_loss(sae, activations, residual.detach(), is_dead)
        else:
            with torch.no_grad():
                activations = frozen_activations(encodings[rows].float())

        if use_maps:
            # Blur shrinks geometrically: wide edges first, so gradients reach far, then sharp ones.
            blur_km = config.blur_start_km * (config.blur_end_km / config.blur_start_km) ** min(1, progress / 0.8)
            size = sae.log_size.exp() if config.gated else 1.0
            if config.inside_weight == 1:
                statistics.add(image_cell[rows], (activations / size).detach())
            else:
                # What the map loss saves by having this image inside the map rather than outside:
                # -log(1 - gate) - inside_weight * -log(gate). Averaged over a cell, positive means "include it".
                logits = sae.gate_logits(normalized).detach()
                statistics.add(image_cell[rows], nn.functional.softplus(logits) - config.inside_weight * nn.functional.softplus(-logits))
            if progress >= config.warmup_share:
                ramp = 1.0 if frozen_activations is not None else min(1, (progress - config.warmup_share) / config.ramp_share)
                # Must come before the maps are computed: it edits the polygons in place.
                if config.learn_regions and step % config.relocate_every == 0 and step > 0 and progress < 0.7:
                    if config.inside_weight == 1:
                        moved = regions.relocate(cells, statistics.images, statistics.mean(), amplitude, blur_km)
                    else:
                        # relocate() values an image at a * (2M - a), so a = 1 and M = (saving + 1) / 2 gives the saving.
                        moved = regions.relocate(cells, statistics.images, (statistics.mean() + 1) / 2, torch.ones_like(amplitude), blur_km)
                    for parameter in regions.parameters():  # momentum from the old place is meaningless in the new one
                        for name in ["exp_avg", "exp_avg_sq"]:
                            if parameter in optimizer.state:
                                optimizer.state[parameter][name][moved] = 0
                maps = compiled_regions(points[rows], blur_km)
                with torch.no_grad():
                    # Least-squares strength inside the map, or typical strength when active.
                    gates = activations / size
                    batch_amplitude = ((gates * maps).sum(0) / maps.square().sum(0).clamp(min=1e-3) if config.amplitude == "mean"
                                       else gates.square().sum(0) / gates.sum(0).clamp(min=1e-3))
                    amplitude.lerp_(batch_amplitude, 0.05 if step > 20 else 0.5)
                if config.gated:
                    geo_loss = unexplained_map_share(sae.gate_logits(normalized), maps, config.inside_weight).mean()
                else:
                    geo_loss = (activations - amplitude * maps).square().sum(dim=1).mean() / encodings.shape[1]
                loss = loss + (ramp * config.geo_weight if frozen_activations is None else 1.0) * geo_loss
                loss = loss + ramp * config.size_weight * maps.mean() if frozen_activations is None else loss
                if config.area_weight > 0 and frozen_activations is None:
                    # Normalized Gaussian vectors are uniform over the sphere, so this average estimates the area share.
                    anywhere = nn.functional.normalize(torch.randn(1024, 3, device=device), dim=1)
                    loss = loss + ramp * config.area_weight * compiled_regions(anywhere, blur_km).mean()
                if config.region_weight > 0:
                    from_maps = ((size if config.gated else amplitude) * maps) @ sae.decoder
                    loss = loss + ramp * config.region_weight * (normalized - from_maps).square().mean()
                if config.learn_regions:
                    loss = loss + 1e-3 * regions.roughness()

        optimizer.zero_grad()
        if loss.requires_grad:
            loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            sae.decoder.div_(sae.decoder.norm(dim=1, keepdim=True))

        if (step + 1) % max(1, total_steps // 5) == 0:
            elapsed = time.time() - start_time
            parts = [f"    step {step + 1}/{total_steps}"]
            if frozen_activations is None:
                parts.append(f"unexplained {reconstruction_loss.item():.3f}, dead {int(is_dead.sum())}, L0 before topk {(activations > 0).float().sum(1).mean().item():.0f}")
            if use_maps and progress >= config.warmup_share:
                parts.append(f"geo loss {geo_loss.item():.4f}")
            log(", ".join(parts) + f", {elapsed:.0f} s, {elapsed / (step + 1) * (total_steps - step - 1):.0f} s left", flush=True)
    regions.amplitude = amplitude
    return sae, regions if use_maps else None
