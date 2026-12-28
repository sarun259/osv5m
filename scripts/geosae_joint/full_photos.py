"""JPEGs to hidden states for the full run: decode on CPU workers, then CLIP's frozen blocks 0-21 on the GPU.

Pixels go through the same resize and crop as the saved encodings. The frozen blocks run in float16; with the last two blocks untouched
this gives the saved encodings back (cosine above 0.9999 on every one of 1,024 photos).
"""

import io
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPVisionModel

from tokens import CLIP_NAME, FIRST_CACHED_BLOCK

MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]  # from the published model's config
PART = 256  # photos per worker task and per pass through the frozen blocks

crop = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True), transforms.CenterCrop(224), transforms.PILToTensor()])


class PhotoParts(Dataset):
    """Item i: photos i * PART ... of `rows`, as uint8 pixels. shard_folder: the train tars, on a local disk since reads are random."""

    def __init__(self, rows, photo_index, shard_folder):
        self.rows, self.index, self.folder = rows, photo_index, Path(shard_folder)
        self.files = {}

    def __len__(self):
        return -(-len(self.rows) // PART)

    def file(self, shard):
        if shard not in self.files:
            self.files[shard] = os.open(self.folder / (self.index["shards"][shard] + self.index.get("suffix", ".tar")), os.O_RDONLY)
            os.posix_fadvise(self.files[shard], 0, 0, os.POSIX_FADV_RANDOM)
        return self.files[shard]

    def __getitem__(self, number):
        rows, pixels = self.rows[number * PART : (number + 1) * PART], []
        for row in rows.tolist():
            size = int(self.index["size"][row])
            data = os.pread(self.file(int(self.index["shard"][row])), size, int(self.index["offset"][row]))
            assert len(data) == size, "short read"
            pixels.append(crop(Image.open(io.BytesIO(data)).convert("RGB")))
        return rows, torch.stack(pixels)


def photo_parts(rows, photo_index, shard_folder, workers, first_part=0):
    """Iterator of (rows, uint8 pixels), PART photos at a time, always in the order of `rows`."""
    dataset = PhotoParts(rows, photo_index, shard_folder)
    return iter(DataLoader(dataset, batch_size=None, sampler=range(first_part, len(dataset)), num_workers=workers, prefetch_factor=4, pin_memory=True))


class FrozenBlocks(torch.nn.Module):
    """uint8 pixels -> what enters block 22, as float16 (photos, 257, 1024)."""

    def __init__(self):
        super().__init__()
        self.clip = CLIPVisionModel.from_pretrained(CLIP_NAME, dtype=torch.float16).eval().requires_grad_(False)
        self.clip.vision_model.encoder.layers = self.clip.vision_model.encoder.layers[:FIRST_CACHED_BLOCK]
        for name, values in {"mean": MEAN, "std": STD}.items():
            self.register_buffer(name, torch.tensor(values).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, pixels):
        images = (pixels.to(self.mean.device, non_blocking=True).float() / 255 - self.mean) / self.std
        return torch.cat([self.clip(pixel_values=part.half()).last_hidden_state for part in images.split(PART)])


def hidden_batches(parts, frozen, batch_size):
    """Groups parts into training batches of (rows on the GPU, hidden states)."""
    assert batch_size % PART == 0
    while True:
        group = [part for _, part in zip(range(batch_size // PART), parts)]
        if not group:
            return
        yield torch.cat([rows for rows, _ in group]).to("cuda"), torch.cat([frozen(pixels) for _, pixels in group])
