"""Cheap fine-tuning of CLIP's last two blocks from cached hidden states (built by build_tokens.py on each node's /tmp).

    blocks = LastBlocks(num_trained=1).cuda()
    for rows, hidden in TokenBatches(torch.arange(NUM_TRAIN), batch_size=2048, shuffle=True, seed=0, epochs=3):
        encodings = blocks(hidden)     # float32 (batch, 1024); with untouched weights, equals the saved encodings
Rows 0..392,111 are Data().train; row 392,112 + i is Data().held[i].
Row 433,098 + i is photo i of extra_photos.pt (more train photos, from select_extra.py).
"""

import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint
from transformers import CLIPVisionConfig
from transformers.models.clip.modeling_clip import CLIPEncoderLayer

CACHE = Path("/tmp/sarun_osv5m_joint")
CLIP_NAME = "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"
NUM_TRAIN, NUM_HELD = 392_112, 40_986
FIRST_CACHED_BLOCK = 22  # the cache holds what enters this block
TOKENS, WIDTH = 257, 1024
# Each photo takes 129 disk pages of 4096 bytes: 257 x 1024 float16 values plus 2048 bytes of padding. Aligned rows allow
# O_DIRECT, which skips the page cache; otherwise the cache would fill the job's memory limit.
ROW_BYTES = 129 * 4096


class LastBlocks(nn.Module):
    """Blocks 22 and 23. The saved encoding is block 23's raw CLS output: no post_layernorm.

    save_memory only matters for num_trained=2: block 22 then runs on 256 photos at a time and is recomputed during backward,
    which gives the same gradients with much less memory, but slower.
    """

    def __init__(self, num_trained, save_memory=False):
        super().__init__()
        assert num_trained in (0, 1, 2)
        self.num_trained, self.save_memory = num_trained, save_memory
        weights = torch.load(hf_hub_download("osv5m/baseline", "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
        config = CLIPVisionConfig.from_pretrained(CLIP_NAME)
        self.blocks = nn.ModuleList()
        for number in (22, 23):
            block, prefix = CLIPEncoderLayer(config), f"backbone.clip.vision_model.encoder.layers.{number}."
            block.load_state_dict({name.removeprefix(prefix): value for name, value in weights.items() if name.startswith(prefix)})
            self.blocks.append(block.float())
        for block in self.blocks[: 2 - num_trained]:
            block.requires_grad_(False)

    def forward(self, hidden):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for number, block in enumerate(self.blocks):
                trained = number >= 2 - self.num_trained
                with torch.set_grad_enabled(trained and torch.is_grad_enabled()):
                    # Only CLS is wanted at the end, so the last block computes only CLS (it still attends to all tokens).
                    if number == 0 and trained and self.save_memory and torch.is_grad_enabled():
                        hidden = torch.cat([checkpoint(run_block, block, part, TOKENS, use_reentrant=False) for part in hidden.split(256)])
                    else:
                        hidden = run_block(block, hidden, 1 if number == 1 else TOKENS)
        return hidden[:, 0].float()


def run_block(block, hidden, num_outputs):
    """CLIPEncoderLayer's computation, for the first num_outputs tokens."""
    attention = block.self_attn

    def heads(projected):
        return projected.unflatten(-1, (attention.num_heads, -1)).transpose(1, 2)

    normalized = block.layer_norm1(hidden)
    attended = scaled_dot_product_attention(heads(attention.q_proj(normalized[:, :num_outputs])),
                                            heads(attention.k_proj(normalized)), heads(attention.v_proj(normalized)))
    outputs = hidden[:, :num_outputs].float() + attention.out_proj(attended.transpose(1, 2).flatten(2))
    return outputs + block.mlp(block.layer_norm2(outputs))


class TokenBatches:
    """Iterate over (row numbers, hidden states as float16 (batch, 257, 1024)), both on the GPU. The last batch may be smaller.

    Rows are read in truly random order. `prefetch` batches are kept ready in pinned memory (1.1 GB each at batch size 2048).
    """

    def __init__(self, rows, batch_size, shuffle=True, seed=0, epochs=1, prefetch=3, readers=16, cache=CACHE):
        self.rows, self.batch_size, self.shuffle, self.seed, self.epochs = torch.as_tensor(rows).cpu(), batch_size, shuffle, seed, epochs
        self.prefetch, self.readers, self.cache = prefetch, readers, Path(cache)
        assert (self.cache / "complete.json").exists(), f"no finished cache in {self.cache} on this node"
        written = json.loads((self.cache / "complete.json").read_text())["rows"]
        assert self.rows.min() >= 0 and self.rows.max() < written

    def __len__(self):
        return self.epochs * -(-len(self.rows) // self.batch_size)

    def batches_of_rows(self):
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            order = torch.randperm(len(self.rows), generator=generator) if self.shuffle else torch.arange(len(self.rows))
            yield from self.rows[order].split(self.batch_size)

    def __iter__(self):
        file = os.open(self.cache / "hidden.bin", os.O_RDONLY | os.O_DIRECT)
        with ThreadPoolExecutor(self.readers) as readers, ThreadPoolExecutor(self.prefetch) as fillers:

            def fill(rows, buffer, copied_to_gpu):
                if copied_to_gpu is not None:
                    copied_to_gpu.synchronize()  # the buffer's previous batch must have left before it is overwritten
                memory = memoryview(buffer.numpy())

                def read(position_and_row):
                    position, row = position_and_row
                    target = memory[position * ROW_BYTES:(position + 1) * ROW_BYTES]
                    assert os.preadv(file, [target], row * ROW_BYTES) == ROW_BYTES

                list(readers.map(read, enumerate(rows.tolist())))
                return rows, buffer

            upcoming, pending = self.batches_of_rows(), deque()
            for _ in range(self.prefetch):
                if (rows := next(upcoming, None)) is not None:
                    pending.append(fillers.submit(fill, rows, aligned_buffer(self.batch_size), None))
            while pending:
                rows, buffer = pending.popleft().result()
                padded = buffer[: len(rows) * ROW_BYTES].to("cuda", non_blocking=True).view(torch.float16).view(len(rows), -1)
                copied_to_gpu = torch.cuda.Event()
                copied_to_gpu.record()
                if (next_rows := next(upcoming, None)) is not None:
                    pending.append(fillers.submit(fill, next_rows, buffer, copied_to_gpu))
                yield rows.to("cuda"), padded[:, : TOKENS * WIDTH].view(len(rows), TOKENS, WIDTH)
        os.close(file)


def aligned_buffer(photos):
    """Pinned bytes for this many photos, at an address O_DIRECT accepts."""
    buffer = torch.empty(photos * ROW_BYTES, dtype=torch.uint8, pin_memory=True)
    assert buffer.data_ptr() % 4096 == 0
    return buffer
