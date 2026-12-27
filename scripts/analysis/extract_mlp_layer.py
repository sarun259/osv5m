"""Save the last hidden layer of the published head's MLP, for the images in outputs/encoding_cuts.

The MLP has two separate branches: classif chooses a map cell, and reg refines the position inside it.
Each gets a folder (outputs/mlp_classif_cuts, outputs/mlp_reg_cuts) laid out like encoding_cuts, so the
other scripts here run on it with --data_dir.
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "encoding"))

from encode_train import load_published_model

SHARED_FILES = ["metadata.parquet", "countries.geojson", "images"]


@torch.inference_mode()
def main():
    os.chdir(REPO_ROOT)  # the model config uses paths relative to the repo root
    source_dir = REPO_ROOT / "outputs" / "encoding_cuts"
    encodings = torch.from_numpy(np.load(source_dir / "features.npy"))
    mlp = load_published_model(torch.device("cpu")).mid

    for name, branch in [("classif", mlp.classif), ("reg", mlp.reg)]:
        # Each branch ends in ..., Linear(1024, 512), GroupNorm, GELU, Linear(512, outputs).
        before_activation = branch[:-2](encodings)
        hidden = branch[-2](before_activation)
        assert torch.allclose(branch[-1](hidden), branch(encodings), atol=1e-4)

        # GELU decreases below about -0.75, so a cut on its output could group very negative inputs
        # with positive ones. Measure how often the median cut differs from one made on its input.
        cut_after = hidden > hidden.median(dim=0).values
        cut_before = before_activation > before_activation.median(dim=0).values
        agreement = (cut_after == cut_before).float().mean(dim=0)
        print(f"{name}: {(before_activation > 0).float().mean():.0%} of values are active (positive); median cuts "
              f"before and after GELU agree on {agreement.median():.0%} of images (median over coordinates)")

        output_dir = REPO_ROOT / "outputs" / f"mlp_{name}_cuts"
        output_dir.mkdir(exist_ok=True)
        np.save(output_dir / "features.npy", hidden.numpy())
        np.save(output_dir / "features_before_gelu.npy", before_activation.numpy())
        for file_name in SHARED_FILES:
            if not (output_dir / file_name).exists():
                (output_dir / file_name).symlink_to(source_dir / file_name)


if __name__ == "__main__":
    main()
