"""How many SAE features does it take to point to a map cell, compared with raw encoder coordinates?

For each sampled quadtree cell, a feature's influence is how much higher it is inside the cell than
elsewhere, in standard deviations. An image's score for the cell is the influence-weighted sum of its k
most influential features. Influence comes from training images and scores from held-out ones. If features
were regions, a handful should be enough. Writes cell_combinations.csv to <sae_dir>.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from region_metrics import RegionMetrics, great_circle_km, to_unit_vectors
from sae import choose_evaluation_rows, load_data, load_sae

NUM_CELLS = 1000
MIN_TRAINING_IMAGES = 100
COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
TOP_IMAGES = 100


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encodings_dir", type=Path, required=True)
    parser.add_argument("--sae_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8192)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    features, metadata, is_held_out = load_data(args.encodings_dir)
    train_rows = np.flatnonzero(~is_held_out)
    evaluation_rows = choose_evaluation_rows(metadata, is_held_out)
    sae = load_sae(args.sae_dir / "sae.pt", device)

    def raw_values(encodings):
        return sae.normalize(encodings)

    def sae_values(encodings):
        strengths, indices = sae.encode(encodings)
        return torch.zeros(len(encodings), len(sae.decoder), device=device).scatter(1, indices, strengths)

    cell_of_image = metadata["quadtree_10_1000"].to_numpy()
    cells, images_per_cell = np.unique(cell_of_image[train_rows], return_counts=True)
    cells = cells[images_per_cell >= MIN_TRAINING_IMAGES]
    cells = rng.choice(cells, min(NUM_CELLS, len(cells)), replace=False)
    # Position of each training image's cell among the sampled ones; all other cells share the last slot.
    slot_of_cell = np.full(cell_of_image.max() + 1, len(cells))
    slot_of_cell[cells] = np.arange(len(cells))
    slots = torch.from_numpy(slot_of_cell[cell_of_image[train_rows]]).to(device)

    evaluation_metadata = metadata.iloc[evaluation_rows].reset_index(drop=True)
    metrics = RegionMetrics(evaluation_metadata, rng)
    in_cell = metadata.iloc[train_rows].loc[lambda table: table["quadtree_10_1000"].isin(cells)]
    centers = in_cell.groupby("quadtree_10_1000")[["latitude", "longitude"]].median().loc[cells]
    distance_to_cell = great_circle_km(metrics.unit_vectors @ to_unit_vectors(centers["latitude"], centers["longitude"]).T)
    results = []

    for name, get_values, width in [("encoder coordinates", raw_values, sae.decoder.shape[1]), ("SAE features", sae_values, len(sae.decoder))]:
        sums = torch.zeros(len(cells) + 1, width, device=device, dtype=torch.float64)
        squares = torch.zeros(width, device=device, dtype=torch.float64)
        active = torch.zeros(width, device=device)
        start_time = last_print = time.time()
        for start in range(0, len(train_rows), args.batch_size):
            batch = torch.from_numpy(features[train_rows[start : start + args.batch_size]]).to(device).float()
            values = get_values(batch)
            sums.index_add_(0, slots[start : start + args.batch_size], values.double())
            squares += values.double().square().sum(dim=0)
            active += (values != 0).sum(dim=0)
            if time.time() - last_print > 30:
                last_print = time.time()
                print(f"{name}: {start:,}/{len(train_rows):,} training images, {last_print - start_time:.0f} s", flush=True)
        mean = sums.sum(dim=0) / len(train_rows)
        deviation = (squares / len(train_rows) - mean.square()).sqrt()
        cell_means = sums[:-1] / torch.bincount(slots, minlength=len(cells) + 1)[:-1, None]
        influence = (cell_means - mean) / deviation
        influence[:, active < MIN_TRAINING_IMAGES] = 0  # too rare to estimate, and the deviation may be 0
        order = influence.abs().argsort(dim=1, descending=True)

        values = torch.cat([get_values(torch.from_numpy(features[evaluation_rows[start : start + args.batch_size]]).to(device).float())
                            for start in range(0, len(evaluation_rows), args.batch_size)])
        standardized = ((values - mean) / deviation).nan_to_num(0, 0, 0).float()
        for count in [count for count in COUNTS if count <= width]:
            kept = torch.zeros_like(influence).scatter(1, order[:, :count], influence.gather(1, order[:, :count]))
            scores = standardized @ kept.float().T
            # Most SAE values are 0, so many images tie. Images are stored in order of location, so ties
            # broken by position would look falsely clustered. Tiny noise breaks them at random.
            scores += 1e-3 * torch.rand_like(scores)
            top_images = scores.topk(TOP_IMAGES, dim=0).indices.cpu().numpy()
            for cell_slot, cell in enumerate(cells):
                members = top_images[:, cell_slot]
                is_member = np.zeros(len(evaluation_rows), dtype=bool)
                is_member[members] = True
                results.append({"values": name, "count": count, "cell": cell,
                                "km_to_cell_best_10": np.median(distance_to_cell[members[:10], cell_slot]),
                                "top_neighbor_share": is_member[metrics.neighbors[members]].mean()})
        print(f"done: {name}", flush=True)

    table = pd.DataFrame(results)
    table.to_csv(args.sae_dir / "cell_combinations.csv", index=False)
    ideal = np.median(np.sort(distance_to_cell, axis=0)[:10])
    text = (f"Combining the most influential values per cell: medians over {len(cells)} cells\n"
            f"(closest possible 10 images: {ideal:.0f} km; neighbor share by chance: {TOP_IMAGES / len(evaluation_rows):.2%})\n"
            + table.groupby(["count", "values"])[["km_to_cell_best_10", "top_neighbor_share"]].median().unstack().round(3).to_string())
    print(text)
    (args.sae_dir / "cell_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
