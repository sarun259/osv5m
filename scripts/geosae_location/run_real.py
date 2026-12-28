"""Score map families on the real encodings with the same metric as the made-up benchmark, using climates as concepts.

Same variant options as run_synthetic.py. "load" scores a model already trained by scripts/geosae/real.py instead.
Trained models are saved in <output>-models/.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

from trainer import MapConfig, train

from concepts import CLIMATES
from continents import continent_eraser, points_to_continent
from geo_sae import NUM_CELLS, Config
from geo_sae import train as train_ordinary
from metrics import hard_map, keep_largest_pieces, linear_scores, map_values, score_model, two_level_maps
from polygon_regions import fibonacci_cells, nearest_cell
from real import EVALUATION_PER_CELL, balanced_rows, load, load_split
from scoring import codes_in_batches, train_linear_probe, variance_explained

# Leaves out climates that are too rare to score on two continents.
SCORED = ["desert", "steppe", "rainforest", "savanna", "mediterranean", "oceanic", "humid subtropical", "humid continental", "subarctic"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = Path(f"{args.output}-models")
    models.mkdir(parents=True, exist_ok=True)
    cells = fibonacci_cells(NUM_CELLS, device)
    raw, points, labels, names, _ = load_split(args.data_dir, "train", device)
    raw_test, test_points, test_labels, _, _ = load_split(args.data_dir, "evaluation", device)
    keep = balanced_rows(test_points, EVALUATION_PER_CELL)
    columns = [names.index(name) for name in SCORED]
    raw_test, test_points, labels, test_labels = raw_test[keep], test_points[keep], labels[:, columns], test_labels[keep][:, columns]
    select = torch.rand(len(keep), generator=torch.Generator(device).manual_seed(0), device=device) < 0.5
    continent = points_to_continent(test_points)
    eraser = continent_eraser(raw, points_to_continent(points))
    erase = lambda table: torch.cat([eraser(batch).half() for batch in table.split(65536)])
    erased, erased_test = erase(raw), erase(raw_test)

    variants = json.loads(args.variants.read_text())
    rows, concept_rows = [], []
    for seed, name in [(seed, name) for seed in args.seeds for name in variants][args.part :: args.parts]:
        options = dict(variants[name])
        encodings, test = (erased, erased_test) if options.pop("erase", False) else (raw, raw_test)
        control = options.pop("control", None)
        most_pieces = options.pop("pieces", None)
        train_points = points[torch.randperm(len(points), device=device)] if control == "shuffled" else points
        extra, values = {}, None
        if name.startswith("probe"):
            codes = torch.cat([batch for batch in [train_linear_probe(encodings, labels)(test)]])
            inside = codes > 0
        else:
            if "load" in options:
                sae, maps, _ = load(Path(options["load"]).expanduser(), device)
            elif "sae" in name:
                sae, maps = train_ordinary(encodings, train_points, Config(seed=seed, **options))
            else:
                sae, maps = train(encodings, train_points, MapConfig(seed=seed, **options))
                torch.save({"sae": sae.state_dict(), "maps": maps.state_dict(), "options": variants[name], "seed": seed},
                           models / f"{name.replace(' ', '_')}_seed{seed}.pt")
            codes = linear_scores(sae, test)
            if "sae" in name:
                table = two_level_maps(codes_in_batches(sae, encodings, False), points, cells)
                table = keep_largest_pieces(table, points, cells, most_pieces) if most_pieces else table
                inside = table[nearest_cell(test_points, cells)]
            else:
                values = map_values(maps, test_points)
                inside = hard_map(values)
                if most_pieces:
                    # Judge the map cell by cell, then drop its smallest pieces.
                    table = keep_largest_pieces(hard_map(map_values(maps, cells)), points, cells, most_pieces)
                    inside = table[nearest_cell(test_points, cells)]
            extra = {"var_expl": variance_explained(sae, test)}
        result, each = score_model(codes, inside, test_labels, continent, select, test_points, cells, values)
        rows.append({"variant": name, "seed": seed, **result, **extra})
        concept_rows.append({"variant": name, "seed": seed, **dict(zip(SCORED, each.tolist()))})
        pd.DataFrame(rows).to_csv(f"{args.output}-part{args.part}.csv", index=False)
        pd.DataFrame(concept_rows).to_csv(f"{args.output}-concepts{args.part}.csv", index=False)
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
