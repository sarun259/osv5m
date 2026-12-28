"""Why do maps with two polygons often show one component? python two_check.py r2_s10 r2_cap1_s10 ...   Also measures the full run's maps, by geometry alone."""

import sys

import pandas as pd
import torch

from common import Data  # first: makes the older folders importable
from full_data import FULL_RUN
from joint import load_geo_model
from metrics import hard_map
from polygon_regions import EARTH_RADIUS_KM
from two_earth import Earth
from two_measure import Bench
from two_model import load_two
from two_table import FOLDER

with torch.no_grad():
    rows = []
    for name in sys.argv[1:]:
        maps = load_two(FOLDER / f"runs/{name}.pt")[0].maps
        center, radius = torch.nn.functional.normalize(maps.center, dim=-1), maps.corner_km().mean(-1)
        level, count = torch.sigmoid(maps.level_logit), pd.read_parquet(FOLDER / f"runs/{name}-maps.parquet")["components"].to_numpy()
        apart = EARTH_RADIUS_KM * (center[:, 0] * center[:, 1]).sum(-1).clamp(-1, 1).arccos()
        off, faint = (radius < 50).any(1), level.amin(1) < 0.5 * level.amax(1)
        one = torch.from_numpy(count < 2).cuda()
        reason = {"a polygon is off": one & off, "one is too faint to be drawn": one & ~off & faint, "touching": one & ~off & ~faint & (apart < radius.sum(1) * 1.3)}
        reason["other"] = one & ~sum(reason.values()).bool()
        rows.append({"model": name, "two or more": (~one).float().mean().item()} | {k: v.float().mean().item() for k, v in reason.items()}
                    | {"median km apart": apart[~off].median().item(), "level, median": level.median().item(), "falloff km, median": maps.log_falloff.exp().median().item()})
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    # The full run's 512 broad maps. Only shapes: its gates need CLIP to be run on photos.
    saved = torch.load(FULL_RUN / "maps/last.pt", map_location="cpu", weights_only=True)["model"]
    data = Data()
    earth, maps = Earth(data), load_geo_model(saved, "cuda", [384, 1536]).maps
    values = torch.cat([maps(b, 75.0) for b in earth.cells.split(4096)])
    drawn = hard_map(values)
    bench = Bench.__new__(Bench)  # only its geometry is needed
    bench.earth = earth
    table, components = bench.geometry(drawn, values, earth.pieces(drawn))
    table.to_parquet(FOLDER / "full_run-maps.parquet"), components.to_parquet(FOLDER / "full_run-components.parquet")
    print(f"full run: components, median {table['components'].median()}, map {table['million km2'].median():.1f} and component {components['million km2'].median():.1f} million km2, "
          f"blobs {components['blob'].mean():.0%}, maps with a blob {components.groupby('map')['blob'].any().mean():.0%}, US-and-Europe {((table['US share'] > .25) & (table['Europe share'] > .25)).mean():.0%}, "
          f"mostly dense {(table['dense share'] > .5).mean():.0%}, photo density {(table['photo share'] / table['land share']).median():.2f}, hidden {table['hidden'].median():.0%}")
