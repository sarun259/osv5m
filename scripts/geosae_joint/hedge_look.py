"""Contact sheet of a RANDOM sample of the least informative photos (street photos: written to scratch only), and the size of the tail.

    JOB=<id> CPUS=4 bash run.sh hedge_look hedge_look.py
"""

import io
import base64

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch

from build_site import read_photos  # after common, which it imports first
from common import OUTPUT, Data
from hedge import RUNS, photo_groups
from hedge_anywhere import EvidenceWithGates, Searcher, information


def main():
    photos = pd.read_parquet(OUTPUT / "hedge_anywhere_photos.parquet").query("model == 'maps' and group == 'new'")
    wide = photos.pivot(index=["seed", "photo", "person"], columns="rule", values="km").reset_index()
    claimed = []
    for seed in [20, 21, 22]:
        data = Data(people_seed=seed)
        evidence, rows = EvidenceWithGates(RUNS["maps"].format(seed=seed), data), torch.from_numpy((photo_groups(data, seed, exclude_seed=10) == "new").nonzero()[0]).cuda()
        claimed.append(pd.DataFrame({"seed": seed, "photo": rows.cpu().numpy(), **information(evidence, rows, Searcher(data.places))}))
    wide = wide.merge(pd.concat(claimed), on=["seed", "photo"])
    wide.to_parquet(OUTPUT / "hedge_anywhere_information.parquet")
    points = lambda km: 5000 * np.exp(-km / 1492.7)
    order = wide["expected GeoScore"].rank(pct=True)
    print("GeoScore and mean km by how little the model claims to know (share of all new people's photos)")
    for low, high in [(0, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.05), (0.05, 0.1), (0.1, 0.2)]:
        part = wide[(order > low) & (order <= high)]
        print(f"  {low:.1%}-{high:.1%} ({len(part)} photos, {part['person'].nunique()} people, claimed {part['expected GeoScore'].mean():.0f}): " + "; ".join(f"{rule} {points(part[rule]).mean():.0f} / {part[rule].mean():.0f} km" for rule in ["argmax", "T=2 cell", "median anywhere", "plain mean, T=2", "best constant for GeoScore"]))
    quality = pd.read_parquet(OUTPUT / "hedge_quality.parquet")
    known = wide[wide["photo"].isin(quality.index)].merge(quality, left_on="photo", right_index=True)
    print(f"image quality known for {len(known):,}: Spearman with what the model claims", {name: round(known[name].corr(known["expected GeoScore"], method="spearman"), 3) for name in quality})
    print("   and with the real GeoScore of T=2", {name: round(known[name].corr(points(known["T=2 cell"]), method="spearman"), 3) for name in quality})

    chosen = wide[order <= 0.03].sample(30, random_state=0).reset_index(drop=True)
    metadata = data.held_metadata.iloc[chosen["photo"]].reset_index(drop=True)
    pictures = read_photos([str(i) for i in metadata["id"]], 300, 80)
    sheet = Image.new("RGB", (6 * 310, 5 * 260), "white")
    for i, (row, info) in enumerate(zip(chosen.to_dict("records"), metadata.to_dict("records"))):
        x, y = i % 6 * 310, i // 6 * 260
        picture = Image.open(io.BytesIO(base64.b64decode(pictures[str(info["id"])]))).convert("RGB")
        picture.thumbnail((300, 215))
        sheet.paste(picture, (x, y + 38))
        ImageDraw.Draw(sheet).text((x + 2, y + 2), f"{i} {info['unique_country']} {str(info['unique_region'])[:22]} claimed {row['expected GeoScore']:.0f}\ncell {row['T=2 cell']:.0f} km, median {row['median anywhere']:.0f} km", fill="black", font_size=13)
    sheet.save(OUTPUT / "figures_with_photos/hedge_least_informed.png")


if __name__ == "__main__":
    main()
