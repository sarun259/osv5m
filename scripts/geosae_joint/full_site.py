"""Build one offline HTML page to look through the full run: our model, the softmax and the published model on scored test photos.

    sbatch -p mit_preemptable --requeue --gpus=l40s:1 -c 8 --mem=56G -t 45 -o <log> --wrap \\
        "module load miniforge/25.11.0-0; source ~/envs/osv5m/bin/activate; HF_HUB_OFFLINE=1 python full_site.py"
    python full_site.py --page-only    puts the saved data into a changed template, without any computing

The page holds street photos, so it is only written to scratch: never into the repo, never uploaded. full_site_score.py says how the sample
was drawn; nothing is filtered or replaced. Based on build_site.py.
"""

import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = Path("/home/sarun/orcd/scratch/osv5m-geosae/joint/figures_with_photos/full_run_site/index.html")
DATA = SITE.with_name("data.json")
FOR, AGAINST, FOR_TRUTH = 6, 3, 3  # features listed per photo
RANDOM_MAPS, HANDFUL, MAP_SEED = 60, 6, 1
MODELS = ["ours T=2", "ours T=1", "ours argmax", "softmax T=2", "softmax T=1", "softmax argmax", "published"]


def write_page():
    template = (Path(__file__).parent / "full_site_template.html").read_text()
    assert template.count("__DATA__") == 1
    SITE.write_text(template.replace("__DATA__", DATA.read_text()))
    print(f"saved {SITE}, {SITE.stat().st_size / 1e6:.1f} MB", flush=True)


def read_test_photos(positions, index, width, quality):
    """{position: base64 JPEG, or None if it can't be read}. One bounded read per photo, by its offset in the test zips."""
    from PIL import Image
    from build_site import encode
    from full_evaluate import TEST_ZIPS

    def read(i):
        with open(TEST_ZIPS / f"{index['shards'][index['shard'][i]]}.zip", "rb") as file:
            content = os.pread(file.fileno(), int(index["size"][i]), int(index["offset"][i]))
        try:  # a broken photo must be shown as broken, not replaced
            image = Image.open(io.BytesIO(content)).convert("RGB")
        except OSError:
            return None
        image.thumbnail((width, 2 * width), Image.LANCZOS)
        return encode(image, "JPEG", quality=quality, optimize=True)

    with ThreadPoolExecutor(4) as pool:
        photos = dict(zip(positions, pool.map(read, positions)))
    print(f"read {len(photos):,} photos, {sum(p is None for p in photos.values())} unreadable", flush=True)
    return photos


def group_statistics(sample_ids):
    """Per group and model: the sample's numbers beside those of the whole scored half, from the guesses the evaluation saved."""
    import numpy as np
    import pandas as pd
    from full_data import FULL_RUN
    from full_report import score_guesses, summary
    from full_site_score import saved_guess

    full, recorded = {"all": {}, "new": {}}, pd.read_csv(FULL_RUN / "test/test_results.csv")
    report_names = {"ours": "ours, ", "softmax": "softmax baseline, ", "published": "published model"}
    for name in MODELS:
        file, variant = saved_guess(name)
        table = pd.read_parquet(FULL_RUN / f"test/{file}.parquet")
        scores = score_guesses(table, variant)
        for group, inside in {"all": np.ones(len(table), bool), "new": ~table["known_contributor"].to_numpy()}.items():
            chosen, everyone = scores[table["id"].isin(sample_ids[group]).to_numpy()], scores[inside]
            assert len(chosen) == len(sample_ids[group])
            row = recorded[(recorded["model"] == report_names[name.split(" ")[0]] + (variant if variant != "own" else "")) & (recorded["photos by"] == {"all": "all", "new": "contributor not in training"}[group])]
            assert len(row) == 1 and abs(row["GeoScore"].item() - everyone["GeoScore"].mean()) < 1e-6
            # Where 95% of the mean GeoScores of random samples of this size fall: how far off a fair sample could be.
            means = np.random.default_rng(1).choice(everyone["GeoScore"].to_numpy(), (4000, len(chosen))).mean(1)
            full[group][name] = {"sample": numbers(summary(chosen)), "full": numbers(summary(everyone)), "range": np.percentile(means, [2.5, 97.5]).tolist()}
            print(f"{group} {name}: sample {chosen['GeoScore'].mean():.0f}, full {everyone['GeoScore'].mean():.0f}, 95% of fair samples {means.min():.0f}..{np.percentile(means, [2.5, 97.5]).round()}", flush=True)
    results = [{"model": r["model"], "by": r["photos by"], **numbers(r.drop(["model", "photos by"]))} for _, r in recorded.iterrows()]
    return full, results, pd.read_csv(FULL_RUN / "test/test_differences.csv").values.tolist()


def numbers(row):
    return {name: float(f"{value:.5g}") if name != "photos" else int(value) for name, value in dict(row).items()}


def main():
    import numpy as np
    import torch
    from full_site_score import score_photos
    from full_site_maps import PlaceNames, describe_maps, describe_photos

    scored = score_photos()
    ids = scored["labels"]["id"].to_numpy()
    groups, results, differences = group_statistics({group: ids[positions] for group, positions in scored["sample"].items()})
    names, random = PlaceNames(scored["data"]), np.random.default_rng(MAP_SEED)
    photos, used = describe_photos(scored, names, (FOR, AGAINST, FOR_TRUTH))
    model = scored["ours"].scorer.model
    broad, features = len(model.maps.center), len(model.sae.decoder)
    random_maps = set(random.choice(broad, RANDOM_MAPS, replace=False).tolist()) | set((broad + random.choice(features - broad, RANDOM_MAPS, replace=False)).tolist())
    maps, wanted = describe_maps(scored, names, used, random_maps, random, HANDFUL)

    sample_rows = np.concatenate(list(scored["sample"].values())).tolist()
    sample_images = read_test_photos(sample_rows, scored["index"], 480, 60)
    for row, photo in zip(sample_rows, photos):
        photo["jpg"] = sample_images[row]
    small_images = read_test_photos(sorted(wanted), scored["index"], 150, 45)
    labels = scored["labels"]
    extras = {r: {"jpg": jpg, "where": names.of_label(labels.iloc[r]), "new": not bool(scored["known"][r])} for r, jpg in small_images.items()}
    page = {"groups": groups, "results": results, "differences": differences, "features": features, "broad": broad, "levels": list(model.small.levels), "gatePhotos": len(scored["gate_rows"]),
            "gatePhotosNew": int((~scored["known"][scored["gate_rows"]]).sum()), "randomMaps": RANDOM_MAPS, "photos": photos, "maps": maps, "extras": extras, "land": names.shapes, "north": names.north, "south": names.south, "places": names.places()}
    SITE.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(page, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"))  # so that no text can end the script tag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page-only", action="store_true")
    if not parser.parse_args().page_only:
        import torch
        assert torch.get_float32_matmul_precision() == "highest"
        main()
    write_page()
