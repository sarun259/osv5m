"""Tables for the full run from saved guesses. Used by full_evaluate.py report."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import reverse_geocoder

AREAS = {"country": "unique_country", "region": "unique_region", "area": "unique_sub-region", "city": "unique_city"}
PAPER = {"GeoScore": 3361, "mean km": 1814, "country": 0.680, "region": 0.394, "area": 0.103, "city": 0.059}
MODEL_NAMES = {"maps": "ours", "softmax": "softmax baseline", "published": "published model"}
BOOTSTRAPS = 2000


def kilometers(first, second):
    """Haversine distance between rows of (latitude, longitude) in degrees."""
    first, second = np.radians(first), np.radians(second)
    a = np.sin((first[:, 0] - second[:, 0]) / 2) ** 2 + np.cos(first[:, 0]) * np.cos(second[:, 0]) * np.sin((first[:, 1] - second[:, 1]) / 2) ** 2
    return 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(np.clip(1 - a, 0, None)))


def area_names(degrees):
    """The paper's place names for each guess: metrics/utils.py looks up the nearest city and joins its parts with underscores."""
    unique, inverse = np.unique(degrees, axis=0, return_inverse=True)
    found = reverse_geocoder.search([tuple(row) for row in unique], mode=1)
    parts = {"country": ["cc"], "region": ["admin1", "cc"], "area": ["admin2", "admin1", "cc"], "city": ["name", "admin2", "admin1", "cc"]}
    return {area: np.array(["_".join(place[p] for p in names) for place in found])[inverse.ravel()] for area, names in parts.items()}


def score_guesses(table, variant):
    """One row per photo."""
    guess = table[[f"{variant} latitude", f"{variant} longitude"]].to_numpy()
    result = pd.DataFrame({"km": kilometers(guess, table[["latitude", "longitude"]].to_numpy())})
    result["GeoScore"] = 5000 * np.exp(-result["km"] / 1492.7)
    for area, names in area_names(guess).items():
        # As in the repo: a photo without a label for an area counts as wrong. A missing admin2 is "" in a guess but "NaN" inside a
        # city label, so the repo can't match those cities. "city, NaN fixed" can.
        truth = table[AREAS[area]].to_numpy().astype(str)
        result[area] = (names == truth) & (truth != "")
        if area == "city":
            result["city, NaN fixed"] = np.array([n.replace("_NaN_", "__") for n in truth]) == names
    return result


def summary(photos):
    km = photos["km"]
    row = {"photos": len(photos), "GeoScore": photos["GeoScore"].mean(), "mean km": km.mean(), "median km": km.median()}
    row |= {area: photos[area].mean() for area in [*AREAS, "city, NaN fixed"]}
    return row | {f"<{limit} km": (km < limit).mean() for limit in [100, 250, 750, 2500]}


def contributor_interval(difference, contributor):
    """Mean difference and its 95% interval when whole contributors are resampled."""
    codes = pd.factorize(contributor)[0]
    total, count = np.bincount(codes, weights=difference), np.bincount(codes)
    random, means = np.random.default_rng(0), []
    for _ in range(BOOTSTRAPS):
        times = np.bincount(random.integers(len(count), size=len(count)), minlength=len(count))
        means.append((times @ total) / (times @ count))
    return difference.mean(), *np.quantile(means, [0.025, 0.975])


def markdown(table):
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)])


def readable(results):
    shares = [c for c in results.columns if c in AREAS or c.startswith("<") or c == "city, NaN fixed"]
    table = results.copy()
    table[shares] = table[shares].map(lambda v: f"{100 * v:.1f}%")
    return table.assign(**{c: table[c].map(lambda v: f"{v:,.0f}") for c in ["photos", "GeoScore", "mean km", "median km"]})


def write_report(folder, photos_name):
    tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in MODEL_NAMES if (folder / f"{name}.parquet").exists()}
    notes = {name: (folder / f"{name}.note.txt").read_text().strip() for name in tables}
    first = next(iter(tables.values()))
    assert all((table["id"] == first["id"]).all() for table in tables.values())
    known, contributor = first["known_contributor"].to_numpy(), first["creator_id"].where(first["creator_id"] != 0, -first.index - 1)
    scored, rows = {}, []
    for name, table in tables.items():
        for variant in ["own"] if name == "published" else ["T=2", "T=1", "argmax"]:
            label = MODEL_NAMES[name] + ("" if name == "published" else f", {variant}")
            scored[label] = score_guesses(table, variant)
            for group, chosen in [("all", known | True), ("contributor also in training", known), ("contributor not in training", ~known)]:
                if chosen.any():
                    rows.append({"model": label, "photos by": group} | summary(scored[label][chosen]))
    results = pd.DataFrame(rows)
    results.to_csv(folder / f"{photos_name}_results.csv", index=False)

    differences = []
    for one, other in [("ours, T=2", "published model"), ("ours, T=1", "published model"), ("ours, argmax", "published model"), ("softmax baseline, T=2", "published model"),
                       ("ours, T=2", "softmax baseline, T=2"), ("ours, T=2", "ours, argmax")]:
        if one in scored and other in scored:
            gain = (scored[one]["GeoScore"] - scored[other]["GeoScore"]).to_numpy()
            for group, chosen in [("all", known | True), ("also in training", known), ("not in training", ~known)]:
                if chosen.any():
                    mean, low, high = contributor_interval(gain[chosen], contributor[chosen])
                    differences.append({"GeoScore difference": f"{one} minus {other}", "contributors": group, "photos": f"{chosen.sum():,}", "people": f"{contributor[chosen].nunique():,}", "gain": f"{mean:+.0f}", "95% interval": f"[{low:.0f}, {high:.0f}]"})
    differences = pd.DataFrame(differences)
    differences.to_csv(folder / f"{photos_name}_differences.csv", index=False)

    main = results[results["photos by"] == "all"].drop(columns="photos by")
    lines = [f"# Full run: results on {'half of the official OSV-5M test split' if photos_name == 'test' else 'the monitoring photos (a test of the script, not a result)'}", "",
             "Written by full_evaluate.py without anyone looking. The plan was fixed beforehand in FULL_RUN_PLAN.md. **Primary number: ours, T=2, all photos.**", "",
             f"{len(first):,} photos by {contributor.nunique():,} contributors." + (" The other half of the test split is reserved and was not decoded or scored (test_reserved_ids.parquet)." if photos_name == "test" else ""), ""]
    unfinished = [name for name, note in notes.items() if name != "published" and note.split(" of ")[0] != note.split(" of ")[1].split(" ")[0]]
    if unfinished:
        lines += [f"**WARNING: training did not finish for {', '.join(MODEL_NAMES[name] for name in unfinished)}. These are the last saved weights.**", ""]
    if "published" in tables and photos_name == "test":
        measured = main[main["model"] == "published model"].iloc[0]
        close = abs(measured["GeoScore"] - PAPER["GeoScore"]) < 100 and abs(measured["country"] - PAPER["country"]) < 0.03
        lines += [("The published model comes out close to the paper, so the scoring looks right. The comparison is approximate: the paper scored the full test set. The proper comparison for our model is the published model on this same half." if close else
                   "**WARNING: the published model does NOT come out close to the paper (GeoScore within 100, country within 3 points). Find out why before claiming any comparison.**"), "",
                  markdown(pd.DataFrame([{"published model": "paper, full test set (210,122 photos)"} | {k: f"{v:,.3f}" if v < 1 else f"{v:,.0f}" for k, v in PAPER.items()},
                                         {"published model": f"measured here, this half ({len(first):,} photos)"} | {k: f"{measured[k]:,.3f}" if v < 1 else f"{measured[k]:,.0f}" for k, v in PAPER.items()}])), ""]
    lines += ["## All photos", "", markdown(readable(main)), "", "## By whether the photo's contributor also has training photos", "",
              markdown(readable(results[results["photos by"] != "all"])), "", "## Differences", "", markdown(differences), "",
              "Intervals resample contributors. They say nothing about how much another training run would differ.", "", "## Notes", "",
              *[f"- {MODEL_NAMES[name]}: {note}" for name, note in notes.items()],
              "- T=2 and T=1: the training place with the best expected GeoScore under the posterior flattened by T. argmax: the most likely place.",
              "- country, region, area and city are computed as in the repo's metrics: the names of the city nearest to the guess must equal the photo's label, and a missing label counts as wrong.",
              "- \"contributor not in training\" means that our model saw none of that person's photos. The published model also trained on the 205 people we kept for monitoring.",
              "- Every model scored these photos once. Per-photo guesses are in the .parquet files."]
    report = folder / ("FULL_RUN_RESULTS.md" if photos_name == "test" else "report.md")
    report.write_text("\n".join(lines) + "\n")
    print(report.read_text(), flush=True)
    if photos_name == "test":
        for name in ["FULL_RUN_RESULTS.md", "test_results.csv", "test_differences.csv"]:
            shutil.copy(folder / name, folder.parent / name)
        shutil.copy(report, Path(__file__).resolve().parent / report.name)
