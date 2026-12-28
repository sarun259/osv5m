"""Tables for the finer run from saved guesses, next to last night's models on the same photos. Used by finer_evaluate.py report."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from full_report import AREAS, contributor_interval, markdown, readable, score_guesses, summary

NEW = {"finer_maps": "finer ours", "finer_softmax": "finer softmax"}
OLD = {"maps": "160 km ours", "softmax": "160 km softmax", "published": "published model"}
VARIANTS = {"published": ["own"], "new": ["chosen", "T=2", "T=1", "argmax"], "old": ["T=2", "T=1", "argmax"]}
# (one, other): FINER_PLAN.md. Last night's models take part with their primary T=2 and with the T that the development photos chose.
PAIRS = [("finer ours, chosen", "160 km ours, T=2"), ("finer ours, chosen", "160 km ours, T=1"), ("finer ours, chosen", "finer softmax, chosen"),
         ("finer ours, chosen", "160 km softmax, T=2"), ("finer ours, chosen", "160 km softmax, T=1"), ("finer ours, chosen", "160 km softmax, argmax"), ("finer ours, chosen", "published model"),
         ("finer softmax, chosen", "160 km softmax, T=2"), ("finer softmax, chosen", "160 km softmax, T=1"), ("finer softmax, chosen", "160 km softmax, argmax"), ("finer softmax, chosen", "published model")]


def write_finer_report(folder, photos_name, old_folder):
    tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in NEW if (folder / f"{name}.parquet").exists()}
    assert tables, "nothing has been scored"
    notes = {NEW[name]: (folder / f"{name}.note.txt").read_text().strip() for name in tables}
    first = next(iter(tables.values()))
    if photos_name == "test":
        tables |= {name: pd.read_parquet(old_folder / f"{name}.parquet") for name in OLD}
        # Same photos in every table; put them in one order.
        tables = {name: table.set_index("id").loc[first["id"]].reset_index() for name, table in tables.items()}
        assert all(len(table) == len(first) for table in tables.values())
    known = first["known_contributor"].to_numpy()
    contributor = first["creator_id"].where(first["creator_id"] != 0, -first.index - 1)
    scored, rows = {}, []
    for name, table in tables.items():
        label = (NEW | OLD)[name]
        for variant in VARIANTS["published" if name == "published" else "new" if name in NEW else "old"]:
            title = label if variant == "own" else f"{label}, {variant}"
            scored[title] = score_guesses(table, variant)
            for group, chosen in [("all", known | True), ("contributor also in training", known), ("contributor not in training", ~known)]:
                if chosen.any():
                    rows.append({"model": title, "photos by": group} | summary(scored[title][chosen]))
    results = pd.DataFrame(rows)
    results.to_csv(folder / f"{photos_name}_results.csv", index=False)

    differences = []
    for one, other in PAIRS:
        if one in scored and other in scored:
            for measure, values in {"GeoScore": lambda t: t["GeoScore"].to_numpy(), "<100 km, points": lambda t: 100.0 * (t["km"] < 100).to_numpy()}.items():
                gain = values(scored[one]) - values(scored[other])
                for group, chosen in [("all", known | True), ("also in training", known), ("not in training", ~known)]:
                    if chosen.any():
                        mean, low, high = contributor_interval(gain[chosen], contributor[chosen])
                        differences.append({"difference": f"{one} minus {other}", "in": measure, "contributors": group, "photos": f"{chosen.sum():,}", "people": f"{contributor[chosen].nunique():,}",
                                            "gain": f"{mean:+.1f}", "95% interval": f"[{low:.1f}, {high:.1f}]"})
    differences = pd.DataFrame(differences, columns=["difference", "in", "contributors", "photos", "people", "gain", "95% interval"])
    differences.to_csv(folder / f"{photos_name}_differences.csv", index=False)

    test = photos_name == "test"
    main = results[results["photos by"] == "all"].drop(columns="photos by")
    lines = [f"# Finer cells: results on {'the scored half of the official OSV-5M test split' if test else 'the monitoring photos (a test of the script, not a result)'}", "",
             "Written by finer_evaluate.py without anyone looking. The plan was fixed beforehand in FINER_PLAN.md. **Primary number: finer ours, chosen rule, all photos.**", "",
             f"{len(first):,} photos by {contributor.nunique():,} contributors." + (" The other half is reserved and was not decoded, encoded or scored. **This half has now been used for a second round:** it also gave the results of FULL_RUN_RESULTS.md, "
             "and those were known when this run was designed. The new models' cells, maps and rules were chosen on train photos only." if test else ""), ""]
    if test and len(notes) < len(NEW):
        lines += [f"**WARNING: only {', '.join(notes)} had been scored when this was written.**", ""]
    unfinished = [name for name, note in notes.items() if note.split(" of ")[0] != note.split(" of ")[1].split(" ")[0]]
    if unfinished:
        lines += [f"**WARNING: training did not finish for {', '.join(unfinished)}. These are the last saved weights.**", ""]
    lines += ["## All photos", "", markdown(readable(main)), "", "## By whether the photo's contributor also has training photos", "", markdown(readable(results[results["photos by"] != "all"])), "",
              "## Differences, on the same photos", "", markdown(differences), "", "Intervals resample contributors. They say nothing about how much another training run would differ.", "", "## Notes", "",
              *[f"- {name}: {note}" for name, note in notes.items()],
              "- T=a: the training place with the best expected GeoScore under the posterior flattened by a. T=a/b: 160 km regions flattened by a, places inside a region by b. argmax: the most likely place.",
              "- 160 km models and the published model: their guesses were saved last night and are only read here.",
              "- country, region, area and city as in FULL_RUN_RESULTS.md."]
    report = folder / ("FINER_RUN_RESULTS.md" if test else "report.md")
    report.write_text("\n".join(lines) + "\n")
    print(report.read_text(), flush=True)
    if test:
        for name in [report.name, "test_results.csv", "test_differences.csv"]:
            shutil.copy(folder / name, folder.parent / name)
        shutil.copy(report, Path(__file__).resolve().parent / report.name)
