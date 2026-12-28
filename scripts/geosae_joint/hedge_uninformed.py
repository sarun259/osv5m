"""Which photos carry no information, do they look bad, and what is the best guess for them? Seed 10's new people.

    JOB=<id> CPUS=4 bash run.sh hedge_uninformed hedge_uninformed.py      (after hedge_quality.py and hedge_anywhere_fit.py)
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import OUTPUT  # first
from hedge_anywhere import ARGMAX, BASELINE, SCORES

SHOWN = {"argmax": ARGMAX, "T=2 cell": BASELINE, "median anywhere T=2": ("best", "power", 1, 2.0, "anywhere"), "mean, all, T=1": ("mean", "share", 1.0, 1.0), "mean, all, T=2": ("mean", "share", 1.0, 2.0), "least squares anywhere T=2": ("best", "power", 2, 2.0, "anywhere")}


def main():
    saved = np.load(OUTPUT / "hedge_anywhere_seed10.npz")
    names = [json.loads(rule) for rule in saved["rules"]]
    kilometers = lambda rule: saved["kilometers"][:, names.index(list(rule))]
    constants = json.loads((OUTPUT / "hedge_anywhere_plan.json").read_text())["constants"]
    info = pd.DataFrame({key[5:]: saved[key] for key in saved if key.startswith("info ")})
    base = SCORES["GeoScore"](kilometers(BASELINE))
    print("How well does each information measure rank the real GeoScore? (Spearman)\n", {key: round(spearmanr(info[key], base)[0], 3) for key in info})

    rules = {name: kilometers(rule) for name, rule in SHOWN.items() if list(rule) in names}
    claimed = info["expected GeoScore"]
    decile = pd.qcut(claimed, 10, labels=False)
    for score_name, score in SCORES.items():
        shown = rules | {"best constant": kilometers(constants[score_name])}
        table = pd.DataFrame({name: pd.Series(score(km)).groupby(decile).mean() for name, km in shown.items()})
        if score_name == "GeoScore":
            table.insert(0, "claimed by model (T=2)", claimed.groupby(decile).mean())
        if score_name == "mean square km":
            table = (-table) ** 0.5 * 1000
            score_name = "root mean square km (lower is better)"
        print(f"\n{score_name} by information decile, 0 = least informative\n{table.round(1).to_string()}")
    # The least informative few percent, more finely.
    print("\nGeoScore and mean km in the least informative tail")
    for share in [0.01, 0.02, 0.05, 0.1]:
        low = (claimed <= claimed.quantile(share)).to_numpy()
        print(f"  lowest {share:.0%} ({low.sum()}):", "; ".join(f"{name} {SCORES['GeoScore'](km[low]).mean():.0f}, {km[low].mean():.0f} km" for name, km in (rules | {"best constant for GeoScore": kilometers(constants['GeoScore']), "for mean km": kilometers(constants['mean km'])}).items()))

    quality = pd.read_parquet(OUTPUT / "hedge_quality.parquet").reindex(saved["rows"]).reset_index(drop=True)
    print(f"\nImage quality: {quality.notna().all(axis=1).sum()} photos. Spearman with (what the model claims, what it gets, what it gets minus claims)")
    for name in quality:
        good = quality[name].notna()
        print(f"  {name}: {spearmanr(quality[name][good], claimed[good])[0]:+.2f} {spearmanr(quality[name][good], base[good])[0]:+.2f} {spearmanr(quality[name][good], (base - claimed)[good])[0]:+.2f}")
    bad = {"blurry": quality["log sharpness"] <= quality["log sharpness"].quantile(0.05), "dark": quality["brightness"] <= quality["brightness"].quantile(0.05), "low contrast": quality["contrast"] <= quality["contrast"].quantile(0.05),
           "few bytes per pixel": quality["log bytes per pixel"] <= quality["log bytes per pixel"].quantile(0.05), "few edges": quality["edge share"] <= quality["edge share"].quantile(0.05)}
    bad["any two of these"] = sum(mask.astype(int) for mask in bad.values()) >= 2
    bad["all photos"] = quality["contrast"].notna()
    low = claimed <= claimed.quantile(0.1)
    rows = [{"photos": name, "n": mask.sum(), "claimed": claimed[mask].mean(), "real T=2": base[mask].mean(), "argmax": SCORES["GeoScore"](rules["argmax"])[mask].mean() if "argmax" in rules else np.nan, "median anywhere": SCORES["GeoScore"](rules["median anywhere T=2"])[mask].mean(), "best constant": SCORES["GeoScore"](kilometers(constants["GeoScore"]))[mask].mean(),
             "mean km T=2": rules["T=2 cell"][mask].mean(), "mean km, median anywhere": rules["median anywhere T=2"][mask].mean(), "in lowest decile": low[mask].mean()} for name, mask in bad.items()]
    print("\nWorst 5% on each quality measure\n" + pd.DataFrame(rows).round(2).to_string(index=False))
    share_bad = bad["blurry"] | bad["dark"] | bad["low contrast"] | bad["few bytes per pixel"] | bad["few edges"]
    print(f"In the lowest information decile {share_bad[low].mean():.1%} are among the worst 5% on some measure, elsewhere {share_bad[~low].mean():.1%}")


if __name__ == "__main__":
    main()
