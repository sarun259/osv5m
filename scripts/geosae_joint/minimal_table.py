"""Mean of every measure per variant (and world), from the run files of one or more folders. Usage: minimal_table.py <name> [--by_world]"""

import argparse
import json

import pandas as pd

from minimal_run import OUTPUT

SHOWN = ["purity", "purity by area", "OR", "meaning", "completeness", "edge precision", "edge error km", "recovery IoU", "multi-place IoU", "found, IoU 0.5", "recovery AUC", "best AUC", "direction cosine", "near-copies", "empty", "world-wide maps",
         "variance explained", "GeoScore", "components", "photo share", "gate in", "gate out", "gates on", "gate-map AUC", "transfer AUC", "home AUC", "same meaning", "gate edge", "seconds"]


def load(name):
    return pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUTPUT / name).glob("*.json"))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--by_world", action="store_true")
    options = parser.parse_args()
    table = pd.concat([load(n) for n in options.names])
    keys = (["world"] if options.by_world else []) + ["variant"]
    mean = table.groupby(keys)[[s for s in SHOWN if s in table]].mean()
    mean.insert(0, "runs", table.groupby(keys).size())
    pd.set_option("display.width", 250)
    print(mean.T.round(3).to_string())
