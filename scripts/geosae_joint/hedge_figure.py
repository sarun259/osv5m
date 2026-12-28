"""What more and less extreme hedges cost and gain: hedge_curves.png, from hedge_curves.csv. No photos in it.

    JOB=<id> bash run.sh hedge_figure hedge_figure.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUTPUT  # first
from hedge import GEOSCORE_KM, LENGTHS

CHOSEN = 2.4
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"new": "#257de0", "familiar": "#f47230"}
NAMES = {"new": "new people", "familiar": "familiar people"}
PANELS = [("GeoScore", "GeoScore", 1), ("<100 km", "Guesses within 100 km (% points)", 100), (">2500 km", "Misses over 2,500 km (% points)", 100)]


def main():
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    curves = pd.read_csv(OUTPUT / "hedge_curves.csv").query("model == 'maps'")
    curves[">2500 km"] = 1 - curves["<2500 km"]
    mean = curves.groupby(["group", "T", "L"])[[key for key, _, _ in PANELS]].mean()
    argmax = mean.xs(0, level="L").xs(1.0, level="T")
    lengths = [length for length in LENGTHS if length]
    temperatures = [t for t in mean.index.unique("T") if 1 <= t <= 4]
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 7), facecolor="white")
    rows = [("T: how much the chances are flattened (L = 1,493 km)", temperatures, [(t, GEOSCORE_KM) for t in temperatures], [f"{t:g}" for t in temperatures], temperatures.index(CHOSEN)),
            ("L in km: how much near misses count (T = 2.4)", lengths, [(CHOSEN, length) for length in lengths], ["∞" if np.isinf(l) else f"{l / 1000:g}k" if l >= 3000 else f"{l:.0f}" for l in lengths], lengths.index(GEOSCORE_KM))]
    for line, (label, values, keys, ticks, chosen) in zip(axes, rows):
        for axis, (column, title, factor) in zip(line, PANELS):
            for group, color in COLORS.items():
                change = np.array([(mean.loc[(group, *key), column] - argmax.loc[group, column]) * factor for key in keys])
                axis.plot(range(len(values)), change, color=color, linewidth=2, label=NAMES[group], solid_capstyle="round", zorder=3)
                axis.plot(chosen, change[chosen], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=4)
                near = 9 if (column, group) in [("GeoScore", "new"), (">2500 km", "familiar")] else -9
                axis.annotate(f"{change[chosen]:+.0f}" if factor == 1 else f"{change[chosen]:+.1f}", (chosen, change[chosen]), (0, near), textcoords="offset points", ha="center", va="bottom" if near > 0 else "top", fontsize=10, color=INK, zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            axis.axhline(0, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=2)
            axis.set_xticks(range(len(values)), ticks)
            axis.set_title(title, fontsize=11, loc="left", color=INK)
            axis.set_xlabel(label, fontsize=9)
            axis.grid(axis="y", color=GRID, linewidth=1)
            axis.tick_params(length=0)
            axis.margins(y=0.15)
            for side in axis.spines.values():
                side.set_visible(False)
    figure.suptitle("Change from the usual guess (argmax, dashed line) as the hedge gets more extreme", x=0.012, y=0.985, ha="left", fontsize=14, fontweight="bold")
    figure.text(0.012, 0.925, "GeoSAE + Bayes on its maps, mean of seeds 20-22. Dots: the setting chosen on seed 10.", fontsize=10, color=MUTED)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False, bbox_to_anchor=(0.99, 0.95))
    figure.tight_layout(rect=(0, 0, 1, 0.91), h_pad=2.5, w_pad=2)
    figure.savefig(OUTPUT / "hedge_curves.png", dpi=130)


if __name__ == "__main__":
    main()
