"""Gain over the T = 2 cell guess by information decile, under three scores: hedge_by_information.png. No photos in it.

    JOB=<id> bash run.sh hedge_anywhere_figure hedge_anywhere_figure.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUTPUT  # first

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SERIES = {"median anywhere": ("#257de0", "geometric median, anywhere (T = 2.8)"), "plain mean, T=2": ("#f47230", "plain weighted mean of everything (T = 2)"), "argmax": ("#00b894", "most likely cell (argmax)")}
PANELS = [("GeoScore", "GeoScore points gained"), ("mean km", "Mean error: km saved"), ("rms", "Root-mean-square error: km saved")]


def main():
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    table = pd.read_csv(OUTPUT / "hedge_anywhere_deciles.csv").query("model == 'maps'")
    table["rms"] = -1000 * (-table["mean square km"]) ** 0.5
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.9), facecolor="white")
    for axis, (column, title) in zip(axes, PANELS):
        wide = table.pivot(index="decile", columns="rule", values=column)
        for rule, (color, name) in SERIES.items():
            gain = wide[rule] - wide["T=2 cell"]
            axis.plot(gain.index + 1, gain, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
            axis.annotate(f"{gain.iloc[0]:+,.0f}", (1, gain.iloc[0]), (-8, 0), textcoords="offset points", ha="right", va="center", color=INK)
        axis.axhline(0, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=2)
        axis.set_title(title, fontsize=11, loc="left", color=INK)
        axis.set_xticks(range(1, 11), ["least"] + [""] * 8 + ["most"])
        axis.set_xlabel("how much the model claims to know (tenths of the photos)", fontsize=9)
        axis.set_xlim(-0.5, 10.4)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.tick_params(length=0)
        for side in axis.spines.values():
            side.set_visible(False)
    figure.suptitle("On photos where the model knows little, averaging saves distance but costs GeoScore", x=0.012, y=0.985, ha="left", fontsize=14, fontweight="bold")
    figure.text(0.012, 0.885, "Difference from the T = 2 hedge (dashed line); above the line is better. Photos by new people, seeds 20-22, averaged over 3 models.", fontsize=10, color=MUTED)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False, bbox_to_anchor=(0.005, -0.005))
    figure.tight_layout(rect=(0, 0.07, 1, 0.88), w_pad=2)
    figure.savefig(OUTPUT / "hedge_by_information.png", dpi=130)


if __name__ == "__main__":
    main()
