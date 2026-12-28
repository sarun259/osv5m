"""One figure: what happens as broad maps get fewer regions, with and without a size cap. Reads final.csv, written by two_table.py. Light."""

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from two_table import FOLDER

matplotlib.use("Agg")
INK, MUTED, GRID, COLORS = "#191919", "#666666", "#e7e7e7", {"no size cap": "#257de0", "cap of 1 million km²": "#f47230"}
REGIONS = [1, 2, 3, 5, 15]
PANELS = [("lost", "GeoScore, minus that of 15 regions without a cap", "new people's photos, same training seed; higher is better", 1), ("variance explained", "Variance explained", "higher is better", 100), ("climate map IoU", "Climate zones: map overlap (IoU)", "higher is better", 1),
          ("maps with a blob", "Maps with a blob", "component > 4 million km² or > 40% of a continent; lower is better", 100), ("real pairs", "Pairs where the gate detects both places", "higher is better", 100),
          ("shares a cue", "Far-apart pairs that share a visual cue", "unrelated pairs pass at most 10%; higher is better", 100)]

table = pd.read_csv(FOLDER / "final.csv").set_index("variant")
table.loc[["r1", "r1_cap1"], ["real pairs", "shares a cue"]] = float("nan")  # one region has no pairs, apart from two maps cut by the grid
base = table.loc["r15"].set_index("seed")["GeoScore"]
table["lost"] = table["GeoScore"] - table["seed"].map(base)
figure, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor="white")
for axis, (column, title, note, scale) in zip(axes.flat, PANELS):
    for (label, color), end in zip(COLORS.items(), ["", "_cap1"]):
        for x, regions in enumerate(REGIONS):
            seeds = table.loc[[f"r{regions}{end}"], column] * scale
            axis.plot([x] * len(seeds), seeds, "o", color=color, alpha=0.35, markersize=5, markeredgewidth=0, zorder=2)
        mean = [table.loc[[f"r{r}{end}"], column].mean() * scale for r in REGIONS]
        axis.plot(range(len(REGIONS)), mean, "-o", color=color, linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        for x in [1, 4]:
            other = table.loc[[f"r{REGIONS[x]}" + ("" if end else "_cap1")], column].mean() * scale
            above = mean[x] >= other
            if mean[x] == mean[x]:
                axis.annotate(f"{mean[x]:.0f}%" if scale == 100 else f"{mean[x]:.0f}" if column == "lost" else f"{mean[x]:.2f}", (x, mean[x]), xytext=(0, 9 if above else -17), textcoords="offset points", ha="center", fontsize=9, color=INK)
    axis.set_title(title, loc="left", fontsize=11.5, color=INK, pad=20)
    axis.text(0, 1.03, note, transform=axis.transAxes, fontsize=8.5, color=MUTED)
    axis.set_xticks(range(len(REGIONS)), REGIONS)
    axis.set_xlim(-0.3, 4.4)
    axis.margins(y=0.2)
    axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.tick_params(colors=MUTED, length=0, labelsize=9)
    if scale == 100:
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel("regions per broad map", fontsize=9, color=MUTED)
handles, labels = axes[0, 0].get_legend_handles_labels()
figure.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=10.5, labelcolor=INK, bbox_to_anchor=(0.99, 0.985))
figure.text(0.012, 0.955, "Fewer regions per map: mean of three training seeds (small dots: each seed)", fontsize=13.5, color=INK)
figure.subplots_adjust(left=0.045, right=0.985, top=0.84, bottom=0.07, hspace=0.55, wspace=0.2)
figure.savefig(FOLDER / "comparison.png", dpi=110)
