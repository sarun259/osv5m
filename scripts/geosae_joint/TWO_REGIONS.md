# Can the broad maps do with two regions each?

Work done 2026-12-28. Frozen CLIP, saved encodings, train split only. Outputs: `~/orcd/scratch/osv5m-geosae/joint/two_regions/`.

## Answer

**No, not as well as 15 by the rule we fixed in advance, though the loss in location is small.** Two regions without a size cap lose 13 GeoScore, but 80% of those maps
contain a huge blob. A cap removes the blobs and costs more. **The current 15-region maps have the blob problem too: 89% contain one.**

New people's photos, mean of seeds 20, 21, 22. Brackets: 95% intervals of the difference from 15 regions, resampling contributors.

| 512 broad maps + 1,920 small cells | 15 (now) | 2 | 2, cap 2M km2 | 15, cap 1M km2 | 5, cap 1M km2 |
|---|---:|---:|---:|---:|---:|
| GeoScore | 2859 | -13 [-22, -4] | -27 [-39, -15] | -14 [-28, -4] | -33 [-48, -17] |
| seeds | | -19 / -15 / -7 | -29 / -26 / -27 | -12 / -21 / -9 | -40 / -29 / -29 |
| GeoScore, hedged with T = 1 | 2947 | -15 [-25, 0] | -36 [-49, -16] | -12 [-23, +2] | -36 [-49, -20] |
| variance explained | .827 | -.041 [-.042, -.039] | -.136 [-.140, -.131] | -.061 [-.063, -.059] | -.119 [-.123, -.114] |
| climate map IoU | .326 | -.086 [-.100, -.066] | -.174 [-.189, -.152] | -.081 [-.095, -.058] | -.154 [-.168, -.133] |
| climate AP of the gate | .373 | +.068 [.041, .083] | +.071 [.043, .085] | +.021 [-.003, .048] | +.045 [.021, .057] |
| small areas found by a gate | 4 | +13 [8, 14] | +18 [13, 20] | +4 [1, 7] | +16 [13, 20] |
| gate-map AUC | .739 | .797 | .844 | .785 | .839 |

- "As well" meant that the interval excludes a loss of over 20 GeoScore and over .02 in map IoU. Both two-region designs fail. Without the cap, the GeoScore part fails by 2 points.
- Fewer regions make better detectors of single places and worse maps of worldwide climates. Two regions can't cover five continents of desert.
- Gate-map AUC is not a fair comparison: every model is scored on its own maps, and small compact ones are easier.

**Broad maps alone, without small cells** (minus 15 regions, which score 2796): 2 regions -7 [-25, +11], 2 with cap 2M -16 [-44, +35], 5 with cap 1M +10 [-11, +31], 15 with cap 1M **+32 [+8, +47]**.
So capping didn't hurt location here. The intervals are wide.

## Is it cheating?

| | 15 (now) | 2 | 2, cap 2M | 15, cap 1M | 5, cap 1M |
|---|---:|---:|---:|---:|---:|
| land per map / per component, million km2 (median) | 19.9 / 2.3 | 10.4 / 6.2 | 2.5 / 1.6 | 5.9 / 0.7 | 2.7 / 0.8 |
| components that are specific | 45% | 10% | 84% | 93% | 93% |
| maps with a blob | 89% | 80% | 0.2% | 8% | 0.7% |
| maps over 25% of both the US and Europe | 10% | 6% | 0% | 0% | 0% |
| largest share of a continent in one component (median map) | 27% | 23% | 7% | 8% | 5% |
| maps mostly in the US or Europe (13% of land) | 3% | 11% | 30% | 12% | 25% |
| photo share / land share | 1.1 | 1.2 | 1.9 | 1.8 | 2.0 |
| maps with 2 or more components | 100% | 65% | **57%** | 100% | 89% |
| near-copies (IoU > 0.5) | 15% | 79% | 60% | 4% | 24% |
| maps left without copies, of 512 | 474 | 242 | 328 | 503 | 447 |
| **real pairs**: gate detects both places | 57% [54, 59] | 62% [59, 65] | 55% [52, 59] | 52% [50, 55] | 58% [56, 61] |
| **shares a cue** (floor: under 10%) | 16% [14, 17] | 14% [12, 17] | 25% [22, 28] | 18% [16, 20] | 27% [24, 29] |
| same, pairs on different continents only | 13% | 13% | 18% | 16% | 21% |
| real *and* sharing a cue, of all maps | 12% [10, 13] | 7% [6, 8] | 9% [8, 11] | 13% [11, 15] | 15% [13, 17] |

- **The US-plus-Europe worry is mostly not what happens.** The blobs are elsewhere too: Australia, the Sahara with Arabia, Canada, Siberia.
- **Most far-apart regions of one map don't look alike, for any design.** For a typical pair, what sets region A apart from its surroundings doesn't set region B apart. Two capped regions do
  better per pair, but almost half of those maps have only one component, so fewer maps in total hold a genuine pair.
- Where the second region goes (seed 10, cap 1M): in 32% of maps the two polygons touch and make one region of up to twice the cap, in 8% one is too faint to be drawn, in 14% other reasons. `relocate` causes this:
  without it 94% keep two components, but then only 11% of the pairs share a cue, about the floor.
- **More features don't fix it:** 3,840 maps with 2 regions (cap 1M) have as many polygons as 512 with 15, but 90% are near-copies, and GeoScore is still -28 [-42, -19].
- The full run's 15-region maps look the same by geometry: 88% have a blob, 16% cover over a quarter of both the US and Europe.
- Weighting places equally in the map loss changed little (seed 10): blobs in 80% of the two-region maps against 78%, GeoScore +1.

**Cost of the cap with 2 regions** (minus 2 without a cap):

| cap, million km2 | GeoScore | variance explained | climate map IoU |
|---|---:|---:|---:|
| 2.0 | -14 [-23, -4] | -.096 | -.087 |
| 1.0 | -25 [-37, -12] | -.122 | -.111 |
| 0.5 | -36 [-47, -23] | -.134 | -.147 |

## What random maps look like

`maps_r15_vs_r2_cap2_s20.png`: the same 24 random feature numbers. (Feature numbers don't correspond between models.)

- **15 regions:** hard to read. Most have dark patches on four to six continents, often including open ocean or the Arctic, and about a third also have wide faint areas. I could not name what most have in common.
- **2 regions, cap 2M:** easy to read, one or two compact patches. Some pairs are plausible, such as the northern US with Scandinavia or North Africa with southeastern Australia. Many are two neighbors,
  such as two parts of Southeast Asia, or a single place. They read as place detectors more than as concepts.
- **2 regions, no cap** (`maps_r15_cap1_vs_r2_s20.png`): all of Australia, all of Canada, most of the Middle East and North Africa. This is the cheating to avoid.
- **15 regions, cap 1M** (same file): many small scattered patches. More specific, still hard to summarize.

## Recommendation

**Don't use 2 regions in a full run.** If the maps should stop cheating, add the cap and keep several regions:

- **15 regions, cap 1M, 512 features** costs least (GeoScore -14, variance explained -.06) and has the fewest near-copies.
- **5 regions, cap 1M** gives the most maps with a genuine pair and is easier to read, but costs 33 GeoScore and .12 of variance explained.

I wouldn't start a full run for this alone. With small cells, broad maps hardly affect location, and no number of regions made most pairs share a cue. That needs a loss that asks for it.
Neither of these two was the planned comparison. Both looked worth a closer look on seed 10 or came from the reference grid.

## Caveats

- Frozen encoder and a small balanced training set. Not checked with CLIP being trained.
- Intervals of scores resample contributors, those of pair rates resample maps. Neither includes much training randomness, so look at the seeds too.
- The cue test is linear and compares with surroundings up to 1,000 km away. It can miss a real shared cue that is confined to few photos, and climate can pass it without any plant or road in common.
- Random pairs from 15 regions include small slivers, which are harder to detect than the two regions of a two-region map.
- Dropped to free GPUs, all on the tuning seed: 15 regions with caps 0.5M and 2M, 1 region with cap 1M, and 5 regions with cap 1M without small cells. All but the first were run on the final seeds. The vegetation labels of `CONCEPTS.md` were not used.

## Files

`two_model.py` training, `two_earth.py` areas and components, `two_measure.py` all measures, `two_run.py` + `two_*.json` runs, `two_check.py`, `two_table.py`, `two_rates.py`, `two_figure.py`, `two_figure_maps.py`, `two_job.sh`, `two_figures.sh`.
Outputs: `screen.csv` (seed 10), `final.csv`, `final_differences.csv`, `final_rates.csv`, `comparison.png`, the two map figures, and `runs/` (models and one table per map, component and pair).

---

## Definitions, fixed 2026-12-28 before any model was trained or measured

**The drawn map.** A map gives every place a value from 0 to 1. The drawn map is where the value is above half of the map's own peak (`hard_map`, as
in all earlier scores), on a grid of 40,000 equal cells (110 km wide). Its **components** are connected groups of cells (neighbors within 1.6 spacings).
Areas count land only, unless noted. Land is the 0.5 degree Koeppen climate grid without Antarctica. Components with no land or under 3 cells are ignored.

**Not cheating** means that each component is a compact, specific area. Measured for every model:

| measure | rule |
|---|---|
| component size | **specific**: at most 2.0 million km2 *and* at most 20% of its continent's land. **Blob**: over 4 million km2, or over 40% of its continent |
| size caps tried | 0.5 (Spain, France, twice the Sonoran Desert), 1.0 (Caatinga, Kalahari), 2.0 million km2 (Mexico, the Cerrado). For scale: the US without Alaska is 8, Europe 10 |
| US-and-Europe map | the drawn map covers over 25% of the US and over 25% of Europe |
| mostly dense areas | over half of the drawn land is in the US or Europe. Compared with the share of all land that is there |
| photo density | share of photos inside / share of land inside. 1: nothing special about where the photos are |
| hidden part | share of the map's total value over photos that lies outside the drawn map. A big one means that the drawing hides what the model uses |

The cap is hard: a polygon over the cap is shrunk to it. Its edge may then be at most a quarter of its mean radius wide, so blur can't get around the cap.
Continents are the rough boxes of `continents.py`.

**Real pair.** Photos: only by contributors left out of training. A component is **detected** if the gate tells photos inside it from photos
outside the drawn map, on the same continent and within 1,000 km of the component: AUC at least 0.60, and above 0.5 in 95% of
resamples of contributors. It is testable with 20 photos by 3 people on each side. A **pair is real** if both components are detected.
Floor: the same test with gates of other features. For maps with more than two components, a random pair is tested.

**Same thing in both.** A linear probe learns component A against its surroundings (training photos), and is tested on component B
against B's surroundings (left-out contributors), and the other way round. The result is the mean of the two AUCs. The gate itself isn't used, because it was
trained on both. Only pairs whose centers are over 1,500 km apart count, as neighbors look alike anyway. Null: the same with B replaced by
components of 20 other features on B's continent that don't overlap A or B.
The pair **shares a cue** if its AUC is at least 0.60 and above 90% of its own nulls. Unrelated pairs pass at most about 10% of the time.

**Concept found.** Among broad features only: the best feature is picked on familiar people's held-out photos and scored on new people's.
Found by gate: AP at least 0.5. Found by map: IoU at least 0.5. Concepts: 9 climates worldwide, and about 147 countries, provinces, climates within one continent and plant areas.

**How settings are chosen.** Seed 10 only. Final numbers: seeds 20, 21 and 22, without the people left out in seed 10. "Works as well" means that the 95% interval of the
difference from 15 regions excludes a loss of more than 20 GeoScore, and of more than 0.02 in gate-map AUC and in climate map IoU.

**Choice made on seed 10, before any final run** (screen.csv). Planned main comparisons on seeds 20-22, all against 15 regions without a cap:
2 regions without a cap, and 2 regions with a cap of 2 million km2 and 512 features. That cap lost least (GeoScore -25, against -43 and -41 for caps 1 and 0.5) and left 0.1% blobs.
More features were not chosen: with 3,840, 90% of the maps were near-copies. Everything else in the final table is for reference.
