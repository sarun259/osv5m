# Do real SAE features look like the noisy maps in SYNTHETIC_MODEL.md?

Answer to the question in `SYNTHETIC_MODEL.md`, run on the main SAE (8,192 features, k=32) over the
139,303 held-out evaluation images. Raw numbers:
`scripts/sae/results/features8192_k32/map_model_check.txt`.

## Short answer

**Partly, and only before TopK.** The activation *before* TopK does behave like a noisy map, at
roughly **model 4 with noise between 1 and 2**. The feature values the SAE actually emits, after
TopK, show **no map at all** — they are barely distinguishable from the shuffled control.

Two things count clearly against the model even for the pre-TopK values:

1. **The maps have no flat areas.** Real features are 98.5% ramp, against about 45% flat-at-0 and
   9-12% flat-at-peak in models 3 and 4. `SYNTHETIC_MODEL.md` lists "the maps have no flat areas" as
   something that would count against the model. This is that.
2. **The SAE's directions carry *less* map than the encodings they came from, and less than random
   directions in the same space.** Variance explained at 200 km is 0.046 for an SAE feature, 0.247
   for an encoder coordinate and 0.239 for a random direction. Whatever the SAE did, it did not
   concentrate the spatial structure; it diluted it.

Your independence assumption holds: median |correlation| between features' leftovers is 0.000
(95th percentile 0.006, max 0.386).

## The numbers

Variance explained by a leave-one-out map, at three cell sizes. Medians over features.

| | 50 km | 200 km | 1000 km | noise / map range | flat at 0 | flat at peak | ramp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SAE, after TopK** (the real features) | -0.041 | -0.005 | -0.000 | 5.25 | 0.901 | 0.003 | 0.092 |
| **SAE, active or not** | -0.044 | -0.005 | -0.000 | 5.21 | 0.886 | 0.003 | 0.107 |
| **SAE, before TopK** | 0.022 | 0.046 | 0.032 | 1.10 | 0.008 | 0.004 | 0.985 |
| CONTROL shuffled locations | -0.069 | -0.011 | -0.001 | 7.41 | 0.786 | 0.002 | 0.209 |
| CONTROL encoder coordinates | 0.266 | 0.247 | 0.185 | 0.45 | - | - | - |
| CONTROL random directions | 0.259 | 0.239 | 0.181 | 0.47 | - | - | - |
| model 3, map as probability | 0.643 | 0.655 | 0.559 | 0.31 | 0.465 | 0.115 | 0.439 |
| model 4, noise 0.3 | 0.584 | 0.599 | 0.516 | 0.33 | 0.459 | 0.087 | 0.444 |
| model 4, noise 1 | 0.058 | 0.108 | 0.092 | 0.94 | 0.413 | 0.022 | 0.553 |
| model 4, noise 2 | -0.036 | 0.020 | 0.026 | 1.68 | 0.465 | 0.004 | 0.517 |

Shape shares are left blank for the two control rows because those values are signed, so "flat near
0" does not mean the same thing as it does for a non-negative map.

Cells hold a median of 4 images at 50 km, 13 at 200 km and 90 at 1000 km. Variance explained is
negative where a cell map built from 3 other images is a worse predictor than the global mean; the
shuffled control shows how negative that gets with no signal at all (-0.069 at 50 km).

## How much noise

Matching the pre-TopK activation against model 4:

- by variance explained (0.046 at 200 km, against 0.108 at noise 1 and 0.020 at noise 2): **noise about 1.6**
- by leftover spread over map range (1.10, against 0.94 at noise 1 and 1.68 at noise 2): **noise about 1.2**

So **noise between 1 and 2, call it 1.2-1.6**. The two estimates disagree because the real map shape
is not the model's shape, so no single noise value reproduces both statistics. In your table that
regime is where the head reached 57% of cells at noise 1 and 24% at noise 2, against 72% and 42%
best possible: a large head-to-Bayes gap, but also limited absolute accuracy.

Realistic parameters to rebuild the made-up features with, taken from the pre-TopK activation:

| | real pre-TopK value |
| --- | --- |
| peak (99.9th percentile of the map) | 0.34 |
| map range, 1st to 99th percentile | 0.22 |
| share flat near 0 / ramp / flat near peak | 0.008 / 0.985 / 0.004 |
| noise / map range | 1.10 |
| share of values above zero | 34.6% (0.4% after TopK) |
| correlation between features' leftovers | 0.000 median, 0.006 at the 95th percentile |

## What this means for the modelling

**TopK is doing the damage, not the absence of a map.** Before TopK, 34.6% of values are above zero
and a weak map exists. After TopK, 0.4% survive and the map is gone: variance explained falls to
-0.041 / -0.005 / -0.000, against the shuffled null's -0.069 / -0.011 / -0.001. If you model SAE
features as noisy maps, you are modelling something the SAE discards before it emits a feature.

**A map that is all ramp is a different object from yours.** Your maps are mostly flat 0 with a few
flat-1 areas and ramps between; real pre-TopK activations are smooth gradients essentially
everywhere, with almost nothing flat. A feature like "roadside shops" being common in some areas and
rare in others does fit the pre-TopK picture; it does not fit the picture of plateaus with edges.

**The dilution result is the one I would chase.** Random directions in the encoding space explain
0.239 of variance at 200 km; the SAE's learned directions explain 0.046. Training a sparse
autoencoder on these encodings produced directions that are five times *less* spatially smooth than
directions picked at random. That is consistent with what `RESULTS.md` found by a different route
(features are scene types, camera effects and road styles rather than places) and it suggests the
sparsity objective is actively selecting against the smooth geographic structure, not merely failing
to find it.

## Method

The map for one feature is the mean of the other images in the same spherical cell, so each image is
predicted without using itself. Cells are equal-area-ish latitude bands, not a lat/lon grid, so
polar cells are not stretched. A per-image-by-per-feature matrix would not fit (139,303 x 8,192), so
everything comes from per-cell counts, sums and sums of squares, using

    m_i = (s - x_i) / (n - 1),    sum of residuals^2 over a cell = n (n q - s^2) / (n - 1)^2

The made-up features are generated at the real image locations with the recipe in
`SYNTHETIC_MODEL.md` (32 cosine waves, smoothstep between two levels, long-ramp settings), so they
pass through exactly the same estimator and the same uneven sampling of the globe.

Script: `~/jobs/check_map_model.py` on Engaging, not committed since it is one-off analysis rather
than part of the pipeline. One CPU job, 1m53s, 19 GB peak.
