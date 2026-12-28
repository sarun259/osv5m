# Finer cells: plan, fixed before the full runs finished and before any test scoring

Written 2026-12-28. Submitted at about 12:00, before training started.

## Question

Do smaller cells raise GeoScore, for our map model and for a plain softmax with the same places, and do the maps catch up with the softmax?

## How the choices were made

On train photos only (`finer_data.py`, `finer_screen.py`, `finer_table.py`). 5% of driving sequences and 1,233 contributors were held out.

- **Main group:** 24,996 held-out photos by 2,026 contributors who also have training photos, one per 100 m cell, over 1 km from every training photo, spread like the training draws.
  1 km is the paper's rule for separating test from train, as quoted in FULL_RUN_PLAN.md.
- **Guard:** 16,322 photos by 814 contributors with no training photos.
- Frozen encoder, all 8.4 M draws, 3 seeds. Then the last two blocks trained on 1.4 M draws (700 steps), 1 seed.
- The last run's test results were known when this was designed. They showed that ours trails the softmax within 100 km. No test photo was used for any choice here.

## Models

Same sampling, draws, contributors, encoder training and 4,500 steps as FULL_RUN_PLAN.md. What changes:

| | last night | finer_maps | finer_softmax |
|---|---|---|---|
| places | 160 km grid, 2,963 | adaptive, 25 to 160 km, 22,497 | the same as finer_maps |
| small map cells | 384 + 1,536 | 384 + 1,536 + 6,144 | none |
| location target smoothed over | 30 km | 5 km | 5 km |
| weight of the location loss | 0.1 | 10 | 1 (its only loss) |
| encoder drift penalty | 0.3 | 3 (the same size next to the location loss as in the softmax) | 0.3 |

Adaptive places: a photo belongs to the finest of the 25, 50, 100 and 160 km grids in which its cell has at least 50 training photos that are not in a finer such cell. The 160 km grid takes the rest.

## Guesses

The place with the best expected GeoScore under the posterior flattened by T.

- **finer_maps: T = 1. finer_softmax: T = 1.** (`finer_rules.json`)
- T = 2, T = 1 and argmax are also reported.

## Evaluation: once per model, at the end of the chain

- Photos: exactly those in `full_run/test_scored_ids.parquet`. The reserved half is never decoded, encoded, scored or summarized, and the script stops if it meets one.
- **Second use:** this half already gave last night's results. So it is no longer untouched, and the results are not as clean as a first use.
- **Primary number:** GeoScore of finer_maps with its chosen rule, all photos.
- **Comparisons,** paired on the same photos, 95% intervals from resampling contributors. finer_maps against: last night's ours (T = 2, its primary rule, and T = 1); finer_softmax (chosen rule);
  last night's softmax (T = 2, T = 1 and argmax); the published model. The same for finer_softmax. Also as shares within 100 km.
- Last night's guesses are read from their files, not scored again. Weights: the last step. No choice is made after seeing test results.

## Development results and expectation

GeoScore on the main group, frozen encoder, mean of 3 seeds, best T for each:

| | main group | over 5 km from training | left-out contributors | within 100 km |
|---|---|---|---|---|
| maps, 160 km | 3907 | 3744 | 3187 | 37.0% |
| softmax, 160 km | 3999 | 3864 | 3245 | 45.1% |
| maps, new settings | 4123 | 4005 | 3282 | 52.9% |
| softmax, new settings | 4196 | 4043 | 3207 | 58.6% |

With two blocks trained for 700 steps (1 seed): softmax 160 km 4113, new maps 4248 (+136 [122, 153]), new softmax 4309 (+196 [177, 218]).
T: between 0.7 and 1 the scores differ by 15 points or less. T = 1 was best for both new models with trained blocks, and longer training makes models more confident, which favors a higher T.
A guess in two stages (region first) with separate T gained nothing.

- **Expected:** both finer models beat both 160 km models by 100 to 200 points. The softmax stays ahead of the maps by about 60 on familiar contributors, and the maps may be ahead on new ones.
- **Not tested:** the drift penalty of 3 against 0.3 for the maps, and whether features are still as easy to interpret with the location loss 100 times heavier.
  The 160 km maps with trained blocks were still running on the development split when this was submitted.
