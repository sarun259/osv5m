# Minimal maps: one feature per map, and nothing just outside it (made-up data)

**UNFINISHED, stopped on 2026-12-28 for an idea with higher priority.** Everything here is from **one made-up world with one seed, the one used for tuning**. The planned test on
fresh worlds with 5 or more seeds was never run, and its pass mark was never written down. So nothing here is "demonstrably better" yet. There are no intervals and no figures.

## What we know so far

- **The current losses make impure maps.** On average only 36-38% of a map's photos lie in the region of its best true feature. 96% of maps with several major components are ORs.
  Training twice as long made this worse: purity 0.32, and 75% near-copies.
- **The losses themselves prefer this.** Started *at the truth*, 1,000 steps of the current losses lower purity from 0.87 to 0.50 and raise near-copies from 5% to 61%.
  Without the map loss for the learned maps, purity falls to 0.67. So the map loss does much of the damage, but not all.
  The new losses don't hold the truth either: "leak ring L1" started there ends at 0.65.
- **Best trade-off among the GeoSAEs: "leak ring L1 rent"** (formulas below). Purity 0.67 against 0.36, recovery 0.37 against 0.21, same variance explained (0.73 against 0.74).
  But 67% of its maps are near-copies, against 41%.
- **An ordinary SAE with maps fitted afterwards had the best recovery and variance explained of all**: 0.46-0.53 and 0.84, with purity 0.77 and completeness 0.57-0.68. Two caveats. This world is built the way
  an SAE assumes (few features per photo, added up), so it favors the SAE. And its 128 maps are the best of 608 features. Earlier work on real encodings found the GeoSAE better at climates and places.

## Which of the two ideas worked

**Idea B, a loss just outside the map: yes, but mostly for purity.** Edge precision hardly moved (0.31 to 0.34-0.35).

| added to the current losses | purity | complete | edge | recovery | var. expl. |
|---|---:|---:|---:|---:|---:|
| nothing | 0.38 | 0.51 | 0.31 | 0.22 | 0.73 |
| rest of the map's countries (what the small maps already have) | 0.56 | 0.49 | 0.34 | 0.32 | 0.77 |
| 300 km ring | 0.54 | 0.51 | 0.35 | 0.31 | 0.77 |
| 300 km ring, 80% of the map loss instead of 50% | 0.59 | 0.45 | 0.35 | 0.34 | 0.78 |

- **Countries and ring are tied** on this single seed. So the simplest version of idea B already exists for the small maps and only has to be applied to the broad ones.
- Letting the ring's target be the map's own fading value gave purity 0.69, but completeness 0.37: smaller maps that miss places.

**Idea A, sparsity: it depends on what is sparse.**

- *In theory*, sparsity per photo can't see an OR. If two features never occur together, one merged feature is on once per photo, just like two separate ones, and it saves a feature.
- *In the runs*, sparsity per photo still raised purity (0.45-0.66), but when strong enough to matter it cost a lot of variance explained (0.43-0.53, from 0.73).
  My guess, not tested: a sparse gate can't add up many weak hints about the place, so it settles on one visible cue.
- *Fewer regions per map* (a penalty on their number): no gain, purity 0.35-0.37. A penalty on area, or only 2 regions, gave 0.51-0.55 with fewer true places covered (0.41-0.42).
  Neither can tell a wrong region from a right one.
- *What targets ORs directly*, "rent" below: purity +0.05 to +0.08 on top of the current losses, and +0.10 to +0.11 on top of the leak loss. It added nothing clear to the country version.
- *Asking less of the gate inside the map* (`inside_weight` 0.3 and 0.1) made maps less pure: 0.27-0.30.

## The losses

g = gate, m = map value. "In" and "ring" mean inside the drawn map and up to 300 km outside it. Everything is per learned map, summed and divided by 256.

- **Leak:** `2 * rate_out / (rate_out + rate_in)`, where rate is the mean gate. 0: never on outside. 1: on equally often. It is a ratio, so turning the gate off everywhere gains nothing.
  It replaces the current loss, which asks the gate to say whether the photo is inside the map, and so rewards recognizing the place by any means.
- **Leak ring:** the average of the leak to everywhere outside and the leak to the ring.
- **Map fit:** the map must predict how often the gate is on: `cross-entropy(g, m) / entropy(g within continents)`, with g held fixed. So the map can't shrink to please the ring loss.
- **L1:** `mean number of learned-map gates on per photo`, weight 1.
- **Rent:** `sum over regions r of max(0, 0.5 - a_r) / 0.5 * share of the map's mass in r`, weight 1. `a_r` is the cosine between what "gate on" means in region r and in the map's main region.
  Meaning: mean encoding of photos with the gate on minus mean with it off, both inside r, whitened.

**What failed:** weight 5 on the leak and map-fit losses (purity 0.86, but variance explained 0.35 and completeness 0.33), and "honest" with `inside_weight` 0.1, where gates and maps fade to nothing together.

## Why the truth itself doesn't score 1

- **Purity 0.87:** the start draws each true place as a circle, but true places have wavy edges. Also, regions of different features overlap, and each map is compared with the one it overlaps most, which can be another feature.
  Purity is 1 by definition for a map equal to the true region.
- **Edge precision 0.40:** even exact true regions get only **0.54**. Half of the features fade out over 150-400 km, so they are still common 200 km outside. Exact regions with sharp edges get 0.82, fading ones 0.23.
  So compare edge scores with 0.54, not 1.

## Measures that need no truth

Rank correlation with the true measure, on the tuning runs:

| without truth ~ true measure | over the maps of one model (mean of 40-44 runs) | over models |
|---|---:|---:|
| transfer AUC ~ purity | 0.36 | 0.86 |
| transfer AUC ~ meaning | 0.29 | 0.83 |
| same meaning ~ purity | -0.22 | 0.21 |
| same meaning ~ meaning | 0.03 | 0.07 |
| gate edge ~ edge precision | 0.36 | 0.39 |
| gate-map AUC ~ purity | 0.50 | 0.73 |

- **Transfer AUC is the useful one.** It ranks *models* by purity well, but single maps only weakly. Even the truth reaches just 0.61, because a feature is missing from many photos inside its region.
  On real data the current model has 0.53 (`two_regions/screen.csv`), as low as the baseline here (0.52-0.54).
- **"Same meaning" failed.** The gate selects the photos it is judged on, which makes all components look alike. "Rent" is built on the same cosine, so it could probably be improved. It still helped.
- **Gate edge is weak.** It mostly shows whether the gate changes at the edge, not whether the feature does.
- These runs were also used for tuning, and the models differ a lot from each other, which makes the correlation over models look better.

## Is the made-up world like the real one?

The first version was too easy to locate (gate-map AUC 0.89, GeoScore 4,203), so the place signals were weakened once, looking only at the baseline.

| | near-copies | gate-map AUC | transfer AUC | home AUC | photos inside a map | var. expl. | GeoScore |
|---|---:|---:|---:|---:|---:|---:|---:|
| real, 15 regions (seed 10) | 20% (full run 31%) | 0.75 | 0.53 | 0.86 | 15% | 0.84 | 3,027 |
| made up, version used | 38% | 0.70 | 0.53 | 0.89 | 19% | 0.73 | 3,487 |

## What I would test next

1. Write the pass mark down, then compare on fresh worlds with 5+ seeds: current losses, current + countries, leak ring L1 rent, ordinary SAE with maps. Include the "easy", "hard", "many" and "few" worlds, none of which has a result in the calibrated version.
2. A penalty on near-copies, together with the leak loss. (`split`, which moves disagreeing regions to a redundant feature, did not clearly help the current losses: purity 0.38.)
3. Tune the baseline as hard as the rest (weight of the map loss, location loss). That was not done.
4. A world that doesn't suit the ordinary SAE so well, with graded features.
5. On real data, start with **current losses + countries for broad maps**: a small change that uses code we have. Drop it if transfer AUC for new people stays near 0.53, or if variance explained or GeoScore falls.

## How to use the world and the measures

    from minimal_world import WORLDS, Made, World
    from minimal_measure import Truth, measure
    made = Made(World(**WORLDS["medium"], seed=0), "cuda")   # or "cpu"
    truth = Truth(made)                                      # once per world
    summary, per_map = measure(model, truth, broad=128)

- `made`: `encodings`, `points`, `country`, `person`, `is_held` (new people), `presence` (photos x features), `regions(points)`, `directions`, `owner` and `centers` (the true places).
- `model` needs `sae` (a `GateSAE`) and `maps` (a `LevelPolygons`; `draw()` reads its parameters). `log_trust`, `map_values` and `place_scores` add a GeoScore. For features **without learned maps**, fit maps first as
  `train_sae_then_maps` in `minimal_train.py` does, and return a `SaeWithMaps`.
- Several variants: `sbatch minimal_job.sh <processes> --name <folder> --variants <file.json> --worlds medium --seeds 1 2` (GPU), or `minimal_cpu.sh` (CPU, 4-5 minutes per run on 8-12 cores). Finished runs are skipped.
- Seed 0 of "medium" has been used for tuning. Batches are 4,096 photos in `tune1` and 2,048 later. The baseline scores about the same with both.
- `minimal_table.py` prints all measures, `minimal_ceiling.py` the scores of the exact true regions, `minimal_tracking.py` the correlations.
- Results: `/home/sarun/orcd/scratch/osv5m-geosae/joint/minimal_maps/`, with `all_tuning_runs.csv` and one JSON and CSV per run in `truth/`, `tune1/`, `tune2/`, `tune3/`. `v0/` and `w1/` are the calibration.


## Definitions, fixed before any method was compared

**Drawn map:** where the map is above half of its own peak, on land cells about 110 km wide. **Components:** connected groups of at least 3 cells. A component is
*major* if it holds at least 10% of the map's photos. **True region** of a feature: where its rate is above half of its peak rate.
Each map is compared with the true feature whose region overlaps it most (IoU over photos). All photos are by people left out of training.

| measure | meaning | good |
|---|---|---|
| **purity** | share of the map's photos that lie in its true feature's region. Also by area | 1 |
| OR rate | among maps with 2+ major components: no single true feature holds over half of the photos of every component | 0 |
| meaning | share of the map (by photos) in components where the gate correlates more with its true feature's presence than with any other feature's | 1 |
| **completeness** | share of the true feature's places of which the map covers at least half. Splitting a feature by continent lowers this | 1 |
| **edge precision** | (rate just inside - rate just outside) / larger of the two. Rate: share of photos that show the true feature. Just: within 200 km of the map's edge | 1 |
| edge error | median distance from the map's edge to the true region's edge | 0 km |
| **recovery** | maps and true features paired one-to-one; mean IoU of the pairs. A map can't gain by copying another, or by staying tiny | 1 |
| near-copies | maps with IoU over 0.5 with another map | 0 |

Also: AUC of the paired gate for the feature's presence, cosine of directions, variance explained, GeoScore from Bayes on the maps.

**Without the truth** (possible on real data):

- **transfer AUC**: a linear detector of one component against its surroundings (1,000 km) is tested on another component against its surroundings. 0.5: they share nothing.
- **same meaning**: cosine, between two components, of (mean encoding of photos with the gate on) - (mean with it off), whitened.
- **gate edge**: edge precision with the mean gate in place of the true rate.
<!-- end -->

## Every run

World "medium", seed 0. One training run per row, so small differences mean nothing. Exact options are in `minimal_tune1.json`, `minimal_tune2.json`, `minimal_tune3.json` and `minimal_truth.json`.
Names: **k 16** at most 16 features on per photo; **k8** at most 8 learned-map features; **count** penalty on the number of regions; **no from-maps** without the loss that rebuilds the encoding from the maps;
**no location** also without the Bayes loss; **warm** map losses start after 30% of training; **truth** starts at the truth; **soft** see idea B; **really off** gives switched-off regions level 0 (this never
happened from a random start, so it equals the baseline). "-": no maps left to measure, or no GeoScore for this model. `A area 10` hit the job's time limit and has no result.

| run | variant | purity | OR rate | meaning | complete | edge | recovery | copies | var. expl. | GeoScore | transfer AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| truth | truth itself | 0.87 | 0.16 | 0.96 | 0.93 | 0.40 | 0.73 | 0.05 | 0.45 | 478 | 0.61 |
| truth | truth, no map loss | 0.67 | 0.53 | 0.64 | 0.70 | 0.36 | 0.51 | 0.13 | 0.82 | 3481 | 0.59 |
| truth | truth, current losses | 0.50 | 0.76 | 0.39 | 0.63 | 0.28 | 0.32 | 0.61 | 0.79 | 3485 | 0.56 |
| truth | truth, current, really off | 0.49 | 0.78 | 0.38 | 0.62 | 0.32 | 0.31 | 0.62 | 0.79 | 3488 | 0.55 |
| tune1 | ordinary SAE | 0.77 | 0.22 | 0.56 | 0.57 | 0.36 | 0.46 | 0.20 | 0.84 | - | 0.67 |
| tune1 | A gate L1 5 | 0.66 | 0.67 | 0.31 | 0.44 | 0.34 | 0.36 | 0.38 | 0.43 | 3459 | 0.56 |
| tune1 | B ring 300 share 0.8 | 0.59 | 0.73 | 0.25 | 0.45 | 0.35 | 0.34 | 0.62 | 0.78 | 3459 | 0.60 |
| tune1 | B country | 0.56 | 0.75 | 0.23 | 0.49 | 0.34 | 0.32 | 0.45 | 0.77 | 3484 | 0.57 |
| tune1 | A k 16 | 0.52 | 0.77 | 0.34 | 0.57 | 0.29 | 0.32 | 0.49 | 0.48 | 3509 | 0.58 |
| tune1 | B ring 300 | 0.54 | 0.84 | 0.21 | 0.51 | 0.35 | 0.31 | 0.49 | 0.77 | 3465 | 0.55 |
| tune1 | A area 3 | 0.55 | 0.79 | 0.30 | 0.42 | 0.32 | 0.30 | 0.41 | 0.63 | 3463 | 0.53 |
| tune1 | B ring 300 soft | 0.69 | 0.69 | 0.25 | 0.37 | 0.30 | 0.29 | 0.29 | 0.78 | 3467 | 0.55 |
| tune1 | A rent 5 | 0.46 | 0.87 | 0.25 | 0.51 | 0.25 | 0.28 | 0.52 | 0.71 | 3484 | 0.56 |
| tune1 | A gate L1 1 | 0.45 | 0.92 | 0.23 | 0.52 | 0.33 | 0.26 | 0.43 | 0.69 | 3486 | 0.54 |
| tune1 | two regions | 0.51 | 0.92 | 0.23 | 0.41 | 0.25 | 0.25 | 0.80 | 0.63 | 3485 | 0.55 |
| tune1 | A rent 1 | 0.43 | 0.88 | 0.25 | 0.52 | 0.31 | 0.25 | 0.61 | 0.72 | 3489 | 0.54 |
| tune1 | A split | 0.38 | 0.92 | 0.21 | 0.53 | 0.27 | 0.22 | 0.34 | 0.76 | 3483 | 0.53 |
| tune1 | baseline | 0.38 | 0.96 | 0.22 | 0.51 | 0.30 | 0.21 | 0.41 | 0.73 | 3495 | 0.54 |
| tune1 | A count 0.1 | 0.37 | 0.95 | 0.18 | 0.59 | 0.20 | 0.20 | 0.69 | 0.74 | 3482 | 0.54 |
| tune1 | honest | 0.31 | 0.95 | 0.22 | 0.58 | 0.24 | 0.17 | 0.21 | 0.79 | 3491 | 0.53 |
| tune1 | baseline long | 0.32 | 0.96 | 0.18 | 0.61 | 0.23 | 0.15 | 0.75 | 0.83 | 3482 | 0.54 |
| tune1 | A count 0.5 | 0.35 | 1.00 | 0.09 | 0.59 | 0.12 | 0.14 | 0.89 | 0.71 | 3468 | 0.54 |
| tune1 | inside 0.3 | 0.27 | 1.00 | 0.12 | 0.64 | 0.20 | 0.11 | 0.76 | 0.74 | 3504 | 0.53 |
| tune1 | inside 0.1 | 0.30 | 1.00 | 0.23 | 0.64 | 0.07 | 0.07 | 0.94 | 0.72 | 3492 | 0.53 |
| tune1 | honest inside 0.1 | 0.70 | 1.00 | 0.00 | 0.44 | 0.55 | 0.02 | 0.08 | 0.26 | 3378 | - |
| tune1 | honest inside 0.1 ring | - | - | - | - | - | 0.00 | 0.07 | 0.25 | 3323 | - |
| tune1 | honest inside 0.1 ring rent 1 | - | - | - | - | - | 0.00 | 0.06 | 0.25 | 3323 | - |
| tune2 | ordinary SAE | 0.77 | 0.31 | 0.64 | 0.68 | 0.35 | 0.53 | 0.15 | 0.84 | - | 0.64 |
| tune2 | leak ring L1 truth | 0.65 | 0.59 | 0.52 | 0.61 | 0.35 | 0.43 | 0.33 | 0.78 | 3485 | 0.59 |
| tune2 | leak ring L1 rent | 0.67 | 0.48 | 0.43 | 0.50 | 0.36 | 0.37 | 0.67 | 0.73 | 3459 | 0.62 |
| tune2 | leak ring L1 no location | 0.65 | 0.77 | 0.39 | 0.45 | 0.32 | 0.35 | 0.45 | 0.74 | 2644 | 0.58 |
| tune2 | leak ring L1 no from-maps | 0.60 | 0.76 | 0.32 | 0.51 | 0.30 | 0.33 | 0.48 | 0.74 | 3462 | 0.57 |
| tune2 | leak ring L1 | 0.58 | 0.73 | 0.42 | 0.52 | 0.32 | 0.33 | 0.42 | 0.73 | 3462 | 0.57 |
| tune2 | leak ring rent | 0.58 | 0.73 | 0.37 | 0.52 | 0.29 | 0.32 | 0.58 | 0.76 | 3467 | 0.58 |
| tune2 | leak ring | 0.46 | 0.91 | 0.30 | 0.52 | 0.33 | 0.27 | 0.24 | 0.76 | 3473 | 0.55 |
| tune2 | leak ring x5 | 0.86 | 0.13 | 0.35 | 0.33 | 0.32 | 0.22 | 0.41 | 0.35 | 3403 | 0.66 |
| tune2 | leak | 0.39 | 0.96 | 0.25 | 0.59 | 0.33 | 0.22 | 0.21 | 0.76 | 3481 | 0.54 |
| tune2 | baseline | 0.36 | 0.96 | 0.20 | 0.53 | 0.28 | 0.21 | 0.41 | 0.74 | 3496 | 0.52 |
| tune2 | really off | 0.36 | 0.96 | 0.20 | 0.53 | 0.28 | 0.21 | 0.41 | 0.74 | 3496 | 0.52 |
| tune3 | leak ring k8 rent no from-maps warm | 0.72 | 0.49 | 0.44 | 0.53 | 0.31 | 0.40 | 0.48 | 0.66 | 3522 | 0.62 |
| tune3 | leak ring k8 rent | 0.73 | 0.52 | 0.35 | 0.46 | 0.26 | 0.37 | 0.47 | 0.62 | 3503 | 0.60 |
| tune3 | leak ring L1 rent 3 | 0.69 | 0.38 | 0.38 | 0.50 | 0.38 | 0.37 | 0.66 | 0.73 | 3458 | 0.64 |
| tune3 | leak ring L1 rent warm | 0.58 | 0.67 | 0.45 | 0.56 | 0.32 | 0.36 | 0.48 | 0.75 | 3471 | 0.59 |
| tune3 | leak ring L1 3 rent no from-maps | 0.78 | 0.42 | 0.35 | 0.44 | 0.32 | 0.36 | 0.55 | 0.70 | 3448 | 0.60 |
| tune3 | leak ring k8 | 0.68 | 0.74 | 0.34 | 0.44 | 0.27 | 0.35 | 0.36 | 0.62 | 3490 | 0.57 |
| tune3 | leak ring k8 rent no from-maps | 0.75 | 0.55 | 0.41 | 0.44 | 0.31 | 0.33 | 0.52 | 0.61 | 3487 | 0.61 |
| tune3 | B country L1 rent | 0.62 | 0.82 | 0.29 | 0.44 | 0.33 | 0.33 | 0.53 | 0.74 | 3471 | 0.55 |
| tune3 | B country L1 | 0.60 | 0.82 | 0.29 | 0.40 | 0.43 | 0.32 | 0.45 | 0.74 | 3468 | 0.56 |
| tune3 | A broad k 8 | 0.55 | 0.78 | 0.36 | 0.55 | 0.39 | 0.32 | 0.54 | 0.53 | 3494 | 0.57 |
| tune3 | B country rent | 0.57 | 0.85 | 0.27 | 0.48 | 0.27 | 0.32 | 0.38 | 0.76 | 3473 | 0.54 |
| tune3 | B country broad k 8 | 0.56 | 0.77 | 0.37 | 0.46 | 0.37 | 0.31 | 0.49 | 0.56 | 3518 | 0.55 |
