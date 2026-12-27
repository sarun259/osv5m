# GeoSAE: what was tried and what happened

Handoff for an agent with no context. State as of 2026-12-27, about 18:50. Read the root `CLAUDE.md` first; its hard rules
(never touch the test split or `val/`, never push to `main`, no photos or weights in git) apply here.

**Where things are.** Code: `~/osv5m/scripts/geosae*` in the main checkout, uncommitted. Outputs:
`~/orcd/scratch/osv5m-geosae/`; every path below without a `.py` or `.sh` ending is relative to that folder.

## 1. The idea and where it stands

An ordinary SAE learns features that reconstruct an image encoding. A **GeoSAE** also asks each feature to match a simple
map of the world ("high in deserts, low elsewhere"), and the map is learned too. The user's goals:

1. features that are geographically meaningful and concrete, e.g. one that matches the world's deserts
2. features the ordinary SAE does not find, including granular clues (a rare plant, one region's look)
3. confidence that the method beats an ordinary SAE. The details (5 polygons, etc.) are free to change

**Status**

- GeoSAE features beat same-width ordinary SAEs at detecting climates and places. Training on shuffled locations removes
  the advantage, so it comes from real geography. It holds on fresh training seeds.
- Best confirmed design: **half broad trained maps, half small fixed maps, "half local" loss** (section 5).
- Best design so far, **one tuning seed only: 512 broad maps + 1,536 fixed 250 km disks** (section 6). Its final seeds and a
  check for camera shortcuts were unfinished at the time of writing.
- Not achieved: one complete "desert" feature (Australia is usually missing), or many features that are clearly one specific
  clue. Photos mostly show "looks like this region".
- Reconstruction is worse than an ordinary SAE's: about 85% of variance explained against 90-91%.

## 2. Setup

**Data** (`data/`): 1,024-dimensional encodings from the published OSV-5M model. 392,112 training photos (at most 600 per
320 km cell) and 139,303 evaluation photos, one per held-out driving sequence. Scores use a balanced 40,986 of those unless
noted. No photo or sequence is in both sets, but places are shared: 37% of evaluation photos are within 1 km of a training
photo and 95% within 10 km.

**Model** (`GateSAE` in `geo_sae.py`): feature = sigmoid gate x learned size. "Tied" means the gate looks along the same
direction that the feature adds to the reconstruction. Loss = reconstruction + mismatch between gate and map
(cross-entropy / entropy of the map) + reconstruction using the maps in place of the gates.

**Metrics**

| name | meaning |
|---|---|
| climate AP | average precision of the best single feature for a climate or similar concept. The feature is picked on half the evaluation photos and scored on the other half |
| primary | mean of (2 AUC - 1) and map IoU, both computed *within* continents, over 9 climates |
| small / larger AP | best-feature AP on 147 countries, provinces, climate areas and plant boxes that a supervised probe can detect (AP >= 0.6). Small (69) = under 0.4% of training photos |
| own spot AUC | how well a small feature separates its spot from the rest of its country |
| spots 250 / 50 km | the same on fixed disks shared by all models, using each model's best feature |
| distinct | effective number of different maps |
| var. expl. | variance explained on evaluation photos |

**Traps**

- **AP is not comparable between sections 3 and 4+.** Section 3 averages 20 concepts, later sections 9 climates.
- **AUC within continents is weak evidence of geography.** A shuffled-location model scores .785, against .789-.810 for real ones.
- **"Distinct", map counts and "areas found" are not quality measures.** Small fixed maps get them for free, shuffled or not.
- **Wider models have more features to pick from**, so compare at equal width.
- **Evaluation photos were used for tuning too.** Only the training seeds are fresh in "final" runs. The official test split is untouched.
- **The supervised probe is a reference, not a ceiling.** The newest models pass its level on some small places.

## 3. First designs (20 concepts, 1,024 features unless noted)

| design | AP | var. expl. |
|---|---:|---:|
| ordinary SAE, k = 32 / 128 / 512 | .449 / .469 / .468 | .81 / .90 / .965 |
| older ordinary SAEs, 8,192 features, k = 16 / 32 / 64 | .410 / .449 / .466 | .77 / .83 / .88 |
| squared-error map loss | .507 | .53 |
| gate, untied | .543 | .81 |
| **gate, tied, 5 polygons** | **.557** (other seeds .546, .546) | .82 |
| same, k = 128 | .575 | .76 |
| same, shuffled locations | .290 | .87 |
| same, frozen random maps | .409 | .85 |
| supervised probe | .717 | - |

- **Tying matters for meaning.** It makes all regions of one map share a visual direction. Untied maps can be arbitrary
  unions of places, each recognized separately.
- **Number of polygons:** 2 / 5 / 10 gave .558 / .557 / .539. Only 256 features gave .473.
- **Synthetic data:** `synthetic.py` is too easy to rank designs. `geosae_location/benchmark.py` is the harder benchmark. It was
  partly calibrated on real scores, so treat real data as the stronger evidence.
- **Novelty:** on their own maps, 83% of tied features beat every old SAE feature (median AP .85 against .55). 28 maps have
  own AP >= .8 while the best old feature has <= .4. This favors the GeoSAE, whose maps were built for its own features.
- **Unseen countries** (`transfer/`): AUC .70, against .59-.62 for SAEs and .68 for frozen random maps. No shuffled control was
  run, and the margin over random maps is small, so don't lean on this.
- **Locating a photo by overlapping its "on" maps:** 611 km median error. Frozen random maps did better, 475 km.
- **Erasing continent information first:** AP fell to .488, worldwide AUC was unchanged (.81 against .80). Dropped.

**Width** (one seed; k grows with width where shown)

| | 1,024 | 4,096 | 8,192 | 16,384 |
|---|---:|---:|---:|---:|
| tied, AP (k) | .550 (512) | .571 (512) | .572 (1,024) | .568 (2,048) |
| ordinary SAE, AP (k = 128) | .474 | .467 | .461 | .467 |

Gains stop by about 4,096. At equal width and k (16,384 and 512) variance explained is .893 against the SAE's .976.

**Punishing "on outside the map" more than "off inside it"** (`inside_weight`, one seed, k = 128)

| weight on "off inside" | on photos that are inside the map | AP | var. expl. |
|---:|---:|---:|---:|
| 1 | 85% | .572 | .76 |
| 0.3 | 94% | .562 | .71 |
| 0.1 | 98% | .513 | .68 |
| 0.03 | 99% | .476 | .64 |

**Map size penalty** (with weight 0.3, one seed)

| penalty | AP | median photos per map | of 516 areas, IoU >= .4 | small AP | larger AP |
|---|---:|---:|---:|---:|---:|
| none | .562 | 8.8% | 27 | .12 | .27 |
| area, 3 | .562 | 6.2% | 38 | .12 | .32 |
| area, 10 | .536 | 4.5% | 54 | .17 | .44 |
| photo count, 3 | .548 | 4.3% | 57 | .17 | .46 |

Strong penalties help medium places, not tiny ones.

## 4. Map network, redundancy, sparsity

**Map network** (`location/`, code in `geosae_location/`; seeds 2-4). The winner has 15 smooth regions, each with its own level, and computes the
map loss *within each continent*. It is called "broad" or "usual" below.

| design | primary | map IoU | AP | pieces per map | distinct | var. expl. |
|---|---:|---:|---:|---:|---:|---:|
| **15 levels, per continent** | **.486** | .352 | .543 | 8 | 36 | .851 |
| same, shuffled | .352 | .134 | .334 | 23 | 11 | .898 |
| 5 polygons | .444 | .309 | .519 | 6 | 22 | .821 |
| ordinary SAE, k = 128 | .382 | .291 | .405 | 40 | 69 | .903 |

- Per-continent loss and more regions give most of the gain. Smooth edges and separate levels alone barely matter.
- At 4,096 features and k = 512 (one seed) the gap shrinks: .468 against .420, and map IoU is no better (.330 against .344).

**Redundancy** (`redundancy/`, code in `geosae_redundancy/`; seeds 30-33). 57% of features have a near-copy map (IoU > 0.5).

| design | primary | near-copies | distinct | IoU with 86 named areas |
|---|---:|---:|---:|---:|
| baseline | .496 | 57% | 36 | .327 |
| penalize near-copies only | .482 | 4% | 42 | .331 |
| penalize all correlation | .452 | 5% | 61 | .378 |
| ordinary SAE | .402 | 13% | 70 | .391 |

- Neither penalty is worth adopting. The stronger one works by shrinking maps, and no new concepts appeared.
- Copies form during training, driven by the map loss.
- Australia's desert usually has its own separate feature. The world's deserts are split across features, not lost.
- About 16% of features failed: faint maps covering much of the world.

**Random masking instead of TopK** (`masking/`, code in `geosae_masking/`; mostly 2 seeds, the last runs were stopped for higher-priority work). The hope was
orthogonal features. In "overlap", 0 is orthogonal and about 1 is random directions.

| design | overlap | primary | distinct | var. expl. |
|---|---:|---:|---:|---:|
| TopK, k = 512 | 3.3 | .490 | 36 | .854 |
| no TopK, no mask | 3.3 | .483 | 36 | .848 |
| keep a random 75% / 50% / 25% | 5.0 / 7.1 / 10.4 | .491 / .469 / .503 | 41 / 39 / 33 | .75 / .66 / .52 |
| TopK + orthogonality penalty 0.1 | 0.2 | .502 | 32 | .856 |
| `scaled relu`, no TopK | 1.2 | .480 | 55 | .886 |

- **Masking makes directions less orthogonal**, because it rewards spare copies. It also hurts reconstruction.
- **TopK does nothing here:** only about 76 gates are on, far below k = 512.
- **A direct penalty gives near-orthogonality for free**, but the maps are no more distinct.
- **A narrow SAE without sparsity does not become orthogonal** (overlap 3.7 to 7.7 at 512 to 64 features). Forcing exact
  orthogonality lowers primary at widths of 256 and up (.40-.44 against .48-.50).
- `scaled relu` (relu of the projection x learned multiplier, in place of the gate) is worth a proper test: more distinct maps, better
  reconstruction, similar primary. Few seeds.

## 5. Granularity: small fixed maps

**Diagnosis** (`map_report/`). Together the features locate a photo about as well as the raw encoding (189 against 181 km
median error), but individual maps are coarse. They fall into 36 families, mostly cover 3% of photos or more, and match
28 of 516 small areas. Clues such as south Florida palms are missed although a probe finds them in the encodings.

**Cause** (`start_small.py`, one run each). Maps started on 66 missed places grew from 0.3% to 5% of photos and lost the place
(median AP under .01). Kept fixed, they reached about .69 (probe .73). Likely reason: widening a map lowers the loss more easily than
learning the clue.

**Final comparison** (`grow_maps.py`, `run_grow.py`, results in `grow/`; seeds 20-22, 1,024 features). Small maps are 250 km
disks, spread evenly and never changed.

| design | primary | climate AP | small AP | larger AP | own spot AUC | var. expl. |
|---|---:|---:|---:|---:|---:|---:|
| ordinary SAE, k = 128 | .396 | .425 | .243 | .443 | - | .903 |
| broad only | .479 | .537 | .123 | .316 | - | .853 |
| small fixed only | .316 | .481 | .504 | .646 | - | .694 |
| 512 broad + 512 small | .470 | .493 | .443 | .656 | .766 | .849 |
| same, shuffled | .352 | .342 | .048 | .145 | .502 | .906 |
| **512 + 512, half local** | **.473** | .499 | **.512** | **.680** | **.810** | .849 |
| same, shuffled | .353 | .342 | .054 | .147 | .506 | .908 |
| 512 + 512, fully local | .490 | .521 | .164 | .316 | .846 | .915 |

Seed-to-seed standard deviation of primary is .002-.026.

- **"Local"** compares a small feature's spot only with the rest of its country. "Half local" averages that with the
  whole-world comparison. Fully local features fire on about 22% of photos elsewhere, so they are useless on their own.
- **Did not work:** unlocking the small maps later in training (small AP .28), and growing a map only into places where its feature
  already works (small AP .28-.46, climates barely improve). The runs named "guarded" in `grow/tune*` had a bug that
  grew maps into empty sea; "guarded 2" is fixed.

**Photo checks** (`figures_with_photos/`, never commit)

- **10 random small features:** one clear clue (red dirt roads and villages, Sierra Leone), one probable (green New Zealand
  hills). The rest show a general regional look. Half local gave no new specific clues.
- **5 older broad features:** one clear theme (northern forest).
- **Caveat:** fixed-map features are close to supervised place detectors. We choose the places; the model only learns how to
  recognize them.

## 6. In progress: more, smaller and other shapes of map

`many_small.py`, `run_many.py`, `many.sh`; results in `many/`. 512 broad maps plus fixed small ones, half local. **Tuning
seed 10 only.** Named plants and places are best-feature AP.

| small maps | features | primary | climate AP | small AP | larger AP | spots 250 km | spots 50 km | saguaro | Joshua tree | redwoods | Florida |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 km x512 | 1,024 | .468 | .449 | .646 | .559 | .887 | .900 | .82 | .28 | .60 | .78 |
| **250 km x1536** | 2,048 | .481 | .475 | .732 | .634 | .903 | .906 | .82 | .60 | .68 | .83 |
| mixed sizes x1536 | 2,048 | .459 | .463 | .749 | .592 | .863 | .908 | .51 | .29 | .60 | .74 |
| 250 km x3584 | 4,096 | .464 | .490 | .750 | .640 | .904 | .913 | .82 | .65 | .70 | .83 |
| mixed sizes x3584 | 4,096 | .466 | .477 | .754 | .620 | .894 | .916 | .82 | .54 | .60 | .78 |
| k-means cells x3584 | 4,096 | .473 | .455 | .765 | .611 | .880 | .932 | .82 | .49 | .58 | .71 |
| ordinary SAE, k = 128 | 2,048 | .397 | .413 | .312 | .422 | .738 | .778 | .61 | .28 | .32 | .57 |
| ordinary SAE, k = 128 | 4,096 | .407 | .406 | .368 | .432 | .738 | .734 | .65 | .34 | .20 | .55 |

- **More 250 km disks help up to about 1,536**, then little changes.
- **Tiny circles and cells do not clearly beat 250 km disks.** Features for 25-50 km spots rank photos well (AUC about .93) but
  almost never switch on, even at home, so they fail as on/off features. 250 km features are on for about 27% of home
  photos, and about 75% of the photos they are on for are at home.
- **Small AP jumped from .51 to .65 at the same width as section 5, cause unknown.** Two things changed together: exact
  loss normalizers with much lower floors (the old floors under-weighted small maps), and disks placed only where at least 50
  photos exist. Larger AP and climate AP fell.
- Own spot AUC here uses all evaluation photos, so it is not comparable with section 5.

**Unfinished when this was written.** Another Claude session ("Geographic SAE feature regularization") was running these. Check
the files first.

1. **Final seeds 20-22**: 250 km x1536 (chosen as the main design before running), its shuffled control, mixed x1536, cells
   x1536, 250 km x512, ordinary SAE 2,048. Results go to `many/final-scores-part*.csv`, log `many/final.log`.
2. **Camera check** (`contributors.py`, not yet run). A small feature might recognize one contributor's camera or car instead of
   the place. The script compares contributors with and without training photos in a spot. It needs `creator_id` from
   the official `train.csv`, downloading to `external/osv5m_train_csv/` (complete at 2,915,296,639 bytes).
   **`data/train_extra.parquet` and `data/evaluation_extra.parquet` came from a partial download and are mostly empty.**
   Unless they are newer than the finished CSV, rebuild them by joining it on `id`.

## 7. Suggested next steps

1. Finish the two items above. If features fail on unfamiliar contributors, the small-place results need rethinking.
2. Find out what caused the jump in section 6.
3. Let a small feature stay off for most of its spot (low `inside_weight` for fixed maps) and give each spot several features,
   so each can specialize in one clue. Judge by photos and by how often it is at home when on.
4. Link features that respond to the same thing on different continents, to get one complete desert feature.
5. Use the unused `train.csv` columns (land cover, soil, road index, distance to sea) as independent concept labels.
6. Confirm on untouched data. Only the user can approve using the test split.

## 8. Practical notes

- **Running:** from `scripts/geosae`, `JOB=<slurm id> PARTS=4 LOG=<name> bash many.sh --variants v_many_a.json --seeds 10`. It attaches
  to an existing allocation (`squeue -u $USER` shows it). Pass `-n1` to any `srun` you write, or it may start several copies.
- **GPU memory:** four training processes fit on one L40S. Overlapping launches ran out of memory.
- **Speed:** keep `torch.compile` on the map network; without it the maps are about 12 times slower.
- **Photos:** each one is read out of a large tar, so photo grids take minutes. Draw few.
- **Seeds already used:** tuning 10-11; finals 2-4 (map network), 12-13 (masking), 20-22 (small maps), 30-33 (redundancy).
