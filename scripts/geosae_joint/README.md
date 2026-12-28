# Joint training of CLIP and a GeoSAE: start here

Work done 2026-12-27 and 28. This page is the overview. The details are in [RESULTS.md](RESULTS.md) (first experiments),
[HEDGING.md](HEDGING.md) (turning probabilities into a guess), [FULL_RUN_PLAN.md](FULL_RUN_PLAN.md) (fixed before any test data was
downloaded) and [FULL_RUN_RESULTS.md](FULL_RUN_RESULTS.md) (the generated test tables).
What came before is in [../geosae/EXPERIMENTS.md](../geosae/EXPERIMENTS.md).

## Answer

**Our model beats the published OSV-5M model on half of the official test set, but the maps are not shown to be the reason.**
A plain classifier trained on the same photos does as well or better.

GeoScore on the same 105,521 test photos (0 to 5,000, higher is better):

| how the guess is made | ours (maps) | plain softmax | ours minus softmax |
|---|---:|---:|---:|
| **hedged, T = 2 (chosen before the test)** | **3684** | 3601 | +83 [64, 103] |
| hedged, T = 1 | 3718 | 3784 | -67 |
| not hedged, most likely place | 3694 | 3794 | -99 |
| published model | 3355 | | |

- **Planned main comparison:** ours at T = 2 minus the published model is **+329, 95% interval [279, 379]**.
- **The published model is still better at very fine guesses:** 38.2% of its guesses are within 100 km, against 28.6% for ours at T = 2.
  Its city accuracy is 6.1% against 2.3%. Both of our models can only name one point per cell, and cells are about 160 km wide.
- No interval was computed for the last two differences between ours and softmax. Differences were rounded after subtracting.

## The question

CLIP turns a photo into 1,024 numbers, its *encoding*. A **sparse autoencoder (SAE)** re-describes an encoding with many features, few of them on at
once. A **GeoSAE** also gives every feature a map of the world, and asks the feature to be on for photos taken inside its map.

If features have maps, they can locate a photo: combine the maps of the features that are on. We asked:

1. Does that work well if we use Bayes' rule and train for it?
2. Does it help to train CLIP's last layers ("blocks") at the same time, instead of leaving CLIP frozen?

## The model

    log P(place | photo) = log prior(place) + sum over features f of  trust_f * map_f(place) * (L_f(photo) - b_f)  + constant

- `L_f(photo)`: the feature's log-odds that this photo lies inside its map. `b_f`: the same log-odds before seeing the photo.
  So the bracket is the evidence the photo adds.
- `map_f(place)`: between 0 and 1. Evidence only counts for places on the map.
- `trust_f >= 0`: learned. Overlapping maps repeat the same evidence, and adding it up in full would count it twice.
- `prior(place)`: how often training photos come from that place.

There are 2,432 features: 512 broad maps that are learned, and 384 medium and 1,536 small ones that are fixed. The fixed ones come from *k-means*, which
groups training locations into compact cells.
The **Bayes loss** rewards a high probability at the true place. It is added to the usual GeoSAE losses (rebuild the encoding, match the maps).

**The softmax baseline** has one weight vector per place and no maps or SAE.

**GeoScore** of a guess is 5000 * exp(-distance / 1492.7 km). A perfect guess gets 5,000.

## First experiments: which parts help

**Contributor leakage changed how we test.** 93% of our usual held-out photos were by people who also have training photos within 25 km. A model can
do well there by recognizing someone's camera or roads. So we left whole people out of training and tested on their photos.
Scores fell by about 1,000 GeoScore, and some improvements disappeared.

GeoScore on new people (29,782 photos by 1,783 people, mean of three training seeds, no hedging):

| | CLIP frozen | last block trained |
|---|---:|---:|
| GeoSAE without the Bayes loss | 2676 | 2803 |
| GeoSAE with it | 2856 | 2884 |
| plain softmax | 2840 | 2826 |

- **The Bayes loss does most of the work:** +179 [100, 261] with CLIP frozen.
- **Joint training adds a little:** +27 [13, 41] over the frozen model.
- **Maps beat the softmax here,** by 58 [36, 75] when both train CLIP's last block. With about twice as many photos to train on, the lead was 26 [7, 44],
  and it was -22 [-59, 15] when every person counts equally.
- **Small k-means maps and broad maps work best together.** The small ones carry most of the evidence, but we chose those cells ourselves. Those features are
  close to supervised place detectors, not discoveries.

## Hedging: from probabilities to one guess

If a photo is 45% likely to be in one place and 28% in a region elsewhere, which point should we name? We pick the place with the best *expected GeoScore*:

    guess = the place c that maximizes  sum over places y of  P(y)^(1/T) * exp(-distance(c, y) / 1492.7 km)

**T** flattens the probabilities. T = 1 leaves them alone, and T = 2 trusts the model less.

- **For new people, T = 2 helped:** +109 [85, 133] over the most likely place. For familiar people it did not: -6 [-15, 1].
- **Averaging coordinates is worse for GeoScore.** The average of two likely places is often somewhere unlikely. The average of the top 5
  lost 23 points for new people and 83 for familiar ones.
- **A center can still be right for another goal.** The geometric median gave a smaller mean distance, but that gain disappears when each
  person counts equally.

## The full run

- **Training data:** the official train split, except 205 people kept out to watch for problems. 9.2 million draws of 4.80 million different photos.
- **Sampling:** a region with n photos gets draws in proportion to sqrt(n), at most 4 per photo. So the US and Europe don't drown out the rest.
- **Training:** first the GeoSAE on saved encodings, then everything together with CLIP's last **two** blocks. The softmax saw the same draws
  and trained CLIP the same way. Each took about 4.5 hours on one L40S GPU.
- **Test half:** drives (photo sequences) were split by a hash of their id. We scored one half, 105,521 photos by 4,172 people.
  **The other 104,601 photos are reserved: don't decode, score or summarize them.**
- **Check of the scoring:** the published model gets 3355 on our half. The paper reports 3361 on the full test set.

GeoScore, split by whether the photographer is in our training data:

| | photos | people | ours, T = 2 | softmax, T = 2 | ours, T = 1 | softmax, T = 1 | published |
|---|---:|---:|---:|---:|---:|---:|---:|
| in training | 103,336 | 3,830 | 3707 | 3625 | 3742 | 3811 | 3382 |
| not in training | 2,185 | 342 | 2571 | 2470 | 2562 | 2519 | 2069 |

## What we conclude, and what we don't

- **Better than the published model on this half: yes.** The softmax beats it too, so that gain comes from things both of our models share,
  such as the data, the sampling and training CLIP. We did not test which.
- **Maps better than a softmax: not shown.** Ours leads only at T = 2. Each model's best score favors the softmax, 3794 against 3718.
  That last comparison was made *after* seeing the test results, so it is a description and not a clean test.
- **T = 2 was a poor choice for this test.** 98% of the photos are by people who are also in training, and hedging that much helps mainly on new people.
  It cost the softmax 193 points and ours 11.
- **Maps may help on new people.** On the 2,185 test photos by people not in training, ours leads by 101 [31, 169] at T = 2.
  But train photos by the people we kept out (191 of the 205 were scored) don't clearly agree: there ours ends 11 ahead at T = 2 and 25 behind at T = 1.
- **One run per model.** The intervals come from resampling contributors. They say nothing about how much a second training run would differ.
- **The scored half is no longer untouched.** Choosing settings by its results makes later scores on it optimistic.

## Mistakes worth knowing

- **Low-precision matrix products corrupted distances.** `torch.set_float32_matmul_precision("high")` lets the GPU use a format with errors near 0.001.
  In the cosine of an angle on the globe, that is hundreds of km. The first sweeps were ruined and redone.
- **The test tars on Hugging Face are defective.** Those in `osv5m/osv5m-wds` hold 1,115 photos twice and lack 2,094. We used the zips in
  `osv5m/osv5m`, which match `test.csv`. We found this by comparing ids, before opening a photo.
- **The usual held-out set was contaminated** by familiar people, as described above. Earlier GeoSAE and SAE scores have not been rechecked for this.

## Code this needs that is not in the repo

**A fresh clone will not run.** `common.py` imports older code by absolute path from `/home/sarun/osv5m/scripts`, and 18 of those files are not committed:

- `scripts/geosae/`: `concepts.py`, `continents.py`, `geo_sae.py`, `grow_maps.py`, `local_scores.py`, `many_small.py`, `map_report.py`, `plot_maps.py`,
  `polygon_regions.py`, `real.py`, `run_many.py`, `scoring.py`, `synthetic.py`
- `scripts/geosae_location/`: `level_maps.py`, `map_families.py`, `metrics.py`, `run_real.py`, `trainer.py`

This list follows imports of imports. It also uses three committed files from there: `scripts/sae/sae.py`, `scripts/sae/train_sae.py` and `scripts/encoding/encode_train.py`.
`full_model.py` mentions a `check_full.py`, which is not in this folder.

## How to rerun

The job scripts contain absolute paths to this worktree and to the folders below. The Python environment is `~/envs/osv5m`.

**Full run, on a login node:**

    cd /home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint
    bash full_submit.sh        # both models and their evaluations

As things stand, its jobs train and score nothing: finished models and finished scores are skipped. To train again under a new name, which does not touch the test set:

    sbatch --job-name=geofull_maps2 full_train.sh maps maps2        # or: softmax softmax2

This repeats the same draws and the same seed 0 (`SHARED` in `full_train.py`), so change the seed there to measure run-to-run variation.
`full_data.py` made the sample and `full_split.py` the test halves. Both refuse to overwrite their output.

**First experiments,** inside an existing GPU allocation, for seeds 20, 21 and 22:

    JOB=<slurm id> bash final.sh 20
    JOB=<slurm id> bash final_more.sh 20
    JOB=<slurm id> bash run.sh final_compare final_compare.py --exclude_seed 10

They need a 414 GB cache in `/tmp` on the GPU node, built by `build_tokens.py` (see its docstring).

## Where everything is

Nothing here is in git except the first row. Scratch is not backed up. **PRIVATE** means it contains street photos: never commit or publish it.

`J` = `/home/sarun/orcd/scratch/osv5m-geosae/joint`

| what | absolute path | street photos? |
|---|---|---|
| code and write-ups | `/home/sarun/osv5m/.claude/worktrees/geosae-summary/scripts/geosae_joint/` | no |
| **Full run** | | |
| **test scores / differences** | `J/full_run/test_results.csv`, `J/full_run/test_differences.csv` | no |
| generated report, plan | `J/full_run/FULL_RUN_RESULTS.md`, `J/full_run/FULL_RUN_PLAN.md`, `J/full_run/plan_before_download.md` | no |
| guesses per photo (with contributor ids: don't publish) | `J/full_run/test/maps.parquet`, `J/full_run/test/softmax.parquet`, `J/full_run/test/published.parquet` | no |
| final checkpoints | `J/full_run/maps/last.pt`, `J/full_run/softmax/last.pt` | no |
| checkpoints before CLIP was trained | `J/full_run/maps/stage1.pt`, `J/full_run/softmax/stage1.pt` | no |
| scores during training | `J/full_run/maps/monitor.csv`, `J/full_run/softmax/monitor.csv` | no |
| ids of the test halves | `J/full_run/test_scored_ids.parquet`, `J/full_run/test_reserved_ids.parquet` | no |
| sampled photos and candidate places | `J/full_run/prepared.pt` | no |
| logs, job ids | `J/full_run/logs/`, `J/full_run/chain.txt` | no |
| tests before the run | `J/full_run/dev/` | no |
| **First experiments** | | |
| final comparison | `J/final_compare.csv` | no |
| Bayes formula on finished models | `J/posthoc.csv` | no |
| map kinds compared | `J/kinds_s20-part0.csv`, `J/kinds_s21-part0.csv`, `J/kinds_s22-part0.csv` | no |
| do features mean something? | `J/feature_check_20.csv`, `J/feature_check_21.csv`, `J/feature_check_22.csv` | no |
| final checkpoints | `J/final_s<seed><f, t, j or m>/`, seeds 20-22 (frozen, tuned softmax, joint, more photos) | no |
| tuning runs | `J/tune*`, `J/tuned*`, `J/people*`, `J/robustness-*.csv` | no |
| broken by low precision, don't use | `J/tf32_bug/` | no |
| logs | `J/logs/` | no |
| **Hedging** | | |
| scores and differences | `J/hedge_test.csv`, `J/hedge_differences.csv`, `J/hedge_curves.csv` | no |
| choice of settings, side runs | `J/hedge_fit_maps.csv`, `J/hedge_fit_softmax.csv`, `J/hedge_train.csv`, `J/hedge_train/` | no |
| guesses anywhere on Earth | `J/hedge_anywhere_*`, `J/hedge_quality.parquet` | no |
| figures | `J/hedge_curves.png`, `J/hedge_by_information.png` | no |
| **Sites and photo figures** | | |
| site: how the model decides, photo by photo | `J/figures_with_photos/site/index.html` | **PRIVATE** |
| same site with hedged guesses | `J/figures_with_photos/site/index_hedged.html` | **PRIVATE** |
| same site with guesses anywhere | `J/figures_with_photos/site/index_hedged2.html` | **PRIVATE** |
| figures with photos | `J/figures_with_photos/*.png` | **PRIVATE** |
| **Inputs** | | |
| train photos | `/home/sarun/orcd/scratch/osv5m-wds/train/` | **PRIVATE** |
| test photos, **both halves mixed** | `/home/sarun/orcd/scratch/osv5m-wds/test_zips/` | **PRIVATE** |
| test labels of both halves, defective test tars | `/home/sarun/orcd/scratch/osv5m-wds/test/` | **PRIVATE** |
| CLIP encodings of the train photos | `/home/sarun/orcd/scratch/osv5m-encodings/` | no |
| balanced subset used by the first experiments | `/home/sarun/orcd/scratch/osv5m-geosae/data/` | no |
| official `train.csv` | `/home/sarun/orcd/scratch/osv5m-geosae/external/osv5m_train_csv/train.csv` | no |

`J/peer_key` is a random key that two nodes used to exchange cached data. Don't commit it.

## Branches

Work added after this page was first written. Every branch starts from `geosae-summary` and changes different files, so they can be merged in any order.

| branch | what it has | status | headline |
|---|---|---|---|
| `geosae-summary` | everything described above | finished | +329 [279, 379] GeoScore over the published model; maps not shown to beat a softmax |
| `geosae-full-run-extras` | website of the full run (`full_site*`), redundancy check (`redundancy_check.py`) | finished | the 512 broad maps are nearly redundant for location, see below |
| `geosae-two-regions` | broad maps with 2 regions instead of 15 (`two_*`, [write-up](https://github.com/sarun259/osv5m/blob/geosae-two-regions/scripts/geosae_joint/TWO_REGIONS.md)) | finished | 2 regions don't work as well: -13 [-22, -4] GeoScore, and 80% of those maps contain a huge blob (89% with 15) |
| `geosae-finer-cells` | 25 to 160 km cells instead of 160 km (`finer_*`, [plan](https://github.com/sarun259/osv5m/blob/geosae-finer-cells/scripts/geosae_joint/FINER_PLAN.md)) | **training; final results pending** | on held-out train photos only: maps 3907 -> 4123, softmax 3999 -> 4196 |

**Redundancy check.** Drop maps, fit the trust weights again, and score 8,000 train photos by people left out of training (hedged, T = 1; one run, no intervals):

| maps kept | GeoScore |
|---|---:|
| all | 3741 |
| without the 512 broad maps | 3710 |
| without broad near-copies (IoU over 0.5; 431 of 512 left) | 3735 |
| without all 1,920 small cells | 3471 |

On photos the model was trained on, dropping the broad maps costs nothing (4500 both times).

Results, with `J` as above:

- website: `J/figures_with_photos/full_run_site/index.html`. **PRIVATE: contains street photos.**
- redundancy check: `J/full_run/redundancy_check.csv`
- two regions: `J/two_regions/` (`final.csv`, `final_differences.csv`, `final_rates.csv`, figures)
- finer cells: `J/finer_run/`
