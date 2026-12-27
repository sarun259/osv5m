# OSV-5M train encoding results

The published `osv5m/baseline` model was run over all 4,894,684 OSV-5M **train** images on the MIT
Engaging cluster. Features and predictions were saved for training geolocation heads.

## Scores

**These are TRAIN images, which the published model probably trained on.** The numbers below are
therefore an optimistic ceiling, not a measure of generalisation. The test split was never
downloaded or read.

Published model on 4,894,684 TRAIN images (it may have trained on these):

|                   | all images equal | density weighted |
| ----------------- | ---------------: | ---------------: |
| geoscore          |         4721.862 |         4357.013 |
| distance_km       |          190.994 |          672.341 |
| correct_country   |            0.932 |            0.870 |
| correct_cell      |            0.635 |            0.662 |
| within_1_km       |            0.030 |            0.025 |
| within_25_km      |            0.721 |            0.613 |
| within_200_km     |            0.892 |            0.799 |
| within_750_km     |            0.958 |            0.874 |
| within_2500_km    |            0.986 |            0.933 |

The second column uses the repo's density weighting (`1 / density^0.75` over a 100x100 lat/lon
grid), so heavily photographed areas count for less.

The 10-shard check beforehand scored 4750.730 GeoScore and 0.951 country accuracy on 100,000
images, close to the laptop sample (~4,800 and 96%). Scores on the full set are slightly lower, as
expected for worldwide coverage.

## Run details

| | |
| --- | --- |
| GPU | 1x NVIDIA L40S (48 GB) |
| CPU / memory | 16 cores, 64 GB |
| Throughput | 580-583 images/s (steady) |
| Encode time | 2 h 19 min wall clock for the full job (480 shards encoded + scoring + merge) |
| Partition | `mit_preemptable` with `--requeue` (never actually preempted) |
| Commit | `986ef58` plus the `encode_train.sh` fix described below |

The 10-shard check ran separately in 3 min 38 s, so 10 of the 490 shards were already finished and
skipped when the full job started.

Shard download: 490 `.tar` files, 307 GiB, in 43 min at ~115 MB/s as an `mit_preemptable` CPU job.
Compute nodes do have internet access, so no special transfer method was needed.

## Where the files are

All outputs are under `~/orcd/scratch/osv5m-encodings`:

- `shards/` — 490 `.parquet` files and 490 `_features.npy` files (per-shard intermediates)
- `train_features.npy` — float16, shape (4894684, 1024), 9.3 GiB; open with `np.load(..., mmap_mode="r")`
- `train_metadata.parquet` — 4,894,684 rows, 333 MiB; row *i* matches row *i* of the features

The downloaded WebDataset shards are at `~/orcd/scratch/osv5m-wds/train` (490 `.tar`, 307 GiB) and
were left in place.

Note that scratch is not backed up, and is deleted after 6 months without a login.

## Problems hit and what changed

**The `miniforge` module default moved to Python 3.14.** The venv was built for Python 3.12, and
`module load miniforge` now resolves to `miniforge/26.7.2-0` (Python 3.14.7). Fixed by pinning the
module to `miniforge/25.11.0-0` (Python 3.12.12) in both the setup header and the body of
`encode_train.sh`. This is the only change to the scripts — two lines, no logic touched. All
package pins in `requirements.txt` installed unchanged, and the `transformers<5` pin was kept.

**GPU queue wait on `mit_normal_gpu` was about three days.** `sbatch --test-only` estimated a start
of 2026-12-29 for the script's default partition, so both the check and the full run were moved to
`mit_preemptable` with `--requeue`, which your instructions allow. The jobs also requested
`--gpus=1` instead of `--gpus=l40s:1` to widen the eligible node pool; every GPU type in that
partition clears the 16 GB minimum, and both jobs happened to land on an L40S anyway. Nothing was
preempted. Slurm's own start estimates proved unreliable throughout — both jobs started within
minutes of estimates that were hours or days out, so the estimates should not be trusted.

**Peak memory essentially filled the 64 GB request.** The full job's `MaxRSS` was 67,110,132 K,
within about 1 MB of the 64 GiB limit, so it came very close to being OOM-killed. The peak comes
from `evaluate_and_merge.py`, which holds all 490 scored shard tables in memory before
concatenating 4,894,684 rows. The request was left at the script's default because the job did
complete, but **anyone rerunning the merge should ask for more than 64 GB**, or change the script
to concatenate incrementally. This is the one thing most likely to break on a rerun.

No assertions were loosened and no `try`/`except` was added. The in-script checks all passed: the
`strict=True` state-dict load, the quadtree cell-agreement check against the CSV, the float16
overflow guard, and the unique-`id` and row-count assertions in the merge.
