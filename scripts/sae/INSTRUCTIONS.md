# Task: train sparse autoencoders on the OSV-5M encodings and test whether their features are regions

**Question:** can each feature be described as a list of places, like "US | Southern Canada | Northern Brazil"?

On a laptop, with 980 train images, single encoder coordinates were not like this. They leaned towards
some regions but were no more regional than random directions, and neither was the last hidden layer of
the published model's MLP. A sparse autoencoder (SAE) looks for better directions: it rewrites each
1024-value encoding as a sum of a few features chosen from thousands. This task trains SAEs on all the
train encodings and runs the same tests on their features.

The scripts are already written. The full pipeline was tested on a laptop CPU with 100,000 synthetic
images, but never on Slurm, CUDA or the real encodings.

## Rules
- Never download or read the test split (`test/` or `test.csv`). Skip `val/` too: it is a subset of train.
- Do heavy work in Slurm jobs, not on the login node. Use one GPU at a time and only free partitions.
- Never commit encodings, SAE weights, street photos, tokens or logs.
- Work on the `encode-train` branch. Don't push to `main`, force-push or rewrite history.
- Keep script fixes small and let errors surface (no try/except to get past them). Don't loosen assertions.
- Report what the numbers say, including if the answer is no. Don't tune settings until features look regional.
- Stop and ask me if you need credentials, payment, or a substantial change to the scripts.

## 1. Check the inputs
This needs the finished output of `scripts/encoding/INSTRUCTIONS.md`. In `~/orcd/scratch/osv5m-encodings`:
- `train_features.npy` is float16 with shape (4894684, 1024) (open it with `mmap_mode="r"`)
- `train_metadata.parquet` has 4,894,684 rows
- `shards/` has 490 `.parquet` files

`~/orcd/scratch/osv5m-wds/train` must still hold the 490 `.tar` files, which are used to show photos.
If anything is missing, finish that task first.

## 2. Set up
- Run `git pull` on `encode-train`, then read `scripts/sae/`. The header of `run_sae.sh` has the setup
  commands: one extra package and a file of country outlines.
- Run `python scripts/sae/test_sae.py` in a short CPU job (about a minute). It must print `all checks
  passed`. It trains an SAE on data built from known features and checks that it finds them.

## 3. Check on a small SAE
```bash
sbatch scripts/sae/run_sae.sh 1024 16 --epochs 1
```
This runs every step on the real data. Continue only if:
- the log shows `on cuda` and about 4.4 million training images (10% of driving sequences are held out)
- all 4 figures in `figures/` and 4 in `figures_with_photos/` look right when you open them. In
  particular, photos should plausibly match the places in their titles
- in `summary.txt`, `random images` has a `neighbor_lift` near 1 and is almost never regional, while
  `one region` and `three countries` are regional most of the time. If not, the test itself is broken: stop and tell me

Use the log to estimate the time for step 4 (rough guess: under an hour per run). Don't report this run's results.

## 4. Train and evaluate the real SAEs
Submit these one at a time, or chain them with `--dependency=afterany:<job id>`:
```bash
sbatch scripts/sae/run_sae.sh 8192 32     # main run: 8,192 features, 32 active per image
sbatch scripts/sae/run_sae.sh 8192 16     # sparser
sbatch scripts/sae/run_sae.sh 8192 64     # denser
sbatch scripts/sae/run_sae.sh 2048 32     # fewer, broader features
```
- Each writes to `~/orcd/scratch/osv5m-sae/features<N>_k<K>/`. If a job is cut off, submit the same line again.
- A finished `sae.pt` is never retrained. To train again with other options, move its folder away first.
- If the queue is long, try `mit_preemptable` with `--requeue`, or another GPU with at least 24 GB.

Check the quality of each run before trusting its features:
- **Variance explained** should still be flat in the last few epochs. If it is clearly rising, say so.
- **Dead features** should be a small share. If more than about 20% are dead, tell me before going on.
- **Published head on SAE reconstruction** should be close to the head on the original encodings. If it
  is much worse, the SAE lost location information, and its features can't answer the question.

## 5. What is measured
`summary.txt` covers everything below. Images come from held-out sequences, one per sequence. A
feature's "set" is the images where it is active. (On the laptop, sets were cut at the median, but SAE
features are zero for most images.)

| Laptop test | Here |
|---|---|
| Maps of images in and out of the set | `1_feature_maps.png`: most regional, typical and random features |
| Do map neighbors fall on the same side? | `neighbor_share`, and `neighbor_lift` = that divided by chance |
| Centroid distance, compactness | `centroid_distance_km`, `spread_ratio` |
| Percent within X km of the top Y clusters | `in_YxXkm` for the set, `out_YxXkm` for all other images |
| Description as a list of places | `countries`, `regions`, `countries_for_80_percent` |
| How different are the sets? | `max_correlation`, effective number of independent sets |
| How many sets separate a pair of images? | `3_pairs.png`, `pairs.parquet`, photos of hard pairs |
| Combine the most influential values per map cell | `cell_summary.txt`, `4_cell_combinations.png` |

Every number is compared with control sets of matching sizes:
- **Unrelated to location:** `random images`.
- **Before the SAE:** `encoder coordinate` and `random direction`. Features must beat these for the SAE to have helped.
- **If the hypothesis were true:** `three countries` (active only there, but not for every image there),
  `five regions` and `one region` (active for every image there).

## 6. Push the results
For each real run, copy `summary.txt`, `cell_summary.txt` and `figures/` to
`scripts/sae/results/features<N>_k<K>/`. For the main run, also copy `feature_statistics.csv`. Leave
`figures_with_photos/` on Engaging.

Add `scripts/sae/RESULTS.md` with:
- **The answer first:** what share of features are regional (broad and fine), next to the same share for
  `encoder coordinate`, `random direction` and `three countries`
- one table comparing the four runs: variance explained, dead features, head error on original and
  reconstructed encodings, both regional shares, median `neighbor_lift`, median `in_5x1000km` and
  `out_5x1000km`, and median `countries_for_80_percent`
- for the main run, 10 of the most regional features written as place lists with their numbers. State that
  these are the best of thousands
- for the main run, the 6 **random** features in the figures: look at their maps and photos, and say
  whether each looks like a place, a kind of scene (such as snow or a highway), a camera effect, or unclear.
  These show what a normal feature is like
- whether a few SAE features point to a map cell better than the same number of encoder coordinates
- which far-apart pairs share the most features, and what they have in common
- GPU type, run times, the commit used, where the files are (starting from `~`, with no usernames or
  other personal details), any problems you hit and what you changed

Check `git status` and `git diff --staged`, then commit only `RESULTS.md`, `results/` and any script
fixes, and push to `encode-train`. Don't open a pull request.

Finally, report the answer, the comparison table, anything that didn't go as planned, and the command to
copy `figures_with_photos/` to my laptop. Remind me that scratch isn't backed up and is deleted after 6
months without a login.
