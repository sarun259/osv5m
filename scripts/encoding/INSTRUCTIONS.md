# Task: encode the OSV-5M train images on MIT Engaging

Run the published OSV-5M model (`osv5m/baseline`) over all 4,894,684 train images. Save its
encodings and scores, then push the scores to GitHub. The scripts are already written. They were
tested on a laptop CPU with 372 images, but never on Slurm or CUDA. I'll use the encodings to train
my own geolocation heads.

## Rules
- Never download or read the test split (`test/` or `test.csv`). Skip `val/` too: it is a subset of train.
- Do heavy work in Slurm jobs, not on the login node. Use one GPU and only free partitions.
- Never commit encodings, images, model weights, tokens or logs.
- Work on the `encode-train` branch. Don't push to `main`, force-push or rewrite history.
- Keep script fixes small and let errors surface (no try/except to get past them). Don't loosen the
  assertions or package pins: they catch silent failures. For example, transformers 5 doesn't load
  this checkpoint correctly.
- Stop and ask me if you need credentials, payment, or a substantial change to the scripts.

## 1. Set up
```bash
git clone -b encode-train git@github.com:sarun259/osv5m.git && cd osv5m
```
If GitHub access fails, ask me to set it up. Then read `scripts/encoding/`. The header of
`encode_train.sh` has the setup commands: create the venv (tested on Python 3.12), install the
requirements, and download the two models.

## 2. Download the train shards (329 GB, no GPU needed)
- Check that scratch has about 350 GB free (`cat ~/orcd/.quota`; the quota is 1 TB).
- I don't know whether compute nodes have internet access, so test it with a short job.
  - If they do, run the `osv5m/osv5m-wds` download from the header as an `mit_normal` CPU job (12 h limit).
  - If they don't, check the ORCD docs for the recommended way to do large downloads, or ask me.
- Rerunning the same command resumes an interrupted download.
- Done when `~/orcd/scratch/osv5m-wds/train` holds 490 `.tar` files, about 329 GB in total.

## 3. Check on 10 shards
```bash
sbatch scripts/encoding/encode_train.sh --max_shards 10
```
- The default request is one L40S, 16 cores, 64 GB and 6 h on `mit_normal_gpu`.
- If the queue is long, try `mit_preemptable` with `--requeue`, or another GPU with at least 16 GB.
  Options passed to `sbatch` before the script path override the script's. If you change the core
  count, also pass a matching `--num_workers` after the script path.
- Continue only if the log shows `Loading model on cuda`, about 100,000 images scored, and sensible
  results. A small laptop sample got a GeoScore near 4,800 and 96% country accuracy. Worldwide
  scores may be lower, but if country accuracy is below about 70%, stop and tell me.
- Use the printed images/s to estimate the full run (rough guess: 1-2 h). If it won't fit in 6 h,
  that's fine: see step 4.

## 4. Run everything
```bash
sbatch scripts/encoding/encode_train.sh
```
- Finished shards are skipped, so if the job times out or is preempted, submit it again.
- Never run two encoding jobs at once: they would write to the same folder.
- The same job then scores and merges the shards.

Done when all of these hold in `~/orcd/scratch/osv5m-encodings`:
- `shards/` has 490 `.parquet` files
- `train_features.npy` is float16 with shape (4894684, 1024) (open it with `mmap_mode="r"`)
- `train_metadata.parquet` has 4,894,684 rows

Don't delete the downloaded shards; I'll decide about those.

## 5. Push the results
Add `scripts/encoding/RESULTS.md` with:
- the full score table, labelled as TRAIN images the model probably trained on
- GPU type, images/s, run time, and the commit used
- where the encodings are, starting from `~` (no usernames or other personal details)
- any problems you hit and what you changed

Check `git status` and `git diff --staged`, then commit only `RESULTS.md` and any script fixes, and
push to `encode-train`. Don't open a pull request.

Finally, report the scores, where the files are, and anything that didn't go as planned. Remind me
that scratch isn't backed up and is deleted after 6 months without a login.
