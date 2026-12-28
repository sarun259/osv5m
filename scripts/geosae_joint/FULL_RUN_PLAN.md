# Full run: plan, fixed before any test data was downloaded

Written 2026-12-28, 01:13, before the first download of anything from the test split. Changes after that are listed at the end.

## Question

What GeoScore does the joint model (CLIP encoder + GeoSAE + Bayes on its maps, with hedged guesses) reach on (half of) the official OSV-5M test split,
when it trains on the whole train split? How does that compare with the published model on the same photos, scored by the same script?

## Model

As in RESULTS.md, with the settings chosen on seed 10 earlier. Nothing is retuned.

- 512 broad trained maps + 384 + 1,536 k-means cells; Bayes loss 0.1; learned trust; targets smoothed over 30 km; map-matching loss on;
  `people_power` 0.5; `drift_weight` 0.3; encoder learning rate 1e-4; CLIP blocks 22 and 23 trained, 0-21 frozen. Seed 0.
- Stage 1: GeoSAE on the saved encodings, encoder frozen, batch 4,096, all draws once.
- Stage 2: everything together, batch 2,048, all draws once, learning rate rising for 200 steps and falling linearly to 0 over the last 80%.
- Candidate places: all 2,963 cells of the 160 km grid that contain a training photo, each at the mean of its photos.
- **Baseline**, if a second GPU is free: the same draws, encoder training and hedge, but a plain softmax over the same places and no SAE.

## Data

- Train: the whole official train split except 205 contributors (1% by a hash of their id, 15,993 photos), who are only used to watch for failures and overfitting.
  `val/` is not used. Test photos, labels and their distribution are used for nothing before the evaluation.
- **Sampling:** 9,216,000 draws of 4.80 M different photos, 1.9 per photo. A 320 km cell with n photos gets draws in proportion to sqrt(n), at most 4 per photo.
  - What the paper says about the test set: one photo per 100 m cell, then sampling with weight local density^-0.75, then removing test photos within 1 km of a training photo or from a shared sequence.
    The last step removes more photos where training photos are dense. So the test set should be spread like train, but flatter.
  - Imitated with train photos only: the 16% of train photos with no other sequence within 1 km are matched best by n^0.8. That sets the least flattening.
  - The authors' code weights photos by n^-0.75 when it trains, which would give n^0.25. The earlier runs' cap of 600 photos per cell is about as flat, but shows only 0.4 M different photos.
  - sqrt(n) lies between these. It shows 98% of all photos at least once, and the 50 busiest of 1,145 cells get 23% of the draws instead of 40%.
  - The paper also gives the entropy of test photos over countries. I read that number while looking up the above. It is a statistic of the test labels, so it was not used to choose anything.
  - Two passes rather than many: earlier, 12 epochs instead of 4 on the same photos gave +1 GeoScore for new people.
- The prior over places is each place's share of the draws. It is not adjusted for the test set.

## Evaluation: once, at the end

- **Weights:** the last checkpoint, after the last step. If training can't finish, the last saved one, and the report says so. Monitoring scores choose nothing.
- **Primary number:** GeoScore, mean of 5000 exp(-km / 1492.7), over the scored half of the test photos (next section), with the hedge from HEDGING.md at T = 2:
  the place c that maximizes sum over places y of P(y)^(1/2) exp(-distance(c, y) / 1492.7).
- **Secondary:** the same with T = 1, and argmax. Mean and median km; country, region, area and city accuracy as the repo computes them; shares within 100, 250, 750 and 2,500 km.
- All of it also split by whether the photo's contributor (`creator_id` in `test.csv`) has photos among those we trained on.
- **Published model** `osv5m/baseline`, loaded as in `encode_train.py`, on the same pixels. The paper reports GeoScore 3361, 1,814 km, country 68.0%, region 39.4%, area 10.3%, city 5.9%.
  The harness counts as validated if GeoScore is within 100 and country within 3 points. If not, no comparison is claimed until the reason is known.
  Our notes say this checkpoint's encoder is plain CLIP, so it may not be the paper's best model.
- **Main comparison:** ours (T = 2) minus published, GeoScore, with a 95% interval from resampling contributors. No significance test decides anything else.
- Before scoring, the script requires that no test photo id and no test sequence occurs in the train split.
- The script is tested beforehand on train photos by the 205 left-out contributors only.
- Guesses are saved once per model and never recomputed. If a bug forces a second scoring, it is recorded here with the reason, and both results are kept.

## Only half of the test set (added 01:16, at the user's request, while the test files were still downloading and before any was opened)

- A photo is **reserved** if the first byte of sha256("osv5m-test-half-2026-12-28:" + its `sequence` id) is odd. So about half of the sequences are reserved, and no drive is split.
  Locations, labels and results play no part. `full_split.py` does it once.
- Every model (ours, softmax baseline, published) scores the other half only. The reserved photos stay untouched for later: never decoded, encoded, scored or summarized.
  Only their ids and sequence ids are read, to form the halves and to check for overlap with train. Their ids are in `full_run/test_reserved_ids.parquet`, and the evaluation stops if it meets one.
- The zips mix both halves, so the full files are on disk.
- The paper's numbers are for the full test set, so that comparison is approximate. The published model on the same half is the proper one.

## Changes and incidents

- 01:16: evaluate on half of the test set, see above. The unchanged first version is `full_run/plan_before_download.md`.
- 01:47: the test tars in `osv5m/osv5m-wds` turned out to hold 1,115 photos twice and to lack 2,094. This was found by comparing ids, before any photo was decoded.
  So the photos come from the zips in `osv5m/osv5m` instead, which match `test.csv` exactly. Bytes were identical for all 340 photos of the scored half that were compared.
- The halves: 105,521 photos (40,610 sequences) to score, 104,601 (40,340) reserved. No test id or sequence occurs in train.
- 02:00: training started at 01:43 (jobs in `full_run/chain.txt`). Tests before that, on train photos only: the published model's guesses for the 4,222 monitored photos
  match those saved by `encode_train.py` (GeoScore 4484.9 and 4484.2). The new photo pipeline repeats the earlier "joint more, 2 blocks" run: GeoScore 3925.9 and 3926.0,
  new people 3160.3 and 3161.9. A killed and resumed run gives the same losses as an uninterrupted one to 0.001.

## Files

`full_data.py` sampling and places; `full_photos.py` decoding and frozen blocks; `full_model.py` training step; `full_train.py`; `full_split.py` test halves;
`full_evaluate.py`, `full_report.py`; `full_train.sh`, `full_copy.sh`, `full_eval.sh`, `full_submit.sh`, `full_submit_eval.sh` jobs; `check_pipeline.py` the repeat of the earlier run.
