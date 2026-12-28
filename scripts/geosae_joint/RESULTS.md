# Joint training of encoder + GeoSAE + Bayes on maps: results

> Written before the test run. Start with [README.md](README.md) for the overview and the test results.

Run 2026-12-27, 19:20-22:10. Outputs are in `~/orcd/scratch/osv5m-geosae/joint/` (paths below are relative to it). Nothing here
touched the test split or `val/`.

## Answer

**It works, but the Bayes loss does most of the work and encoder tuning adds a little.** All numbers are GeoScore on photos by
people who were left out of training (3 fresh folds, 29,782 photos, 1,783 people).

| | encoder frozen | last block tuned |
|---|---:|---:|
| GeoSAE without the Bayes loss | 2676 | 2803 |
| **GeoSAE + Bayes on its maps** | **2856** | **2884** |
| unrestricted softmax (no maps) | 2840 | 2826 |
| GeoSAE + Bayes, twice the photo pool | 2889 | **2913** |
| softmax, twice the photo pool | 2877 | 2888 |

| difference | gain | 95% interval | every person counted once | seeds 20 / 21 / 22 |
|---|---:|---|---|---|
| Bayes loss, frozen encoder | +179 | [100, 261] | +265 [215, 315] | 220 / 94 / 227 |
| joint tuning over frozen | +27 | [13, 41] | +25 [-7, 56] | 28 / 16 / 40 |
| joint over tuned softmax | +58 | [36, 75] | +47 [7, 89] | 59 / 52 / 64 |
| joint over tuning first, GeoSAE after | +38 | [25, 53] | +47 [16, 79] | 36 / 43 / 36 |
| frozen maps over frozen softmax | +17 | [-1, 38] | +15 [-27, 55] | 25 / 12 / 12 |
| twice the photo pool (joint) | +30 | [12, 48] | +30 [-2, 62] | 36 / 22 / 30 |

Intervals resample contributors, not training runs. People also left out in the development fold are excluded.
One contributor supplies 19% of these photos, so check the per-person column.

## The model

    log P(place | photo) = log prior(place) + sum_f trust_f * map_f(place) * (gate_logit_f(photo) - base_logit_f) + constant

`base_logit_f` is the log-odds that a training photo lies in map f; `trust_f >= 0` is learned, because overlapping maps repeat the
same evidence. Places are the 2,700-2,900 cells of a 160 km grid that contain training photos.
Maps: 512 broad trained ones + 384 + 1,536 fixed k-means cells. Joint stage: start from the frozen-encoder model, train CLIP's last
block at 1e-4 for 4 epochs, with a penalty for drifting from CLIP (0.3).

## What was learned

1. **Test on new people.** 93% of the usual evaluation photos are by contributors with training photos within 25 km. On those,
   scores are about 1,000 GeoScore higher and reward recognizing a person's roads or camera. Going from 4 to 12 epochs added
   +120 for familiar people and +1 for new ones (one fold). Tuning a softmax gained +49 for familiar people and -14 [-28, 4] for new ones.
   Earlier GeoSAE and SAE results used the usual evaluation photos and have not been rechecked this way.
2. **The old Bayes formula left out `base_logit`.** On finished models (`posthoc.csv`) adding it cut median error from 894 to 386 km, and
   fitting a trust per feature cut it to 158 km (usual photos).
3. **The map-matching loss must stay.** Without it, location on the usual photos improves, but features stop meaning anything:
   small-place AP .74 to .10 (seed 10).
4. **Joint tuning improves the features too.** Feature picked on familiar people, scored on new people (`feature_check_*.csv`, mean of 3 seeds):

   | | climate AP | small-place AP |
   |---|---:|---:|
   | frozen | .394 | .404 |
   | joint | .415 | .458 |
   | joint without the Bayes loss | .417 | .477 |
   | tuned with softmax first, GeoSAE after | .383 | .367 |

   So the feature gain comes from the map loss reaching the encoder, not from the Bayes loss. No intervals were computed.
5. **Broad and small maps are both needed.** Frozen encoder, Bayes loss, mean of seeds 20-22, all `data.test` photos by new people
   (seed-10 people not excluded, so not comparable with the first table):

   | maps | new people | familiar people |
   |---|---:|---:|
   | broad only (2,432) | 2882 | 3734 |
   | small cells only (1,920) | 2860 | 3896 |
   | 384 medium cells + 512 broad | 2918 | 3845 |
   | all: 512 broad + 1,920 cells | **2937** | **3960** |

   All together is best in every seed. Small cells carry most of the evidence in single photos (`explain.py`), yet for new people broad
   maps alone do at least as well.
6. **Down-weighting busy contributors helps on new people** (`people_power` 0.5): +70 for maps, +105 for softmax (one fold).
7. **Two tuned blocks look better than one:** +30 on new people with the larger pool (one fold, 5 epochs against 4). Not confirmed.

## Costs and limits

- The joint model explains less of the encoding: 79% of its own and 52% of CLIP's variance, against 83% frozen.
- Small-map gates are rarely above 0.5 even at home (3% of home photos frozen, 14% joint), so read them as evidence, not as on/off.
- Small maps are fixed cells that we chose, so those features are close to supervised place detectors.
- New people's photos are still mostly within 10 km of someone's training photo. Beyond 10 km the joint gain is +14 [-1, 36].
- Settings were chosen on seed 10's fold. Only seeds 20-22 are clean. Only one joint setting was confirmed on them.

## Traps

- **Never call `torch.set_float32_matmul_precision("high")` near geography.** It allows TF32, whose 1e-3 error in a cosine is
  hundreds of km. It silently corrupted the first sweeps here (kept in `tf32_bug/`, do not use).
- The repo's `unfreeze_last` hardcodes layer 11. ViT-L/14 has 24 blocks, so it would train a middle one.
- Familiar and new people disagree about what is better. Report both.

## Files

`joint.py` model and training; `common.py` data, people split, location scores; `evaluate.py`; `run_joint.py` + `v_*.json` variants;
`final.sh`, `final_more.sh`, `final_compare.py` final runs and intervals; `robustness.py`; `explain.py` per-photo figures
(`figures_with_photos/`, never commit); `tokens.py`, `build_tokens.py`, `select_extra.py` activation cache.

The cache (block-22 inputs for 783,000 photos, 414 GB) makes an epoch take about 1 minute on an idle L40S. It is in `/tmp/sarun_osv5m_joint` on
node3203 and node3206 and must be deleted by hand before those allocations end. Rebuilding takes about 25-45 minutes with two GPUs.
