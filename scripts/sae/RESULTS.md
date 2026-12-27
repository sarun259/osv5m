# Are SAE features regions?

**Question:** can each feature be described as a list of places, like "US | Southern Canada | Northern Brazil"?

## The answer: no

Sparse autoencoders trained on all 4.4 million train encodings do **not** produce features that are
lists of places. Across every setting tried, the share of features that pass the regional test is in
the single digits, and is no better than directions that involved no SAE at all.

Share of sets that are regional, main run (8,192 features, k=32), against the controls:

| set | regional broad | regional fine |
| --- | ---: | ---: |
| **SAE feature** | **3.8%** | **5.3%** |
| encoder coordinate (before the SAE) | 7.2% | 6.6% |
| random direction (before the SAE) | 8.8% | 7.6% |
| three countries (if the hypothesis were true) | 97.5% | 93.1% |
| one region (if the hypothesis were true) | 99.9% | 98.5% |
| random images (unrelated to location) | 0.0% | 0.0% |

*Broad: 5 disks of 1,000 km hold at least 80% of the set and at most 30% of other images. Fine: 10
disks of 250 km hold at least 80% of the set and at most 10% of other images.*

The SAE features score **below** both pre-SAE baselines on the main run. The test itself works: the
`one region` and `three countries` controls, which are regional by construction, score 93-100%, and
`random images` scores 0%. So the SAE did not find better directions than chance; on the main
setting it found slightly worse ones.

A typical feature needs **12 countries to cover 80% of its images** (`one region` needs 1, `three
countries` needs 2). The median feature's map-neighbour lift is 11.4, close to a random direction's
12.1 and far from `one region`'s 658.

## The four runs

| | 8192 / k=32 (main) | 8192 / k=16 | 8192 / k=64 | 2048 / k=32 |
| --- | ---: | ---: | ---: | ---: |
| variance explained | 83.7% | 77.7% | 88.7% | 83.0% |
| dead features (never active) | 0 | 1,247 (15.2%) | 0 | 0 |
| usable features (active in >= 20 images) | 5,631 | 2,839 | 8,182 | 2,021 |
| head on original encodings (median km) | 12 | 12 | 12 | 12 |
| head on SAE reconstruction (median km) | 42 | 95 | 23 | 47 |
| **regional broad** | **3.8%** | **7.9%** | **1.6%** | **3.8%** |
| **regional fine** | **5.3%** | **11.3%** | **1.8%** | **4.9%** |
| median neighbor_lift | 11.4 | 17.5 | 6.5 | 8.7 |
| median in_5x1000km | 0.714 | 0.757 | 0.667 | 0.697 |
| median out_5x1000km | 0.424 | 0.419 | 0.482 | 0.472 |
| median countries_for_80_percent | 12 | 12 | 16 | 16 |

Quality checks passed everywhere: held-out variance explained was flat over the last four epochs in
all four runs (for example 84.0 -> 84.1% for the main run), so none was still improving when it
stopped. Dead features were 0 except at k=16, where 15.2% never fired on the evaluation images;
that is below the 20% level you asked to be warned about, but it is the one run where capacity was
clearly wasted. The published head still works on every reconstruction (12 km -> 23-95 km, against
5,858 km for the mean encoding alone), so no run destroyed the location information.

**Sparsity is the only lever that helped, and not enough.** Going from k=64 to k=16 raises the
regional share from 1.8% to 11.3% fine. Only k=16 beats the encoder-coordinate baseline (11.3% vs
6.6% fine), and even that run stays below the `random direction` baseline on the broad measure (7.9%
vs 8.8%) while paying for it with the worst reconstruction (95 km) and 15.2% dead features. Per the
rules I did not tune further to chase this.

## The 10 most regional features (main run)

These are the best of 5,631 usable features, picked as the largest gap between coverage of the set
and of other images. They *are* describable as place lists. The point is that only about 4% of
features look like this.

| feature | images | places |
| --- | ---: | --- |
| 2637 | 1644 | AU 97% (29x) |
| 76 | 692 | AU 96% (29x) |
| 643 | 1118 | TH 82% (60x) \| ID 4% \| VN 3% \| MM 3% \| LA 1% |
| 7546 | 24 | JP 83% (21x) \| US 12% \| CN 4% |
| 932 | 963 | ID 85% (68x) \| TR 3% \| MY 1% \| TH 1% |
| 6058 | 1205 | AU 90% (27x) \| US 2% \| ID 1% \| PT 1% |
| 5419 | 741 | KW 28% (71x) \| AE 20% (72x) \| BH 20% (106x) \| OM 6% \| QA 6% |
| 6789 | 923 | ID 33% (27x) \| TH 27% (20x) \| VN 7% \| PH 6% \| IN 6% |
| 859 | 1144 | ID 74% (60x) \| BR 9% \| TH 4% \| MX 3% |
| 7918 | 314 | MY 37% (229x) \| SG 22% (192x) \| BN 12% (204x) \| TH 8% \| ID 4% |

Feature 5419 (the Gulf states) and 7918 (Malaysia / Singapore / Brunei) are the clearest examples of
the hypothesis being literally true for a single feature.

## The 6 random features (main run)

These show what a normal feature is like. Judged from their maps in `figures/1_feature_maps.png` and
their photos in `figures_with_photos/strongest_random.png`.

| feature | countries for 80% | what it looks like | verdict |
| --- | ---: | --- | --- |
| 7895 | 30 | small open-fronted roadside shops and kiosks with goods stacked outside; RW, CO, IN, SN, ID, NG, GH | **a kind of scene** |
| 3828 | 18 | coastline and open sea horizon; US, GN, AL, JP, GR, NZ, MU | **a kind of scene** |
| 3686 | 25 | two-storey concrete houses with gated garages and security bars; NG, CO, VN, PA, PE, MX | **a kind of scene** |
| 4512 | 8 | open road seen over a visible dashboard and car hood, bright sky; US 53% | **a camera effect** (plus a US skew) |
| 8082 | 8 | village streets with pitched-roof houses; DE 37%, FR 17%, BE 8%, SE 6%, AT 4% | **a place** (German-speaking and neighbouring Europe) |
| 636 | 22 | a car or van directly ahead in frame; US, JP, DE, RU, GB — neighbour lift 2.6, barely above chance | **a kind of scene** |

One of six is a place. Four are scene types and one is a camera artefact. A separate randomly drawn
feature (3850) is "railway track receding from the camera", strongest in DE, HU, US, JP, FR, LT and
GT: eight photos, seven countries. That is a crisp, interpretable concept that is simply not
geographic, and it is typical of what the SAE learns.

## Do a few SAE features point to a map cell?

Yes, and this is the one clear win. Combining the most influential values per quadtree cell, medians
over 1,000 cells (main run; the closest possible 10 images average 9 km):

| values combined | SAE features | encoder coordinates |
| ---: | ---: | ---: |
| 1 | **256 km** | 1,522 km |
| 2 | 223 km | 665 km |
| 4 | 207 km | 435 km |
| 8 | 192 km | 310 km |
| 16 | 190 km | 255 km |
| 64 | 188 km | 212 km |
| 1024 | 187 km | 184 km |

A single SAE feature points to a cell about six times better than a single encoder coordinate, and
four SAE features beat sixteen encoder coordinates. The advantage disappears by about 128 values,
where both reach roughly 185-190 km. So the SAE does concentrate location information into fewer
values; it just does not concentrate it into values that are *regions*.

## Which far-apart images share the most features?

Among pairs more than 3,000 km apart, the most-shared pairs have 10-12 of 32 features in common:
Argentina/Ecuador, Argentina/Minnesota, Costa Rica/Thailand, Brazil/Myanmar, California/Turkmenistan,
New York/Derbyshire, Japan/Germany, Victoria/California, Sierra Leone/Laos, Victoria/Madeira.

What they have in common is **road type, roadside vegetation, season and camera framing**, not
location: Togo and Sierra Leone share red dirt tracks, Missouri and Saskatchewan share a snowy
two-lane highway under flat light, Tennessee and Virginia share a green verge behind a guardrail,
Texas and Michigan share a car directly ahead over a visible hood. Features shared by a pair fall
smoothly with distance (7.2 at under 1 km, 1.0 above 3,000 km) while features separating a pair rise
only from 50 to 62, so distance is encoded diffusely across many features rather than by a few
regional switches.

Feature sets also overlap little: the largest absolute correlation of a feature with any other has
median 0.16, and the 5,631 usable features behave like about 3,556 independent sets.

## Run details

| | |
| --- | --- |
| GPU | 1x NVIDIA L40S (48 GB) for every run |
| CPU / memory | 16 cores, 64 GB |
| Run times | 17m19s (8192/k32), 17m21s (8192/k16), 18m48s (8192/k64), 12m51s (2048/k32) |
| Of which training | about 7 minutes per 8,192-feature run, 1.7 minutes at 2,048 |
| Partition | `mit_preemptable` with `--requeue`, chained with `--dependency=afterany` so only one GPU ran at a time; nothing was preempted |
| Commit | `8d54191` plus the `run_sae.sh` fix below |
| Evaluation set | 139,303 images, one per held-out driving sequence, 209 countries |

## Where the files are

- Full outputs, including `sae.pt`, `codes.npz`, `pairs.parquet` and the photo figures:
  `~/orcd/scratch/osv5m-sae/features<N>_k<K>/`
- Encodings this was built on: `~/orcd/scratch/osv5m-encodings`
- Copied into the repo: `scripts/sae/results/features<N>_k<K>/` with `summary.txt`,
  `cell_summary.txt` and `figures/`, plus `feature_statistics.csv` for the main run.
  `figures_with_photos/` was left on Engaging because it contains street photos.

## Problems hit and what changed

**The `miniforge` module default moved to Python 3.14**, while the venv is Python 3.12. Pinned the
module to `miniforge/25.11.0-0` in both the setup header and the body of `run_sae.sh`. Two lines;
this is the same fix already applied to `scripts/encoding/encode_train.sh`. It is the only change to
the scripts.

**GPU queue.** `mit_normal_gpu` was estimating three-day waits, so all runs went to
`mit_preemptable` with `--requeue`, which the rules allow. Every run still landed on an L40S and
none was preempted.

Nothing else went wrong. The self-test (`test_sae.py`) passed with 100% of planted features
recovered, the pipeline check at 1,024 features and 1 epoch reproduced the expected control
behaviour, and all four real runs exited `COMPLETED`. No assertions were loosened, no `try`/`except`
was added, and no settings were tuned to make features look more regional.
