# Full run: results on half of the official OSV-5M test split

Written by full_evaluate.py without anyone looking. The plan was fixed beforehand in FULL_RUN_PLAN.md. **Primary number: ours, T=2, all photos.**

105,521 photos by 4,172 contributors. The other half of the test split is reserved and was not decoded or scored (test_reserved_ids.parquet).

The published model comes out close to the paper, so the scoring looks right. The comparison is approximate: the paper scored the full test set. The proper comparison for our model is the published model on this same half.

| published model | GeoScore | mean km | country | region | area | city |
|---|---|---|---|---|---|---|
| paper, full test set (210,122 photos) | 3,361 | 1,814 | 0.680 | 0.394 | 0.103 | 0.059 |
| measured here, this half (105,521 photos) | 3,355 | 1,858 | 0.677 | 0.395 | 0.104 | 0.061 |

## All photos

| model | photos | GeoScore | mean km | median km | country | region | area | city | city, NaN fixed | <100 km | <250 km | <750 km | <2500 km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours, T=2 | 105,521 | 3,684 | 1,205 | 206 | 73.0% | 35.6% | 4.6% | 2.3% | 5.3% | 28.6% | 55.7% | 77.8% | 89.0% |
| ours, T=1 | 105,521 | 3,718 | 1,185 | 189 | 74.1% | 37.7% | 5.1% | 2.5% | 5.7% | 31.3% | 57.8% | 78.2% | 89.2% |
| ours, argmax | 105,521 | 3,694 | 1,219 | 193 | 73.5% | 37.5% | 5.2% | 2.5% | 5.5% | 31.4% | 56.9% | 77.6% | 88.8% |
| softmax baseline, T=2 | 105,521 | 3,601 | 1,388 | 187 | 71.8% | 37.8% | 6.0% | 3.3% | 8.3% | 34.6% | 56.3% | 74.0% | 86.8% |
| softmax baseline, T=1 | 105,521 | 3,784 | 1,190 | 133 | 75.7% | 44.0% | 7.6% | 4.0% | 10.4% | 42.7% | 63.2% | 77.9% | 88.8% |
| softmax baseline, argmax | 105,521 | 3,794 | 1,188 | 125 | 76.1% | 45.0% | 8.0% | 4.2% | 10.7% | 44.2% | 63.8% | 77.9% | 88.8% |
| published model | 105,521 | 3,355 | 1,858 | 226 | 67.7% | 39.5% | 10.4% | 6.1% | 12.1% | 38.2% | 51.4% | 66.8% | 81.3% |

## By whether the photo's contributor also has training photos

| model | photos by | photos | GeoScore | mean km | median km | country | region | area | city | city, NaN fixed | <100 km | <250 km | <750 km | <2500 km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours, T=2 | contributor also in training | 103,336 | 3,707 | 1,186 | 201 | 73.5% | 36.1% | 4.7% | 2.4% | 5.3% | 29.1% | 56.5% | 78.5% | 89.2% |
| ours, T=2 | contributor not in training | 2,185 | 2,571 | 2,114 | 897 | 49.3% | 12.3% | 0.5% | 0.0% | 2.2% | 7.0% | 20.1% | 45.7% | 77.6% |
| ours, T=1 | contributor also in training | 103,336 | 3,742 | 1,165 | 184 | 74.6% | 38.2% | 5.2% | 2.6% | 5.7% | 31.8% | 58.5% | 78.9% | 89.4% |
| ours, T=1 | contributor not in training | 2,185 | 2,562 | 2,142 | 893 | 50.4% | 12.7% | 0.7% | 0.0% | 2.4% | 7.1% | 20.5% | 45.6% | 77.4% |
| ours, argmax | contributor also in training | 103,336 | 3,719 | 1,197 | 187 | 74.1% | 38.0% | 5.3% | 2.5% | 5.6% | 31.9% | 57.7% | 78.3% | 89.1% |
| ours, argmax | contributor not in training | 2,185 | 2,504 | 2,266 | 949 | 48.7% | 11.5% | 0.6% | 0.0% | 2.4% | 7.0% | 18.8% | 44.4% | 76.0% |
| softmax baseline, T=2 | contributor also in training | 103,336 | 3,625 | 1,369 | 181 | 72.3% | 38.3% | 6.1% | 3.3% | 8.5% | 35.2% | 57.1% | 74.7% | 87.0% |
| softmax baseline, T=2 | contributor not in training | 2,185 | 2,470 | 2,282 | 978 | 48.1% | 12.3% | 0.7% | 0.1% | 2.7% | 7.9% | 18.1% | 42.2% | 75.3% |
| softmax baseline, T=1 | contributor also in training | 103,336 | 3,811 | 1,167 | 128 | 76.3% | 44.7% | 7.8% | 4.1% | 10.5% | 43.4% | 64.1% | 78.6% | 89.1% |
| softmax baseline, T=1 | contributor not in training | 2,185 | 2,519 | 2,288 | 975 | 49.6% | 14.2% | 1.0% | 0.1% | 3.3% | 8.8% | 22.0% | 43.3% | 75.1% |
| softmax baseline, argmax | contributor also in training | 103,336 | 3,823 | 1,161 | 121 | 76.6% | 45.7% | 8.1% | 4.3% | 10.9% | 45.0% | 64.7% | 78.7% | 89.1% |
| softmax baseline, argmax | contributor not in training | 2,185 | 2,416 | 2,458 | 1,041 | 48.2% | 12.5% | 1.0% | 0.1% | 3.0% | 8.3% | 20.1% | 40.1% | 72.7% |
| published model | contributor also in training | 103,336 | 3,382 | 1,829 | 214 | 68.3% | 40.1% | 10.6% | 6.2% | 12.3% | 38.8% | 52.1% | 67.5% | 81.7% |
| published model | contributor not in training | 2,185 | 2,069 | 3,205 | 1,498 | 38.9% | 11.4% | 1.6% | 0.9% | 1.9% | 8.0% | 15.3% | 34.1% | 63.8% |

## Differences

| GeoScore difference | contributors | photos | people | gain | 95% interval |
|---|---|---|---|---|---|
| ours, T=2 minus published model | all | 105,521 | 4,172 | +329 | [279, 379] |
| ours, T=2 minus published model | also in training | 103,336 | 3,830 | +326 | [278, 376] |
| ours, T=2 minus published model | not in training | 2,185 | 342 | +502 | [309, 683] |
| ours, T=1 minus published model | all | 105,521 | 4,172 | +363 | [313, 410] |
| ours, T=1 minus published model | also in training | 103,336 | 3,830 | +360 | [315, 409] |
| ours, T=1 minus published model | not in training | 2,185 | 342 | +494 | [289, 680] |
| ours, argmax minus published model | all | 105,521 | 4,172 | +340 | [292, 386] |
| ours, argmax minus published model | also in training | 103,336 | 3,830 | +338 | [295, 385] |
| ours, argmax minus published model | not in training | 2,185 | 342 | +435 | [229, 628] |
| softmax baseline, T=2 minus published model | all | 105,521 | 4,172 | +246 | [197, 294] |
| softmax baseline, T=2 minus published model | also in training | 103,336 | 3,830 | +243 | [197, 293] |
| softmax baseline, T=2 minus published model | not in training | 2,185 | 342 | +401 | [232, 557] |
| ours, T=2 minus softmax baseline, T=2 | all | 105,521 | 4,172 | +83 | [64, 103] |
| ours, T=2 minus softmax baseline, T=2 | also in training | 103,336 | 3,830 | +83 | [64, 103] |
| ours, T=2 minus softmax baseline, T=2 | not in training | 2,185 | 342 | +101 | [31, 169] |
| ours, T=2 minus ours, argmax | all | 105,521 | 4,172 | -11 | [-26, 4] |
| ours, T=2 minus ours, argmax | also in training | 103,336 | 3,830 | -12 | [-29, 2] |
| ours, T=2 minus ours, argmax | not in training | 2,185 | 342 | +67 | [12, 122] |

Intervals resample contributors. They say nothing about how much another training run would differ.

## Notes

- ours: 4500 of 4500 steps, 9,216,000 photos, saved 2026-12-28 06:05:07
- softmax baseline: 4500 of 4500 steps, 9,216,000 photos, saved 2026-12-28 06:19:02
- published model: osv5m/baseline
- T=2 and T=1: the training place with the best expected GeoScore under the posterior flattened by T. argmax: the most likely place.
- country, region, area and city are computed as in the repo's metrics: the names of the city nearest to the guess must equal the photo's label, and a missing label counts as wrong.
- "contributor not in training" means that our model saw none of that person's photos. The published model also trained on the 205 people we kept for monitoring.
- Every model scored these photos once. Per-photo guesses are in the .parquet files.
