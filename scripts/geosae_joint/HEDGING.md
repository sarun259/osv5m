# Hedged guesses: results

Run 2026-12-27. Model: `maps_joint` from RESULTS.md. All numbers are means over seeds 20-22 unless stated. Hedges were fitted on seed 10
only. "New people" were left out of training (29,782 photos), "familiar" ones were not.

## Answer

**Hedging helps on new people: about +110 GeoScore, four times what tuning the encoder gave (+27).** Use

    guess = the cell c that maximizes  sum over places y of  P(y)^(1/T) * exp(-distance(c, y) / 1492.7),   T = 2

- **The formula matters.** A plain weighted average makes things worse, because it lands between the options.
- **Flattening the probabilities is over half of the gain.** The model is overconfident on new people. T = 2 fixes most of that.
- **A learned hedge did not beat one fixed setting.**
- **The cost is exact hits:** 1-2 points fewer guesses within 100 km for new people, 4-6 for familiar ones.

| | GeoScore, new | GeoScore, familiar | <100 km, new / familiar | <250 km, new / familiar | >2,500 km, new / familiar |
|---|---:|---:|---:|---:|---:|
| argmax (before) | 2884 | 4010 | 16.2 / 53.8% | 28.8 / 68.3% | 20.5 / 8.3% |
| weighted average of top 5 | 2859 | 3927 | 12.5 / 46.5% | 27.3 / 64.3% | 20.2 / 8.4% |
| expected GeoScore, T = 1 | 2930 | **4021** | 16.0 / 53.3% | 29.6 / 68.6% | 19.8 / 8.1% |
| **expected GeoScore, T = 2** | 2991 | 4003 | 15.1 / 49.9% | 30.0 / 67.3% | 18.5 / 8.0% |
| expected GeoScore, T = 2.4 (best on seed 10) | **2998** | 3983 | 14.2 / 47.7% | 29.4 / 66.0% | 18.2 / 8.1% |
| learned hedge | 2988 | 3982 | 14.1 / 47.7% | 29.1 / 65.8% | 18.5 / 8.1% |
| oracle: best L per photo (T = 2.4) | 3282 | 4215 | | | |

The oracle looks at the true location, so it also profits from luck. It is a ceiling, not a target.

| difference in GeoScore | new people | every new person counted once | familiar people |
|---|---|---|---|
| T = 2 over argmax | +109 [85, 133] | +92 [65, 119] | -6 [-15, 1] |
| T = 2.4 over argmax | +116 [84, 148] | +89 [58, 119] | -27 [-38, -17] |
| T = 1 over argmax | +47 [35, 55] | +39 [20, 58] | +11 [7, 15] |
| T = 2.4 over T = 1 | +69 [46, 94] | +50 [26, 74] | -39 [-47, -30] |
| average of top 5 over argmax | -23 [-44, -3] | -53 [-76, -28] | -83 [-97, -71] |
| learned over T = 2.4 | -10 [-16, -3] | -7 [-20, 7] | -1 [-4, 3] |

Seeds 20 / 21 / 22 for T = 2 over argmax, new people: +121 / +112 / +88. Intervals resample contributors, not training runs.
`hedge_curves.png` shows more and less extreme hedges.

## Photo 14

It is as you saw. Puebla, Mexico, by a new person; the guess is Reunion, 17,160 km off. Reunion has 45%. Mexico has 28%, spread over many cells.

At T = 1 even a perfect hedge stays on Reunion, since 45% beats 28%. Flattening is what changes it:

| T | Reunion | Mexico | guess | error |
|---|---:|---:|---|---:|
| 1 | 45% | 28% | Reunion | 17,160 km |
| 1.4 | 26% | 33% | Reunion | 17,160 km |
| **2 and 2.4** | 12%, 7% | 29%, 25% | Michoacan, Mexico | **492 km** |
| 4 | under 4% | 13% | Valencia, Spain | 9,315 km |

So too much hedging breaks it again.

## What was learned

1. **Averages land nowhere.** 10% of top-5 averages for new people are over 200 km from any training photo, and 16% are where the model itself
   puts under 5% within 500 km. For spread-out posteriors it is 21% and 34%. The kernel hedge can only guess cells with training photos,
   and under 1% of its guesses at T = 2 or 2.4 are in such an in-between place.
2. **Is the gain real, or does it game the metric?** Mostly real for new people. T = 2.4 moves 31% of their guesses by over 250 km:
   60% of those get over 100 km closer and 32% get farther. Within 250 km and right country do not drop. But hits within 100 km do, and in about half of the moves
   the new guess has *less* of the original probability within 500 km, so those are compromises, not a likelier region.
   For familiar people the moves are close to a coin flip (49% closer, 45% farther).
3. **The gain is where the posterior is spread out.** New people, T = 2.4: +225 when under 80% of the probability is within 500 km of the guess, +25 otherwise.
4. **L hardly matters once T is set.** On seed 10, L from 750 to 3,000 km scores within 1 point at T = 2.4.
5. **Separate T for broad and small maps adds little:** +12 [-2, 24] for new people, -31 for familiar ones.
6. **Learning did not help.** Tried: a network that picks T and L, and networks that set 1/T per kind of evidence, from 24 summaries of the posterior, with and
   without the encoding. Cross-validated on seed 10, the best for the maps was 5 points above a fixed T. Adding the encoding made it worse.
   Training the picker on familiar people too gave the same as T = 2 (new -9, familiar +4).
7. **The softmax gains as much or more:** +133 [109, 165] against +116 for the maps (difference -17 [-45, 6]; -73 [-116, -30] counting each person once). So hedging is not special to maps.
   The maps stay ahead after hedging (2998 against 2956; no interval computed). With separate factors for the head and the prior, the softmax reaches 2994.
8. **Hedging inside the training loss did not help** (frozen encoder, seed 10, one run each): 3176 without, 3169 and 3175 with, each at its own best hedge.
   Softer location targets (200 km) were worse: 3096.
9. **Guessing off the cell centers hardly matters** (seed 10): a 50 km grid gives +8, and any point on Earth gives -9.

## Limits

- **The choices were not fully blind.** The first version chose T and L together on seed 10 (T = 2.4, L = 750) and gave +103. That choice was a
  tie decided by rounding, so L was then fixed at the GeoScore value. By then seeds 20-22 had been seen.
  The T = 2 rule (best for new people without costing familiar ones, on seed 10) was also added after seeing that familiar people lose.
- The best T depends on how unfamiliar the photographer is: about 2.4 for new people, 1 for familiar ones. The model can't tell which it has.
- The model with the larger photo pool behaves the same: 2913 to 3035 at T = 2.4, 3029 at T = 2.

## Files

`hedge.py` rules and metrics; `hedge_learn.py` learned hedges; `hedge_fit.py` cross-validation on seed 10; `hedge_test.py` seeds 20-22;
`hedge_candidates.py`, `hedge_train.py` side experiments; `hedge_figure.py`; `hedge_site.py`.
In `~/orcd/scratch/osv5m-geosae/joint/`: `hedge_test.csv`, `hedge_differences.csv`, `hedge_curves.csv`, `hedge_curves.png`, `hedge_fit_*.csv`, `hedge_train.csv`, and
`figures_with_photos/site/index_hedged.html` (street photos: keep private), where every photo shows both guesses and six hedge strengths.

---

# Follow-up: guesses that may land anywhere, even in the sea

## Rules to test on seeds 20-22 (written 2026-12-28, 00:40, before running them there)

Chosen on seed 10 alone. Seeds 20-22 were already used for the T = 2 rule above, so they are not untouched.
Baseline: T = 2 expected GeoScore on cells. Against it: argmax; the same rule anywhere; the geometric median (T = 2.8) and the point with the least sum of distance^1.5 (T = 2.8),
each anywhere and on cells only; the center of the best 2,500 km circle (T = 2); the plain mean of the whole posterior (T = 2); the median used only for the least informed 10%;
the switch that cross-validation chose for GeoScore; learned gates for GeoScore and for mean km; a network that outputs a point, for mean km; the best constant guess.

## Answer

**Averaging is right if the goal is a small typical distance on hard photos. It is wrong for GeoScore.** Landing in the sea is not what matters: letting a guess
leave the training cells changes almost nothing (+4 GeoScore, 2 km). What matters is which score the guess is built for.

Photos by new people, mean of seeds 20-22. Every rule is the best guess for its own goal, given a flattened posterior.

| rule | GeoScore | mean km | root-mean-square km | median km | <750 km | >2,500 km | >5,000 km | in the sea |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| argmax | 2884 | 2137 | 4282 | 607 | 55.6% | 20.5% | 13.4% | 5% |
| **T = 2 expected GeoScore, cells** | 2991 | 1982 | 4111 | **536** | 59.4% | 18.5% | 12.4% | 4% |
| the same, anywhere | **2995** | 1980 | 4110 | 533 | **59.5%** | 18.5% | 12.4% | 6% |
| geometric median, anywhere | 2924 | **1906** | 3867 | 587 | 58.0% | 18.0% | 11.7% | 14% |
| least distance^1.5, anywhere | 2683 | 1999 | **3674** | 732 | 51.3% | 21.6% | 12.3% | 24% |
| plain weighted mean (T = 2) | 2719 | 1966 | 3730 | 715 | 51.8% | 20.4% | **11.3%** | 25% |
| center of the best 2,500 km circle | 2092 | 2384 | 4176 | 1325 | 22.6% | **14.8%** | 11.8% | 27% |
| best constant guess | 522 | 7057 | 8193 | 7885 | 2.6% | 76.7% | 67.3% | 0% |

"In the sea" means outside coarse country outlines, so coasts and small islands count: that is the 4-5% of the cell rules.

| gain over T = 2 on cells | all new people | every person counted once | least informed 10% |
|---|---|---|---|
| geometric median: GeoScore | -65 [-96, -28] | -123 [-154, -92] | -306 [-452, -204] |
| geometric median: km saved | +79 [7, 150] | +3 [-52, 63] | +258 [-128, 567] |
| geometric median: mean square error, 1000 km squared | +2.0 [0.9, 3.0] | +1.1 [0.3, 1.9] | +9.3 [4.0, 12.5] |
| plain mean: GeoScore | -271 [-314, -221] | -341 [-378, -304] | -634 [-817, -532] |
| plain mean: mean square error | +2.9 [1.8, 4.1] | +2.0 [1.4, 2.6] | +13.6 [10.5, 15.6] |
| anywhere instead of cells (T = 2): GeoScore | +4 [3, 6] | +3 [0, 5] | 0 [-4, 2] |

So the gain in mean distance is not certain, but the gain in squared distance is. For familiar people the median costs 178 GeoScore and 71 km.
`hedge_by_information.png` shows the gains by how much the model knows.

## Why GeoScore never wants the middle of two places

- **Two places:** exp(-d/1,493) falls fastest right next to a place. Moving off it loses more than you gain from getting closer to the other. This holds for any two weights and any distance:
  at 1,000 km apart, an end gets 3,779 and the middle 3,577; at 5,000 km apart, 2,588 against 937.
- **Three or more places around a point** can make the middle win, but only when close: three equal places must be under 1,130 km apart. A whole ring wins up to a radius of about 2,000 km.
- **On real posteriors** the best GeoScore point is over 200 km from any cell for only 0.1% of photos (T = 2). For the geometric median it is 3%, for the least-squares point 20%, for the best 5,000 km circle 67%.

Scores that punish far misses by their distance do want the middle, squared distance most of all.

## Photos with no information

I measured information by the GeoScore the model itself expects at T = 2. It ranks the real scores best (Spearman 0.56 on seed 10; entropy 0.51, distance from the prior 0.37, surest small gate 0.25).

1. **Few photos are truly uninformative: about 1%.** In the lowest 1% the T = 2 guess is not clearly better than a constant guess (+209 [-173, 681]). In the lowest 2% it is (+385 [22, 726]), and in the lowest 10% it gets
   1,270 against 332. Even hard photos carry a lot of information.
2. **The lowest 0.5% is where your idea works for GeoScore too, but it is not established.** There the median gets 727 against 589 and saves 1,450 km. That is about 150 photos by 50 people, and several I looked at are indoor photos from Russia. The interval for the GeoScore gain is
   [-349, 459], counting each person once reverses the sign, and seed 10's lowest 1% shows the opposite (404 against 552).
3. **What they look like.** A random 30 from the lowest 3%: about 5 are not street views (a desk, a stack of papers, a blurred table), one is a chameleon, one a tunnel mouth. The rest are ordinary roads, walls and trees that could be on several continents.
4. **Image quality does not predict it.** Blur, darkness, contrast, detail and bytes per pixel correlate with the model's expected score at about 0.10 or less (7,521 photos on seed 10, 10,101 on seeds 20-22).
   Of the least informed 10%, 23% are among the worst 5% on some measure, against 15% elsewhere. The model is not specially overconfident on bad images: blurry photos get 2,583 where it claims 2,889, all photos 3,190 where it claims 3,326.

## Switching and learning

| rule | GeoScore, against T = 2 | km saved, against T = 2 |
|---|---|---|
| median only for the least informed 10% | -33 [-44, -21] | +27 [-15, 70] |
| switch chosen for GeoScore on seed 10 | -6 [-15, 0] | -27 [-43, -12] |
| learned gate, for GeoScore | +10 [4, 17]; each person once -3 [-16, 9] | +14 [3, 24] |
| learned gate, for mean km | -45 [-70, -18] | +86 [30, 142]; each person once +25 [-22, 74] |
| network that outputs a point, for mean km | -97 [-133, -63] | +39 [-3, 81] |

- **The point network overfits.** For GeoScore it gains 38 on its own training people and loses 18 on others. Adding image quality makes that +54 and -31, adding the encoding +79 and -48.
- Averaging inside the best cluster only, and shrinking toward the mean, did not beat T = 2 for GeoScore in cross-validation (-21 and -1).

## Which to use

- **GeoScore, median error, right within 750 km:** T = 2 expected GeoScore. Letting it leave the cells is free but worth only 4 points.
- **Mean distance:** the geometric median, anywhere. **Root-mean-square distance:** least distance^1.5, or the plain mean.
- **Fewest misses over 2,500 km:** the center of the best 2,500 km circle, at the price of nearly all close hits.

## Examples (`#photo/N` in `index_hedged2.html`, errors for T = 2 and for the geometric median)

These come from the site's 16 least informed photos by new people. The median is over 100 km closer on 10 of them and farther on 5, and it gets 693 GeoScore against 902.

| photo | what it is | T = 2 | median | where the median lands |
|---|---|---:|---:|---|
| 207 | stack of papers on a desk, Russia | 10,460 km | 2,498 km | sea off Italy: helps |
| 72 | blurry night view through a windshield, Russia | 8,063 km | 1,618 km | Baltic Sea: helps |
| 241 | building site, Ivory Coast | 7,184 km | 2,984 km | mid-Atlantic: helps, but still scores 680 |
| 14 | highway in Mexico | 492 km | 8,457 km | sea off Morocco: hurts |
| 257 | road tunnel, Japan | 425 km | 8,572 km | Romania: hurts |

## Limits

- Seeds 20-22 have now been used for several rounds. The rules were fixed on seed 10 and written down first, but the lowest 0.5% and 1% splits were chosen afterwards.
- 1,783 people, and the least informed 10% come from 466 of them, so its intervals are wide.
- The larger-pool model agrees: median against T = 2, -112 GeoScore and 45 km saved [-22, 112].

## Files (follow-up)

`hedge_anywhere.py` rules; `hedge_theory.py`; `hedge_quality.py`; `hedge_point_net.py`; `hedge_anywhere_fit.py` (seed 10); `hedge_anywhere_test.py` (seeds 20-22); `hedge_uninformed.py`, `hedge_look.py`; `hedge_anywhere_figure.py`; `hedge_site2.py`.
Outputs in the joint folder: `hedge_anywhere_*.csv`, `hedge_anywhere_plan.json`, `hedge_quality.parquet`, `hedge_by_information.png`. With street photos, so private: `figures_with_photos/site/index_hedged2.html`, `hedge_least_informed.png`, `hedge_site_least_informed.png`, `hedge_shot_*.png`.
