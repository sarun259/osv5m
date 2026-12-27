# A model of features as noisy maps, and whether real SAE features follow it

On a laptop, we made up features with a known relationship to location, to test whether the published
head (the MLP) can learn from them. This file describes the models we tried. **The question for you: do
the real SAE features look like any of them, and with how much noise?**

`RESULTS.md` already rules out the strictest version, where a feature is a list of places. The later
models are softer: a feature varies smoothly over the globe, and each image adds noise. A feature like
"roadside shops" could fit that, being common in some areas, rare in others and never certain.

The code (`scripts/synthetic/`) isn't pushed. Everything needed to rebuild the models is below.

## The models, in the order we tried them
All have 512 features and points spread evenly over the globe. `m(place)` is a feature's map, from 0 to 1.

| | Model | The feature's value for an image |
|---|---|---|
| 1 | **Circles** | 1 if the place is in any of the feature's 1-10 circles (radius 200-2,500 km), otherwise 0 |
| 2 | **Map as value** | `m(place)`, no noise |
| 3 | **Map as probability** | 1 with probability `m(place)`, otherwise 0 |
| 4 | **Map plus noise** (latest) | `m(place)` + Gaussian noise with standard deviation 0.3, 1 or 2 |

In 3 and 4, the randomness is independent for every image and every feature.

### How a map is made
1. Make a smooth random landscape: `h(place) = sum over 32 waves of cos(w · place + phase)`, where `place`
   is a unit vector, phases are uniform, and each `w` is a 3D Gaussian with standard deviation
   `6371 / length`. `length` sets the width of the hills, and is log-uniform per feature.
2. Choose two levels. Below `low` the map is 0, and above `high` it is 1.
3. In between, `t = (h - low) / (high - low)` and `m = t² (3 - 2t)`, which joins the flat parts smoothly.

So each map has flat areas at 0, flat areas at 1, and ramps between them. We used two styles:

| | Blobs (models 2, 3) | Long ramps (models 3, 4) |
|---|---|---|
| `length` | 500-3,000 km | 500-2,000 km |
| Levels | above 0 on 2-25% of the globe; 20-80% of that is at 1 | `m > 0.5` on 25-35% of the globe; `low` and `high` are 0.6-1.1 standard deviations of `h` either side of that level |
| Result | mostly 0, a few areas of 1, short ramps | on average 38% flat 0, 54% ramp, 9% flat 1 |
| Separate flat areas per map | not measured | median 10 of 0s and 13 of 1s |

The long-ramp shares were chosen by hand, not fitted to anything. Real SAE features are active for far
fewer images (32 of 8,192 per image), so expect different shares and a much lower peak than 1.

## What the head did with them
"Best possible" is Bayes' rule with the true maps and noise. The task is to choose among 2,189 map cells.

| Model | Head: correct cell | Best possible |
|---|---:|---:|
| Circles, combinations of features seen in training | 71% | 74% |
| Circles, new combinations | 49% | 77% |
| Map as probability, blobs | 86.5% | 89.9% |
| Map as probability, long ramps | 80.7% | 89.2% |
| Map plus noise 0.3, long ramps | 81% | 91.5% |
| Map plus noise 1, long ramps | 57% | 72% |
| Map plus noise 2, long ramps | 24% | 42% |

At noise 1 we also trained on new points every epoch (62%), then also decreased the learning rate (60%),
then also raised it to 1e-3 (63%). About 9 points of the gap remain unexplained. All of this is from one
random set of maps.

**Why the noise level matters:** it decides how much there is to gain from a better head. Even noise
larger than the map's whole range leaves a lot of information, because 512 independent features are
combined. If real noise is shared between features, that no longer holds.

## Checking the real features
`codes.npz` (strengths, 0 when inactive) and `evaluation_images.parquet` (one image per held-out sequence)
from the main run have what's needed. Suggested checks, for each usable feature:

1. **Is there a map at all?** Predict an image's strength from the average over nearby images, leaving
   itself out. Try several radii (such as 50, 200 and 1,000 km). Report the share of variance this
   explains. Repeat while ignoring images within about 25 km, since those may show the same street.
2. **How noisy is it?** Divide the standard deviation of what's left over by the range of the estimated map
   (such as its 1st to 99th percentile). This is comparable to our 0.3, 1 and 2.
3. **What shape is the map?** Estimate the shares that are flat near 0, flat near the top, and ramp, and
   count the separate areas. Averaging blurs sharp edges into ramps, so also run this on made-up
   features sampled at the same image locations, where the true shape is known.
4. **What kind of noise?** Model 4 predicts the same spread everywhere. Model 3 predicts on/off values
   whose frequency follows the map. TopK sets most strengths to exactly 0, so a mix is likely: whether
   the feature is active, and how strong it is when active. Check the two parts separately.
5. **Is the noise independent between features?** Correlate the leftovers of pairs of features. We assumed
   zero. Scene types, seasons and cameras probably break this, and TopK makes features compete.

**Controls:** the same features with locations shuffled between images (should show no map), encoder
coordinates and random directions (is the SAE any better?), and made-up features from models 3 and 4
(should pass). Images are very unevenly spread over the globe, so shares of images aren't shares of area.

**What would count against the model:** location explains little more than in the shuffled control, the
maps have no flat areas, or the leftovers are strongly correlated. A clear no is as useful as a yes.
Don't tune settings until the features fit. The rules in `INSTRUCTIONS.md` still apply.

**Most useful to report back:** the typical noise level, realistic map shares and peak heights, and how
correlated the noise is. With those, the made-up features can be made to match the real ones.
