"""Purity and edge precision if the drawn maps were exactly the true regions: what limits the scores besides the method. CPU, about a minute."""

import torch

from minimal_measure import BAND_KM, Truth
from minimal_world import WORLDS, Made, World

torch.set_num_threads(4)
truth = Truth(Made(World(**WORLDS["medium"]), "cpu"))
rows = []
for g in range(truth.region.shape[1]):
    inside, near = truth.region[:, g], truth.to_border(truth.region_cells[:, g])[truth.cell] < BAND_KM
    just_in, just_out = inside & near, ~inside & near
    if min(just_in.sum(), just_out.sum()) >= 15:
        a, b = truth.present[just_in, g].mean().item(), truth.present[just_out, g].mean().item()
        rows.append(((a - b) / max(a, b, 0.02), truth.made.fade_km[g].item()))
sharp, fading = ([e for e, km in rows if (km <= 20) == kind] for kind in [True, False])
print(f"edge precision of the true regions: {sum(sharp) / len(sharp):.2f} for {len(sharp)} features with sharp edges, {sum(fading) / len(fading):.2f} for {len(fading)} that fade out, "
      f"{sum(e for e, _ in rows) / len(rows):.2f} overall")
