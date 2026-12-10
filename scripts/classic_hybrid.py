"""Classic (Oliva et al. 2006 style) hybrid baseline: low-pass of image A + high-pass of image B,
using the *same* Gaussian decomposition as our factorized runs, so the only difference is
that the two images were generated independently.

    python scripts/classic_hybrid.py outputs/sd_vanilla_tiger/seed0.png outputs/sd_vanilla_plants/seed0.png \
        --sigma 16 --out outputs/classic_tiger_plants/s0_0.png
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factorized import viz  # noqa: E402
from factorized.decompositions import LowHigh  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("low")
p.add_argument("high")
p.add_argument("--sigma", type=float, default=16.0, help="pixels at 512 px (= sigma 2 at 64 px x 8)")
p.add_argument("--out", required=True)
a = p.parse_args()

d = LowHigh(sigma=a.sigma, size=int(6 * a.sigma) | 1)
lo = viz.from_pil(Image.open(a.low))
hi = viz.from_pil(Image.open(a.high))
with torch.no_grad():
    x = d.components(lo)[0] + d.components(hi)[1]
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
viz.save_report(out, d, x.clamp(-1, 1), ["a photo of a tiger (low)", "a photo of houseplants (high)"])
print(out)
