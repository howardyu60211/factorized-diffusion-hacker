"""Lower a reference image's contrast around its mean (x' = mean + k (x - mean)).

Lesson from the hidden-text task: a high-contrast reference (black-and-white text, a panda's patches,
a skull's eye sockets) forces its shape through even at close range. Softening the reference only
changes x_ref, so the projection stays exactly the paper's linear one.

    python scripts/soften_ref.py data/gen2_skull.png data/gen2_skull_c60.png --k 0.6
"""

import argparse

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("ref")
p.add_argument("out")
p.add_argument("--k", type=float, default=0.6)
a = p.parse_args()
x = np.asarray(Image.open(a.ref).convert("RGB"), dtype=np.float32) / 255
y = x.mean() + a.k * (x - x.mean())
Image.fromarray((np.clip(y, 0, 1) * 255).round().astype(np.uint8)).save(a.out)
print("saved", a.out)
