"""Rough person silhouette for the region hybrid: everything that is NOT the bright, low-saturation
lavender backdrop, with each row filled between its leftmost and rightmost person pixel (so the white
shirt / microphone count as person). Good enough for a blurred low-pass constraint.

    python scripts/make_person_mask.py data/rick_ref.png data/rick_person_mask.png --ellipse 252 165 68 92
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

p = argparse.ArgumentParser()
p.add_argument("ref")
p.add_argument("out")
p.add_argument("--feather", type=float, default=6.0)
p.add_argument("--ellipse", type=int, nargs=4, default=None, metavar=("CX", "CY", "RX", "RY"),
               help="also include this ellipse (e.g. a pale face the colour test misses)")
a = p.parse_args()

im = Image.open(a.ref).convert("RGB")
hsv = np.asarray(im.convert("HSV")).astype(np.float32) / 255
hue, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
backdrop = (val > 0.62) & (sat < 0.32) & ((hue > 190) | (sat < 0.12))
person = ~backdrop
person = np.asarray(Image.fromarray((person * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(7))
                    .filter(ImageFilter.MaxFilter(7))) > 0  # drop speckles in the window lattice
filled = np.zeros_like(person)
for y in range(person.shape[0]):
    xs = np.flatnonzero(person[y])
    if xs.size > 8:
        filled[y, xs[0]:xs[-1] + 1] = True
if a.ellipse:
    cx, cy, rx, ry = a.ellipse
    ell = Image.new("L", im.size, 0)
    ImageDraw.Draw(ell).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    filled |= np.asarray(ell) > 0
m = Image.fromarray((filled * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(a.feather))
m.save(a.out)
print("saved", a.out, f"area={filled.mean():.2f}")
