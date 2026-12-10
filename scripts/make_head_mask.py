"""Tight head mask (hair + skin) for the region hybrid: colour threshold inside a rough ellipse.

    python scripts/make_head_mask.py data/rick_ref.png data/rick_head_mask.png --ellipse 252 162 82 104

A loose ellipse also pins the background around the head, which IF turns into a white 'halo'."""

import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

p = argparse.ArgumentParser()
p.add_argument("ref")
p.add_argument("out")
p.add_argument("--ellipse", type=int, nargs=4, default=[252, 162, 82, 104], metavar=("CX", "CY", "RX", "RY"))
p.add_argument("--min-sat", type=float, default=0.22)
p.add_argument("--erode", type=int, default=9, help="shrink (px, odd) so no background is pinned at the edge")
a = p.parse_args()

im = Image.open(a.ref).convert("RGB")
hsv = np.asarray(im.convert("HSV")).astype(np.float32) / 255
hue, sat = hsv[..., 0] * 360, hsv[..., 1]
warm = ((hue < 45) | (hue > 340)) & (sat > a.min_sat)  # hair + skin; lavender bg / grey mic are excluded
cx, cy, rx, ry = a.ellipse
ell = Image.new("L", im.size, 0)
ImageDraw.Draw(ell).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
m = Image.fromarray(((warm & (np.asarray(ell) > 0)) * 255).astype(np.uint8))
m = m.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.MinFilter(11))  # close holes (eyes, brows)
if a.erode > 1:  # a pinned lavender rim around the head shows up as a purple outline
    m = m.filter(ImageFilter.MinFilter(a.erode))
m.filter(ImageFilter.GaussianBlur(3)).save(a.out)
print("saved", a.out)
