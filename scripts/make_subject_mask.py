"""Silhouette mask for a subject on a plain backdrop (the v2 'generate, then hide' references).

The backdrop colour is the median of the image border; a pixel is subject if it differs from it by
more than --thr (RGB distance, 0-1). Only the largest blob is kept and its holes are filled, small
speckles removed, then the mask is feathered -- it only gates a blurred low-pass, so rough is fine.

    python scripts/make_subject_mask.py data/gen2_cat.png data/gen2_cat_mask.png
"""

import argparse

import numpy as np
from scipy import ndimage
from PIL import Image, ImageFilter

p = argparse.ArgumentParser()
p.add_argument("ref")
p.add_argument("out")
p.add_argument("--thr", type=float, default=0.2)
p.add_argument("--feather", type=float, default=6.0)
a = p.parse_args()

x = np.asarray(Image.open(a.ref).convert("RGB"), dtype=np.float32) / 255
b = 6
border = np.concatenate([x[:b].reshape(-1, 3), x[-b:].reshape(-1, 3), x[:, :b].reshape(-1, 3), x[:, -b:].reshape(-1, 3)])
bg = np.median(border, axis=0)
subj = np.linalg.norm(x - bg, axis=-1) > a.thr
subj = np.asarray(Image.fromarray((subj * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))
                  .filter(ImageFilter.MaxFilter(9))) > 0
lab, n = ndimage.label(subj)  # keep the largest blob (drops floor / shadow fragments), fill its holes
if n:
    subj = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
filled = ndimage.binary_fill_holes(subj)
Image.fromarray((filled * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(a.feather)).save(a.out)
print("saved", a.out, f"backdrop={np.round(bg, 2)} area={filled.mean():.2f}")
