"""Re-draw *_views.png / *_pyramid.png for finished runs from their saved PNGs + args.json
(no GPU needed).   python scripts/rerender_views.py outputs/sd_cb_landscape_fox [...]"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from factorized import viz  # noqa: E402
from generate import build_decomp  # noqa: E402  (DeepFloyd runs)
from sd_generate import pixel_decomp  # noqa: E402  (Stable Diffusion runs)

for d in map(Path, sys.argv[1:]):
    a = argparse.Namespace(**json.load(open(d / "args.json")))
    decomp = pixel_decomp(a) if hasattr(a, "mode") else build_decomp(a).scaled(4)
    for f in sorted(d.glob("seed*.png")):
        if not f.stem[4:].isdigit():  # skip seed0_views.png, seed0_64.png, …
            continue
        viz.save_report(f, decomp, viz.from_pil(Image.open(f)), a.prompts)
    print("rerendered", d)
