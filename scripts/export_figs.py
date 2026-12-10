"""Export each 'view' of one sample as its own PNG for the slides (labels live in the slide HTML).

    python scripts/export_figs.py outputs/sd_cb_landscape_fox 1 cb_fox
    -> outputs/figs/cb_fox_0.png (full image), cb_fox_1.png (colour-blind view), ...
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from factorized import viz  # noqa: E402
from generate import build_decomp  # noqa: E402
from sd_generate import pixel_decomp  # noqa: E402

run, seed, name = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
a = argparse.Namespace(**json.load(open(run / "args.json")))
decomp = pixel_decomp(a) if hasattr(a, "mode") else build_decomp(a).scaled(4)
x = viz.from_pil(Image.open(run / f"seed{seed}.png"))
views, labels = viz.views_for(decomp, x)
out = HERE.parent / "outputs" / "figs"
out.mkdir(parents=True, exist_ok=True)
for k, v in enumerate(views):
    v.resize((512, 512), Image.LANCZOS).save(out / f"{name}_{k}.png")
print(name, [f"{k}:{l}" for k, l in enumerate(labels)])
