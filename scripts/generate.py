"""
Generate factorized-diffusion illusions with DeepFloyd IF (stage I 64px -> stage II 256px).

Examples
--------
# hybrid image (prompt order = decomposition order: low, high)
python scripts/generate.py --decomp hybrid --sigma 2 \
    --prompts "a photo of a cat" "a photo of a dog" --seeds 0 1 2 3 --tag cat_dog

# inverse hybrid: low frequencies come from YOUR photo
python scripts/generate.py --decomp hybrid --sigma 2 --ref data/nycu.jpg --ref-component 0 \
    --prompts "" "a photo of a forest" --tag nycu_forest
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorized import decompositions as D  # noqa: E402
from factorized import models, viz  # noqa: E402
from factorized.sampler import factorized_sample, prepare_stage2_condition  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def build_decomp(a) -> D.Decomposition:
    if a.decomp == "hybrid":
        return D.LowHigh(a.sigma)
    if a.decomp == "hybrid_fft":
        return D.LowHighFFT(a.sigma)
    if a.decomp == "hybrid_luma":
        return D.LowLumaHigh(a.sigma)
    if a.decomp == "hybrid_region":
        # inside --mask: colour + finer detail (sigma2); inside --mask-luma (default: everywhere else):
        # luminance at sigma; the rest is free, or only coarsely pinned with --sigma-bg
        def load(p):
            m = torch.from_numpy(np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0)
            return m[None, None]
        return D.RegionHybrid(load(a.mask) if a.mask else None, a.sigma, a.sigma2,
                              mask_luma=load(a.mask_luma) if a.mask_luma else None, sigma_bg=a.sigma_bg,
                              mask_norm=a.mask_norm)
    if a.decomp == "triple":
        return D.Triple(a.sigma, a.sigma2)
    if a.decomp == "color":
        return D.ColorGray()
    if a.decomp == "colorblind":
        return D.ColorBlind(a.cb_kind)
    if a.decomp == "motion":
        return D.Motion(a.kernel, a.direction)
    raise ValueError(a.decomp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decomp", default="hybrid",
                   choices=["hybrid", "hybrid_fft", "hybrid_luma", "hybrid_region", "triple", "color",
                            "colorblind", "motion"])
    p.add_argument("--mask", default=None, help="hybrid_region: grayscale mask, white = pin more of --ref")
    p.add_argument("--mask-luma", default=None, help="hybrid_region: pin luminance only here (e.g. a person)")
    p.add_argument("--sigma-bg", type=float, default=None, help="hybrid_region: coarse luma pin elsewhere")
    p.add_argument("--mask-norm", action="store_true",
                   help="hybrid_region: blur inside --mask by normalised convolution (no backdrop bleed)")
    p.add_argument("--prompts", nargs="+", required=True, help="one per component, decomposition order")
    p.add_argument("--sigma", type=float, default=2.0, help="Gaussian sigma at 64px (x4 at 256px)")
    p.add_argument("--sigma2", type=float, default=1.6)
    p.add_argument("--kernel", type=int, default=7, help="motion kernel at 64px (x4 at 256px)")
    p.add_argument("--direction", default="diag")
    p.add_argument("--cb-kind", default="deutan")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps1", type=int, default=30)
    p.add_argument("--steps2", type=int, default=30)
    p.add_argument("--cfg1", type=float, default=7.0)
    p.add_argument("--cfg2", type=float, default=4.0)
    p.add_argument("--noise-level", type=int, default=50, help="stage II noise augmentation")
    p.add_argument("--no-stage2", action="store_true")
    p.add_argument("--stage2-plain", action="store_true",
                   help="stage II with ONE prompt (last) instead of factorized — ablation")
    p.add_argument("--ref", type=str, default=None, help="real image for the inverse problem")
    p.add_argument("--ref-component", type=int, default=0)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--tag", default=None)
    a = p.parse_args()

    decomp = build_decomp(a)
    assert len(a.prompts) == decomp.n, f"{a.decomp} needs {decomp.n} prompts: {decomp.names}"
    tag = a.tag or f"{a.decomp}_{int(time.time())}"
    out = ROOT / "outputs" / tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=2, ensure_ascii=False)

    # prompts for components that are fixed to a reference image are irrelevant; use ""
    embeds = models.encode_prompts(a.prompts + [""])
    prompt_embeds, uncond = embeds[:-1], embeds[-1:]

    dev = "cuda"
    unet1, sched1, _ = models.load_stage(1, dev)
    if not a.no_stage2:
        unet2, sched2, noising = models.load_stage(2, dev)

    ref64 = ref256 = None
    if a.ref:
        img = Image.open(a.ref)
        ref64 = viz.from_pil(img, 64, dev)
        ref256 = viz.from_pil(img, 256, dev)
        viz.to_pil(ref256).save(out / "ref.png")

    for seed in a.seeds:
        g = torch.Generator(dev).manual_seed(seed)
        frames = []

        def cb(st, size):
            if a.gif and (st.i % 2 == 0 or st.i == a.steps1 - 1):
                frames.append(viz.labelled_row(
                    [viz.to_pil(st.x0_hat)] + [viz.component_to_pil(c) if j else viz.to_pil(c)
                                               for j, c in enumerate(decomp_s.components(st.x0_hat))],
                    [f"x0_hat  t={st.t}"] + [f"f_{n}" for n in decomp_s.names], height=256))

        t0 = time.time()
        decomp_s = decomp
        x_T = torch.randn(1, 3, 64, 64, generator=g, device=dev)
        x64 = factorized_sample(unet1, sched1, decomp, prompt_embeds.to(dev), uncond.to(dev), x_T,
                                a.steps1, a.cfg1, g, ref=ref64, ref_component=a.ref_component,
                                callback=lambda s: cb(s, 64))
        viz.to_pil(x64).save(out / f"seed{seed}_64.png")
        result, d_final = x64, decomp

        if not a.no_stage2:
            decomp_s = d2 = decomp.scaled(4)
            cond, nl = prepare_stage2_condition(x64, 256, noising, a.noise_level, g)
            x_T2 = torch.randn(1, 3, 256, 256, generator=g, device=dev)
            if a.stage2_plain:
                d2 = D.Scaling([1.0])
                pe = prompt_embeds[-1:]
            else:
                pe = prompt_embeds
            result = factorized_sample(unet2, sched2, d2, pe.to(dev), uncond.to(dev), x_T2, a.steps2,
                                       a.cfg2, g, cond_image=cond, noise_level=nl,
                                       ref=None if a.stage2_plain else ref256, ref_component=a.ref_component,
                                       callback=lambda s: cb(s, 256))
            d_final = decomp.scaled(4)

        viz.save_report(out / f"seed{seed}.png", d_final, result, a.prompts)
        if frames:
            viz.save_gif(frames, out / f"seed{seed}_denoise.gif")
        mem = torch.cuda.max_memory_allocated() / 2**30
        print(f"[{tag}] seed {seed}: {time.time() - t0:.1f}s, peak VRAM {mem:.2f} GiB -> {out}", flush=True)


if __name__ == "__main__":
    main()
