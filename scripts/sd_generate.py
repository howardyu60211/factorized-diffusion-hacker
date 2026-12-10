"""
Factorized Diffusion on a *latent* model (Stable Diffusion v1.4, ungated, 512 px).

  --mode latent : the paper's Appendix F — apply the decomposition to the 4-channel
                  latent noise estimates directly (only hybrid/color make sense).
  --mode vae    : OUR hack — compose in PIXEL space through the VAE, on x0-predictions:
                    x0_i   = (z_t - sqrt(1-a) eps_i) / sqrt(a)          per prompt
                    x0_pix = sum_i f_i( Dec(x0_i) )                      Eq. (4), on x0
                    eps~   = (z_t - sqrt(a) Enc(x0_pix)) / sqrt(1-a)
                  For a pixel model with linear f_i, composing x0-predictions is EXACTLY
                  composing eps (x0 is affine in eps and sum_i f_i = I), so this is the
                  paper's method with the VAE inserted. Cost: N decodes + 1 encode / step.
                  Inverse problem (Eq. 20) becomes even simpler in x0-space:
                    x0_pix = f_ref(x_ref) + sum_{i != ref} f_i(Dec(x0_i))
  --mode vanilla: plain SD with the first prompt.

Sigma / kernel are given on the 64-px grid like the paper (x8 at 512 px).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorized import decompositions as D  # noqa: E402
from factorized import viz  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPO = "CompVis/stable-diffusion-v1-4"
SCALE = 0.18215


def pixel_decomp(a, f=8):
    taps = lambda s: int(6 * s) | 1  # noqa: E731  (paper's fixed 33 taps would truncate at 512 px)
    if a.decomp == "hybrid":
        return D.LowHigh(a.sigma * f, size=taps(a.sigma * f))
    if a.decomp == "hybrid_fft":
        return D.LowHighFFT(a.sigma * f)
    if a.decomp == "triple":
        return D.Triple(a.sigma * f, a.sigma2 * f, size=taps(a.sigma2 * f))
    if a.decomp == "color":
        return D.ColorGray()
    if a.decomp == "colorblind":
        return D.ColorBlind(a.cb_kind)
    if a.decomp == "motion":
        return D.Motion(int(a.kernel * f) | 1, a.direction)
    raise ValueError(a.decomp)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["latent", "vae", "vanilla"], default="vae")
    p.add_argument("--decomp", default="hybrid",
                   choices=["hybrid", "hybrid_fft", "triple", "color", "colorblind", "motion"])
    p.add_argument("--prompts", nargs="+", required=True, help="one per component, decomposition order")
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--sigma2", type=float, default=1.6)
    p.add_argument("--kernel", type=int, default=7)
    p.add_argument("--direction", default="diag")
    p.add_argument("--cb-kind", default="deutan")
    p.add_argument("--ref", default=None)
    p.add_argument("--ref-component", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=7.5)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--tag", default=None)
    a = p.parse_args()

    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    dev, dt = "cuda", torch.float16
    tok = CLIPTokenizer.from_pretrained(REPO, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(REPO, subfolder="text_encoder", torch_dtype=dt).to(dev)
    unet = UNet2DConditionModel.from_pretrained(REPO, subfolder="unet", torch_dtype=dt).to(dev).eval()
    vae = AutoencoderKL.from_pretrained(REPO, subfolder="vae", torch_dtype=dt).to(dev).eval()
    sched = DDIMScheduler.from_pretrained(REPO, subfolder="scheduler")

    def embed(ps):
        ids = tok(ps, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(dev)
        return te(ids)[0]

    d_pix = pixel_decomp(a)
    if a.mode == "vanilla":
        prompts, d_use = a.prompts[:1], D.Scaling([1.0])
    elif a.mode == "latent":
        assert a.decomp in ("hybrid", "color"), "latent mode: only hybrid / color are definable"
        prompts = a.prompts
        d_use = D.LowHigh(a.sigma) if a.decomp == "hybrid" else D.ColorGray()  # on the 64x64x4 latent
    else:
        prompts, d_use = a.prompts, d_pix
    assert len(prompts) == d_use.n
    N = len(prompts)
    enc = torch.cat([embed([""]), embed(prompts)])

    ref = None
    if a.ref:
        ref = viz.from_pil(Image.open(a.ref), 512, dev)

    tag = a.tag or f"sd_{a.mode}_{a.decomp}"
    out = ROOT / "outputs" / tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=2, ensure_ascii=False)
    if ref is not None:
        viz.to_pil(ref).save(out / "ref.png")

    for seed in a.seeds:
        g = torch.Generator(dev).manual_seed(seed)
        z = torch.randn(1, 4, 64, 64, generator=g, device=dev, dtype=torch.float32)
        sched.set_timesteps(a.steps, device=dev)
        frames, t0 = [], time.time()
        for i, t in enumerate(sched.timesteps):
            e = unet(z.to(dt).expand(N + 1, -1, -1, -1), t, encoder_hidden_states=enc).sample.float()
            eps_i = e[:1] + a.cfg * (e[1:] - e[:1])
            ab = sched.alphas_cumprod[t].to(dev)
            if a.mode != "vae":
                eps = d_use.combine(list(eps_i.split(1)))
            else:
                x0_i = (z - (1 - ab).sqrt() * eps_i) / ab.sqrt()
                pix_i = vae.decode((x0_i / SCALE).to(dt)).sample.float()
                comps = [d_pix.components(pix_i[k:k + 1])[k] for k in range(N)]
                if ref is not None:
                    comps[a.ref_component] = d_pix.components(ref)[a.ref_component]
                pix = sum(comps)
                x0 = vae.encode(pix.to(dt)).latent_dist.mean.float() * SCALE
                eps = (z - ab.sqrt() * x0) / (1 - ab).sqrt()
                if a.gif and i % 2 == 0:
                    frames.append(viz.labelled_row(
                        [viz.to_pil(pix)] + [viz.component_to_pil(c) if j else viz.to_pil(c)
                                             for j, c in enumerate(d_pix.components(pix))],
                        [f"x0  t={int(t)}"] + [f"f_{n}" for n in d_pix.names], height=256))
            z = sched.step(eps, t, z).prev_sample.float()
        img = vae.decode((z / SCALE).to(dt)).sample.float()
        viz.save_report(out / f"seed{seed}.png", d_pix, img, a.prompts)
        if frames:
            viz.save_gif(frames, out / f"seed{seed}_denoise.gif")
        print(f"[{tag}] seed {seed}: {time.time() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
              flush=True)


if __name__ == "__main__":
    main()
