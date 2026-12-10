"""
Our own reverse-diffusion loop for DeepFloyd IF (stage I 64px, stage II 256px)
with Factorized Diffusion (Geng, Park & Owens, ECCV 2024).

We only borrow `UNet2DConditionModel` + `DDPMScheduler` from diffusers; the
sampling loop (CFG, noise composition, variance handling, inverse-problem
projection) is written here so every line can be shown in class.

The whole paper, in four lines (see `factorized_step`):

    eps_i      = eps_uncond + s * (eps_cond_i - eps_uncond)     # CFG per prompt
    eps_tilde  = sum_i f_i(eps_i)                                # Eq. (4)
    x_{t-1}    = scheduler.step(eps_tilde, t, x_t)               # unchanged
    [inverse]  x_{t-1} <- f_1(noised x_ref) + sum_{i>1} f_i(x_{t-1})   # Eq. (20)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from .decompositions import Decomposition


@dataclass
class StageState:
    """Things the callback can look at (for GIFs / component visualisation)."""

    i: int
    t: int
    x: torch.Tensor          # x_{t-1} after the update
    eps_tilde: torch.Tensor  # composite noise estimate
    x0_hat: torch.Tensor     # predicted clean image from eps_tilde


def _alpha_bar(scheduler, t: int) -> torch.Tensor:
    if t < 0:
        return torch.tensor(1.0)
    return scheduler.alphas_cumprod[t]


def _noise_like(x, generator):
    return torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)


@torch.no_grad()
def factorized_sample(
    unet,
    scheduler,
    decomp: Decomposition,
    prompt_embeds: torch.Tensor,     # (N, L, D) — one prompt per component, in decomp order
    uncond_embeds: torch.Tensor,     # (1, L, D)  — embedding of "" for CFG
    x_T: torch.Tensor,               # (1, 3, H, W) initial noise
    steps: int = 30,
    guidance: float = 7.0,
    generator: torch.Generator | None = None,
    # stage II only
    cond_image: torch.Tensor | None = None,   # (1, 3, H, W) noised upsampled stage-I output
    noise_level: torch.Tensor | None = None,  # (1,) long
    # inverse problem (Sec. 3.5)
    ref: torch.Tensor | None = None,          # (1, 3, H, W) in [-1, 1]
    ref_component: int = 0,                   # which f_i is held fixed to f_i(ref)
    variance: str = "mean",                   # how to merge IF's learned variance channels
    callback: Callable[[StageState], None] | None = None,
) -> torch.Tensor:
    device, dtype = x_T.device, unet.dtype
    N = decomp.n
    assert prompt_embeds.shape[0] == N, "one prompt per component"

    scheduler.set_timesteps(steps, device=device)
    timesteps = scheduler.timesteps

    # Batch = [uncond, cond_1, ..., cond_N].  All components see the SAME x_t,
    # so the unconditional estimate is shared: N+1 UNet rows instead of 2N.
    enc = torch.cat([uncond_embeds, prompt_embeds]).to(device, dtype)
    x = x_T.float()

    for i, t in enumerate(timesteps):
        inp = x.to(dtype).expand(N + 1, -1, -1, -1)
        kwargs = {}
        if cond_image is not None:  # stage II: UNet input = [x_t, upsampled low-res image]
            inp = torch.cat([inp, cond_image.to(dtype).expand(N + 1, -1, -1, -1)], dim=1)
            kwargs["class_labels"] = noise_level.to(device).expand(N + 1)
        inp = scheduler.scale_model_input(inp, t)
        out = unet(inp, t, encoder_hidden_states=enc, **kwargs).sample.float()

        eps, var = out[:, :3], out[:, 3:]                       # IF predicts eps AND variance
        eps_u, eps_c = eps[:1], eps[1:]
        eps_i = eps_u + guidance * (eps_c - eps_u)              # (N,3,H,W) CFG per prompt

        # ---------------- Factorized Diffusion, Eq. (4) ----------------
        eps_tilde = decomp.combine(list(eps_i.split(1)))
        # ----------------------------------------------------------------

        # learned-range variance is NOT a noise estimate -> do not decompose it
        if variance == "mean":
            v = var[1:].mean(0, keepdim=True)
        elif variance == "first":
            v = var[1:2]
        else:
            raise ValueError(variance)

        step = scheduler.step(torch.cat([eps_tilde, v], dim=1), t, x, generator=generator)
        x = step.prev_sample.float()

        # ---------------- inverse problem, Eq. (20) ---------------------
        if ref is not None:
            t_prev = int(timesteps[i + 1]) if i + 1 < len(timesteps) else -1
            ab = _alpha_bar(scheduler, t_prev).to(device)
            ref_t = ab.sqrt() * ref + (1 - ab).sqrt() * _noise_like(ref, generator)
            cx, cr = decomp.components(x), decomp.components(ref_t)
            x = sum(cr[j] if j == ref_component else cx[j] for j in range(N))
        # ----------------------------------------------------------------

        if callback is not None:
            callback(StageState(i, int(t), x, eps_tilde, step.pred_original_sample.float()))

    return x


@torch.no_grad()
def vanilla_sample(unet, scheduler, prompt_embeds, uncond_embeds, x_T, steps=30, guidance=7.0,
                   generator=None, cond_image=None, noise_level=None):
    """Plain DeepFloyd IF sampling = factorized_sample with the trivial decomposition x = x."""
    from .decompositions import Scaling

    return factorized_sample(unet, scheduler, Scaling([1.0]), prompt_embeds[:1], uncond_embeds, x_T,
                             steps, guidance, generator, cond_image, noise_level)


def prepare_stage2_condition(img64: torch.Tensor, size: int, noising_scheduler, noise_level: int,
                             generator=None):
    """Upsample the stage-I image and add `noise_level` noise (IF's noise augmentation)."""
    up = F.interpolate(img64.float(), size=(size, size), mode="bilinear", align_corners=True)
    nl = torch.tensor([noise_level], device=img64.device)
    up = noising_scheduler.add_noise(up, _noise_like(up, generator), nl)
    return up, nl
