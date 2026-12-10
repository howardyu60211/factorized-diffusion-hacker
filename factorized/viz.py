"""Visualisations that make each illusion visible on a slide / projector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from . import decompositions as D


def to_pil(x: torch.Tensor) -> Image.Image:
    """(1,3,H,W) in [-1,1] -> PIL."""
    a = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def from_pil(img: Image.Image, size: int | None = None, device="cpu") -> torch.Tensor:
    img = img.convert("RGB")
    if size is not None:
        w, h = img.size  # centre crop to square, then resize
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        img = img.resize((size, size), Image.LANCZOS)
    a = torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1)[None] / 127.5 - 1
    return a.to(device)


def component_to_pil(c: torch.Tensor) -> Image.Image:
    """Zero-mean components (high-pass, colour, …) need re-centring to be visible."""
    c = c.float()
    c = c / (c.abs().amax() + 1e-8)
    return to_pil(c)


def _font(size=18):
    for p in ["/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _fit(d, text, font, width):
    """Trim text with an ellipsis so it fits in `width` pixels."""
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def labelled_row(images: list[Image.Image], labels: list[str], height=256, pad=8) -> Image.Image:
    """Images side by side; a label 'name: prompt' is drawn as two lines under its image."""
    font = _font(16)
    ims = [im.resize((int(im.width * height / im.height), height), Image.NEAREST if im.height < height else Image.LANCZOS)
           for im in images]
    W = sum(im.width for im in ims) + pad * (len(ims) + 1)
    canvas = Image.new("RGB", (W, height + 56), "white")
    d = ImageDraw.Draw(canvas)
    x = pad
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, pad))
        for k, line in enumerate(lab.split(": ", 1)):
            d.text((x, height + pad + 4 + 20 * k), _fit(d, line, font, im.width), fill="black", font=font)
        x += im.width + pad
    return canvas


def hybrid_pyramid(img: Image.Image, scales=(1, 0.5, 0.25, 0.125)) -> Image.Image:
    """Classic hybrid-image figure: the same image at shrinking sizes, bottom-aligned."""
    ims = [img.resize((max(8, int(img.width * s)),) * 2, Image.LANCZOS) for s in scales]
    W = sum(i.width for i in ims) + 10 * (len(ims) + 1)
    canvas = Image.new("RGB", (W, img.height + 20), "white")
    x = 10
    for im in ims:
        canvas.paste(im, (x, img.height + 10 - im.height))
        x += im.width + 10
    return canvas


def views_for(decomp: D.Decomposition, x: torch.Tensor) -> tuple[list[Image.Image], list[str]]:
    """How each illusion should be 'viewed' to reveal each prompt."""
    full = to_pil(x)
    if isinstance(decomp, (D.LowHigh, D.LowHighFFT, D.LowLumaHigh, D.RegionHybrid)):
        s = decomp.sigma  # already at this resolution (decomp.scaled() was applied)
        far = to_pil(D.gaussian_blur(x, s, size=int(6 * s) | 1))
        return [full, far], ["近看 (full)", "遠看 (blurred)"]
    if isinstance(decomp, D.Triple):
        g1 = D.gaussian_blur(x, decomp.sigma1, size=int(6 * decomp.sigma1) | 1)
        g2 = D.gaussian_blur(g1, decomp.sigma2, size=int(6 * decomp.sigma2) | 1)
        return [full, to_pil(g1), to_pil(g2)], ["近看", "中距離", "遠看"]
    if isinstance(decomp, D.ColorGray):
        return [full, to_pil(decomp.components(x)[0])], ["彩色", "灰階 / 暗光"]
    if isinstance(decomp, D.ColorBlind):
        return [full, to_pil(decomp.project(x))], ["一般視覺", f"色盲模擬 ({decomp.kind})"]
    if isinstance(decomp, D.Motion):
        return [full, to_pil(decomp.components(x)[0])], ["靜止", "動態模糊"]
    return [full], ["result"]


def save_report(path: Path, decomp: D.Decomposition, x: torch.Tensor, prompts: list[str]):
    """One PNG per sample: views + the actual components f_i(x)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    to_pil(x).save(path)
    views, vlabels = views_for(decomp, x)
    comps = decomp.components(x.float())
    cims = [component_to_pil(c) if j > 0 else to_pil(c) for j, c in enumerate(comps)]
    clabels = [f"f_{n}: {p[:28]}" for n, p in zip(decomp.names, prompts)]
    labelled_row(views + cims, vlabels + clabels).save(path.with_name(path.stem + "_views.png"))
    if isinstance(decomp, (D.LowHigh, D.LowHighFFT, D.LowLumaHigh, D.RegionHybrid, D.Triple)):
        hybrid_pyramid(to_pil(x)).save(path.with_name(path.stem + "_pyramid.png"))


def save_gif(frames: list[Image.Image], path: Path, ms=80):
    frames[0].save(path, save_all=True, append_images=frames[1:] + [frames[-1]] * 10, duration=ms, loop=0)
