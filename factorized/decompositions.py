"""
Image decompositions x = sum_i f_i(x) used by Factorized Diffusion (Geng et al., ECCV 2024).

Every decomposition here is *linear* in x, which is exactly what the paper's
analysis (Sec. 3.3) needs: if update(x_t, eps) = w_t * x_t + g_t * eps and f_i is
linear, then f_i(x_{t-1}) only depends on f_i(x_t) and f_i(eps). So conditioning
f_i(eps) on prompt y_i "steers" only component i of the image.

All functions take/return tensors of shape (B, C, H, W) in the model's pixel
range ([-1, 1] for DeepFloyd IF). The `components()` method returns a list whose
sum reconstructs the input exactly (up to float error) — see tests/.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


class Decomposition:
    """x = sum(self.components(x)). Subclasses implement `components`."""

    n: int = 2
    names: tuple[str, ...] = ()

    def components(self, x: torch.Tensor) -> list[torch.Tensor]:  # pragma: no cover
        raise NotImplementedError

    def combine(self, eps_list: list[torch.Tensor]) -> torch.Tensor:
        """The core of the paper (Eq. 4):  eps_tilde = sum_i f_i(eps_i)."""
        assert len(eps_list) == self.n, f"need {self.n} noise estimates, got {len(eps_list)}"
        return sum(self.components(e)[i] for i, e in enumerate(eps_list))

    def scaled(self, factor: float) -> "Decomposition":
        """Same decomposition at a different resolution (IF stage II is 4x stage I)."""
        return self


# ---------------------------------------------------------------- frequency
def _gaussian_kernel1d(sigma: float, size: int, device, dtype) -> torch.Tensor:
    r = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
    k = torch.exp(-0.5 * (r / sigma) ** 2)
    return (k / k.sum()).to(dtype)


def gaussian_blur(x: torch.Tensor, sigma: float, size: int = 33) -> torch.Tensor:
    """Separable Gaussian blur, reflect padding (paper: kernel 33 'to minimise edge effects').

    Reflect padding needs pad < H, so for 64x64 images we fall back to
    replicate padding when the kernel is huge (sigma*4 at stage II).
    """
    if sigma <= 0:
        return x
    size = int(size) | 1  # odd
    pad = size // 2
    k = _gaussian_kernel1d(sigma, size, x.device, x.dtype)
    c = x.shape[1]
    mode = "reflect" if pad < min(x.shape[-2:]) else "replicate"
    x = F.pad(x, (pad, pad, pad, pad), mode=mode)
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x


@dataclass
class LowHigh(Decomposition):
    """Hybrid images (Eq. 14):  x = [x - G_s(x)]_high + [G_s(x)]_low.

    Prompt order: [low, high]."""

    sigma: float = 2.0
    size: int = 33
    n: int = 2
    names: tuple[str, ...] = ("low", "high")

    def components(self, x):
        low = gaussian_blur(x, self.sigma, self.size)
        return [low, x - low]

    def scaled(self, factor):
        return LowHigh(self.sigma * factor, self.size)


def gaussian_halfpower_cutoff(sigma: float) -> float:
    """Frequency (cycles/pixel) where a Gaussian's transfer fn exp(-2 pi^2 s^2 f^2) = 0.5."""
    return math.sqrt(math.log(2) / 2) / (math.pi * sigma)


@dataclass
class LowHighFFT(Decomposition):
    """OUR variant: ideal low-pass via a binary FFT mask -> an exact *projection*.

    Why: the paper's Eq. (13) ("component i is only affected by prompt i") needs
    f_i(f_j(x)) = delta_ij f_i(x). A Gaussian blur G is not idempotent, so with
    the paper's decomposition f_low(eps_tilde) = G eps_low + G(I-G)(eps_high - eps_low):
    up to 25 % cross-talk in the transition band. A binary frequency mask has
    zero cross-talk but rings (Gibbs). Cutoff matched to the Gaussian's
    half-power frequency so both versions are comparable at the same sigma.
    Order [low, high]."""

    sigma: float = 2.0
    n: int = 2
    names: tuple[str, ...] = ("low", "high")

    def _mask(self, h, w, device):
        fy = torch.fft.fftfreq(h, device=device)[:, None]
        fx = torch.fft.rfftfreq(w, device=device)[None, :]
        return ((fy**2 + fx**2).sqrt() <= gaussian_halfpower_cutoff(self.sigma)).float()

    def components(self, x):
        X = torch.fft.rfft2(x.float())
        low = torch.fft.irfft2(X * self._mask(*x.shape[-2:], x.device), s=x.shape[-2:]).to(x.dtype)
        return [low, x - low]

    def scaled(self, factor):
        return LowHighFFT(self.sigma * factor)


@dataclass
class Triple(Decomposition):
    """Triple hybrids (Eq. 15): 3-level Laplacian pyramid. Prompt order [low, mid, high]."""

    sigma1: float = 1.0
    sigma2: float = 1.6
    size: int = 33
    n: int = 3
    names: tuple[str, ...] = ("low", "mid", "high")

    def components(self, x):
        g1 = gaussian_blur(x, self.sigma1, self.size)
        g2 = gaussian_blur(g1, self.sigma2, self.size)
        return [g2, g1 - g2, x - g1]

    def scaled(self, factor):
        return Triple(self.sigma1 * factor, self.sigma2 * factor, self.size)


# ---------------------------------------------------------------- colour
class ColorGray(Decomposition):
    """Color hybrids (Eq. 16-17): gray = channel mean, color = residual. Order [gray, color]."""

    n = 2
    names = ("gray", "color")

    def components(self, x):
        gray = x.mean(dim=1, keepdim=True).expand_as(x)
        return [gray, x - gray]


@dataclass
class LowLumaHigh(Decomposition):
    """Hybrid x colour, 3 parts (OUR extension):  x = gray(G_s x) + [G_s x - gray(G_s x)] + [x - G_s x].

    For inverse hybrids, fix ONLY the low-frequency luminance to the photo; the low-frequency colour
    and the detail stay free, so the generated scene keeps its own colours instead of looking like the
    photo was printed onto it.  Prompt order: [low_luma, low_chroma, high]."""

    sigma: float = 2.0
    size: int = 33
    n: int = 3
    names: tuple[str, ...] = ("low_luma", "low_chroma", "high")

    def components(self, x):
        low = gaussian_blur(x, self.sigma, self.size)
        luma = low.mean(dim=1, keepdim=True).expand_as(low)
        return [luma, low - luma, x - low]

    def scaled(self, factor):
        return LowLumaHigh(self.sigma * factor, self.size)


class RegionHybrid(Decomposition):
    """Spatially varying inverse hybrid (OUR extension). Two parts, order [fixed, free]:

        fixed = m * G_{sigma_in}(x) + (1 - m) * gray(G_sigma(x)),    free = x - fixed

    Inside the soft mask m (e.g. a face) we pin MORE of the photo — full colour and finer
    detail (sigma_in < sigma); elsewhere only the coarse luminance (pose / silhouette).
    Still linear in x, so the paper's argument applies. `mask` is (1,1,h,w) in [0,1] at any
    resolution; it is resized to the input on the fly, so scaled() only scales the sigmas.

    Optional `mask_luma` (e.g. a person silhouette) restricts the luminance pin to that region
    instead of (1 - mask): the rest is left FREE, so the model paints a real background instead
    of meaningless blobs that only exist to match the photo's blurred backdrop. With `sigma_bg`,
    the rest keeps a very coarse luminance pin (overall brightness only).

    `mask_norm=True` blurs the masked region with normalised convolution G(m*x) / G(m), so a
    coarse sigma_in does not bleed the surrounding backdrop colour into it (still linear in x)."""

    n = 2
    names = ("fixed", "free")

    def __init__(self, mask: torch.Tensor | None, sigma: float = 2.0, sigma_in: float = 1.0, size: int = 33,
                 mask_luma: torch.Tensor | None = None, sigma_bg: float | None = None, mask_norm: bool = False):
        self.mask, self.sigma, self.sigma_in, self.size = mask, sigma, sigma_in, size
        self.mask_luma, self.sigma_bg, self.mask_norm = mask_luma, sigma_bg, mask_norm

    def _resize(self, m, x):
        return F.interpolate(m.to(x), size=x.shape[-2:], mode="bilinear", align_corners=False)

    def components(self, x):
        m = self._resize(self.mask, x) if self.mask is not None else torch.zeros_like(x[:, :1])
        ml = self._resize(self.mask_luma, x) * (1 - m) if self.mask_luma is not None else 1 - m
        low = gaussian_blur(x, self.sigma, self.size)
        if self.mask_norm:
            inner = gaussian_blur(m * x, self.sigma_in, self.size) / gaussian_blur(m, self.sigma_in, self.size).clamp_min(1e-3)
        else:
            inner = gaussian_blur(x, self.sigma_in, self.size)
        fixed = m * inner + ml * low.mean(dim=1, keepdim=True)
        if self.sigma_bg:
            bg = gaussian_blur(x, self.sigma_bg, int(6 * self.sigma_bg) | 1)
            fixed = fixed + (1 - m - ml) * bg.mean(dim=1, keepdim=True)
        return [fixed, x - fixed]

    def scaled(self, factor):
        return RegionHybrid(self.mask, self.sigma * factor, self.sigma_in * factor, self.size, self.mask_luma,
                            self.sigma_bg * factor if self.sigma_bg else None, self.mask_norm)


# Vienot, Brettel & Mollon (1999) — dichromat simulation is a *linear projection*
# in (linear) RGB, so it slots straight into Factorized Diffusion.
# This is OUR extension (not in the paper): "colour-blind hybrids".
_RGB2LMS = torch.tensor(
    [
        [17.8824, 43.5161, 4.11935],
        [3.45565, 27.1554, 3.86714],
        [0.0299566, 0.184309, 1.46709],
    ]
)
_DEUTAN_LMS = torch.tensor(  # M cone missing -> M rebuilt from L and S
    [
        [1.0, 0.0, 0.0],
        [0.494207, 0.0, 1.24827],
        [0.0, 0.0, 1.0],
    ]
)
_PROTAN_LMS = torch.tensor(  # L cone missing
    [
        [0.0, 2.02344, -2.52581],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)


def dichromat_matrix(kind: str = "deutan") -> torch.Tensor:
    sim = {"deutan": _DEUTAN_LMS, "protan": _PROTAN_LMS}[kind]
    return torch.linalg.inv(_RGB2LMS) @ sim @ _RGB2LMS  # 3x3 in RGB, rank 2, idempotent


class ColorBlind(Decomposition):
    """OUR extension. x = P x + (I - P) x, P = dichromat projection (rank 2).

    component 0 ("seen"):  what a red-green colour-blind viewer can perceive
    component 1 ("hidden"): the red-green axis only trichromats see
    Order [seen_by_colourblind, hidden_red_green].

    Note: Vienot's matrix is defined on *linear* RGB; we apply it directly on
    the model's [-1,1] (gamma-encoded) pixels because Factorized Diffusion
    needs a linear map of the pixels the model actually denoises. We simulate
    with the same matrix, so the illusion is self-consistent; see docs/.
    """

    n = 2
    names = ("colorblind_view", "red_green")

    def __init__(self, kind: str = "deutan"):
        self.kind = kind
        self.P = dichromat_matrix(kind)

    def project(self, x):
        P = self.P.to(x.device, x.dtype)
        return torch.einsum("ij,bjhw->bihw", P, x)

    def components(self, x):
        seen = self.project(x)
        return [seen, x - seen]


# ---------------------------------------------------------------- motion
def motion_kernel(k: int = 29, direction: str = "diag") -> torch.Tensor:
    """Constant-velocity blur: a k x k matrix with a line of 1/k (paper: K = I/k, k=29)."""
    if direction == "diag":
        K = torch.eye(k)
    elif direction == "anti":
        K = torch.eye(k).flip(1)
    elif direction == "horizontal":
        K = torch.zeros(k, k)
        K[k // 2] = 1
    elif direction == "vertical":
        K = torch.zeros(k, k)
        K[:, k // 2] = 1
    else:
        raise ValueError(direction)
    return K / K.sum()


@dataclass
class Motion(Decomposition):
    """Motion hybrids (Eq. 18): x = K*x (blurred) + (x - K*x). Order [motion, still]."""

    k: int = 29
    direction: str = "diag"
    n: int = 2
    names: tuple[str, ...] = ("motion", "still")

    def components(self, x):
        K = motion_kernel(self.k, self.direction).to(x.device, x.dtype)
        c, pad = x.shape[1], self.k // 2
        xp = F.pad(x, (pad, pad, pad, pad), mode="reflect" if pad < min(x.shape[-2:]) else "replicate")
        blurred = F.conv2d(xp, K[None, None].repeat(c, 1, 1, 1), groups=c)
        return [blurred, x - blurred]

    def scaled(self, factor):
        k = int(round(self.k * factor)) | 1
        return Motion(k, self.direction)


# ---------------------------------------------------------------- spatial / scaling
class Spatial(Decomposition):
    """Eq. 19: x = sum m_i * x with disjoint binary masks (special case of MultiDiffusion)."""

    def __init__(self, masks: torch.Tensor):  # (N, 1, H, W), sum over N == 1
        self.masks = masks
        self.n = masks.shape[0]
        self.names = tuple(f"region{i}" for i in range(self.n))

    def components(self, x):
        m = F.interpolate(self.masks.to(x.device, x.dtype), size=x.shape[-2:], mode="nearest")
        return [m[i : i + 1] * x for i in range(self.n)]


class Scaling(Decomposition):
    """x = sum a_i x. a_i = 1/N -> Liu et al. composable diffusion (AND operator)."""

    def __init__(self, weights: list[float]):
        assert abs(sum(weights) - 1) < 1e-6
        self.w = weights
        self.n = len(weights)
        self.names = tuple(f"w{w:g}" for w in weights)

    def components(self, x):
        return [w * x for w in self.w]


def get(name: str, **kw) -> Decomposition:
    return {
        "hybrid": LowHigh,
        "hybrid_fft": LowHighFFT,
        "hybrid_luma": LowLumaHigh,
        "triple": Triple,
        "color": ColorGray,
        "colorblind": ColorBlind,
        "motion": Motion,
    }[name](**kw)
