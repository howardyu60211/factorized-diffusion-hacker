"""Figure for the cross-talk slide: why Eq. (13) is only approximate for Gaussian hybrids.

With eps_tilde = G eps_low + (I - G) eps_high, the low component of the update is
    f_low(eps_tilde) = G^2 eps_low + G(I - G) eps_high
so per frequency the high-prompt noise leaks in with gain g(1-g) (max 0.25 at g = 0.5).
An ideal (binary) mask has g in {0, 1}, hence g(1-g) = 0 everywhere.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorized.decompositions import gaussian_halfpower_cutoff  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2E5FD0", "#D9731F", "#141B2D", "#5A6275", "#E3E0D8"
BG = "#F7F5F0"

sigma = 2.0                       # paper's typical sigma at 64 px
f = np.linspace(0, 0.5, 400)      # cycles / pixel (Nyquist = 0.5)
g = np.exp(-2 * np.pi**2 * sigma**2 * f**2)
fc = gaussian_halfpower_cutoff(sigma)
ideal = (f <= fc).astype(float)

plt.rcParams.update({"font.family": ["Noto Sans CJK TC", "DejaVu Sans"], "font.size": 15})
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

ax.plot(f, g, color=BLUE, lw=2.5, label="低通 g(f)　Gaussian σ=2（論文）")
ax.plot(f, 1 - g, color=ORANGE, lw=2.5, label="高通 1−g(f)")
ax.fill_between(f, 0, g * (1 - g), color=INK, alpha=0.18, lw=0)
ax.plot(f, g * (1 - g), color=INK, lw=2, label="串擾 g(1−g)，最大 0.25")
ax.plot(f, ideal, color=BLUE, lw=1.5, ls=(0, (4, 3)), label="理想 FFT 遮罩（我們）：串擾 = 0")
leg = ax.legend(loc="center right", frameon=False, fontsize=14, labelcolor=INK)

for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED)
ax.grid(axis="y", color=GRID, lw=1)
ax.set_xlim(0, 0.5)
ax.set_ylim(0, 1.05)
ax.set_xlabel("空間頻率 (cycles / pixel, 64×64)", color=MUTED)
ax.set_ylabel("增益", color=MUTED)
fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "outputs" / "figs"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "crosstalk.png", facecolor=BG)
print(out / "crosstalk.png")
