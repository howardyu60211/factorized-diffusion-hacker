"""The paper's argument (Sec. 3.3) needs three properties. We check them all.

1. completeness:  sum_i f_i(x) == x
2. linearity:     f_i(a x + b y) == a f_i(x) + b f_i(y)
3. separation:    f_i(update(x, eps_tilde)) == update(f_i(x), f_i(eps_i))   (Eq. 13)

(3) only holds EXACTLY when the f_i are complementary projections
(f_i o f_j = delta_ij f_i). The paper's Gaussian / motion-blur decompositions are
not, so we measure their cross-talk instead of asserting it away.
"""
import pytest
import torch

from factorized import decompositions as D

torch.manual_seed(0)
tri = torch.ones(1, 64, 64).tril()
DECOMPS = {
    "hybrid": D.LowHigh(sigma=2.0),
    "hybrid_stage2": D.LowHigh(sigma=2.0).scaled(4),
    "hybrid_fft": D.LowHighFFT(sigma=2.0),
    "triple": D.Triple(1.0, 1.6),
    "color": D.ColorGray(),
    "colorblind": D.ColorBlind("deutan"),
    "motion": D.Motion(29),
    "spatial": D.Spatial(torch.stack([tri, 1 - tri])),
    "scaling": D.Scaling([0.5, 0.5]),
}
PROJECTIONS = ["hybrid_fft", "color", "colorblind", "spatial"]


@pytest.mark.parametrize("name", DECOMPS)
@pytest.mark.parametrize("size", [64, 256])
def test_complete(name, size):
    x = torch.randn(2, 3, size, size)
    assert torch.allclose(sum(DECOMPS[name].components(x)), x, atol=1e-5)


@pytest.mark.parametrize("name", DECOMPS)
def test_linear(name):
    d = DECOMPS[name]
    x, y = torch.randn(2, 1, 3, 64, 64)
    lhs = d.components(0.3 * x - 1.7 * y)
    rhs = [0.3 * a - 1.7 * b for a, b in zip(d.components(x), d.components(y))]
    for l, r in zip(lhs, rhs):
        assert torch.allclose(l, r, atol=1e-4)


def crosstalk(d, size=64, trials=4):
    """Relative error of Eq. (13) under a DDIM-like linear update."""
    errs = []
    for _ in range(trials):
        x = torch.randn(1, 3, size, size)
        eps = [torch.randn(1, 3, size, size) for _ in range(d.n)]
        w, g = 1.02, -0.13
        x_next = w * x + g * d.combine(eps)
        for i in range(d.n):
            ideal = w * d.components(x)[i] + g * d.components(eps[i])[i]
            got = d.components(x_next)[i]
            errs.append(((got - ideal).norm() / (g * d.components(eps[i])[i]).norm()).item())
    return max(errs)


@pytest.mark.parametrize("name", PROJECTIONS)
def test_update_separates_exactly_for_projections(name):
    assert crosstalk(DECOMPS[name]) < 1e-4


@pytest.mark.parametrize("name", ["hybrid", "triple", "motion"])
def test_paper_filters_have_crosstalk(name):
    """Gaussian / motion blur are not idempotent -> Eq. (13) is only approximate."""
    assert crosstalk(DECOMPS[name]) > 1e-2


def test_colorblind_projection():
    P = D.dichromat_matrix("deutan")
    assert torch.allclose(P @ P, P, atol=1e-5)          # idempotent -> clean split
    assert torch.allclose(P.sum(1), torch.ones(3), atol=1e-5)  # greys stay grey
    assert torch.linalg.matrix_rank(P) == 2


if __name__ == "__main__":  # print the cross-talk table used on the slides
    for n, d in DECOMPS.items():
        print(f"{n:15s} cross-talk = {crosstalk(d):.4f}")
