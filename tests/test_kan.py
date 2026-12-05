"""The Legendre-KAN, its loss and its preset (needs the neural extra).

The network is checked against numpy's Legendre series and its own formula,
the loss against hand-computed terms, and the preset trains a handful of
steps on a small grid, as in test_neural.py.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from maesolvers import (  # noqa: E402
    T1,
    T9,
    DirichletKAN,
    GridSampler,
    LegendreKAN,
    PINNLoss,
)
from maesolvers.metrics import evaluate  # noqa: E402
from maesolvers.neural import Batch  # noqa: E402
from maesolvers.neural._torch import building, legendre  # noqa: E402

pytestmark = pytest.mark.neural


class _Function(torch.nn.Module):
    """A plain function of the points, as the module a loss is called with."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)


def _module(problem=T1, seed=0, **kwargs):
    points = GridSampler(points_per_side=4).sample(problem, np.random.default_rng(0))
    with building(seed):
        return LegendreKAN(**kwargs).build(problem, points)


def test_the_basis_is_numpys_legendre_polynomials():
    z = torch.linspace(-1.0, 1.0, 41, dtype=torch.float64)
    basis = legendre(z, 6)
    assert basis.shape == (41, 7)
    for n in range(7):
        coefficients = np.zeros(n + 1)
        coefficients[n] = 1.0
        expected = np.polynomial.legendre.legval(z.numpy(), coefficients)
        np.testing.assert_allclose(basis[:, n].numpy(), expected, atol=1e-14)
    assert legendre(z, 0).shape == (41, 1)


def test_the_paper_network_has_616_parameters_all_trainable():
    module = _module()
    parameters = list(module.parameters())
    assert sum(p.numel() for p in parameters) == (2 * 8 + 8 * 8 + 8 * 1) * 7
    assert all(p.requires_grad and p.dtype == torch.float64 for p in parameters)
    assert sum(p.numel() for p in _module(T9).parameters()) == (3 * 8 + 64 + 8) * 7


def test_each_layer_sums_legendre_series_of_tanh_of_its_inputs():
    module = _module(width=3, depth=1, degree=2)
    first, second = module[0], module[1]
    x = torch.tensor([[0.2, 0.7], [0.9, 0.1]], dtype=torch.float64)
    c = first.coefficients.detach()  # (inputs, outputs, degree + 1)
    z = np.tanh(x.numpy())
    p = np.stack([np.ones_like(z), z, (3 * z**2 - 1) / 2], axis=-1)
    hidden = np.einsum("min,ion->mo", p, c.numpy())
    np.testing.assert_allclose(first(x).detach().numpy(), hidden, rtol=1e-13)
    out = module(x).detach().numpy()
    np.testing.assert_allclose(
        out, second(torch.tensor(hidden)).detach().numpy()[:, 0], rtol=1e-13
    )
    assert out.shape == (2,)


def test_the_coefficients_start_with_the_chebyshev_kan_scale():
    module = _module(width=64, depth=1, degree=6, seed=3)
    first = module[0].coefficients.detach().numpy()
    assert first.std() == pytest.approx(1 / (2 * 7), rel=0.1)
    second = module[1].coefficients.detach().numpy()
    assert second.std() == pytest.approx(1 / (64 * 7), rel=0.1)
    again = _module(width=64, depth=1, degree=6, seed=3)[0].coefficients
    np.testing.assert_array_equal(first, again.detach().numpy())


def _batch(interior, boundary, f, g):
    def tensor(v):
        return torch.tensor(v, dtype=torch.float64)

    return Batch(
        interior=tensor(interior),
        f=tensor(f),
        boundary=tensor(boundary),
        g=None if g is None else tensor(g),
        f_boundary=torch.zeros(len(boundary), dtype=torch.float64),
    )


def test_the_loss_is_the_weighted_mean_residual_plus_the_mean_boundary_misfit():
    u = _Function(lambda x: 0.5 * (x**2).sum(dim=-1))  # D^2 u = I, det 1
    interior = np.array([[0.2, 0.3], [0.5, 0.5], [0.7, 0.1]])
    boundary = np.array([[0.0, 0.5], [1.0, 0.0]])
    f = np.array([1.0, 3.0, 0.0])  # residuals 0, -2, 1
    g = np.array([0.125, 0.0])  # misfits 0, 0.5
    terms = PINNLoss(equation_weight=0.1, boundary_weight=2.0)(
        u, _batch(interior, boundary, f, g)
    )
    assert float(terms["equation"]) == pytest.approx(5.0 / 3.0)
    assert float(terms["boundary"]) == pytest.approx(0.125)
    assert float(terms["loss"]) == pytest.approx(0.1 * 5.0 / 3.0 + 2.0 * 0.125)
    assert set(terms) == {"loss", "equation", "boundary"}


def test_the_loss_needs_boundary_points_with_dirichlet_data():
    u = _Function(lambda x: (x**2).sum(dim=-1))
    interior = np.array([[0.5, 0.5]])
    with pytest.raises(ValueError, match="needs boundary points"):
        PINNLoss()(u, _batch(interior, np.zeros((0, 2)), [1.0], np.zeros(0)))
    with pytest.raises(ValueError, match="needs boundary points"):
        PINNLoss()(u, _batch(interior, np.array([[0.0, 0.5]]), [1.0], None))


def _small(seed=0):
    """The preset on an 8 x 8 grid for 30 steps, on the CPU."""
    return DirichletKAN(points_per_side=8, max_steps=30, seed=seed, accelerator="cpu")


@pytest.fixture(scope="module")
def t1_result():
    return _small().solve(T1)


def test_the_preset_trains_a_fixed_number_of_steps(t1_result):
    info = t1_result.info
    assert info["stop"] == "max_steps" and info["iterations"] == 30
    assert info["history"][-1] < info["history"][0]
    assert info["collocation"]["interior_points"] == 36
    assert info["collocation"]["boundary_points"] == 28
    assert info["unknowns"] == 616
    assert set(info["loss_terms"]) == {"loss", "equation", "boundary"}
    metrics = evaluate(t1_result)
    assert np.isfinite(metrics["max"]) and 0.0 <= metrics["nonconvex_fraction"] <= 1


def test_a_seed_changes_the_network_but_not_the_grid(t1_result):
    other = _small(seed=1).solve(T1)
    again = _small().solve(T1)
    fingerprint = t1_result.info["collocation"]["fingerprint"]
    assert other.info["collocation"]["fingerprint"] == fingerprint
    x = np.array([[0.3, 0.6]])
    assert t1_result.u(x) == again.u(x)
    assert t1_result.u(x) != other.u(x)
