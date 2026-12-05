"""The target density in the neural transport solver (needs the neural extra).

``HausdorffLoss`` puts ``g(grad u)`` into its residual through the
linearisation of ADR 0009 (``functional.linearised``): checked against the
same loss with ``g`` written in torch, on test problem 1 of #97
(``density.py``). The gate itself is in test_forms.py.
"""

import dataclasses
import functools

import numpy as np
import pytest
from density import DENSITY, DENSITY_WITH_GRADIENT, SQUARE, density, density_gradient
from narrow import present

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from maesolvers import T12, HausdorffLoss, Transport, TransportICNN  # noqa: E402
from maesolvers.core import f_of_x, target_density_gradient  # noqa: E402
from maesolvers.neural import Batch  # noqa: E402
from maesolvers.neural import functional as F  # noqa: E402

pytestmark = pytest.mark.neural


def _tensor(array):
    return torch.tensor(np.asarray(array, dtype=float), dtype=torch.float64)


class Wave(torch.nn.Module):
    """``a |x|^2 / 2 + b . x - c cos(pi x1) cos(pi x2) / pi^2``: test problem 1's
    solution at ``a = 1``, ``b = 0``, ``c = 1/5``."""

    def __init__(self, a=1.0, b=(0.0, 0.0), c=0.2):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(a, dtype=torch.float64))
        self.b = torch.nn.Parameter(torch.tensor(b, dtype=torch.float64))
        self.c = torch.nn.Parameter(torch.tensor(c, dtype=torch.float64))

    def forward(self, x):
        wave = torch.cos(np.pi * x[:, 0]) * torch.cos(np.pi * x[:, 1]) / np.pi**2
        return 0.5 * self.a * (x**2).sum(dim=1) + x @ self.b - self.c * wave


def _batch(gradient="exact", with_density=True):
    """Test problem 1's data at a few points, the density with its gradient."""
    rng = np.random.default_rng(0)
    interior = rng.uniform(0.0, 1.0, size=(20, 2))
    t = np.linspace(0.0, 1.0, 9)
    zero, one = 0.0 * t, 1.0 + 0.0 * t
    sides = np.concatenate(
        [np.stack(pair, axis=1) for pair in ((t, zero), (t, one), (zero, t), (one, t))]
    )
    slope = {
        "exact": density_gradient,
        "central": functools.partial(
            target_density_gradient, Transport(SQUARE, density=density)
        ),
    }[gradient]
    return Batch(
        interior=_tensor(interior),
        f=_tensor(f_of_x(DENSITY)(interior)),
        boundary=_tensor(sides),
        g=None,
        f_boundary=_tensor(f_of_x(DENSITY)(sides)),
        target=SQUARE,
        target_boundary=_tensor(sides[::2]),
        density=density if with_density else None,
        density_gradient=slope if with_density else None,
    )


def _torch_density_loss(u, batch):
    """HausdorffLoss with ``g(y) = exp(|y|^2 / 2)`` written in torch."""
    hess = F.hessian(u, batch.interior)
    g = torch.exp(0.5 * F.gradient(u, batch.interior).pow(2).sum(dim=1))
    equation = (torch.linalg.det(hess) - batch.f / g).pow(2).mean()
    into, onto = F.nearest_squared_distances(
        F.gradient(u, batch.boundary), batch.target_boundary
    )
    return equation + into.mean() + onto.mean()


def _gradient(loss, u):
    u.zero_grad()
    loss.backward()
    return torch.cat([p.grad.reshape(-1) for p in u.parameters()])


# The kernel


def test_linearised_has_the_value_and_the_first_derivative_of_the_field():
    x = _tensor(np.random.default_rng(1).uniform(-1, 2, size=(30, 2)))
    x.requires_grad_(True)
    out = F.linearised(density, density_gradient, x)
    np.testing.assert_array_equal(out.detach().numpy(), density(x.detach().numpy()))
    (slope,) = torch.autograd.grad(out.sum(), x)
    np.testing.assert_array_equal(slope.numpy(), density_gradient(x.detach().numpy()))


def test_linearised_checks_the_shapes():
    x = _tensor(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="the gradient"):
        F.linearised(density, density, x)


# The loss


def test_the_equation_term_vanishes_at_the_exact_solution_with_the_density():
    terms = HausdorffLoss()(Wave(), _batch())
    assert float(terms["equation"]) == pytest.approx(0.0, abs=1e-26)
    # With g = 1 the same solution leaves the residual det D^2 u (1 - g).
    uniform = HausdorffLoss()(Wave(), _batch(with_density=False))
    assert float(uniform["equation"]) > 0.1


@pytest.mark.parametrize(("gradient", "rtol"), [("exact", 1e-12), ("central", 1e-7)])
def test_the_loss_and_its_gradient_match_the_density_written_in_torch(gradient, rtol):
    batch = _batch(gradient)
    u = Wave(a=1.3, b=(0.1, -0.2), c=0.05)  # away from the solution
    terms = HausdorffLoss()(u, batch)
    ours = _gradient(terms["loss"], u)
    reference_loss = _torch_density_loss(u, batch)
    reference = _gradient(reference_loss, u)
    assert float(terms["loss"]) == pytest.approx(float(reference_loss), rel=1e-13)
    scale = float(reference.abs().max())
    np.testing.assert_allclose(ours.numpy(), reference.numpy(), atol=rtol * scale)
    assert float(reference.abs().max()) > 1e-2  # a gradient worth comparing


def test_without_a_density_the_residual_is_the_old_one_bit_for_bit():
    batch = _batch(with_density=False)
    u = Wave(a=1.3, b=(0.1, -0.2), c=0.05)
    terms = HausdorffLoss()(u, batch)
    old = F.monge_ampere_residual(F.hessian(u, batch.interior), batch.f).pow(2).mean()
    assert torch.equal(terms["equation"], old)


def test_the_loss_needs_the_gradient_of_the_density():
    batch = dataclasses.replace(_batch(), density_gradient=None)
    with pytest.raises(ValueError, match="density_gradient"):
        HausdorffLoss()(Wave(), batch)


# The solver


def _small(**options):
    """The preset on a few points, as in test_transport_icnn.py."""
    return TransportICNN(
        interior_points=40,
        boundary_points=30,
        target_points=30,
        fit_steps=30,
        accelerator="cpu",
        **options,
    )


def test_the_solver_passes_the_density_and_its_gradient_to_the_loss():
    preset = _small()
    batch = preset._batch(preset.setup(DENSITY))
    assert batch.density is density
    points = np.array([[0.2, 0.7], [1.1, -0.3]])
    np.testing.assert_allclose(
        present(batch.density_gradient)(points), density_gradient(points), rtol=1e-8
    )
    given = preset._batch(preset.setup(DENSITY_WITH_GRADIENT))
    np.testing.assert_array_equal(
        present(given.density_gradient)(points), density_gradient(points)
    )
    uniform = preset._batch(preset.setup(T12))
    assert uniform.density is None and uniform.density_gradient is None


def test_a_short_training_on_a_target_density():
    result = _small(max_steps=4, adam_steps=2).solve(DENSITY)
    info = result.info
    assert info["iterations"] == 4 and info["stop"] == "max_steps"
    assert set(info["loss_terms"]) == {"loss", "equation", "into", "onto"}
    assert all(np.isfinite(value) for value in info["loss_terms"].values())
