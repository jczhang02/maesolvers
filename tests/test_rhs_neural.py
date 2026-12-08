"""A right-hand side F(x, u, grad u) in the neural solvers (needs the neural extra).

``PenaltyLoss`` evaluates an ``RHS`` at every evaluation through the
linearisation of ADR 0009 (``functional.linearised_rhs``), or through its
torch version when it has one; both are checked against the loss with
``F`` written in torch, on the test problems of rhs.py. The gate itself is
in test_rhs.py.
"""

import dataclasses

import numpy as np
import pytest
from narrow import present
from rhs import (
    CAP,
    CURVATURE,
    MIXED_DISK,
    MIXED_SQUARE,
    SQUARE,
    cap_rhs,
    curvature_rhs,
    mixed_rhs,
    rhs_of,
    sphere,
)

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from maesolvers import RHS, T1, DirichletICNN, PenaltyLoss, PenaltyMLP  # noqa: E402
from maesolvers.core import f_of_x  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402
from maesolvers.neural import Batch  # noqa: E402
from maesolvers.neural import functional as F  # noqa: E402

pytestmark = pytest.mark.neural


def _tensor(array):
    return torch.tensor(np.asarray(array, dtype=float), dtype=torch.float64)


class Sphere(torch.nn.Module):
    """``-a sqrt(c - |x|^2) + b . x``: the sphere of radius ``sqrt c`` at ``a = 1``, ``b = 0``."""

    def __init__(self, a=1.0, c=4.0, b=(0.0, 0.0)):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(a, dtype=torch.float64))
        self.c = torch.nn.Parameter(torch.tensor(c, dtype=torch.float64))
        self.b = torch.nn.Parameter(torch.tensor(b, dtype=torch.float64))

    def forward(self, x):
        return -self.a * torch.sqrt(self.c - x.pow(2).sum(dim=1)) + x @ self.b


def _points(domain, count, rng):
    lo, hi = np.asarray(domain.bbox.lo), np.asarray(domain.bbox.hi)
    points = rng.uniform(lo, hi, size=(4 * count, 2))
    return points[domain.interior(points)][:count]


def _boundary(domain):
    if domain is SQUARE:
        t = np.linspace(0.0, 1.0, 7)
        zero, one = 0.0 * t, 1.0 + 0.0 * t
        pairs = ((t, zero), (t, one), (zero, t), (one, t))
        return np.concatenate([np.stack(pair, axis=1) for pair in pairs])
    angle = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    return domain.radius * np.stack([np.cos(angle), np.sin(angle)], axis=1)


def _batch(problem, rhs=None):
    """The problem's points and data, ``f`` NaN as the solver gives it for an RHS."""
    rng = np.random.default_rng(0)
    interior = _points(problem.domain, 25, rng)
    boundary = _boundary(problem.domain)
    exact = sphere(2.0 if problem.domain is SQUARE else 1.0)
    return Batch(
        interior=_tensor(interior),
        f=_tensor(np.full(len(interior), np.nan)),
        boundary=_tensor(boundary),
        g=_tensor(exact(boundary)),
        f_boundary=_tensor(np.full(len(boundary), np.nan)),
        rhs=rhs_of(problem) if rhs is None else rhs,
    )


def _module(problem):
    """A sphere away from the solution, so that the residual and F_u, F_p are not zero."""
    if problem.domain is SQUARE:
        return Sphere(a=1.1, c=4.3, b=(0.1, -0.2))
    return Sphere(a=0.9, c=1.2, b=(0.05, 0.1))


def _gradient(loss, u):
    u.zero_grad()
    loss.backward()
    return torch.cat([p.grad.reshape(-1) for p in u.parameters()])


LOSSES = {
    "penalty_mlp": PenaltyLoss(),
    "dirichlet_icnn": PenaltyLoss(
        convexity_weight=0.0, boundary_weight=100.0, equation_at_boundary=True
    ),
}

VARIANTS = {
    "rhs2": (CURVATURE, lambda **k: curvature_rhs(2.0, **k)),
    "rhs3": (CAP, cap_rhs),
    "mixed-square": (MIXED_SQUARE, mixed_rhs),
    "mixed-disk": (MIXED_DISK, mixed_rhs),
}


# The kernels


def test_derivatives_returns_the_hessian_of_hessian_bit_for_bit():
    u = Sphere(a=1.1, c=4.3, b=(0.1, -0.2))
    x = _tensor(_points(SQUARE, 30, np.random.default_rng(1)))
    values, gradient, hess = F.derivatives(u, x)
    assert torch.equal(hess, F.hessian(u, x))
    assert torch.equal(values, u(x))
    assert torch.equal(gradient, F.gradient(u, x))
    assert values.requires_grad and gradient.requires_grad  # graphs in the parameters


def test_derivatives_of_an_affine_and_a_constant_function():
    x = _tensor(np.random.default_rng(2).uniform(size=(5, 2)))
    weight = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    _, gradient, hess = F.derivatives(lambda y: y @ weight, x)
    assert torch.equal(hess, torch.zeros(5, 2, 2, dtype=torch.float64))
    np.testing.assert_array_equal(gradient.detach().numpy(), [[1.0, -2.0]] * 5)
    shift = torch.nn.Parameter(torch.tensor(3.0, dtype=torch.float64))
    _, gradient, hess = F.derivatives(lambda y: shift + 0.0 * y[:, 0].detach(), x)
    assert torch.equal(gradient, torch.zeros(5, 2, dtype=torch.float64))


def test_linearised_rhs_has_the_value_and_the_first_derivatives_of_f():
    rhs = mixed_rhs()
    rng = np.random.default_rng(4)
    x = _tensor(rng.uniform(0.0, 0.5, size=(12, 2)))
    u = _tensor(rng.uniform(-1.5, -1.0, size=12)).requires_grad_(True)
    p = _tensor(rng.uniform(-1.0, 1.0, size=(12, 2))).requires_grad_(True)
    out = F.linearised_rhs(rhs, x, u, p)
    arguments = [t.detach().numpy() for t in (x, u, p)]
    np.testing.assert_array_equal(out.detach().numpy(), rhs.values(*arguments))
    du, dp = torch.autograd.grad(out.sum(), (u, p))
    exact_u, exact_p = rhs.derivatives(*arguments)
    np.testing.assert_array_equal(du.numpy(), exact_u)
    np.testing.assert_array_equal(dp.numpy(), exact_p)
    assert not np.all(exact_u == 0.0) and not np.all(exact_p == 0.0)


def test_rhs_values_takes_the_torch_version_when_given():
    x = _tensor(np.zeros((4, 2)))
    u = _tensor(-np.ones(4)).requires_grad_(True)
    p = _tensor(np.ones((4, 2))).requires_grad_(True)
    out = F.rhs_values(mixed_rhs(torch=True), x, u, p)
    (second,) = torch.autograd.grad(
        torch.autograd.grad(out.sum(), u, create_graph=True)[0].sum(), u
    )
    np.testing.assert_allclose(second.numpy(), 6.0 * 3.0)  # 6 (1 + |p|^2) / u^4
    linear = F.rhs_values(mixed_rhs(), x, u, p)
    (first,) = torch.autograd.grad(linear.sum(), u, create_graph=True)
    assert not first.requires_grad  # the linearisation has no second derivative
    wrong = RHS(lambda x, u, p: u, depends={"u"}, torch_function=lambda x, u, p: u[:2])
    with pytest.raises(ValueError, match="torch_function returned shape"):
        F.rhs_values(wrong, x, u, p)


# The loss


def _torch_batch(problem, rhs, u):
    """``_batch`` with ``f`` the torch ``F`` at ``u(x)`` and ``F.gradient(u, x)``, ``rhs`` None.

    The loss reads ``f`` as given when ``rhs`` is None, so this reference
    takes ``u`` and its gradient without ``functional.derivatives`` and
    ``functional.rhs_values``, through which the loss takes an RHS: a defect
    in them shows in one arm only.
    """
    batch = _batch(problem)
    function = present(rhs.torch_function)

    def f(x):
        return function(x, u(x), F.gradient(u, x))

    return dataclasses.replace(
        batch, f=f(batch.interior), f_boundary=f(batch.boundary), rhs=None
    )


@pytest.mark.parametrize("loss_name", sorted(LOSSES))
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize(("derivatives", "rtol"), [(True, 1e-12), (False, 1e-7)])
def test_the_linearised_loss_has_the_gradient_of_the_torch_loss(
    loss_name, variant, derivatives, rtol
):
    problem, make = VARIANTS[variant]
    loss = LOSSES[loss_name]
    u = _module(problem)
    linear = loss(u, _batch(problem, make(derivatives=derivatives)))
    ours = _gradient(linear["loss"], u)
    reference_terms = loss(u, _torch_batch(problem, make(torch=True), u))
    reference = _gradient(reference_terms["loss"], u)
    assert float(linear["loss"]) == pytest.approx(
        float(reference_terms["loss"]), rel=1e-12
    )
    scale = float(reference.abs().max())
    assert scale > 1e-2  # a gradient worth comparing
    np.testing.assert_allclose(
        ours.numpy(), reference.numpy(), rtol=0, atol=rtol * scale
    )


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_equation_term_vanishes_at_the_solution(variant):
    problem, _ = VARIANTS[variant]
    radius2 = 4.0 if problem.domain is SQUARE else 1.0
    terms = LOSSES["dirichlet_icnn"](Sphere(c=radius2), _batch(problem))
    assert float(terms["equation"]) == pytest.approx(0.0, abs=1e-20)
    assert float(terms["boundary"]) == pytest.approx(0.0, abs=1e-24)


def test_without_an_rhs_the_penalty_loss_is_the_old_one_bit_for_bit():
    rng = np.random.default_rng(5)
    interior = _tensor(_points(SQUARE, 25, rng))
    boundary = _tensor(_boundary(SQUARE))
    batch = Batch(
        interior=interior,
        f=_tensor(f_of_x(T1)(interior.numpy())),
        boundary=boundary,
        g=_tensor(f_of_x(T1)(boundary.numpy())),
        f_boundary=_tensor(f_of_x(T1)(boundary.numpy())),
    )
    u = Sphere(a=1.1, c=4.3, b=(0.1, -0.2))
    for loss in LOSSES.values():
        terms = loss(u, batch)
        points, f = interior, batch.f
        if loss.equation_at_boundary:
            points, f = torch.cat([points, boundary]), torch.cat([f, batch.f_boundary])
        old = F.monge_ampere_residual(F.hessian(u, points), f).pow(2).sum()
        assert torch.equal(terms["equation"], old)


class _Counting:
    """``F`` that counts its calls."""

    def __init__(self, rhs):
        self.rhs = rhs
        self.calls = 0

    def __call__(self, x, u, p):
        self.calls += 1
        return self.rhs.function(x, u, p)


def test_f_is_evaluated_at_every_evaluation_of_the_loss_and_not_in_setup():
    counting = _Counting(curvature_rhs(2.0))
    rhs = dataclasses.replace(curvature_rhs(2.0), function=counting)
    problem = dataclasses.replace(CURVATURE, f=rhs)
    solver = DirichletICNN(interior_points=30, boundary_points=12, max_steps=1)
    context = solver.setup(problem)
    assert counting.calls == 0
    assert np.all(np.isnan(context.f)) and np.all(np.isnan(context.f_boundary))
    assert context.rhs is rhs
    batch = solver._batch(context)
    assert batch.rhs is rhs
    u = _module(CURVATURE)
    first = solver.loss(u, batch)["loss"]
    assert counting.calls == 1  # the derivative is given: one call per evaluation
    with torch.no_grad():
        u.a.add_(0.05)
    second = solver.loss(u, batch)["loss"]
    assert counting.calls == 2
    assert float(first) != float(second)  # F at the new parameters


@pytest.mark.parametrize(
    ("make", "problem"),
    [
        (
            lambda: PenaltyMLP(interior_points=60, boundary_points=24, max_steps=15),
            CURVATURE,
        ),
        (lambda: PenaltyMLP(interior_points=60, boundary_points=24, max_steps=15), CAP),
        (
            lambda: DirichletICNN(interior_points=60, boundary_points=24, max_steps=15),
            CAP,
        ),
        # At the default init_std = 1 the first |grad u| is near 5e4, where F of
        # test problem 2 grows like |p|^4: the first loss is near 1e38, and BFGS
        # takes one step and stalls at the second (benchmarks/equation_forms_rhs.md).
        (
            lambda: DirichletICNN(
                interior_points=60, boundary_points=24, max_steps=15, init_std=0.3
            ),
            CURVATURE,
        ),
    ],
    ids=[
        "penalty_mlp-rhs2",
        "penalty_mlp-rhs3",
        "dirichlet_icnn-rhs3",
        "dirichlet_icnn-std0.3-rhs2",
    ],
)
def test_the_penalty_loss_presets_train_on_an_rhs(make, problem):
    result = make().solve(problem)
    history = result.info["history"]
    assert len(history) > 1 and np.all(np.isfinite(history))
    assert history[-1] < history[0]
    assert np.isfinite(result.info["loss_terms"]["equation"])
    assert np.isfinite(evaluate(result)["max"])
    assert result.problem is problem
