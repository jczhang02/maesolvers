"""Right-hand sides F(x, u, grad u) (ADR 0009, #100): RHS, the gate, Standard9 and FDNewton.

Needs no extra. The neural part (PenaltyLoss, the linearisation) is in
test_rhs_neural.py; the test problems are in rhs.py.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
import pytest
from narrow import present
from rhs import (
    CAP,
    CAP_DISK,
    CURVATURE,
    CURVATURE_T2,
    ELLIPSE,
    MIXED_DISK,
    MIXED_ELLIPSE,
    MIXED_SQUARE,
    SQUARE,
    cap_rhs,
    curvature_rhs,
    mixed_rhs,
    rhs_of,
    sphere,
    sphere_gradient,
)

from maesolvers import (
    CATALOGUE,
    RHS,
    SOLVERS,
    T1,
    T12,
    CutQuarterDisk,
    Dirichlet,
    Disk,
    FDMixed,
    FDNewton,
    FDPoisson,
    FDSemiLagrangian,
    Filtered,
    Hybrid,
    Monotone17,
    Multigrid,
    Newton,
    PoissonIteration,
    Problem,
    Standard9,
    StandardBox,
    UnsupportedProblemError,
)
from maesolvers.classical.schemes import (
    first_difference_operators,
    shortley_weller_first_differences,
    shortley_weller_operators,
)
from maesolvers.core import EQUATION_FORMS, equation_forms, f_of_x
from maesolvers.metrics import evaluate, gradient_fd

FIXTURES = [CURVATURE, CURVATURE_T2, CAP, MIXED_SQUARE, MIXED_DISK, MIXED_ELLIPSE]
RADIUS = {
    "rhs2": 2.0,
    "rhs2-T2": np.sqrt(2.0),
    "rhs3": 1.0,
    "rhs-mixed-square": 2.0,
    "rhs-mixed-disk": 1.0,
    "rhs-mixed-ellipse": 1.0,
}

# The test problems


def _inside(problem, count=200, margin=0.02):
    rng = np.random.default_rng(3)
    lo, hi = np.asarray(problem.domain.bbox.lo), np.asarray(problem.domain.bbox.hi)
    points = rng.uniform(lo + margin, hi - margin, size=(4 * count, 2))
    return points[problem.domain.interior(points)][:count]


@pytest.mark.parametrize("problem", FIXTURES, ids=lambda p: p.name)
def test_each_test_problem_solves_its_equation(problem):
    radius = RADIUS[problem.name]
    x = _inside(problem)
    u, p = sphere(radius)(x), sphere_gradient(radius)(x)
    # atol: rtol alone fails on a component near zero, as on the ellipse
    np.testing.assert_allclose(p, gradient_fd(sphere(radius), x), rtol=1e-8, atol=1e-10)
    hessian = np.stack(
        [
            gradient_fd(lambda y, i=i: sphere_gradient(radius)(y)[..., i], x)
            for i in (0, 1)
        ],
        axis=-2,
    )
    assert np.linalg.eigvalsh(hessian).min() > 0.0  # convex
    np.testing.assert_allclose(
        np.linalg.det(hessian), rhs_of(problem).values(x, u, p), rtol=1e-7
    )


@pytest.mark.parametrize(
    "make",
    [lambda d: curvature_rhs(2.0, derivatives=d), lambda d: mixed_rhs(derivatives=d)],
    ids=["curvature", "mixed"],
)
def test_the_given_derivatives_are_those_of_the_function(make):
    x = _inside(MIXED_SQUARE, 50)
    u, p = sphere(2.0)(x), sphere_gradient(2.0)(x)
    given = make(True).derivatives(x, u, p)
    central = make(False).derivatives(x, u, p)
    for exact, approx in zip(given, central, strict=True):
        np.testing.assert_allclose(approx, exact, rtol=1e-8, atol=1e-10)


def test_the_cap_derivative_is_positive_and_matches_central_differences():
    x = _inside(CAP, 50)
    u, p = sphere(1.0)(x), sphere_gradient(1.0)(x)
    du, dp = cap_rhs().derivatives(x, u, p)
    assert np.all(du > 0.0)
    np.testing.assert_array_equal(dp, np.zeros_like(p))  # not in depends
    np.testing.assert_allclose(
        cap_rhs(derivatives=False).derivatives(x, u, p)[0], du, rtol=1e-8
    )


# RHS


def test_an_rhs_declares_its_dependence_and_is_not_callable():
    assert curvature_rhs(2.0).forms == {"rhs_gradient"}
    assert cap_rhs().forms == {"rhs_u"}
    assert mixed_rhs().forms == {"rhs_u", "rhs_gradient"}
    assert mixed_rhs().depends == frozenset({"u", "gradient"})
    assert not callable(curvature_rhs(2.0))


def _f(x, u, p):
    return u


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (dict(function=1.0, depends={"u"}), TypeError, "RHS.function must be callable"),
        (dict(depends="u"), TypeError, "must be a collection"),
        (dict(depends=3), TypeError, "must be a collection"),
        (dict(depends=()), ValueError, "a right-hand side of x alone is a Field"),
        (dict(depends={"p"}), ValueError, "names 'p'"),
        (
            dict(depends={"u"}, derivative_p=_f),
            ValueError,
            "derivative_p is given but depends does not name 'gradient'",
        ),
        (
            dict(depends={"gradient"}, derivative_u=_f),
            ValueError,
            "derivative_u is given but depends does not name 'u'",
        ),
        (dict(depends={"u"}, torch_function=2), TypeError, "torch_function must be"),
    ],
)
def test_rhs_rejects_bad_arguments(kwargs, error, message):
    arguments = {"function": _f, **kwargs}
    function = arguments.pop("function")
    with pytest.raises(error, match=message):
        RHS(function, **arguments)  # ty: ignore[invalid-argument-type]


def test_rhs_checks_the_shapes():
    rhs = mixed_rhs()
    x = np.ones((4, 2))
    with pytest.raises(ValueError, match="u must have shape"):
        rhs.values(x, np.ones(3), np.ones((4, 2)))
    with pytest.raises(ValueError, match="u must have shape"):
        rhs.values(x, np.ones(4), np.ones((4, 3)))
    wrong = RHS(lambda x, u, p: np.ones(2), depends={"u"})
    with pytest.raises(ValueError, match=r"RHS\.function returned shape"):
        wrong.values(x, np.ones(4), np.ones((4, 2)))
    bad = RHS(_f, depends={"u", "gradient"}, derivative_p=_f)
    with pytest.raises(ValueError, match=r"derivative_p returned shape"):
        bad.derivatives(x, np.ones(4), np.ones((4, 2)))


def test_central_differences_take_a_step_relative_to_the_values():
    # F = exp(u / s) |p|^2 at u and p of order 1e6 and 1e5: a fixed step,
    # eps^(1/3) ~ 6e-6, would lose the digits to rounding (relative error near
    # 1e-5); the relative step keeps them.
    scale = 1e6
    rhs = RHS(
        lambda x, u, p: np.exp(u / scale) * np.sum(p**2, axis=-1),
        depends={"u", "gradient"},
    )
    x = np.zeros((3, 2))
    u = np.array([1e6, 3e6, -4e5])
    p = np.array([[1.0, 2.0], [3e5, -1e5], [1e-3, 0.0]])
    du, dp = rhs.derivatives(x, u, p)
    value = rhs.values(x, u, p)
    np.testing.assert_allclose(du, value / scale, rtol=1e-8)
    np.testing.assert_allclose(dp, 2.0 * p * np.exp(u / scale)[:, None], rtol=1e-8)


# Problem


def test_the_forms_of_a_problem_with_an_rhs():
    assert frozenset({"target_density", "rhs_u", "rhs_gradient"}) == EQUATION_FORMS
    assert equation_forms(CURVATURE) == {"rhs_gradient"}
    assert equation_forms(CAP) == {"rhs_u"}
    assert equation_forms(MIXED_SQUARE) == {"rhs_u", "rhs_gradient"}
    for problem in CATALOGUE.values():
        # T60 is the one catalogue problem whose f is an RHS of grad u, T15a
        # the one with a target density.
        expected = {"T60": {"rhs_gradient"}, "T15a": {"target_density"}}.get(
            problem.name, frozenset()
        )
        assert equation_forms(problem) == expected, problem.name


def test_f_of_x_narrows_a_field_and_refuses_an_rhs():
    assert f_of_x(T1) is T1.f
    with pytest.raises(TypeError, match=r"rhs2 has an RHS .* forms rhs_gradient"):
        f_of_x(CURVATURE)


def test_a_transport_problem_takes_a_field_not_an_rhs():
    with pytest.raises(TypeError, match="source density, a Field"):
        Problem("bad", T12.domain, mixed_rhs(), T12.boundary)
    Problem("good", T12.domain, f_of_x(T12), T12.boundary)  # a Field passes
    with pytest.raises(
        TypeError, match=r"Problem.f must be callable \(a Field\) or an RHS"
    ):
        Problem("bad", SQUARE, 2.0, Dirichlet(sphere(2.0)))  # ty: ignore[invalid-argument-type]


# The gate

SOLVING = {
    "FDNewton": {"rhs_u", "rhs_gradient"},
    "PenaltyMLP": {"rhs_u", "rhs_gradient"},
    "DirichletICNN": {"rhs_u", "rhs_gradient"},
    "FDMeshfree": {"rhs_gradient"},
}
"""The presets that declare a form of an RHS: FDNewton and the two on
PenaltyLoss both, FDMeshfree ``rhs_gradient`` alone."""


@pytest.mark.parametrize(
    "problem", [CURVATURE, CAP, MIXED_SQUARE], ids=lambda p: p.name
)
@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_only_the_declaring_presets_take_an_rhs(name, problem):
    solver = SOLVERS[name]()
    handled = SOLVING.get(name, set())
    assert solver.handled_forms() & {"rhs_u", "rhs_gradient"} == handled
    forms = rhs_of(problem).forms
    if forms <= handled:
        assert solver.supports(problem)
        return
    assert not solver.supports(problem)
    form = sorted(forms - handled)[0]
    with pytest.raises(UnsupportedProblemError, match=f"form {form}"):
        solver.solve(problem)


@pytest.mark.parametrize("cls", [FDMixed, FDSemiLagrangian])
@pytest.mark.parametrize(
    "problem", [CURVATURE, CAP, MIXED_SQUARE], ids=lambda p: p.name
)
def test_fdmixed_and_fdsemilagrangian_refuse_both_forms(cls, problem):
    solver = cls(n=8)
    assert solver.handled_forms() == frozenset()
    assert not solver.supports(problem)
    for refuse in (solver.check, solver.solve):
        with pytest.raises(UnsupportedProblemError, match=r"form (rhs_\w+, )+which"):
            refuse(problem)


def test_newton_handles_the_forms_of_its_scheme_and_its_start():
    assert Newton(scheme=Standard9(n=8)).supports(CURVATURE)
    assert FDNewton(n=8).handled_forms() == {"rhs_u", "rhs_gradient"}
    with_start = Newton(scheme=Standard9(n=8), start=FDPoisson(n=8))
    assert with_start.handled_forms() == frozenset()  # the Poisson iteration has none
    assert not with_start.supports(CURVATURE) and with_start.supports(T1)

    @dataclass(frozen=True, kw_only=True)
    class Heir(FDNewton):
        pass

    assert not Heir(n=8).supports(CURVATURE) and Heir(n=8).supports(T1)


@dataclass(frozen=True, kw_only=True)
class _DeclaringFiltered(Filtered):
    forms = frozenset({"rhs_gradient"})


@dataclass(frozen=True, kw_only=True)
class _DeclaringMonotone(Monotone17):
    forms = frozenset({"rhs_gradient"})


def test_filtered_handles_the_forms_both_parts_declare():
    plain = Filtered(accurate=Standard9(n=8), monotone=Monotone17(n=8))
    assert plain.handled_forms() == frozenset()
    declaring = _DeclaringFiltered(accurate=Standard9(n=8), monotone=Monotone17(n=8))
    assert declaring.handled_forms() == frozenset()  # Monotone17 declares none
    solver = Newton(scheme=declaring)
    assert not solver.supports(CURVATURE)
    # check names the form that the monotone part lacks, not the generic message
    with pytest.raises(UnsupportedProblemError, match="form rhs_gradient"):
        solver.check(CURVATURE)
    both = _DeclaringFiltered(accurate=Standard9(n=8), monotone=_DeclaringMonotone(n=8))
    assert both.handled_forms() == {"rhs_gradient"}


BOTH = frozenset({"rhs_u", "rhs_gradient"})


@dataclass(frozen=True, kw_only=True)
class _BothMonotone(Monotone17):
    forms = BOTH


@dataclass(frozen=True, kw_only=True)
class _BothBox(StandardBox):
    forms = BOTH


REFUSING = {
    "Monotone17": lambda: Newton(scheme=Monotone17(n=8)),
    "Filtered": lambda: Newton(
        scheme=Filtered(accurate=Standard9(n=8), monotone=_BothMonotone(n=8))
    ),
    "Hybrid": lambda: Newton(scheme=Hybrid(n=8)),
    "StandardBox": lambda: Newton(scheme=StandardBox(n=8)),
    "Multigrid": lambda: Multigrid(scheme=_BothBox(n=8)),
    "PoissonIteration": lambda: PoissonIteration(scheme=Standard9(n=8)),
}
"""The parts of #101, which refuse an RHS (their method pages say why), each
among parts that declare both forms, so that the refusal is its own."""


@pytest.mark.parametrize("part", sorted(REFUSING))
def test_the_parts_of_101_refuse_both_forms(part):
    solver = REFUSING[part]()
    assert solver.handled_forms() & BOTH == frozenset()
    for problem in (CURVATURE, CAP, MIXED_SQUARE):
        assert not solver.supports(problem)
        named = ", ".join(sorted(rhs_of(problem).forms))
        for refuse in (solver.check, solver.solve):
            with pytest.raises(UnsupportedProblemError, match=f"form {named}, which"):
                refuse(problem)


# Standard9: the first differences


def _quadratic(x):
    """``x^2 + x y / 2 + 3 y^2 / 2 - y``, its gradient ``(2 x + y / 2, x / 2 + 3 y - 1)``."""
    x = np.asarray(x, dtype=float)
    return (
        x[..., 0] ** 2 + 0.5 * x[..., 0] * x[..., 1] + 1.5 * x[..., 1] ** 2 - x[..., 1]
    )


def _quadratic_gradient(x):
    return np.stack(
        [2.0 * x[..., 0] + 0.5 * x[..., 1], 0.5 * x[..., 0] + 3.0 * x[..., 1] - 1.0], -1
    )


def test_the_centred_first_differences_are_exact_on_quadratics():
    n, hx, hy = 6, 0.3, 0.2
    dx, dy = first_difference_operators(n, hx, hy)
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    nodes = np.stack([i * hx, j * hy], axis=-1).reshape(-1, 2)
    inner = ((i > 0) & (i < n) & (j > 0) & (j < n)).reshape(-1)
    values = _quadratic(nodes)
    expected = _quadratic_gradient(nodes[inner])
    np.testing.assert_allclose(dx @ values, expected[:, 0], atol=1e-12)
    np.testing.assert_allclose(dy @ values, expected[:, 1], atol=1e-12)
    assert dx.nnz == 2 * (n - 1) ** 2  # two points each


@pytest.mark.parametrize(
    "domain",
    [
        Disk((0.5, 0.5), 0.5),
        CAP_DISK,
        Disk((0.02, 0.51), 0.23),
        # boxes that are not square, hx != hy: a quadratic tells 1/hx from 1/hy
        pytest.param(ELLIPSE, id="ellipse"),
        pytest.param(CutQuarterDisk(), id="cut-quarter-disk"),
    ],
    ids=str,
)
def test_the_shortley_weller_first_differences_are_exact_on_quadratics(domain):
    n = 13
    nodes, interior, *_, min_step = shortley_weller_operators(domain, n)
    dx, dy = shortley_weller_first_differences(domain, n)
    assert min_step.min() < 0.5  # cut stencils are tested
    values = _quadratic(nodes)
    expected = _quadratic_gradient(nodes[interior])
    np.testing.assert_allclose(dx @ values, expected[:, 0], atol=1e-10)
    np.testing.assert_allclose(dy @ values, expected[:, 1], atol=1e-10)
    full = min_step == 1.0
    assert np.all(np.diff(dx.indptr)[full] == 2)  # centred where both arms are whole


def test_a_field_problem_has_no_first_differences():
    scheme = Standard9(n=8)
    grid = scheme.discretize(T1)
    assert grid.rhs is None and grid.first is None
    with pytest.raises(ValueError, match="only for a problem whose f is an RHS"):
        scheme.first_derivatives(grid, np.zeros(49))


@pytest.mark.parametrize("problem", [CURVATURE, CAP, MIXED_DISK], ids=lambda p: p.name)
def test_standard9_evaluates_the_rhs_at_the_unknowns(problem):
    scheme = Standard9(n=12)
    grid = scheme.discretize(problem)
    radius = RADIUS[problem.name]
    x = grid.nodes[grid.interior]
    exact = sphere(radius)(x)
    ux, uy = scheme.first_derivatives(grid, exact)
    p = np.stack([ux, uy], axis=-1)
    np.testing.assert_allclose(p, sphere_gradient(radius)(x), atol=0.05)
    uxx, uyy, uxy = scheme.second_derivatives(grid, exact)
    rhs = rhs_of(problem)
    expected = grid.row_scale * (uxx * uyy - uxy**2 - rhs.values(x, exact, p))
    np.testing.assert_allclose(scheme.residual(grid, exact), expected, rtol=1e-13)
    # The reference rhs: F at the discrete harmonic function with the data.
    harmonic = scheme.solve_laplace(grid, np.zeros(len(x)))
    first = np.stack(scheme.first_derivatives(grid, harmonic), axis=-1)
    np.testing.assert_allclose(scheme.rhs(grid), rhs.values(x, harmonic, first))


def _smooth_direction(x):
    return np.cos(3.0 * x[..., 0]) * np.sin(2.0 * x[..., 1] + 0.3) + 0.5


@pytest.mark.parametrize(
    "problem", [CURVATURE, CAP, MIXED_SQUARE, MIXED_DISK], ids=lambda p: p.name
)
def test_the_jacobian_matches_differences_of_the_residual(problem):
    scheme = Standard9(n=10)
    grid = scheme.discretize(problem)
    x = grid.nodes[grid.interior]
    v = sphere(RADIUS[problem.name])(x) + 0.01 * np.sin(5.0 * x[:, 0])
    w = _smooth_direction(x)
    eps = 1e-6
    central = (
        scheme.residual(grid, v + eps * w) - scheme.residual(grid, v - eps * w)
    ) / (2.0 * eps)
    applied = scheme.jacobian(grid, v) @ w
    np.testing.assert_allclose(
        applied, central, rtol=0, atol=1e-6 * np.abs(central).max()
    )
    if isinstance(problem.domain, Disk):
        assert grid.row_scale.min() < 1.0  # the row scale is tested


# FDNewton


def _order(problem, sizes):
    errors = []
    for n in sizes:
        result = FDNewton(n=n).solve(problem)
        assert result.info["converged"], (problem.name, n)
        errors.append(evaluate(result)["max"])
    return errors, np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))


@pytest.mark.parametrize(
    "problem",
    [CURVATURE, CAP, MIXED_SQUARE, MIXED_DISK, MIXED_ELLIPSE],
    ids=lambda p: p.name,
)
def test_fdnewton_converges_at_second_order(problem):
    errors, orders = _order(problem, (16, 32, 64))
    assert np.all(orders > 1.8) and np.all(orders < 2.2), (errors, orders)


def test_fdnewton_on_test_problem_2_at_second_order_as_on_t1():
    _, rhs = _order(CURVATURE, (16, 32, 64))
    _, t1 = _order(T1, (16, 32, 64))
    np.testing.assert_allclose(rhs, t1, atol=0.15)


def test_central_differences_reach_the_same_discrete_solution():
    for problem, numeric in [
        (CURVATURE, curvature_rhs(2.0, derivatives=False)),
        (CAP, cap_rhs(derivatives=False)),
        (MIXED_DISK, mixed_rhs(derivatives=False)),
    ]:
        exact = FDNewton(n=24).solve(problem)
        central = FDNewton(n=24).solve(dataclasses.replace(problem, f=numeric))
        assert central.info["converged"]
        np.testing.assert_allclose(
            present(central.values), present(exact.values), rtol=0, atol=1e-9
        )


def test_fdnewton_on_an_rhs_records_what_it_records_on_a_field():
    result = FDNewton(n=16).solve(CURVATURE)
    assert result.problem is CURVATURE
    assert result.hparams == FDNewton(n=16).hparams  # no new hyperparameter
    assert {"h", "residual_max", "min_step", "interpolant"} <= set(result.info)
    assert result.info["residual_max"] <= 1e-10
