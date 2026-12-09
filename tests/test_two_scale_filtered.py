"""The accurate operator and the filtered scheme of Nochetto-Ntogkas 2019.

Each test pins one part of the default path of ``FETwoScaleFiltered`` and of
``Newton`` on ``TwoScaleAccurate`` with a check that a plausible slip there
fails: the quadratic function on the mesh of size ``2 h`` and its weights,
the five-point second differences of eq. (1.5), the min over frames of the
accurate operator, its Poisson start, the spacing of each axis on a
non-square box, the filters of eqs. (2.2) and (2.5) and their slopes, the
choice between them, the filter scale, the semi-smooth Jacobian, the linear
solve, the solution fields with the filter's band, the preset's wiring and
the constants of the run script.
"""

import csv
import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from narrow import present
from scipy.sparse.linalg import spsolve

skfem = pytest.importorskip("skfem")

from maesolvers import (  # noqa: E402
    SOLVERS,
    T1,
    T2,
    T8,
    T9,
    T20,
    Box,
    Dirichlet,
    FETwoScale,
    FETwoScaleFiltered,
    Newton,
    Problem,
    Scheme,
    TwoScale,
    TwoScaleAccurate,
    TwoScaleFiltered,
    UnsupportedProblemError,
    from_config,
)
from maesolvers.classical.filtered import filter_function, filter_slope  # noqa: E402
from maesolvers.fem import box_mesh, lagrange_basis  # noqa: E402
from maesolvers.fem import two_scale as ts  # noqa: E402
from maesolvers.fem import two_scale_filtered as tsf  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402

pytestmark = pytest.mark.fem

UNIT = Box((0.0, 0.0), (1.0, 1.0))
HESSIAN = np.diag([1.0, 3.0])


def _quadratic(hessian, slope=(0.3, -0.2), constant=0.1):
    """The field x . H x / 2 + slope . x + constant."""
    hessian, slope = np.asarray(hessian), np.asarray(slope)

    def u(x):
        x = np.asarray(x, dtype=float)
        return (
            0.5 * np.einsum("...i,ij,...j->...", x, hessian, x) + x @ slope + constant
        )

    return u


def _constant(value):
    return lambda x: np.full(np.shape(x)[:-1], float(value))


QUADRATIC = Problem(
    "quadratic",
    UNIT,
    _constant(np.linalg.det(HESSIAN)),
    Dirichlet(_quadratic(HESSIAN)),
    exact=_quadratic(HESSIAN),
)
"""A quadratic with a diagonal Hessian: the quadratic elements hold it exactly,
and the axis frame attains the min over frames, ``det H = 3``."""


def _load(name: str):
    """benchmarks/<name>.py as a module."""
    path = Path(__file__).parent.parent / "benchmarks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def _unknowns(grid, field):
    return field(grid.nodes[grid.interior])


def _skfem_p2(n):
    """The P2 basis on the coarse mesh of n / 2 cells and its dofs on the fine vertices."""
    nodes = np.asarray(box_mesh(UNIT, n).p, dtype=float).T
    basis = lagrange_basis(box_mesh(UNIT, n // 2), 2)
    where = np.rint(np.asarray(basis.doflocs, dtype=float).T * n).astype(int)
    table = tsf._lookup(UNIT, n, nodes)
    return nodes, basis, table[where[:, 0], where[:, 1]]


def _filtered(n=10, tau=None, sigma=tsf.SIGMA, symmetric=None, **accurate):
    return TwoScaleFiltered(
        monotone=TwoScale(n=n, delta=0.25, theta=np.pi / 6),
        accurate=TwoScaleAccurate(
            n=n, **({"delta": 0.3, "theta": np.pi / 5} | accurate)
        ),
        tau=tau,
        sigma=sigma,
        symmetric=symmetric,
    )


# The filters -------------------------------------------------------------------


SIGMA = 0.1
"""A band wide enough to put points inside it."""


def test_the_symmetric_filter_is_eq_2_2():
    s = np.array([0.0, 0.4, -0.7, 1.0, -1.0, 1.05, -1.05, 1.1, -1.1, 1.5, -3.0])
    expected = [0.0, 0.4, -0.7, 1.0, -1.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(tsf.two_scale_filter(s, SIGMA), expected, atol=1e-12)
    # The paper's band at its sigma
    assert tsf.SIGMA == 1e-4
    np.testing.assert_allclose(
        tsf.two_scale_filter([1.00005, -1.00005, 1.0002]), [0.5, -0.5, 0.0], atol=1e-9
    )


def test_the_nonsymmetric_filter_is_eq_2_5():
    s = np.array([0.0, 0.4, -0.7, 1.0, -1.0, 1.05, -1.05, -1.1, -3.0])
    expected = [0.0, 0.0, -0.7, 0.0, -1.0, 0.0, -0.5, 0.0, 0.0]
    np.testing.assert_allclose(
        tsf.two_scale_filter(s, SIGMA, symmetric=False), expected, atol=1e-12
    )


def test_the_filter_slopes_are_the_derivatives_and_take_the_identity_at_corners():
    s = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.05, -1.05, 1.1, -1.1, 2.0])
    np.testing.assert_array_equal(
        tsf.two_scale_filter_slope(s, SIGMA),
        [1, 1, 1, 1, 1, -10, -10, 0, 0, 0],
    )
    np.testing.assert_array_equal(
        tsf.two_scale_filter_slope(s, SIGMA, symmetric=False),
        [1, 0, 1, 0, 1, 0, -10, 0, 0, 0],
    )
    t = np.linspace(-1.3, 1.3, 2601)
    t = t[np.min(np.abs(np.abs(t)[:, None] - [0.0, 1.0, 1.1]), axis=1) > 1e-3]
    for symmetric in (True, False):
        step = 1e-7
        numeric = (
            tsf.two_scale_filter(t + step, SIGMA, symmetric)
            - tsf.two_scale_filter(t - step, SIGMA, symmetric)
        ) / (2 * step)
        np.testing.assert_allclose(
            tsf.two_scale_filter_slope(t, SIGMA, symmetric), numeric, atol=1e-5
        )


def test_the_filter_at_sigma_one_is_froese_obermans_unchanged():
    x = np.linspace(-3.0, 3.0, 6001)
    a = np.abs(x)
    old = np.sign(x) * np.clip(np.minimum(a, 2.0 - a), 0.0, None)  # 0.4.0's, verbatim
    np.testing.assert_array_equal(filter_function(x), old)
    np.testing.assert_array_equal(tsf.two_scale_filter(x, 1.0), old)
    old_slope = np.where(a <= 1.0, 1.0, np.where(a < 2.0, -1.0, 0.0))
    np.testing.assert_array_equal(filter_slope(x), old_slope)


# The quadratic function and the five-point differences ---------------------------


def test_the_p2_weights_are_scikit_fems_quadratic_interpolant():
    n = 8
    nodes, basis, dofs = _skfem_p2(n)
    rng = np.random.default_rng(0)
    values = rng.normal(size=len(nodes))
    points = rng.uniform(0.0, 1.0, size=(200, 2))
    points[:20] = rng.integers(0, 2 * n + 1, size=(20, 2)) / (2 * n)  # on edges
    index, weights = tsf.p2_weights(UNIT, n, nodes, points)
    ours = np.sum(weights * values[index], axis=1)
    theirs = basis.probes(points.T) @ values[dofs]
    np.testing.assert_allclose(ours, theirs, atol=1e-12)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)
    assert np.any(weights < 0)


def test_the_p2_weights_reproduce_quadratics_at_any_vertex_order():
    n = 6
    nodes = np.asarray(box_mesh(UNIT, n).p, dtype=float).T
    order = np.random.default_rng(1).permutation(len(nodes))
    u = _quadratic([[2.0, 0.7], [0.7, -1.0]])
    points = np.random.default_rng(2).uniform(0.0, 1.0, size=(100, 2))
    index, weights = tsf.p2_weights(UNIT, n, nodes[order], points)
    np.testing.assert_allclose(
        np.sum(weights * u(nodes[order])[index], axis=1), u(points), atol=1e-12
    )


def test_the_p2_weights_need_an_even_n_and_the_box_vertices():
    nodes = np.asarray(box_mesh(UNIT, 6).p, dtype=float).T
    with pytest.raises(ValueError, match="even"):
        tsf.p2_weights(UNIT, 5, nodes, nodes)
    with pytest.raises(ValueError, match="box mesh"):
        tsf.p2_weights(UNIT, 4, nodes, nodes)
    with pytest.raises(ValueError, match="box mesh"):
        tsf.p2_weights(UNIT, 6, nodes[:-1], nodes)


def test_the_five_point_rows_are_eq_1_5_on_the_quadratic_function():
    n = 8
    nodes, basis, dofs = _skfem_p2(n)
    interior = np.flatnonzero(np.min(np.minimum(nodes, 1.0 - nodes), axis=1) > 0.0)
    rng = np.random.default_rng(5)
    unknown = rng.choice(interior, size=12, replace=False)
    centre = nodes[unknown]
    reach = 0.9 * np.min(np.minimum(centre, 1.0 - centre), axis=1)
    directions = ts.two_scale_directions(np.pi / 5)
    values = rng.normal(size=len(nodes))
    rows = tsf.five_point_operators(UNIT, n, nodes, unknown, directions, reach)
    assert rows.shape == (len(directions) * 12, len(nodes))
    np.testing.assert_allclose(rows.sum(axis=1), 0.0, atol=1e-8)
    ours = (rows @ values).reshape(len(directions), 12)
    for j, v in enumerate(directions):

        def u(t, v=v):
            points = centre + t * reach[:, None] * v
            return basis.probes(points.T) @ values[dofs]

        formula = (
            -u(1.0) + 16 * u(0.5) - 30 * values[unknown] + 16 * u(-0.5) - u(-1.0)
        ) / (3 * reach**2)
        np.testing.assert_allclose(ours[j], formula, rtol=1e-10, atol=1e-8)


def test_the_five_point_differences_are_exact_on_quadratics_of_any_reach():
    n = 8
    nodes = np.asarray(box_mesh(UNIT, n).p, dtype=float).T
    unknown = np.flatnonzero(np.min(np.minimum(nodes, 1.0 - nodes), axis=1) > 0.0)
    centre = nodes[unknown]
    reach = np.min(np.minimum(centre, 1.0 - centre), axis=1) * np.linspace(
        0.3, 1.0, len(unknown)
    )
    hessian = np.array([[2.0, 0.7], [0.7, -1.0]])
    directions = ts.two_scale_directions(0.4)
    rows = tsf.five_point_operators(UNIT, n, nodes, unknown, directions, reach)
    d = (rows @ _quadratic(hessian)(nodes)).reshape(len(directions), -1)
    expected = np.einsum("ki,ij,kj->k", directions, hessian, directions)
    np.testing.assert_allclose(
        d, np.repeat(expected[:, None], len(unknown), 1), atol=1e-8
    )


# The accurate operator -----------------------------------------------------------


def test_the_accurate_scheme_supports_only_a_2d_box_with_dirichlet_data():
    scheme = TwoScaleAccurate(n=8)
    assert scheme.supports(T1) and scheme.supports(T20) and scheme.supports(T2)
    assert not scheme.supports(T8) and not scheme.supports(T9)
    with pytest.raises(UnsupportedProblemError, match="T8"):
        scheme.discretize(T8)
    assert not _filtered(n=8).supports(T8)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("n", 7, "even"), ("n", 0, "n"), ("delta", 0.0, "delta"), ("theta", 2.0, "theta")],
)
def test_the_accurate_scheme_checks_its_parameters(field, value, match):
    with pytest.raises(ValueError, match=match):
        TwoScaleAccurate(**{field: value})


def test_the_accurate_defaults_are_remark_5_9_and_table_1s_points():
    assert tsf.default_accurate_delta(1 / 64) == pytest.approx(1 / 8)
    assert tsf.default_accurate_theta(1 / 64) == pytest.approx(3.5 / 16)
    h = 1 / 50
    assert TwoScaleAccurate(n=50).scales(T1) == pytest.approx(
        (h, h**0.5, 3.5 * h ** (2 / 3))
    )
    assert TwoScaleAccurate(n=50, delta=0.3, theta=0.2).scales(T1) == (h, 0.3, 0.2)


@pytest.mark.parametrize(
    ("n", "points"), [(32, None), (64, 56), (128, 88), (256, 144), (512, 224)]
)
def test_the_default_theta_a_has_the_points_of_table_1_top(n, points):
    frames = len(ts.two_scale_directions(tsf.default_accurate_theta(1 / n))) // 2
    assert 8 * (frames - 1) == (32 if points is None else points)


def test_the_accurate_operator_is_det_d2u_on_a_quadratic():
    scheme = TwoScaleAccurate(n=8, delta=0.3, theta=np.pi / 7)
    grid = scheme.discretize(QUADRATIC)
    v = _unknowns(grid, _quadratic(HESSIAN))
    np.testing.assert_allclose(scheme.operator(grid, v), 3.0, atol=1e-9)
    np.testing.assert_allclose(scheme.residual(grid, v), 0.0, atol=1e-9)
    a, b = ts._frames(scheme.second_differences(grid, v))
    assert np.max(ts.two_scale_values(a, b)) > 3.5  # a max over frames would differ


def test_the_reach_is_delta_a_or_the_distance_to_the_boundary():
    grid = TwoScaleAccurate(n=10, delta=0.25).discretize(T1)
    x = grid.nodes[grid.interior]
    distance = np.min(np.minimum(x, 1.0 - x), axis=1)
    np.testing.assert_allclose(grid.reach, np.minimum(0.25, distance), atol=1e-12)


def test_newton_on_the_accurate_scheme_recovers_the_quadratic():
    result = Newton(scheme=TwoScaleAccurate(n=8, delta=0.3, theta=np.pi / 7)).solve(
        QUADRATIC
    )
    assert result.info["converged"]
    measured = evaluate(result)
    assert measured["max"] < 1e-9 and measured["max_grid"] < 1e-9
    # The quadratic function's Hessian, and its average at every vertex
    np.testing.assert_allclose(
        present(result.hessian)(np.array([[0.3, 0.6]]))[0], HESSIAN, atol=1e-6
    )
    node_hessian = present(result.node_hessian)
    assert node_hessian.shape == (81, 2, 2)
    np.testing.assert_allclose(
        node_hessian, np.broadcast_to(HESSIAN, (81, 2, 2)), atol=1e-6
    )
    assert measured["nonconvex_fraction"] == 0.0


def test_the_accurate_solve_laplace_is_the_p1_galerkin_solve_with_the_lumped_load():
    # As TwoScale's: on the box mesh P1 with the lumped mass is the 5-point
    # Laplacian, exact on a quadratic, laplace q = 1 + 3 = 4, whose nonzero
    # Dirichlet data enter through the lifting.
    scheme = TwoScaleAccurate(n=8)
    grid = scheme.discretize(QUADRATIC)
    v = scheme.solve_laplace(grid, np.full(grid.f.size, 4.0))
    np.testing.assert_allclose(v, _unknowns(grid, _quadratic(HESSIAN)), atol=1e-12)
    # The monotone part's solve, on the same vertices with T1's curved data
    monotone = TwoScale(n=8)
    grid, other = scheme.discretize(T1), monotone.discretize(T1)
    rhs = 2.0 * np.sqrt(grid.f)
    np.testing.assert_allclose(
        scheme.solve_laplace(grid, rhs), monotone.solve_laplace(other, rhs), rtol=1e-12
    )


def test_newton_on_the_accurate_scheme_starts_from_laplace_u_equal_to_two_sqrt_f():
    scheme = TwoScaleAccurate(n=8)
    grid = scheme.discretize(T1)
    start = Newton(scheme=scheme).initial_guess(T1, grid)
    monotone = TwoScale(n=8)
    other = monotone.discretize(T1)
    np.testing.assert_allclose(
        start, monotone.solve_laplace(other, 2.0 * np.sqrt(other.f)), rtol=1e-12
    )


def test_the_accurate_jacobian_matches_finite_differences():
    scheme = TwoScaleAccurate(n=10, delta=0.3, theta=np.pi / 6)
    grid = scheme.discretize(T1)
    rng = np.random.default_rng(3)
    v = _unknowns(grid, T1.exact) + 0.01 * rng.normal(size=grid.f.size)
    jacobian = scheme.jacobian(grid, v).toarray()
    assert np.any(jacobian - np.diag(np.diag(jacobian)) < 0)  # not an M-matrix
    e = 1e-7
    for k in rng.choice(grid.f.size, size=12, replace=False):
        step = np.zeros_like(v)
        step[k] = e
        fd = (scheme.residual(grid, v + step) - scheme.residual(grid, v - step)) / (
            2 * e
        )
        np.testing.assert_allclose(jacobian[:, k], fd, atol=1e-4 * np.abs(fd).max())


def test_the_accurate_scheme_is_higher_order_than_the_monotone_one_on_t1():
    errors = [evaluate(Newton(scheme=TwoScaleAccurate(n=n)).solve(T1)) for n in (8, 16)]
    monotone = evaluate(FETwoScale(n=16).solve(T1))
    assert errors[1]["max"] < errors[0]["max"] / 2
    assert errors[1]["max"] < monotone["max"] / 5


def test_the_accurate_solution_holds_the_quadratic_and_the_fine_vertices():
    n = 8
    scheme = TwoScaleAccurate(n=n, delta=0.3, theta=np.pi / 5)
    result = Newton(scheme=scheme).solve(T1)
    nodes = present(result.nodes)
    assert nodes.shape == ((n + 1) ** 2, 2)
    values = present(result.values)
    np.testing.assert_allclose(result.u(nodes), values, atol=1e-12)
    boundary = ~present(result.interior)
    assert isinstance(T1.boundary, Dirichlet)
    np.testing.assert_allclose(values[boundary], T1.boundary.g(nodes[boundary]))
    # u is the quadratic function of the values on the coarse mesh
    fine, basis, dofs = _skfem_p2(n)
    np.testing.assert_array_equal(fine, nodes)
    points = np.random.default_rng(4).uniform(0.0, 1.0, size=(50, 2))
    np.testing.assert_allclose(
        result.u(points), basis.probes(points.T) @ values[dofs], atol=1e-12
    )
    info = result.info
    frames = math.ceil(np.pi / 2 / (np.pi / 5))
    assert (info["frames"], info["points"]) == (frames, 8 * frames)
    assert info["delta"] == 0.3 and info["h"] == (1 / n, 1 / n)
    assert info["residual_max"] < 1e-9 and info["unknowns"] == (n - 1) ** 2


RECTANGLE = Box((0.0, 0.0), (2.0, 1.0))
STRETCHED = np.diag([2.0, 1.0])
ON_RECTANGLE = Problem(
    "quadratic on a rectangle",
    RECTANGLE,
    _constant(np.linalg.det(STRETCHED)),
    Dirichlet(_quadratic(STRETCHED, slope=(0.1, 0.0), constant=0.0)),
    exact=_quadratic(STRETCHED, slope=(0.1, 0.0), constant=0.0),
)
"""A non-square box, ``h = (1/8, 1/16)`` at ``n = 16``: every stencil value
depends on the spacing of each axis."""


def test_a_non_square_box_takes_the_spacing_of_each_axis():
    n = 16
    nodes = np.asarray(box_mesh(RECTANGLE, n).p, dtype=float).T
    u = _quadratic([[2.0, 0.7], [0.7, -1.0]])
    points = np.random.default_rng(9).uniform(0.0, 1.0, size=(100, 2)) * (2.0, 1.0)
    index, weights = tsf.p2_weights(RECTANGLE, n, nodes, points)
    np.testing.assert_allclose(
        np.sum(weights * u(nodes)[index], axis=1), u(points), atol=1e-10
    )
    scheme = TwoScaleAccurate(n=n, delta=0.3, theta=np.pi / 12)
    grid = scheme.discretize(ON_RECTANGLE)
    assert grid.h == (1 / 8, 1 / 16)
    exact = ON_RECTANGLE.exact
    assert exact is not None
    np.testing.assert_allclose(
        scheme.operator(grid, _unknowns(grid, exact)), 2.0, atol=1e-9
    )
    for solver in (Newton(scheme=scheme, max_iter=50), FETwoScaleFiltered(n=n)):
        result = solver.solve(ON_RECTANGLE)
        assert result.info["converged"]
        assert evaluate(result)["max"] < 1e-9


def test_solve_linear_is_the_krylov_solve_with_a_budget(monkeypatch):
    seen = []

    def fake(matrix, rhs, budget=None):
        seen.append(budget)
        return rhs

    monkeypatch.setattr(tsf, "solve_m_matrix", fake)
    accurate = TwoScaleAccurate(n=4)
    filtered = _filtered(n=4)
    grid = filtered.discretize(T1)
    for x in (
        accurate.solve_linear(grid.accurate, sp.eye(3), np.ones(3)),
        filtered.solve_linear(grid, sp.eye(3), np.ones(3)),
    ):
        assert x.tolist() == [1, 1, 1]
    assert seen == [ts.KRYLOV_BUDGET, ts.KRYLOV_BUDGET]


# The filtered scheme -------------------------------------------------------------


def test_the_filtered_scheme_checks_its_parts():
    with pytest.raises(ValueError, match="one mesh"):
        TwoScaleFiltered(monotone=TwoScale(n=8), accurate=TwoScaleAccurate(n=10))
    with pytest.raises(TypeError):
        TwoScaleFiltered(
            monotone=TwoScaleAccurate(n=8),  # ty: ignore[invalid-argument-type]
            accurate=TwoScaleAccurate(n=8),
        )
    for field, value in (("tau", 0.0), ("sigma", -1.0)):
        with pytest.raises(ValueError, match=field):
            _filtered(**{field: value})


def test_the_default_tau_is_6_e2_h_and_a_given_tau_is_kept():
    assert tsf.default_tau(0.5) == pytest.approx(3.0 * math.e**2)
    assert _filtered(n=10).discretize(T1).tau == pytest.approx(6 * math.e**2 / 10)
    assert _filtered(n=10, tau=0.3).discretize(T1).tau == 0.3


def test_the_filter_is_symmetric_where_f_is_positive_unless_told():
    assert _filtered(n=8).discretize(T1).symmetric is True
    assert _filtered(n=8).discretize(T2).symmetric is True
    assert _filtered(n=8).discretize(T20).symmetric is False  # f = 0 in a disk
    assert _filtered(n=8, symmetric=False).discretize(T1).symmetric is False
    assert _filtered(n=8, symmetric=True).discretize(T20).symmetric is True


def _spread_tau(scheme, problem, v, target=1.2):
    """A tau that puts the filter's arguments around ``target``."""
    grid = scheme.discretize(problem)
    tm, ta, _ = scheme.arguments(grid, v)
    return float(np.median(np.abs(ta - tm))) / target


@pytest.mark.parametrize("symmetric", [True, False])
def test_the_filtered_operator_is_t_m_plus_tau_f_of_the_difference(symmetric):
    probe = _filtered(n=10, sigma=0.5, symmetric=symmetric)
    rng = np.random.default_rng(6)
    v0 = _unknowns(probe.discretize(T1).accurate, T1.exact)
    v = v0 + 0.02 * rng.normal(size=v0.size)
    tau = _spread_tau(probe, T1, v)
    scheme = dataclasses.replace(probe, tau=tau)
    grid = scheme.discretize(T1)
    tm = TwoScale(n=10, delta=0.25, theta=np.pi / 6)
    ta = TwoScaleAccurate(n=10, delta=0.3, theta=np.pi / 5)
    m = tm.operator(tm.discretize(T1), v)
    a = ta.operator(ta.discretize(T1), v)
    s = (a - m) / tau
    np.testing.assert_allclose(
        scheme.operator(grid, v),
        m + tau * tsf.two_scale_filter(s, 0.5, symmetric),
        rtol=1e-12,
    )
    identity = (np.abs(s) <= 1) if symmetric else ((s >= -1) & (s <= 0))
    off = np.abs(s) >= 1.5 if symmetric else (s >= 1e-12) | (s <= -1.5)
    assert identity.any() and off.any()
    np.testing.assert_allclose(scheme.operator(grid, v)[identity], a[identity])
    np.testing.assert_allclose(scheme.operator(grid, v)[off], m[off])
    np.testing.assert_allclose(
        scheme.residual(grid, v), scheme.operator(grid, v) - grid.monotone.f
    )


@pytest.mark.parametrize("symmetric", [True, False])
def test_the_band_holds_the_arguments_where_the_filter_falls(symmetric):
    # With sigma = 0.5 the arguments fall on both sides of the band; F~ is 0
    # on (1, 1.5), so its band is (-1.5, -1) only.
    probe = _filtered(n=10, sigma=0.5, symmetric=symmetric)
    rng = np.random.default_rng(6)
    v0 = _unknowns(probe.discretize(T1).accurate, T1.exact)
    v = v0 + 0.02 * rng.normal(size=v0.size)
    scheme = dataclasses.replace(probe, tau=_spread_tau(probe, T1, v))
    grid = scheme.discretize(T1)
    s = scheme.arguments(grid, v)[2]
    below = (s > -1.5) & (s < -1.0)
    above = (s > 1.0) & (s < 1.5)
    assert below.any() and above.any()
    info = scheme.solution(grid, v).info
    assert info["band"] == int(np.count_nonzero(below | above if symmetric else below))
    identity = (np.abs(s) <= 1) if symmetric else ((s >= -1) & (s <= 0))
    assert info["active"] == int(np.count_nonzero(~identity))


@pytest.mark.parametrize("symmetric", [True, False])
def test_the_filtered_jacobian_matches_finite_differences_in_every_piece(symmetric):
    probe = _filtered(n=10, sigma=0.5, symmetric=symmetric)
    rng = np.random.default_rng(7)
    v0 = _unknowns(probe.discretize(T1).accurate, T1.exact)
    v = v0 + 0.02 * rng.normal(size=v0.size)
    scheme = dataclasses.replace(probe, tau=_spread_tau(probe, T1, v))
    grid = scheme.discretize(T1)
    s = scheme.arguments(grid, v)[2]
    slope = tsf.two_scale_filter_slope(s, 0.5, symmetric)
    assert {1.0, 0.0, -2.0} <= set(slope.tolist())  # every piece occurs
    jacobian = scheme.jacobian(grid, v).toarray()
    e = 1e-7
    for k in rng.choice(v.size, size=20, replace=False):
        step = np.zeros_like(v)
        step[k] = e
        fd = (scheme.residual(grid, v + step) - scheme.residual(grid, v - step)) / (
            2 * e
        )
        np.testing.assert_allclose(jacobian[:, k], fd, atol=1e-4 * np.abs(fd).max())


def test_the_filtered_solution_reports_both_operators_and_the_active_set():
    scheme = _filtered(n=8, tau=0.5)
    solver = Newton(scheme=scheme)
    result = solver.solve(T20)
    info = result.info
    grid = scheme.discretize(T20)
    _, _, s = scheme.arguments(grid, present(result.values)[grid.accurate.interior])
    identity = (s >= -1) & (s <= 0)
    assert info["active"] == int(np.count_nonzero(~identity)) > 0
    assert info["symmetric"] is False and info["tau"] == 0.5
    assert info["sigma"] == tsf.SIGMA and 0 <= info["band"] <= info["active"]
    assert (info["frames_m"], info["frames_a"]) == (3, 3)
    assert (info["delta_m"], info["delta_a"]) == (0.25, 0.3)
    assert info["residual_max"] < 1e-8 and info["converged"]
    # The fields are the accurate part's: its quadratic function of the values
    accurate = scheme.accurate.solution(
        grid.accurate, present(result.values)[grid.accurate.interior]
    )
    points = np.random.default_rng(8).uniform(0.0, 1.0, size=(30, 2))
    np.testing.assert_allclose(result.u(points), accurate.u(points), atol=1e-14)
    assert present(result.nodes).shape == (81, 2)


def test_newton_on_the_filtered_scheme_starts_from_the_monotone_poisson_solve():
    scheme = _filtered(n=8)
    grid = scheme.discretize(T1)
    start = Newton(scheme=scheme).initial_guess(T1, grid)
    np.testing.assert_allclose(
        start,
        scheme.monotone.solve_laplace(grid.monotone, 2.0 * np.sqrt(grid.monotone.f)),
    )


# The preset --------------------------------------------------------------------


def test_the_preset_is_newton_on_the_filtered_scheme():
    preset = FETwoScaleFiltered(
        n=12, delta=0.3, theta=0.4, delta_a=0.35, theta_a=0.5, tau=0.2, tol=1e-9
    )
    assert preset.scheme == TwoScaleFiltered(
        monotone=TwoScale(n=12, delta=0.3, theta=0.4),
        accurate=TwoScaleAccurate(n=12, delta=0.35, theta=0.5),
        tau=0.2,
    )
    other = FETwoScaleFiltered(n=12, sigma=0.01, symmetric=True)
    assert (other.scheme.sigma, other.scheme.symmetric) == (0.01, True)
    assert other.setup(T20).symmetric is True  # where the default would take F~
    assert preset.max_iter == 200 and preset.start is None
    assert preset.hparams["init_args"] == {
        "n": 12,
        "delta": 0.3,
        "theta": 0.4,
        "delta_a": 0.35,
        "theta_a": 0.5,
        "tau": 0.2,
        "sigma": 1e-4,
        "symmetric": None,
        "max_iter": 200,
        "tol": 1e-9,
    }
    assert SOLVERS["FETwoScaleFiltered"] is FETwoScaleFiltered
    a = preset.solve(T20)
    b = Newton(scheme=preset.scheme, max_iter=200, tol=1e-9).solve(T20)
    np.testing.assert_array_equal(present(a.values), present(b.values))
    assert a.info["symmetric"] is False


def test_the_preset_defaults_are_the_smooth_examples():
    preset = FETwoScaleFiltered(n=16)
    grid = preset.setup(T1)
    h = 1 / 16
    assert grid.tau == pytest.approx(6 * math.e**2 * h) and grid.symmetric
    assert grid.monotone.delta == pytest.approx(h**0.5)
    assert grid.monotone.theta == pytest.approx(ts.default_theta(h))
    assert grid.accurate.delta == pytest.approx(h**0.5)
    assert grid.accurate.theta == pytest.approx(3.5 * h ** (2 / 3))
    assert preset.scheme.sigma == 1e-4


def test_the_preset_and_its_parts_come_back_from_their_configs():
    pytest.importorskip("jsonargparse")  # the cli extra, absent in the fem-only job
    preset = FETwoScaleFiltered(n=12, delta_a=0.3, tau=0.4, symmetric=False)
    assert from_config(preset.hparams) == preset
    parts = Newton(scheme=_filtered(n=12, tau=0.3), max_iter=7)
    assert from_config(parts.hparams) == parts


def test_the_preset_refuses_a_start_and_an_odd_n():
    with pytest.raises(TypeError):
        FETwoScaleFiltered(start=FETwoScale())  # ty: ignore[unknown-argument]
    with pytest.raises(ValueError, match="even"):
        FETwoScaleFiltered(n=9)


def test_the_preset_converges_on_t20_and_the_error_falls_with_h():
    coarse = FETwoScaleFiltered(n=16, tau=0.62 * 16**-0.4).solve(T20)
    fine = FETwoScaleFiltered(n=32, tau=0.62 * 32**-0.4).solve(T20)
    assert coarse.info["converged"] and fine.info["converged"]
    assert evaluate(fine)["max"] < 0.6 * evaluate(coarse)["max"]
    assert evaluate(fine)["max"] < 2e-3


# The run script ----------------------------------------------------------------


def test_the_run_script_has_the_points_of_table_1_and_the_papers_values():
    run = _load("run_two_scale_filtered")
    for name in run.PROBLEMS:
        for setting in run.SETTINGS[name]:
            for n in run.ladder_ns(name, setting):
                run.check_points(name, setting, n)
    assert run.ACCURATE["T1"][512] == (2.42e-5, 7, 224)
    assert run.ACCURATE["T20"][64] == (2.48e-4, 9, 40)
    assert run.FILTERED["T1"][512] == (1.99e-5, 8, 5035)
    assert run.FILTERED["T20"][512] == (4.89e-5, 16, 10825)
    assert run.FILTERED["T2"][256] == (1.9e-3, 51, 336)


def test_the_run_script_takes_t20s_monotone_rules_at_2h_for_the_accurate_operator():
    run = _load("run_two_scale_filtered")
    for n in (64, 128):
        assert run.accurate_scales("T20", "paper", n) == pytest.approx(
            run.monotone_scales("T20", n // 2)
        )
        assert run.accurate_scales("T1", "paper", n) == pytest.approx(
            (tsf.default_accurate_delta(1 / n), tsf.default_accurate_theta(1 / n))
        )
    assert run.filter_scale("T1", 64) == pytest.approx(tsf.default_tau(1 / 64))
    assert run.filter_scale("T20", 32) == pytest.approx(0.62 * 32**-0.4)
    assert run.filter_scale("T2", 32) == pytest.approx(13 * math.e**2 * 32**-0.4)
    solver = run.solver_of("T20", "filtered", "paper", 32)
    assert solver.scheme.symmetric is False and solver.scheme.sigma == 1e-4


# The diagnostics of the run script -------------------------------------------


def test_the_dense_sampling_is_h_over_4_on_the_square_and_h_over_64_at_the_corner():
    run = _load("run_two_scale_filtered")
    square, corner = run.dense_points(32)
    for points, low, step in ((square, 0.0, 1 / 128), (corner, 0.75, 1 / 2048)):
        for axis in (0, 1):
            t = np.unique(points[:, axis])
            assert t[0] == pytest.approx(low) and t[-1] == 1.0
            np.testing.assert_allclose(np.diff(t), step, rtol=1e-9)
        assert len(points) == len(t) ** 2


def test_the_dense_error_is_the_max_over_both_samplings_and_its_point():
    run = _load("run_two_scale_filtered")
    zero = Problem(
        "zero", UNIT, _constant(1.0), Dirichlet(_constant(0.0)), exact=_constant(0.0)
    )
    peak = np.array([1.0 - 3 / 2048, 1.0 - 5 / 2048])  # on the corner's lattice only

    def bumps(height):
        def u(x):
            near = np.exp(-np.sum((x - peak) ** 2, axis=-1) / 1e-6)
            return near + height * np.exp(-np.sum((x - 0.5) ** 2, axis=-1) / 1e-6)

        return u

    corner = run.dense_error(zero, bumps(0.0), 32)
    assert corner["max_corner"] == pytest.approx(1.0) and corner["max_square"] < 1e-3
    assert corner["max_dense"] == corner["max_corner"]
    assert (corner["x"], corner["y"]) == pytest.approx(tuple(peak))
    middle = run.dense_error(zero, bumps(2.0), 32)
    assert middle["max_dense"] == middle["max_square"] == pytest.approx(2.0)
    assert (middle["x"], middle["y"]) == (0.5, 0.5)
    # The size of the error: a dip of depth 2 beats the corner's bump of height 1.
    dip = run.dense_error(zero, bumps(-2.0), 32)
    assert dip["max_dense"] == dip["max_square"] == pytest.approx(2.0)
    assert (dip["x"], dip["y"]) == (0.5, 0.5)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Scripted(Scheme):
    """Residual (1, 1) at 0 and (1.05, 0.3) elsewhere, identity Jacobian.

    So the full Newton step lowers the l2 residual, from 1.41 to 1.09, and
    raises the max residual, from 1 to 1.05.
    """

    def supports(self, problem):
        return True

    def discretize(self, problem):
        return None

    def rhs(self, grid):
        return np.ones(2)

    def solution(self, grid, v):
        raise NotImplementedError

    def residual(self, grid, v):
        return np.array([1.0, 1.0]) if not np.any(v) else np.array([1.05, 0.3])

    def jacobian(self, grid, v):
        return sp.identity(2, format="csr")

    def solve_laplace(self, grid, rhs):
        return np.zeros(2)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ScriptedKrylov(_Scripted):
    """``_Scripted`` with its own ``solve_linear``, the path of the two-scale schemes."""

    def solve_linear(self, grid, matrix, rhs):
        return spsolve(matrix, rhs)


@pytest.mark.parametrize("scheme", [_Scripted(), _ScriptedKrylov()])
def test_the_l2_damped_newton_accepts_a_step_that_lowers_the_l2_residual_alone(scheme):
    run = _load("run_two_scale_filtered")
    start = np.zeros(2)
    step = run.L2Newton(scheme=scheme).step(QUADRATIC, None, start)
    assert step is not None
    np.testing.assert_array_equal(step[0], [-1.0, -1.0])  # the full step
    assert step[1] == 1.05  # the max residual, which the stopping rule reads
    assert Newton(scheme=scheme).step(QUADRATIC, None, start) is None


def test_the_damping_diagnostic_runs_the_presets_newton_with_either_norm():
    run = _load("run_two_scale_filtered")
    for name, n in run.DAMPING:
        preset = run.solver_of(name, "filtered", "start=2sqrt(f)", n)
        assert type(preset) is FETwoScaleFiltered
        for damping, newton in (("max", Newton), ("l2", run.L2Newton)):
            solver = run.damped(name, n, damping)
            assert type(solver) is newton and solver.scheme == preset.scheme
            assert (solver.max_iter, solver.tol) == (preset.max_iter, preset.tol)


def test_the_damping_rows_are_solves_of_the_receipt_that_stop_short():
    """Finding 9 reruns T1 at h = 2^-7 and T2 at h = 2^-5, two solves of the preset
    from Delta u_0 = 2 sqrt(f) that stopped short of the tolerance in the receipt."""
    run = _load("run_two_scale_filtered")
    assert run.DAMPING == (("T1", 128), ("T2", 32))
    with (run.HERE / "two_scale_filtered.csv").open(newline="") as file:
        rows = {
            (r["problem"], int(r["n"])): r
            for r in csv.DictReader(file)
            if (r["operator"], r["setting"]) == ("filtered", "start=2sqrt(f)")
        }
    for name, n in run.DAMPING:
        assert rows[name, n]["converged"] == "False", (name, n)


def test_the_diagnostics_are_t2_on_every_grid_and_both_norms_on_the_damping_rows():
    run = _load("run_two_scale_filtered")
    assert run.diagnostics("linf", False) == [
        ("linf", "T2", n, "", False) for n in (32, 64, 128, 256)
    ]
    assert run.diagnostics("damping", True) == [
        ("damping", name, n, damping, True)
        for name, n in (("T1", 128), ("T2", 32))
        for damping in ("max", "l2")
    ]


def _recording_pool(calls: list) -> type:
    """A ``multiprocessing.Pool`` that appends what it is given to ``calls`` and runs
    nothing."""

    class Recorder:
        def __init__(self, processes):
            calls.append(("Pool", processes))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def map(self, function, tasks, chunksize=None):
            calls.append(("map", function, list(tasks), chunksize))
            return []

    return Recorder


@pytest.mark.parametrize("kind", ["linf", "damping"])
def test_a_diagnostic_maps_its_solves_and_runs_no_ladder(kind, monkeypatch, tmp_path):
    """``--diagnostic`` maps :func:`run_diagnostic` over its solves, one process each
    up to ``--processes``, and returns before the ladders and their CSV. For its 4
    solves ``--processes 3`` opens a pool of 3 and ``--processes 5`` one of 4."""
    run = _load("run_two_scale_filtered")
    tasks = run.diagnostics(kind, False)
    assert len(tasks) == 4
    for processes, pooled in ((3, 3), (5, 4)):
        calls = []
        monkeypatch.setattr(run, "Pool", _recording_pool(calls))
        out = tmp_path / "two_scale_filtered.csv"
        argv = ["run_two_scale_filtered.py", "--diagnostic", kind, "--no-mlflow"]
        argv += ["--processes", str(processes), "--out", str(out)]
        monkeypatch.setattr("sys.argv", argv)
        run.main()
        assert calls == [("Pool", pooled), ("map", run.run_diagnostic, tasks, 1)]
        assert not out.exists()


def test_the_linf_diagnostic_solves_the_accurate_operator_and_samples_densely():
    """At h = 2^-5 the receipt's row of the accurate operator on T2 from the paper's
    start (two_scale_filtered.csv: 1.061150e-01 at the vertices, 1.209919e-01 on
    the half grid), and the dense sampling, whose lattice holds both grids."""
    run = _load("run_two_scale_filtered")
    m = run.run_diagnostic(("linf", "T2", 32, "", False))
    assert m["converged"]
    assert m["max"] == pytest.approx(1.061150e-01, rel=1e-5)
    assert m["max_half"] == pytest.approx(1.209919e-01, rel=1e-5)
    assert m["max_dense"] == max(m["max_square"], m["max_corner"])
    assert m["max_dense"] >= max(m["max_half"], m["max"])  # h/4 holds h/2 and h


def test_the_l2_damping_converges_on_t2_to_the_root_of_the_papers_start():
    """Finding 9: on T2 at h = 2^-5 the l2 line search converges, to the solution
    of the paper's start (two_scale_filtered.csv: 1.100196e-02, 8 active vertices),
    where the receipt's max-norm search from Delta u_0 = 2 sqrt(f) stops short."""
    run = _load("run_two_scale_filtered")
    m = run.run_diagnostic(("damping", "T2", 32, "l2", False))
    assert m["converged"]
    assert m["max"] == pytest.approx(1.100196e-02, rel=1e-5)
    assert m["active"] == 8
