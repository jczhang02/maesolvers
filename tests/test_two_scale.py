"""The two-scale method of Nochetto-Ntogkas-Zhang 2019: kernels, scheme and preset.

Each test pins one part of the default path of ``FETwoScale`` with a check
that a plausible slip there fails: the directions of ``S_theta``, the
operator of a frame and its slant derivatives, the second differences of
eq. (2.1) with one ``rho`` per node, the P1 Poisson start, the Jacobian, the
scheme's own linear solve under Newton, and the defaults that reproduce the
number of points of the paper's tables.
"""

import dataclasses
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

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
    T6,
    T8,
    T9,
    T12,
    T20,
    Box,
    Dirichlet,
    FETwoScale,
    Newton,
    Problem,
    TwoScale,
    UnsupportedProblemError,
    from_config,
)
from maesolvers.classical.iterations import _convex_start  # noqa: E402
from maesolvers.fem import box_mesh, domain_mesh  # noqa: E402
from maesolvers.fem import two_scale as ts  # noqa: E402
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
"""A quadratic with a diagonal Hessian, which the axis frame differentiates
exactly when its ends are nodes."""


def _load(name: str):
    """benchmarks/<name>.py as a module."""
    path = Path(__file__).parent.parent / "benchmarks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unknowns(grid, field):
    return field(grid.nodes[grid.interior])


# Kernels -----------------------------------------------------------------------


def test_directions_are_frames_theta_apart_with_their_perpendiculars():
    s = ts.two_scale_directions(np.pi / 8)
    assert s.shape == (8, 2)
    np.testing.assert_allclose(np.linalg.norm(s, axis=1), 1.0)
    angles = np.arctan2(s[:, 1], s[:, 0])
    np.testing.assert_allclose(angles[:4], np.pi / 8 * np.arange(4), atol=1e-15)
    np.testing.assert_allclose(angles[4:], angles[:4] + np.pi / 2, atol=1e-15)
    np.testing.assert_allclose(np.sum(s[:4] * s[4:], axis=1), 0.0, atol=1e-16)


def test_directions_keep_the_last_frame_short_of_a_right_angle():
    # The rule of the paper's Figure 2: theta = (sqrt(2) h)^(2/5) at h = 2^-7,
    # 9.45 degrees, ten frames, the last 4.9 degrees short of 90.
    theta = (math.sqrt(2.0) / 128) ** 0.4
    s = ts.two_scale_directions(theta)
    assert s.shape == (20, 2)
    angles = np.degrees(np.arctan2(s[:10, 1], s[:10, 0]))
    np.testing.assert_allclose(np.diff(angles), np.degrees(theta))
    assert 85.0 < angles[-1] < 90.0 - 4.5


def test_directions_leave_out_a_right_angle_reached_by_rounding():
    # pi / 2 = 3 theta up to rounding: the fourth frame would repeat the first
    theta = (np.pi / 2) / 3 * (1.0 + 1e-14)
    assert len(ts.two_scale_directions(theta)) == 6
    assert len(ts.two_scale_directions(np.pi / 2 / 3.5)) == 8


@pytest.mark.parametrize("theta", [np.pi / 2, 2.0, 0.0, -0.1])
def test_directions_need_two_frames(theta):
    with pytest.raises(ValueError, match="theta"):
        ts.two_scale_directions(theta)


def test_values_are_the_product_of_positive_parts_minus_the_negative_parts():
    a = np.array([2.0, 2.0, -1.0, -1.0, 0.0, 3.0])
    b = np.array([3.0, -0.5, 4.0, -2.0, 5.0, 0.0])
    np.testing.assert_array_equal(
        ts.two_scale_values(a, b), [6.0, -0.5, -1.0, -3.0, 0.0, 0.0]
    )


def test_values_are_nondecreasing_in_both_differences():
    rng = np.random.default_rng(0)
    a, b = 3.0 * rng.normal(size=(2, 500))
    step = rng.uniform(0.0, 1.0, size=500)
    base = ts.two_scale_values(a, b)
    assert np.all(ts.two_scale_values(a + step, b) >= base)
    assert np.all(ts.two_scale_values(a, b + step) >= base)


def test_slopes_are_the_derivatives_away_from_zero():
    rng = np.random.default_rng(1)
    a, b = 3.0 * rng.normal(size=(2, 400))
    a, b = a[np.abs(a) > 0.1], b[np.abs(a) > 0.1]
    a, b = a[np.abs(b[: len(a)]) > 0.1], b[np.abs(b[: len(a)]) > 0.1]
    da, db = ts.two_scale_slopes(a, b)
    e = 1e-6
    fd_a = (ts.two_scale_values(a + e, b) - ts.two_scale_values(a - e, b)) / (2 * e)
    fd_b = (ts.two_scale_values(a, b + e) - ts.two_scale_values(a, b - e)) / (2 * e)
    np.testing.assert_allclose(da, fd_a, atol=1e-8)
    np.testing.assert_allclose(db, fd_b, atol=1e-8)


def test_slopes_take_the_negative_branch_at_zero():
    # H+ is 1 for a strictly positive component, H- is -1 for a nonpositive one.
    da, db = ts.two_scale_slopes([0.0, 2.0, 0.0], [3.0, 0.0, 0.0])
    np.testing.assert_array_equal(da, [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(db, [0.0, 1.0, 1.0])


def test_barycentric_weights_reproduce_linear_functions():
    mesh = box_mesh(UNIT, 6)
    rng = np.random.default_rng(2)
    points = np.concatenate([rng.uniform(0.0, 1.0, (300, 2)), [[0.5, 0.5], [1.0, 0.0]]])
    vertices, weights = ts.barycentric_weights(mesh, points)
    assert np.all(weights >= 0.0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    p = np.asarray(mesh.p).T
    linear = p @ [2.0, -3.0] + 1.0
    np.testing.assert_allclose(
        np.sum(weights * linear[vertices], axis=1), points @ [2.0, -3.0] + 1.0
    )


def test_a_point_outside_by_rounding_takes_the_boundary_edge():
    mesh = box_mesh(UNIT, 4)
    vertices, weights = ts.barycentric_weights(mesh, np.array([[0.3, -1e-17]]))
    assert np.all(weights >= 0.0)
    p = np.asarray(mesh.p).T
    np.testing.assert_allclose(weights[0] @ p[vertices[0]], [0.3, 0.0], atol=1e-15)


def test_lumped_mass_adds_up_to_the_area():
    assert ts.lumped_mass(box_mesh(UNIT, 5)).sum() == pytest.approx(1.0, rel=1e-14)
    mass = ts.lumped_mass(box_mesh(UNIT, 4))
    np.testing.assert_allclose(mass[6], 1.0 / 16)  # an interior vertex: six cells


def test_operators_vanish_on_linear_functions_and_have_the_m_matrix_signs():
    mesh = box_mesh(UNIT, 8)
    p = np.asarray(mesh.p).T
    unknown = np.setdiff1d(np.arange(len(p)), mesh.boundary_nodes())
    directions = ts.two_scale_directions(np.pi / 5)
    reach = np.full(unknown.size, 0.1)
    reach = np.minimum(reach, np.min(np.minimum(p[unknown], 1 - p[unknown]), axis=1))
    d = ts.two_scale_operators(mesh, unknown, directions, reach)
    assert d.shape == (len(directions) * unknown.size, len(p))
    np.testing.assert_allclose(d @ (p @ [1.5, -2.0] + 0.7), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(d.sum(axis=1)).ravel(), 0.0, atol=1e-10)
    centre = np.tile(unknown, len(directions))
    rows = np.arange(d.shape[0])
    assert np.all(d[rows, centre] < 0.0)
    off = d.tolil()
    off[rows, centre] = 0.0
    assert off.tocsr().min() >= 0.0


def test_operators_differentiate_a_quadratic_exactly_where_the_ends_are_nodes():
    mesh = box_mesh(UNIT, 8)
    p = np.asarray(mesh.p).T
    unknown = np.array([np.flatnonzero(np.all(np.isclose(p, 0.5), axis=1))[0]])
    axes = np.array([[1.0, 0.0], [0.0, 1.0]])
    q = _quadratic([[2.0, 0.5], [0.5, 4.0]])
    d = ts.two_scale_operators(mesh, unknown, axes, np.array([0.25]))
    np.testing.assert_allclose(d @ q(p), [2.0, 4.0], rtol=1e-12)
    diagonal = np.array([[1.0, 1.0]]) / math.sqrt(2.0)
    d = ts.two_scale_operators(mesh, unknown, diagonal, np.array([0.25 * math.sqrt(2)]))
    np.testing.assert_allclose(d @ q(p), [3.5], rtol=1e-12)  # (2 + 1 + 4) / 2


# The scheme --------------------------------------------------------------------


def test_the_scheme_supports_a_2d_box_and_a_disk_with_dirichlet_data():
    scheme = TwoScale(n=8)
    assert scheme.supports(T1) and scheme.supports(T20) and scheme.supports(T8)
    for problem in (T9, T12, T6):
        assert not scheme.supports(problem)
    with pytest.raises(UnsupportedProblemError, match="T9"):
        scheme.discretize(T9)


@pytest.mark.parametrize(
    ("field", "value"), [("n", 1), ("delta", 0.0), ("delta", -1.0), ("theta", 2.0)]
)
def test_the_scheme_checks_its_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        TwoScale(**{field: value})


def test_the_defaults_are_the_rates_of_the_smooth_example():
    assert ts.default_delta(1 / 64) == pytest.approx(1 / 8)
    h = 1 / 50
    assert ts.default_theta(h) == pytest.approx(0.5 * np.pi * (math.sqrt(2) * h) ** 0.5)
    scheme = TwoScale(n=50)
    assert scheme.scales(T1) == pytest.approx((h, h**0.5, ts.default_theta(h)))
    assert TwoScale(n=50, delta=0.3, theta=0.2).scales(T1) == (h, 0.3, 0.2)
    assert TwoScale(n=10).scales(T8)[0] == pytest.approx(0.2)  # the disk's 2 R / n


@pytest.mark.parametrize(("n", "points"), [(32, 16), (64, 24), (128, 36), (256, 52)])
def test_the_default_theta_has_the_points_of_table_1(n, points):
    frames = len(ts.two_scale_directions(ts.default_theta(1 / n))) // 2
    assert 4 * (frames - 1) == points


@pytest.mark.parametrize(("n", "points"), [(32, 20), (64, 28), (128, 36), (256, 48)])
def test_the_run_script_has_the_points_of_table_1_bottom(n, points):
    run = _load("run_two_scale")
    delta, theta = run.scales("T20", "paper", n)
    assert 4 * (len(ts.two_scale_directions(theta)) // 2 - 1) == points
    assert run.PAPER["T20"][n][0] == points
    assert delta * n == pytest.approx(6.45 * (n / 128) ** 0.2)  # h^(4/5) / h
    assert run.scales("T1", "paper", n) == pytest.approx(
        (ts.default_delta(1 / n), ts.default_theta(1 / n))
    )


def test_the_run_script_has_the_sisc_rows_and_the_literal_constants():
    run = _load("run_two_scale")
    assert run.PAPER["T1"][512] == (None, 6.4e-4, None)
    assert run.PAPER["T20"][512] == (None, 3.83e-4, None)
    delta, _ = run.scales("T20", "delta=2.44h^(4/5)", 128)
    assert 6.42 < delta * 128 < 6.47  # inside the spread of Figure 2's radius
    assert run.scales("T20", "delta=2.44h", 128)[0] * 128 == pytest.approx(2.44)
    assert run.scales("T20", "delta=h^(4/5) theta=h^(2/5)", 128) == pytest.approx(
        (2**-5.6, 2**-2.8)
    )
    assert run.scales("T1", "delta=theta=h^(1/2)", 64) == pytest.approx((1 / 8, 1 / 8))


def test_the_locate_diagnostic_splits_the_error_at_delta_from_the_boundary():
    # Finding 6: the max error at the vertices, where it sits, and the max
    # errors within delta of the boundary and beyond. The third node is in the
    # layer only through its distance 1 - y to the top side.
    run = _load("run_two_scale")
    nodes = np.array([[0.5, 0.5], [0.05, 0.5], [0.9, 0.97], [0.3, 0.2]])
    found = run.locate(nodes, np.array([1.0, 3.0, 3.5, 4.0]), 0.1)
    assert found == {
        "max": 4.0,
        "x": 0.3,
        "y": 0.2,
        "distance_over_delta": pytest.approx(2.0),
        "max_layer": 3.5,
        "max_beyond": 4.0,
    }
    np.testing.assert_allclose(
        run.boundary_distance(nodes), [0.5, 0.05, 0.03, 0.2], atol=1e-15
    )


def test_the_locate_diagnostic_solves_t1_with_the_main_constants():
    """``run_locate`` at h = 2^-5: the receipt's row of T1 (two_scale.csv, the max
    error 6.995245e-03), located: it is the larger of the two sides of delta."""
    run = _load("run_two_scale")
    found = run.run_locate((32, False))
    assert found["n"] == 32
    assert found["max"] == pytest.approx(6.995245e-03, rel=1e-5)
    assert found["max"] == max(found["max_layer"], found["max_beyond"])
    assert found["distance_over_delta"] > 1.0 and found["max_beyond"] == found["max"]


def test_the_locate_diagnostic_takes_the_size_of_the_error(monkeypatch):
    """T1's two-scale solution lies on or above the exact one, so a real solve does
    not tell the error from its size; a stand-in below it, most at the centre,
    does."""
    run = _load("run_two_scale")
    nodes = np.array([[0.5, 0.5], [0.1, 0.5], [0.0, 0.0]])
    assert T1.exact is not None
    below = T1.exact(nodes) - np.array([0.3, 0.1, 0.0])

    class Below:
        def __init__(self, **scales):
            pass

        def solve(self, problem, callbacks=()):
            info = {"iterations": 1, "converged": True}
            return SimpleNamespace(nodes=nodes, values=below, info=info)

    monkeypatch.setattr(run, "FETwoScale", Below)
    found = run.run_locate((32, False))
    assert (found["max"], found["x"], found["y"]) == (pytest.approx(0.3), 0.5, 0.5)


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


def test_locate_maps_t1_at_h_2_to_the_minus_8_and_9_and_writes_no_csv(
    monkeypatch, tmp_path
):
    """``--locate`` runs Finding 6's two solves, h = 2^-8 and 2^-9, in a pool of
    two, and returns before the receipt's solves and its CSV."""
    run = _load("run_two_scale")
    calls = []
    monkeypatch.setattr(run, "Pool", _recording_pool(calls))
    out = tmp_path / "two_scale.csv"
    argv = ["run_two_scale.py", "--locate", "--no-mlflow", "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    run.main()
    assert calls == [
        ("Pool", 2),
        ("map", run.run_locate, [(256, False), (512, False)], 1),
    ]
    assert not out.exists()


def test_the_reach_is_delta_or_the_distance_to_the_boundary_for_every_direction():
    grid = TwoScale(n=16, delta=0.2).discretize(T1)
    x = grid.nodes[grid.interior]
    distance = np.min(np.minimum(x, 1.0 - x), axis=1)
    np.testing.assert_allclose(grid.reach, np.minimum(0.2, distance), rtol=1e-12)
    assert np.any(grid.reach < 0.2) and np.any(grid.reach == 0.2)


def test_the_reach_on_a_disk_stops_at_the_inscribed_polygon():
    grid = TwoScale(n=12, delta=0.4).discretize(T8)
    mesh = domain_mesh(T8.domain, 12)
    edges = np.asarray(mesh.facets)[:, mesh.boundary_facets()].T
    a, b = grid.nodes[edges[:, 0]], grid.nodes[edges[:, 1]]
    x = grid.nodes[grid.interior][:, None, :]
    s = np.clip(np.sum((x - a) * (b - a), -1) / np.sum((b - a) ** 2, -1), 0.0, 1.0)
    distance = np.min(np.linalg.norm(a + s[..., None] * (b - a) - x, axis=-1), axis=1)
    np.testing.assert_allclose(grid.reach, np.minimum(0.4, distance), rtol=1e-12)
    assert np.any(grid.reach < 0.4)


def test_the_operator_is_exact_on_a_quadratic_whose_axis_frame_ends_on_nodes():
    # delta = 2 h, and the reach near the boundary is a multiple of h: the axis
    # frame's ends are nodes, where P1 is exact; the diagonal frame's product
    # (v' H v)(w' H w) = 4 exceeds det H = 3, so the minimum is the axis frame.
    scheme = TwoScale(n=8, delta=0.25, theta=np.pi / 4)
    grid = scheme.discretize(QUADRATIC)
    v = _unknowns(grid, _quadratic(HESSIAN))
    np.testing.assert_allclose(scheme.operator(grid, v), 3.0, rtol=1e-12)
    np.testing.assert_allclose(scheme.residual(grid, v), 0.0, atol=1e-11)
    a = scheme.second_differences(grid, v)
    np.testing.assert_allclose(a[[0, 2]], [[1.0] * a.shape[1], [3.0] * a.shape[1]])
    assert np.all(a[[1, 3]] > 2.0 - 1e-12)  # I_h q >= q at the diagonal ends


def test_the_solution_of_that_quadratic_is_its_interpolant():
    result = FETwoScale(n=8, delta=0.25, theta=np.pi / 4).solve(QUADRATIC)
    nodes, values = present(result.nodes), present(result.values)
    np.testing.assert_allclose(values, _quadratic(HESSIAN)(nodes), atol=1e-12)
    assert result.info["converged"]
    assert evaluate(result)["max"] < 1e-12
    hess = present(result.node_hessian)[present(result.interior)]
    assert np.all(np.isnan(present(result.node_hessian)[~present(result.interior)]))
    # The least-squares fit to the four directions 0, pi/4, pi/2, 3 pi/4 sets
    # hxx - hyy to the axis frame's 1 - 3, exact here, and hxy to half the
    # difference of the diagonal ones; the diagonal ends are not nodes, and P1
    # overestimates a convex function between nodes, so hxx and hyy are too big.
    np.testing.assert_allclose(hess[:, 0, 0] - hess[:, 1, 1], -2.0, atol=1e-12)
    np.testing.assert_array_equal(hess[:, 0, 1], hess[:, 1, 0])
    assert np.all(hess[:, 0, 0] >= 1.0 - 1e-12)
    a = TwoScale(n=8, delta=0.25, theta=np.pi / 4).second_differences(
        TwoScale(n=8, delta=0.25, theta=np.pi / 4).discretize(QUADRATIC),
        values[present(result.interior)],
    )
    np.testing.assert_allclose(hess[:, 0, 1], (a[1] - a[3]) / 2, atol=1e-12)


def test_the_jacobian_matches_finite_differences_of_the_residual():
    scheme = TwoScale(n=10, delta=0.2, theta=np.pi / 6)
    grid = scheme.discretize(T1)
    rng = np.random.default_rng(3)
    v = _unknowns(grid, T1.exact) + 0.01 * rng.normal(size=grid.f.size)
    jacobian = scheme.jacobian(grid, v).toarray()
    e = 1e-7
    for k in rng.choice(grid.f.size, size=12, replace=False):
        step = np.zeros_like(v)
        step[k] = e
        fd = (scheme.residual(grid, v + step) - scheme.residual(grid, v - step)) / (
            2 * e
        )
        np.testing.assert_allclose(jacobian[:, k], fd, atol=1e-4 * np.abs(fd).max())


def test_the_jacobian_is_an_m_matrix_with_a_nonpositive_second_difference():
    scheme = TwoScale(n=10, delta=0.2, theta=np.pi / 6)
    grid = scheme.discretize(T1)
    rng = np.random.default_rng(4)
    v = _unknowns(grid, T1.exact) + 0.2 * rng.normal(size=grid.f.size)
    a, b = ts._frames(scheme.second_differences(grid, v))
    assert np.any(a < 0) and np.any(b < 0)
    jacobian = scheme.jacobian(grid, v).toarray()
    diagonal = np.diag(jacobian)
    assert np.all(diagonal < 0.0)
    assert np.all(jacobian - np.diag(diagonal) >= 0.0)


def test_solve_laplace_is_the_p1_galerkin_solve_with_the_lumped_load():
    # On the box mesh P1 with the lumped mass is the 5-point Laplacian, exact on
    # a quadratic: laplace q = 1 + 3 = 4.
    scheme = TwoScale(n=8)
    grid = scheme.discretize(QUADRATIC)
    v = scheme.solve_laplace(grid, np.full(grid.f.size, 4.0))
    np.testing.assert_allclose(v, _unknowns(grid, _quadratic(HESSIAN)), atol=1e-12)


def test_newton_starts_from_laplace_u_equal_to_two_sqrt_f():
    scheme = TwoScale(n=8)
    grid = scheme.discretize(QUADRATIC)
    start = Newton(scheme=scheme).initial_guess(QUADRATIC, grid)
    # 2 sqrt(3) is not 4, so the start is not the quadratic
    np.testing.assert_allclose(start, scheme.solve_laplace(grid, 2.0 * np.sqrt(grid.f)))
    np.testing.assert_allclose(start, _convex_start(scheme, QUADRATIC, grid))


def test_a_negative_f_is_an_error_naming_the_problem():
    bad = Problem("bad", UNIT, _constant(-1.0), Dirichlet(_constant(0.0)))
    with pytest.raises(ValueError, match="bad"):
        TwoScale(n=4).discretize(bad)


def test_the_solution_reports_the_scales_and_the_points():
    result = FETwoScale(n=16).solve(T1)
    info = result.info
    h = 1 / 16
    assert info["h"] == (h, h)
    assert info["delta"] == pytest.approx(h**0.5)
    assert info["theta"] == pytest.approx(ts.default_theta(h))
    frames = math.ceil(np.pi / 2 / ts.default_theta(h))
    assert info["frames"] == frames and info["points"] == 4 * frames
    assert info["min_reach"] == pytest.approx(1.0)
    assert info["residual_max"] < 1e-9
    assert present(result.nodes).shape == ((17) ** 2, 2)
    assert info["unknowns"] == 15**2


# Newton ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CountingTwoScale(TwoScale):
    """TwoScale that counts its linear solves; ``lu`` solves them by LU instead."""

    lu: bool = False
    calls: list = dataclasses.field(default_factory=list, compare=False)

    def solve_linear(self, grid, matrix, rhs):
        self.calls.append(matrix.shape)
        if self.lu:
            return spsolve(sp.csc_matrix(matrix), rhs)
        return super().solve_linear(grid, matrix, rhs)


def test_newton_solves_with_the_schemes_linear_solve_and_lu_agrees():
    krylov = _CountingTwoScale(n=16)
    lu = _CountingTwoScale(n=16, lu=True)
    first = Newton(scheme=krylov).solve(T20)
    second = Newton(scheme=lu).solve(T20)
    assert len(krylov.calls) == first.info["iterations"] > 0
    assert len(lu.calls) == second.info["iterations"]
    np.testing.assert_allclose(present(first.values), present(second.values), atol=1e-9)


def test_solve_linear_is_the_m_matrix_krylov_solve_with_a_budget(monkeypatch):
    seen = {}

    def fake(matrix, rhs, budget=None):
        seen["budget"] = budget
        return rhs

    monkeypatch.setattr(ts, "solve_m_matrix", fake)
    scheme = TwoScale(n=4)
    grid = scheme.discretize(T1)
    assert scheme.solve_linear(grid, sp.eye(3), np.ones(3)).tolist() == [1, 1, 1]
    assert seen["budget"] == ts.KRYLOV_BUDGET


def test_two_starts_reach_the_same_root():
    # The discrete solution is unique (Lemma 3.1), whatever the start.
    solver = FETwoScale(n=16)
    grid = solver.setup(T20)
    poisson = solver.run(T20, grid, ())
    other = solver.run_from(T20, grid, (), _unknowns(grid, present(T20.exact)) + 0.05)
    assert poisson.converged and other.converged
    # Both stop once max |residual| <= 1e-10 max(1, max f), which the inverse
    # Jacobian amplifies by up to about (rho delta)^-2 times the domain's size.
    assert np.max(np.abs(poisson.state - other.state)) < 1e-6
    assert (
        np.max(np.abs(_unknowns(grid, present(T20.exact)) + 0.05 - poisson.state))
        > 0.04
    )


# The preset --------------------------------------------------------------------


def test_the_preset_is_newton_on_the_scheme():
    preset = FETwoScale(n=12, delta=0.3, theta=0.4, tol=1e-9)
    assert preset.scheme == TwoScale(n=12, delta=0.3, theta=0.4)
    assert preset.max_iter == 200 and preset.start is None
    assert preset.hparams["init_args"] == {
        "n": 12,
        "delta": 0.3,
        "theta": 0.4,
        "max_iter": 200,
        "tol": 1e-9,
    }
    assert SOLVERS["FETwoScale"] is FETwoScale
    a = preset.solve(T1)
    b = Newton(scheme=TwoScale(n=12, delta=0.3, theta=0.4), max_iter=200, tol=1e-9)
    np.testing.assert_array_equal(present(a.values), present(b.solve(T1).values))


def test_the_preset_and_its_parts_come_back_from_their_configs():
    pytest.importorskip("jsonargparse")  # the cli extra, absent in the fem-only job
    preset = FETwoScale(n=12, delta=0.3, theta=0.4, tol=1e-9)
    assert from_config(preset.hparams) == preset
    parts = Newton(scheme=TwoScale(n=12, theta=0.4), max_iter=7)
    assert from_config(parts.hparams) == parts


def test_the_preset_refuses_a_start():
    with pytest.raises(TypeError):
        FETwoScale(start=FETwoScale())  # ty: ignore[unknown-argument]


@pytest.mark.parametrize("problem", [T1, T20, T2, T8])
def test_the_preset_converges_and_the_error_falls_with_h(problem):
    coarse = evaluate(FETwoScale(n=16).solve(problem))
    fine_result = FETwoScale(n=32).solve(problem)
    fine = evaluate(fine_result)
    assert fine_result.info["converged"]
    assert fine["max"] < 0.8 * coarse["max"]
    assert fine["max"] < 0.02
