"""The MA-LBR scheme of Benamou-Collino-Mirebeau 2016, its pure kernels and its preset."""

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from narrow import dirichlet_of, present

from maesolvers import (
    FDMALBR,
    MALBR,
    SOLVERS,
    T1,
    T2,
    T8,
    T9,
    T20,
    T23,
    T24,
    Box,
    BoxGrid,
    ConvexExtension,
    Dirichlet,
    FDMonotone,
    Monotone17,
    Newton,
    PositiveNewton,
    Problem,
    Scheme,
    Standard9,
    UnsupportedProblemError,
    from_config,
)
from maesolvers.classical import malbr
from maesolvers.classical.malbr import (
    convex_extension,
    stern_brocot_stencil,
    superbase_derivatives,
    superbase_operator,
    superbase_value,
    superbase_weights,
)
from maesolvers.classical.oliker_prussner import convex_envelope, lower_hull
from maesolvers.metrics import evaluate

# The function h of eq. (1.8)


def test_h_takes_its_two_forms():
    # (1, 1, 2): 2 >= 1 + 1, so h = 1 * 1; the other form agrees on the edge.
    assert superbase_value(1.0, 1.0, 2.0) == pytest.approx(1.0)
    assert superbase_value(3.0, 1.0, 1.0) == pytest.approx(1.0)
    # Inside the triangle inequalities: (ab + bc + ca)/2 - (a^2 + b^2 + c^2)/4.
    assert superbase_value(2.0, 2.0, 2.0) == pytest.approx(6.0 - 3.0)
    assert superbase_value(2.0, 3.0, 4.0) == pytest.approx(13.0 - 29.0 / 4.0)


def test_h_is_symmetric_nondecreasing_and_vanishes_with_an_argument():
    rng = np.random.default_rng(0)
    a, b, c = rng.uniform(0.0, 3.0, size=(3, 1000))
    h = superbase_value(a, b, c)
    for p in itertools.permutations((a, b, c)):
        assert np.allclose(superbase_value(*p), h)
    for k in range(3):
        bumped = [a, b, c]
        bumped[k] = bumped[k] + 0.01
        assert np.all(superbase_value(*bumped) >= h - 1e-15)
    assert np.all(superbase_value(np.zeros_like(a), b, c) <= 1e-15)
    # Lemma 3.6: h <= min(ab, bc, ca).
    assert np.all(h <= np.minimum(np.minimum(a * b, b * c), c * a) + 1e-12)


def _selling(matrix):
    """An M-obtuse superbase of Z^2 by Selling's algorithm (the paper's Algorithm 1)."""
    e = [np.array([-1, -1]), np.array([1, 0]), np.array([0, 1])]
    while True:
        pairs = itertools.combinations(range(3), 2)
        acute = [(i, j) for i, j in pairs if e[i] @ matrix @ e[j] > 0]
        if not acute:
            return e
        i, j = acute[0]
        e = [e[i] - e[j], e[j], -e[i]]


def test_h_is_det_m_exactly_on_an_obtuse_superbase():
    """Proposition 2.2: h of <e_i, M e_i> is det M on an M-obtuse superbase, above it elsewhere."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=(2, 2))
        matrix = q @ q.T + 0.05 * np.eye(2)
        e = _selling(matrix)
        assert np.all(e[0] + e[1] + e[2] == 0)
        assert abs(e[1][0] * e[2][1] - e[1][1] * e[2][0]) == 1
        assert max(e[i] @ matrix @ e[j] for i, j in [(0, 1), (0, 2), (1, 2)]) <= 1e-12
        delta = [v @ matrix @ v for v in e]
        assert superbase_value(*delta) == pytest.approx(np.linalg.det(matrix))
    matrix = np.array([[1.0, 0.9], [0.9, 1.0]])  # (1, 0), (0, 1) is not obtuse
    delta = [v @ matrix @ v for v in ([1, 0], [0, 1], [-1, -1])]
    assert superbase_value(*delta) > np.linalg.det(matrix) + 0.1


def test_derivatives_of_h_match_differences():
    rng = np.random.default_rng(2)
    a, b, c = rng.uniform(0.1, 3.0, size=(3, 500))
    t = 1e-6
    for k, d in enumerate(superbase_derivatives(a, b, c)):
        up, down = [a, b, c], [a, b, c]
        up[k], down[k] = up[k] + t, down[k] - t
        fd = (superbase_value(*up) - superbase_value(*down)) / (2 * t)
        assert np.allclose(d, fd, atol=1e-6)
        assert np.all(d >= 0.0)


def test_the_operator_continues_below_zero_with_slope_kappa():
    a, b, c = np.array([-0.5, 1.0]), np.array([1.0, 1.0]), np.array([2.0, 2.0])
    kappa = np.array([3.0, 3.0])
    value = superbase_operator(a, b, c, kappa)
    assert value[0] == pytest.approx(-1.5)  # h vanishes with a = 0, then kappa a
    assert value[1] == pytest.approx(1.0)
    weights = superbase_weights(a, b, c, kappa, floor=1e-9)
    assert weights[0, 0] == 3.0
    assert np.all(weights >= 1e-9)


# The Stern-Brocot stencils


def test_width_one_is_the_eight_point_stencil():
    stencil = stern_brocot_stencil(1)
    assert stencil.tolist() == [[[1, 1], [1, 0], [0, 1]], [[-1, 1], [0, 1], [-1, 0]]]


def test_width_four_is_the_48_point_stencil_with_its_decompositions():
    stencil = stern_brocot_stencil(4)
    e, f, g = stencil[:, 0], stencil[:, 1], stencil[:, 2]
    assert len(stencil) == 22
    assert np.all(e == f + g)
    assert np.all(f[:, 0] * g[:, 1] - f[:, 1] * g[:, 0] == 1)  # direct basis
    assert np.all(np.sum(f * g, axis=1) >= 0)  # acute
    expected = {
        (a, b)
        for a in range(-4, 5)
        for b in range(1, 5)
        if a != 0 and np.gcd(a, b) == 1
    }
    assert {tuple(v) for v in e.tolist()} == expected
    assert 2 * (len(stencil) + 2) == 48  # with the two axes, up to sign
    seen = {(1, 0), (0, 1), (-1, 0)}
    for row in stencil.tolist():  # parents before children
        assert tuple(row[1]) in seen and tuple(row[2]) in seen
        seen.add(tuple(row[0]))


def test_stencil_width_must_be_positive():
    with pytest.raises(ValueError):
        stern_brocot_stencil(0)


# The scheme


def _interior_values(scheme, problem):
    grid = scheme.discretize(problem)
    return grid, problem.exact(grid.nodes[grid.interior])


def test_the_scheme_is_exact_on_the_anisotropic_quadratic():
    """T23 needs the superbase (2, 3), (-1, -1), (-1, -2), which only the refinement
    reaches away from the boundary layer (Section 4, the quadratic test)."""
    scheme = MALBR(n=24)
    grid, v = _interior_values(scheme, T23)
    assert np.max(np.abs(scheme.residual(grid, v))) < 1e-9
    assert scheme.solution(grid, v).info["superbase_width"] >= 3
    monotone = Monotone17(n=24)
    m_grid, m_v = _interior_values(monotone, T23)
    assert np.max(np.abs(monotone.residual(m_grid, m_v))) > 0.1  # WS is not


def test_without_room_for_the_obtuse_superbase_the_quadratic_is_not_exact():
    # On 4 cells no node has room for (2, 3) inside the square, and the
    # 8-point stencil has no obtuse superbase of T23's M (condition number 100).
    scheme = MALBR(n=4, boundary_layer=0, boundary_width=1)
    grid, v = _interior_values(scheme, T23)
    assert np.max(np.abs(scheme.residual(grid, v))) > 0.1


def _reach(node, step, n):
    """The fraction t in (0, 1] of the step that stays in [0, n]^2."""
    t = 1.0
    for x, s in zip(node, step, strict=True):
        if s > 0:
            t = min(t, (n - x) / s)
        elif s < 0:
            t = min(t, x / -s)
    return t


def _delta(problem, n, node, e):
    """Delta_e u(x) / h^2 of eq. (1.3), written from the paper, at the exact solution."""
    h = 1.0 / n
    lo = np.asarray(problem.domain.bbox.lo)
    point = lambda p: lo + h * np.asarray(p, dtype=float)  # noqa: E731
    u0 = problem.exact(point(node))
    tp, tm = _reach(node, e, n), _reach(node, -np.asarray(e), n)
    g = problem.boundary.g
    up = (problem.exact if tp == 1.0 else g)(point(np.add(node, tp * np.asarray(e))))
    um = (problem.exact if tm == 1.0 else g)(
        point(np.subtract(node, tm * np.asarray(e)))
    )
    return 2.0 / (tp + tm) * ((up - u0) / tp + (um - u0) / tm) / h**2


def _tree(limit):
    """Every e = f (+) g of the upper half-plane with max |e_i| <= limit."""
    rows, front = [], [((1, 1), (1, 0), (0, 1)), ((-1, 1), (0, 1), (-1, 0))]
    while front:
        rows.extend(front)
        nxt = []
        for e, f, g in front:
            for child in ((np.add(f, e), f, e), (np.add(e, g), e, g)):
                if max(abs(child[0][0]), abs(child[0][1])) <= limit:
                    nxt.append(tuple(tuple(int(c) for c in v) for v in child))
        front = nxt
    return rows


def _extensive(problem, n, layer, width):
    """The MA-LBR operator over the stencils V(x) united with V_Omega(x), by brute force."""
    kappa = MALBR(n=n).discretize(problem).kappa
    tree = _tree(n)
    out = []
    for k, node in enumerate(itertools.product(range(1, n), repeat=2)):
        depth = min(node[0], node[1], n - node[0], n - node[1])
        values = []
        for e, f, g in tree:
            stencil = max(abs(e[0]), abs(e[1])) <= (width if depth <= layer else 1)
            inside = all(
                1 <= node[0] + s * w[0] <= n - 1 and 1 <= node[1] + s * w[1] <= n - 1
                for w in (e, f, g)
                for s in (1, -1)
            )
            if stencil or inside:
                d = [_delta(problem, n, node, w) for w in (e, f, g)]
                values.append(superbase_operator(*d, kappa[k]))
        out.append(min(values))
    return np.array(out)


@pytest.mark.parametrize("problem", [T1, T24, T23], ids=lambda p: p.name)
def test_adaptive_refinement_equals_the_extensive_operator(problem):
    """Theorem 1.21: where the operator is positive, Algorithm 2 finds the minimum
    over every superbase whose arms stay in the domain."""
    n = 13
    scheme = MALBR(n=n)
    grid, v = _interior_values(scheme, problem)
    adaptive = scheme.operator(grid, v)
    assert np.all(adaptive > 0)
    assert np.allclose(adaptive, _extensive(problem, n, 4, 4), rtol=1e-10, atol=1e-10)


def test_the_operator_is_monotone():
    """Raising u at one node lowers the operator there and raises it elsewhere."""
    scheme = MALBR(n=16)
    grid, v = _interior_values(scheme, T24)
    base = scheme.operator(grid, v)
    for k in (0, 17, 100, 120, 224):
        bumped = v.copy()
        bumped[k] += 1e-6
        change = scheme.operator(grid, bumped) - base
        assert change[k] < 0
        assert np.all(np.delete(change, k) >= -1e-9)


def test_the_jacobian_matches_differences_off_the_convex_set():
    """At Newton's Poisson start on T24 about four fifths of the nodes see a negative
    second difference and a tenth a refined superbase; where neither the minimising
    superbase nor the sign of a difference changes within the step, the Jacobian
    is the derivative."""
    scheme = MALBR(n=20)
    grid = scheme.discretize(T24)
    v = scheme.solve_laplace(grid, 2.0 * np.sqrt(grid.f))
    best = malbr._minimise(grid, v)
    assert np.mean(best.differences.min(axis=0) < 0) > 0.7
    assert np.mean(best.fixed < 0) > 0.1
    direction = np.random.default_rng(3).normal(size=v.size)
    t = 1e-8
    plus, minus = (
        malbr._minimise(grid, v + t * direction),
        malbr._minimise(grid, v - t * direction),
    )
    smooth = np.all(plus.vectors == minus.vectors, axis=(1, 2))
    smooth &= np.all(np.sign(plus.differences) == np.sign(minus.differences), axis=0)
    assert smooth.mean() > 0.8
    fd = (plus.value - minus.value) / (2 * t)
    jv = scheme.jacobian(grid, v) @ direction
    scale = np.abs(fd) + np.abs(jv) + 1.0
    assert np.all(np.abs(fd - jv)[smooth] <= 1e-4 * scale[smooth])


def test_the_jacobian_matches_finite_differences():
    scheme = MALBR(n=16)
    grid, v = _interior_values(scheme, T24)
    v = v + 1e-6 * np.sin(
        np.arange(v.size)
    )  # breaks the ties of the radial u, still convex
    direction = np.cos(0.37 * np.arange(v.size))
    t = 1e-9
    fd = (
        scheme.residual(grid, v + t * direction)
        - scheme.residual(grid, v - t * direction)
    ) / (2 * t)
    jv = scheme.jacobian(grid, v) @ direction
    assert np.allclose(jv, fd, rtol=1e-4, atol=1e-4 * np.max(np.abs(fd)))


def test_minus_the_jacobian_is_an_m_matrix_pattern():
    scheme = MALBR(n=12)
    grid, v = _interior_values(scheme, T24)
    jac = scheme.jacobian(grid, v).toarray()
    off = jac - np.diag(np.diag(jac))
    assert np.all(np.diag(jac) < 0) and np.all(off >= 0)
    assert np.all(jac.sum(axis=1) <= 1e-9 * np.abs(np.diag(jac)))


def _tilted(x):
    """``u = x^2 + x y / 2 + 3 y^2 / 2 - y``: Laplacian 5, det D^2 u = 23/4."""
    x = np.asarray(x, dtype=float)
    return (
        x[..., 0] ** 2 + 0.5 * x[..., 0] * x[..., 1] + 1.5 * x[..., 1] ** 2 - x[..., 1]
    )


TILTED = Problem(
    "TILTED",
    Box((-1.0, 0.5), (0.5, 2.0)),
    lambda x: np.full(np.shape(x)[:-1], 2.0 * 3.0 - 0.25),
    Dirichlet(_tilted),
    exact=_tilted,
)


@pytest.mark.parametrize("n", [2, 7])
def test_solve_laplace_keeps_the_dirichlet_data(n):
    """The 5-point Laplacian is exact on a quadratic, so the solve returns it."""
    scheme = MALBR(n=n)
    grid = scheme.discretize(TILTED)
    v = scheme.solve_laplace(grid, np.full((n - 1) ** 2, 5.0))
    np.testing.assert_allclose(v, _tilted(grid.nodes[grid.interior]), atol=1e-12)


def test_newton_from_its_poisson_start_reaches_the_monotone_start_root():
    """``Newton``'s own start, ``solve_laplace`` of ``2 sqrt(f)``, converges on T1."""
    result = Newton(scheme=MALBR(n=12)).solve(T1)
    assert result.info["converged"]
    assert "start_iterations" not in result.info
    monotone = FDMALBR(n=12).solve(T1)
    np.testing.assert_allclose(
        present(result.values), present(monotone.values), atol=1e-9
    )


def test_negative_second_differences_make_the_residual_negative():
    """A strictly concave grid function has a negative value on every superbase."""

    def concave(x):
        return -np.sum(np.asarray(x) ** 2, axis=-1)

    problem = Problem(
        "CONCAVE",
        Box((0.0, 0.0), (1.0, 1.0)),
        lambda x: np.ones(np.shape(x)[:-1]),
        Dirichlet(concave),
        exact=concave,
    )
    scheme = MALBR(n=10)
    grid, v = _interior_values(scheme, problem)
    assert np.all(scheme.residual(grid, v) < -1.0)
    weights_below = scheme.jacobian(grid, v).diagonal()
    assert np.all(weights_below < 0)


# The preset


def test_fdmalbr_recovers_the_quadratic_to_the_rounding_level():
    result = FDMALBR(n=24).solve(T23)
    assert result.info["converged"]
    assert evaluate(result)["max"] < 1e-11


def test_fdmalbr_converges_at_second_order_on_a_smooth_problem():
    errors = [evaluate(FDMALBR(n=n).solve(T1))["max"] for n in (16, 32)]
    assert np.log2(errors[0] / errors[1]) > 1.6


def test_fdmalbr_solves_the_singular_problem():
    result = FDMALBR(n=16).solve(T2)
    metrics = evaluate(result)
    assert result.info["converged"] and metrics["max"] < 5e-3


def test_fdmalbr_is_newton_on_malbr_from_the_monotone_root():
    preset = FDMALBR(n=12, boundary_layer=2, boundary_width=3, tol=1e-11)
    composed = Newton(
        scheme=MALBR(n=12, boundary_layer=2, boundary_width=3),
        start=FDMonotone(n=12, tol=1e-11),
        tol=1e-11,
        max_iter=200,
    )
    assert preset.scheme == composed.scheme and preset.start == composed.start
    a, b = preset.solve(T1), composed.solve(T1)
    np.testing.assert_array_equal(a.values, b.values)
    assert a.info["start_converged"] and a.info["converged"]
    assert "start" not in preset.hparams["init_args"]
    assert SOLVERS["FDMALBR"] is FDMALBR


def test_fdmalbr_builds_from_a_configuration():
    pytest.importorskip("jsonargparse")
    config = {"class_path": "FDMALBR", "init_args": {"n": 12}}
    assert from_config(config) == FDMALBR(n=12)


RECTANGLE = Problem("RECT", Box((0.0, 0.0), (1.0, 2.0)), T1.f, T1.boundary)


@pytest.mark.parametrize("problem", [T8, T9, RECTANGLE], ids=lambda p: p.name)
def test_the_scheme_needs_a_2d_square_with_dirichlet_data(problem):
    assert not FDMALBR().supports(problem)
    with pytest.raises(UnsupportedProblemError):
        FDMALBR(n=8).solve(problem)
    with pytest.raises(UnsupportedProblemError):
        MALBR(n=8).discretize(problem)


def test_a_negative_f_is_refused():
    problem = Problem(
        "NEG",
        Box((0.0, 0.0), (1.0, 1.0)),
        lambda x: -np.ones(x.shape[:-1]),
        T1.boundary,
    )
    with pytest.raises(ValueError, match="f >= 0"):
        MALBR(n=8).discretize(problem)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 1},
        {"boundary_layer": -1},
        {"boundary_width": 0},
        {"jacobian_floor": 0.0},
        {"spline_degree": 6},
    ],
)
def test_parameters_are_checked(kwargs):
    with pytest.raises(ValueError):
        MALBR(**kwargs)
    with pytest.raises(ValueError):
        FDMALBR(**kwargs)


# The paper's solver: the start of Remark 4.1 and the damping of footnote 2


def _node_values(grid, values, g):
    """The start at the interior nodes and the Dirichlet data at the boundary nodes."""
    full = np.empty(len(grid.nodes))
    full[grid.interior] = values
    full[~grid.interior] = g(grid.nodes[~grid.interior])
    return full


START_PROBLEMS = [T23, T24, T2, T20]


@pytest.mark.parametrize("problem", START_PROBLEMS, ids=lambda p: p.name)
def test_the_convex_start_is_convex_and_equals_g_on_the_boundary(problem):
    """Remark 4.1: V = Sigma + eps |x|^2, Sigma the maximal convex extension of
    g - eps |x|^2, which g - eps |x|^2 is on the boundary when it is convex on
    every side."""
    n = 12
    grid = BoxGrid(problem.domain.bbox, n)
    g = dirichlet_of(problem).g
    values, epsilon = convex_extension(grid, g)
    assert epsilon > 0
    full = _node_values(grid, values, g)
    centre = np.mean([problem.domain.bbox.lo, problem.domain.bbox.hi], axis=0)
    lowered = full - epsilon * np.sum((grid.nodes - centre) ** 2, axis=1)
    boundary = ~grid.interior
    # every boundary node is a corner of the lower hull, so the convex function
    # takes the data there, and no interior node lies above it
    corners = set(lower_hull(grid.nodes, lowered, boundary).triangles.ravel())
    assert set(np.flatnonzero(boundary).tolist()) <= corners
    np.testing.assert_allclose(
        convex_envelope(grid.nodes, lowered, boundary), lowered, rtol=0, atol=1e-10
    )
    # strictly convex: along e every centred second difference is at least 2 eps |e|^2
    u, h2 = full.reshape(n + 1, n + 1), grid.h[0] ** 2
    for a, b in [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (2, 1), (2, -1), (3, -1)]:
        i = np.arange(abs(a), n + 1 - abs(a))
        j = np.arange(abs(b), n + 1 - abs(b))
        mid = u[np.ix_(i, j)]
        ahead, behind = u[np.ix_(i + a, j + b)], u[np.ix_(i - a, j - b)]
        second = (ahead - 2.0 * mid + behind) / h2
        assert np.all(second >= 2.0 * epsilon * (a * a + b * b) * (1.0 - 1e-9))


@pytest.mark.parametrize("problem", START_PROBLEMS, ids=lambda p: p.name)
def test_at_the_convex_start_every_second_difference_of_malbr_is_positive(problem):
    """The data are sampled at h/12, every end of an arm of the 48-point stencil
    that leaves the square: where the scheme reads g (eq. (1.3)), the start's
    second differences are still those of the convex V, at least 2 eps |e|^2, and
    the operator is positive at every node."""
    scheme = MALBR(n=12)
    grid = scheme.discretize(problem)
    values, epsilon = convex_extension(grid.box_grid, dirichlet_of(problem).g)
    second = (grid.operators @ values).reshape(grid.data.shape) + grid.data
    lengths = np.sum(grid.directions**2, axis=1)[:, None]
    assert np.all(second >= 2.0 * epsilon * lengths * (1.0 - 1e-9))
    assert np.all(scheme.operator(grid, values) > 0)


def _bowl(x):
    """``3 |x - (0.2, 0.7)|^2 + x_1 - 2 x_2``, whose sides have second derivative 6."""
    x = np.asarray(x, dtype=float)
    return 3.0 * np.sum((x - (0.2, 0.7)) ** 2, axis=-1) + x[..., 0] - 2.0 * x[..., 1]


def test_the_convex_start_of_a_paraboloid_with_the_largest_epsilon_is_the_paraboloid():
    """With the largest eps, 3, g - eps |x|^2 is affine on the boundary, its maximal
    convex extension affine, and V the paraboloid; with half of it V lies above."""
    grid = BoxGrid(Box((-1.0, 0.0), (1.0, 2.0)), 10)
    inner = _bowl(grid.nodes[grid.interior])
    values, epsilon = convex_extension(grid, _bowl, epsilon_fraction=1.0)
    assert epsilon == pytest.approx(3.0, rel=1e-9)
    np.testing.assert_allclose(values, inner, rtol=0, atol=1e-10)
    half, epsilon = convex_extension(grid, _bowl)
    assert epsilon == pytest.approx(1.5, rel=1e-9)
    assert np.all(half >= inner - 1e-10) and np.max(half - inner) > 0.1


def test_the_convex_start_needs_data_strictly_convex_on_every_side():
    grid = BoxGrid(Box((0.0, 0.0), (1.0, 1.0)), 8)
    with pytest.raises(ValueError, match="strictly convex along every side"):
        convex_extension(grid, lambda x: x[..., 0] ** 2)  # constant on two sides


@pytest.mark.parametrize(
    "scheme", [MALBR(n=12), Monotone17(n=12)], ids=["MALBR", "Monotone17"]
)
def test_the_convex_extension_is_a_start_of_no_step(scheme):
    result = ConvexExtension(scheme=scheme).solve(T24)
    values, epsilon = convex_extension(
        BoxGrid(T24.domain.bbox, 12), dirichlet_of(T24).g
    )
    assert result.info["iterations"] == 0 and result.info["converged"]
    assert result.info["epsilon"] == epsilon
    np.testing.assert_array_equal(present(result.values)[result.interior], values)


def test_newton_from_the_convex_extension_reaches_the_root_of_fdmalbr():
    n = 16
    start = ConvexExtension(scheme=MALBR(n=n))
    result = Newton(scheme=MALBR(n=n), start=start, max_iter=200).solve(T24)
    assert result.info["converged"]
    assert result.info["start_iterations"] == 0 and result.info["start_converged"]
    reference = FDMALBR(n=n).solve(T24)
    np.testing.assert_allclose(
        present(result.values), present(reference.values), rtol=0, atol=1e-9
    )


def test_the_convex_extension_needs_a_scheme_on_a_box_grid():
    with pytest.raises(TypeError, match="box_grid"):
        ConvexExtension(scheme=Standard9(n=8)).solve(T1)
    assert not ConvexExtension(scheme=Standard9(n=8)).supports(T8)  # a disk


@pytest.mark.parametrize(
    "kwargs",
    [{"epsilon_fraction": 0.0}, {"epsilon_fraction": 1.5}, {"subdivisions": 0}],
)
def test_the_convex_extension_parameters_are_checked(kwargs):
    with pytest.raises(ValueError):
        ConvexExtension(scheme=MALBR(n=4), **kwargs)
    with pytest.raises(ValueError):
        convex_extension(BoxGrid(T24.domain.bbox, 4), dirichlet_of(T24).g, **kwargs)


@dataclass(frozen=True, kw_only=True)
class _Line(Scheme):
    """One unknown ``v``, the operator ``D(v) = v`` and the Jacobian ``slope``."""

    f: float = 1.0
    slope: float = 1.0

    def supports(self, problem: Problem) -> bool:
        return True

    def discretize(self, problem: Problem) -> None:
        return None

    def rhs(self, grid: Any) -> np.ndarray:
        return np.array([self.f])

    def operator(self, grid: Any, v: np.ndarray) -> np.ndarray:
        return np.array(v, dtype=float)

    def residual(self, grid: Any, v: np.ndarray) -> np.ndarray:
        return self.operator(grid, v) - self.f

    def jacobian(self, grid: Any, v: np.ndarray) -> sp.csc_matrix:
        return sp.csc_matrix([[self.slope]])

    def solve_laplace(self, grid: Any, rhs: np.ndarray) -> np.ndarray:
        return np.array([2.0])

    def solution(self, grid: Any, v: np.ndarray) -> Any:
        raise NotImplementedError


def test_positive_newton_takes_the_smallest_positive_local_minimum_in_k():
    """From v = 2 the direction -4 overshoots the root 1: v = 2 - 4 (0.7)^k is not
    positive for k = 0, 1, and the residual |v - 1| falls from k = 2 to k = 4
    and rises at k = 5, so footnote 2 takes k = 4, where Newton's halving takes 1."""
    solver = PositiveNewton(scheme=_Line(slope=0.25))
    stepped = solver.step(T1, None, np.array([2.0]))
    assert stepped is not None
    new, residual = stepped
    assert new[0] == pytest.approx(2.0 - 4.0 * 0.7**4, rel=1e-14)
    assert residual == pytest.approx(abs(new[0] - 1.0), rel=1e-14)
    halved = Newton(scheme=_Line(slope=0.25)).step(T1, None, np.array([2.0]))
    assert halved is not None and halved[0][0] == pytest.approx(1.0)


def test_positive_newton_waives_the_left_comparison_where_k_minus_1_is_not_positive():
    """With f = 0 the full step reaches the root v = 0, where the operator is not
    positive; the residual |v| grows with k from there, so the literal two-sided
    minimum has no admissible k, and the rule takes k = 1, v = 2 - 2 (0.7)."""
    stepped = PositiveNewton(scheme=_Line(f=0.0)).step(T1, None, np.array([2.0]))
    assert stepped is not None
    assert stepped[0][0] == pytest.approx(0.6, rel=1e-14)


def test_positive_newton_stops_where_no_power_is_positive():
    """From v = -1 the direction -2 points away from the positive half-line."""
    solver = PositiveNewton(scheme=_Line(slope=-1.0))
    assert solver.step(T1, None, np.array([-1.0])) is None


def test_positive_newton_tries_powers_up_to_80():
    """With the Jacobian 1e-12 Newton's step from v = 2 is -1e12: v = 2 - 1e12 (0.7)^k
    is positive from k = 76 on, and the residual |v - 1| falls to k = 78 and rises at
    k = 79, so footnote 2 takes k = 78, v = 1.1727. With the Jacobian 0.7^80 it takes
    k = 80, v = 1, the largest power it tries; with 0.7^81 it would need k = 81 and
    stops. The paper's solver, PositiveNewton from ConvexExtension, admits powers up
    to 70 on the flat test, and 63 from its 34th step on T20 (benchmarks/ma_lbr.md,
    Finding 8 and the section on the paper's solver)."""
    stepped = PositiveNewton(scheme=_Line(slope=1e-12)).step(T1, None, np.array([2.0]))
    assert stepped is not None
    new, residual = stepped
    assert new[0] == pytest.approx(2.0 - 1e12 * 0.7**78, rel=1e-12)
    assert new[0] == pytest.approx(1.1727, abs=1e-4)
    assert residual == pytest.approx(new[0] - 1.0, rel=1e-12)
    last = PositiveNewton(scheme=_Line(slope=0.7**80)).step(T1, None, np.array([2.0]))
    assert last is not None and last[0][0] == pytest.approx(1.0, abs=1e-12)
    past = PositiveNewton(scheme=_Line(slope=0.7**81))
    assert past.step(T1, None, np.array([2.0])) is None


def test_positive_newton_returns_a_converged_iterate_unchanged():
    """With f = 0, v = -5e-11 meets the stopping rule (5e-11 <= 1e-10) though the
    operator is not positive there, and no damped step from it is positive, so a
    warm start at such a root, as convex-newton's on T20 with the operator down to
    -6.8e-11 (benchmarks/ma_lbr.md, Finding 8), must come back unchanged."""
    iterate = np.array([-5e-11])
    stepped = PositiveNewton(scheme=_Line(f=0.0)).step(T1, None, iterate)
    assert stepped is not None
    new, residual = stepped
    np.testing.assert_array_equal(new, iterate)
    assert residual == 5e-11


def test_positive_newton_keeps_the_operator_positive_at_every_iterate_on_t24():
    """From the convex start, every iterate of footnote 2's damping has a positive
    operator at every node, where Newton's halving from the same start does not,
    and both reach FDMALBR's root."""
    n = 20
    scheme = MALBR(n=n)
    reference = FDMALBR(n=n).solve(T24)
    root = present(reference.values)[present(reference.interior)]
    start = ConvexExtension(scheme=scheme)
    for solver, always in [
        (PositiveNewton(scheme=scheme, start=start), True),
        (Newton(scheme=scheme, start=start), False),
    ]:
        grid = solver.setup(T24)
        iterate = start.run(T24, start.setup(T24), ()).state
        assert np.all(scheme.operator(grid, iterate) > 0)
        positive = []
        for _ in range(solver.max_iter):
            stepped = solver.step(T24, grid, iterate)
            assert stepped is not None
            iterate, residual = stepped
            positive.append(bool(np.all(scheme.operator(grid, iterate) > 0)))
            if solver.converged(T24, grid, residual):
                break
        assert solver.converged(T24, grid, residual)
        assert all(positive) is always
        np.testing.assert_allclose(iterate, root, rtol=0, atol=1e-9)


def test_positive_newton_needs_the_operator_and_takes_no_equation_form():
    with pytest.raises(TypeError, match="operator"):
        PositiveNewton(scheme=Monotone17(n=8)).solve(T1)
    assert PositiveNewton.forms == frozenset()


@pytest.mark.parametrize("damping", [0.0, 1.0, 1.5])
def test_the_damping_is_between_0_and_1(damping):
    with pytest.raises(ValueError, match="damping"):
        PositiveNewton(scheme=MALBR(n=4), damping=damping)


def test_positive_newton_damps_by_the_powers_of_its_own_damping():
    """With delta = 0.5 from v = 2 the step -4 gives v = 2 - 4 (0.5)^k: not positive
    for k = 0, 1, the root 1 at k = 2 and a residual that rises at k = 3, so the
    rule takes k = 2, where the paper's 0.7 would take k = 4, v = 1.0396 (#175)."""
    solver = PositiveNewton(scheme=_Line(slope=0.25), damping=0.5)
    stepped = solver.step(T1, None, np.array([2.0]))
    assert stepped is not None
    np.testing.assert_array_equal(stepped[0], [1.0])
    assert stepped[1] == 0.0


def test_positive_newton_takes_the_smaller_power_at_a_tie_of_the_residual():
    """r(k) <= r(k + 1) holds at a tie: with f = 3.5 and the Jacobian 0.75, the step
    from v = 8 is -6, and delta = 0.5 gives v = 2 and 5 at k = 0 and 1, both positive
    with the residual 1.5 exactly; the rule takes k = 0 where r(0) < r(1) would go on
    to k = 1, whose residual is below r(2) = 3 (#175)."""
    residuals = [abs(8.0 - 6.0 * 0.5**k - 3.5) for k in range(3)]
    assert residuals == [1.5, 1.5, 3.0]
    solver = PositiveNewton(scheme=_Line(f=3.5, slope=0.75), damping=0.5)
    stepped = solver.step(T1, None, np.array([8.0]))
    assert stepped is not None
    np.testing.assert_array_equal(stepped[0], [2.0])
    assert stepped[1] == 1.5


def test_the_convex_extension_takes_its_epsilon_fraction():
    """A quarter of the largest epsilon is half the default's half (#175)."""
    grid = BoxGrid(T24.domain.bbox, 12)
    g = dirichlet_of(T24).g
    values, epsilon = convex_extension(grid, g, epsilon_fraction=0.25)
    _, default = convex_extension(grid, g)
    assert epsilon == pytest.approx(0.5 * default, rel=1e-12)
    result = ConvexExtension(scheme=MALBR(n=12), epsilon_fraction=0.25).solve(T24)
    assert result.info["epsilon"] == epsilon
    np.testing.assert_array_equal(present(result.values)[result.interior], values)
