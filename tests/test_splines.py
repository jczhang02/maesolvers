"""The spline element method of Awanou 2015 (issue #38).

The Bernstein-Bezier toolbox is checked against finite differences and exact
integrals; the spline space reproduces polynomials of its degree through
every linear solve, ``C^0`` and ``C^1``, in 2D and 3D; the ``C^1``
conditions are checked across the facets; the augmented Lagrangian solve is
checked against a dense null-space solve. The iterations converge to the
exact quadratic solution, and on T1 and T35 to the errors
``benchmarks/awanou_splines.md`` records.
"""

import csv
import dataclasses
import importlib.util
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import scipy.sparse as sp

skfem = pytest.importorskip("skfem")

from maesolvers import (  # noqa: E402
    SOLVERS,
    T1,
    T8,
    T9,
    T10,
    T12,
    T35,
    Box,
    Dirichlet,
    Problem,
    SplineElement,
    SplineSpace,
    SubharmonicIteration,
    UnsupportedProblemError,
    VanishingMomentNewton,
    from_config,
)
from maesolvers.fem import bernstein, splines  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402

pytestmark = pytest.mark.fem

RNG = np.random.default_rng(0)


def _unit(dim):
    return Box((0.0,) * dim, (1.0,) * dim)


def _spline(u) -> splines.SplineFunction:
    """The ``u`` of a spline result, as the spline it is."""
    assert isinstance(u, splines.SplineFunction)
    return u


def _exact(problem):
    assert problem.exact is not None
    return problem.exact


# Bernstein-Bezier polynomials on a simplex


def test_multi_indices_are_the_degree_d_indices_in_descending_order():
    alpha = bernstein.multi_indices(2, 3)
    assert alpha.shape == (10, 3)
    assert np.all(alpha.sum(axis=1) == 3)
    assert alpha[0].tolist() == [3, 0, 0] and alpha[-1].tolist() == [0, 0, 3]
    assert len({tuple(a) for a in alpha}) == 10
    assert bernstein.multi_indices(3, 4).shape == (35, 4)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("degree", [1, 3, 5])
def test_the_tables_are_the_derivatives_of_the_basis(dim, degree):
    lam = RNG.dirichlet(np.ones(dim + 1), 6)
    value = bernstein.bernstein(lam, degree)
    assert np.allclose(value.sum(axis=1), 1.0)
    table = bernstein.tables(lam, degree)
    assert np.allclose(table.value, value)
    h = 1e-6
    for k in range(dim + 1):
        e = h * np.eye(dim + 1)[k]
        first = (
            bernstein.bernstein(lam + e, degree) - bernstein.bernstein(lam - e, degree)
        ) / (2 * h)
        assert np.allclose(table.first[:, :, k], first, atol=1e-6)
        second = (
            bernstein.tables(lam + e, degree).first
            - bernstein.tables(lam - e, degree).first
        ) / (2 * h)
        assert np.allclose(table.second[:, :, k], second, atol=1e-5)


def test_a_bernstein_polynomial_at_its_domain_point_ordering():
    # B_alpha = d! / alpha! lam^alpha: at lam = (1/2, 1/2, 0), degree 2, the
    # basis is (1/4, 1/2, 0, 1/4, 0, 0) in the order (2,0,0), (1,1,0), (1,0,1),
    # (0,2,0), (0,1,1), (0,0,2).
    value = bernstein.bernstein(np.array([[0.5, 0.5, 0.0]]), 2)
    assert np.allclose(value, [[0.25, 0.5, 0.0, 0.25, 0.0, 0.0]])


@pytest.mark.parametrize("dim", [2, 3])
def test_the_simplex_quadrature_integrates_polynomials_of_its_order(dim):
    from math import factorial

    lam, weights = bernstein.simplex_quadrature(dim, 9)
    assert np.isclose(weights.sum(), 1.0)
    x = lam[:, 1:]
    for powers in np.ndindex(*(10,) * dim):
        if sum(powers) > 9:
            continue
        # int over the unit simplex of x^a = prod a! / (|a| + D)!, over its volume 1/D!
        exact = np.prod([factorial(p) for p in powers]) / factorial(sum(powers) + dim)
        got = np.sum(weights * np.prod(x**powers, axis=1)) / factorial(dim)
        assert np.isclose(got, exact, rtol=1e-12, atol=0), powers
    _, few = bernstein.simplex_quadrature(dim, 2)
    assert len(few) < len(weights)


def test_geometry_gives_the_barycentric_gradients_and_volumes():
    corners = np.array([[[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]])
    gradients, volumes = bernstein.geometry(corners)
    assert np.allclose(volumes, [1.0])
    assert np.allclose(gradients[0], [[-0.5, -1.0], [0.5, 0.0], [0.0, 1.0]])
    x = np.array([[0.5, 0.25]])
    lam = bernstein.barycentric(x, corners[:, 0], gradients)
    assert np.allclose(lam, [[0.5, 0.25, 0.25]])
    with pytest.raises(ValueError, match="degenerate"):
        bernstein.geometry(np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]]))


def test_domain_points_are_the_multi_indices_over_the_degree():
    assert np.allclose(bernstein.domain_points(2, 4), bernstein.multi_indices(2, 4) / 4)


@pytest.mark.parametrize("dim", [2, 3])
def test_adjugate_and_determinant(dim):
    hess = RNG.normal(size=(4, 5, dim, dim))
    hess = hess + np.swapaxes(hess, -1, -2)
    det = np.linalg.det(hess)
    assert np.allclose(bernstein.determinant(hess), det)
    adj = bernstein.adjugate(hess)
    assert np.allclose(adj @ hess, det[..., None, None] * np.eye(dim))
    general = RNG.normal(size=(3, dim, dim))  # not symmetric: the order matters
    assert np.allclose(
        bernstein.adjugate(general),
        np.linalg.det(general)[:, None, None] * np.linalg.inv(general),
    )


# The spline space


def _polynomial(dim, degree):
    """A polynomial of the given degree with its Laplacian, Hessian, gradient."""
    coefficients = RNG.normal(size=dim + 1)

    def u(x):
        s = x @ np.arange(1, dim + 1) / dim
        return coefficients[0] + s**degree + np.sum(coefficients[1:] * x, axis=-1) * s

    def laplacian(x):
        return np.trace(hessian(x), axis1=-2, axis2=-1)

    def hessian(x):
        w = np.arange(1, dim + 1) / dim
        s = x @ w
        c = coefficients[1:]
        out = (
            degree * (degree - 1) * s[..., None, None] ** (degree - 2) * np.outer(w, w)
        )
        return out + np.outer(c, w) + np.outer(w, c)

    return u, laplacian, hessian


def _space_cases():
    return [
        (2, 0, 5, "positive", "fit"),
        (2, 1, 5, "positive", "fit"),
        (2, 1, 4, "negative", "fit"),
        (2, 1, 5, "positive", "interpolant"),
        (3, 0, 3, "positive", "fit"),
        (3, 1, 4, "positive", "interpolant"),
    ]


@pytest.mark.parametrize(
    ("dim", "smoothness", "degree", "diagonal", "boundary"), _space_cases()
)
def test_the_poisson_solve_reproduces_a_polynomial_of_the_degree(
    dim, smoothness, degree, diagonal, boundary
):
    u, laplacian, _ = _polynomial(dim, degree)
    problem = Problem("poly", _unit(dim), lambda x: np.ones(x.shape[:-1]), Dirichlet(u))
    space = SplineSpace(
        n=3 if dim == 2 else 1,
        degree=degree,
        smoothness=smoothness,
        diagonal=diagonal,
        boundary=boundary,
    )
    grid = space.discretize(problem)
    v = space.solve_linear(grid, laplacian(grid.points))
    x = RNG.random((50, dim))
    solution = space.solution(grid, v)
    assert np.allclose(solution.u(x), u(x), atol=1e-10)
    assert solution.info["smoothness_residual"] < 1e-12
    assert solution.info["unconverged_solves"] == 0


def test_the_mesh_diagonals():
    space = SplineSpace(n=1, degree=2, smoothness=0, diagonal="negative")
    grid = space.discretize(T1)
    diagonal = {
        tuple(sorted(map(tuple, grid.vertices[c].tolist()))) for c in grid.cells
    }
    # Both triangles hold the corners (1, 0) and (0, 1).
    assert all((1.0, 0.0) in t and (0.0, 1.0) in t for t in diagonal)
    grid = SplineSpace(n=1, degree=2, smoothness=0).discretize(T1)
    assert all(
        (0.0, 0.0) in t and (1.0, 1.0) in t
        for t in {tuple(map(tuple, grid.vertices[c].tolist())) for c in grid.cells}
    )
    assert len(SplineSpace(n=2, degree=3).discretize(T9).cells) == 48


@pytest.mark.parametrize(("dim", "n", "degree"), [(2, 4, 3), (3, 1, 3)])
def test_c1_splines_have_continuous_gradients(dim, n, degree):
    # The harmonic spline with T1's (or T9's) boundary values is no polynomial.
    problem = T1 if dim == 2 else T9
    space = SplineSpace(n=n, degree=degree)
    grid = space.discretize(problem)
    v = space.solve_linear(grid, np.zeros_like(grid.f))
    function = _spline(space.solution(grid, v).u)
    c0 = dataclasses.replace(space, smoothness=0)
    grid0 = c0.discretize(problem)
    function0 = _spline(
        c0.solution(grid0, c0.solve_linear(grid0, np.zeros_like(grid0.f))).u
    )
    # Points on the interior facets: their centroids.
    facets, ids, counts = splines._facets(grid.cells)
    interior = counts[ids] == 2  # (E, D + 1)
    centres = grid.vertices[facets[interior]].mean(axis=1)
    normal = np.ones(dim) / np.sqrt(dim) + 0.1 * np.arange(dim)
    step = 1e-7 * normal
    jump = function.gradient(centres + step) - function.gradient(centres - step)
    jump0 = function0.gradient(centres + step) - function0.gradient(centres - step)
    assert np.max(np.abs(jump)) < 1e-5
    assert np.max(np.abs(jump0)) > 1e-3


def test_the_c1_conditions_hold_for_a_global_polynomial_and_fail_for_a_c0_kink():
    space = SplineSpace(n=2, degree=3)
    grid = space.discretize(T1)
    u, _, _ = _polynomial(2, 3)
    lam = bernstein.domain_points(2, 3)
    basis = bernstein.bernstein(lam, 3)
    x = np.einsum("pk,ekd->epd", lam, grid.vertices[grid.cells])
    c = np.zeros(grid.size)
    c[grid.dofs.ravel()] = np.linalg.solve(basis, u(x).T).T.ravel()
    assert grid.constraints is not None
    assert np.max(np.abs(grid.constraints @ c)) < 1e-12
    kink = np.maximum(x[..., 0] - 0.5, 0.0)  # piecewise linear: C^0, not C^1
    c[grid.dofs.ravel()] = np.linalg.solve(basis, kink.T).T.ravel()
    assert np.max(np.abs(grid.constraints @ c)) > 0.1


def test_the_augmented_lagrangian_solve_matches_a_null_space_solve():
    size = 12
    a = RNG.normal(size=(size, size))
    matrix = sp.csr_matrix(a @ a.T + size * np.eye(size))
    rows = RNG.normal(size=(4, size))
    constraints = sp.csr_matrix(np.vstack([rows, rows[:2] + rows[2:4]]))  # redundant
    r = np.concatenate([np.ones(4), [2.0, 2.0]])
    b = RNG.normal(size=size)
    c, residual, converged = splines._ConstrainedSolve(matrix, constraints, 1e-5)(b, r)
    assert converged and residual < 1e-12
    dense = constraints.toarray()
    particular = np.linalg.lstsq(dense, r, rcond=None)[0]
    null = np.linalg.svd(dense)[2][4:].T
    y = np.linalg.solve(
        null.T @ matrix.toarray() @ null, null.T @ (b - matrix.toarray() @ particular)
    )
    assert np.allclose(c, particular + null @ y, atol=1e-10)


def test_a_zero_pivot_falls_back_to_partial_pivoting():
    matrix = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c, _, converged = splines._ConstrainedSolve(matrix, None, 1e-5)(
        np.array([1.0, 2.0]), None
    )
    assert converged
    assert np.allclose(c, [2.0, 1.0])


def test_the_boundary_normal_load_is_the_flux_of_the_gradient():
    # sum_i c_i int dB_i/dn = int_bdry du/dn = int laplace u = 2 dim for |x|^2.
    for dim, n in ((2, 2), (3, 1)):
        space = SplineSpace(n=n, degree=3)
        grid = space.discretize(T1 if dim == 2 else T9)
        lam = bernstein.domain_points(dim, 3)
        basis = bernstein.bernstein(lam, 3)
        x = np.einsum("pk,ekd->epd", lam, grid.vertices[grid.cells])
        c = np.zeros(grid.size)
        c[grid.dofs.ravel()] = np.linalg.solve(basis, np.sum(x**2, axis=-1).T).T.ravel()
        assert np.isclose(grid.boundary_normal @ c, 2.0 * dim)


def test_the_solution_carries_the_vertex_values_and_hessians():
    space = SplineSpace(n=2, degree=3)
    u = Dirichlet(lambda x: 0.5 * np.sum(x**2, axis=-1) + x[..., 0] * x[..., 1])
    problem = Problem("quad", _unit(2), lambda x: np.zeros(x.shape[:-1]), u)
    grid = space.discretize(problem)
    v = space.solve_linear(grid, np.full(grid.f.shape, 2.0))
    solution = space.solution(grid, v)
    assert solution.nodes is not None and solution.values is not None
    assert solution.node_hessian is not None
    assert np.allclose(solution.nodes, grid.vertices)
    assert np.allclose(solution.values, u.g(grid.vertices))
    assert np.allclose(solution.node_hessian, [[1.0, 1.0], [1.0, 1.0]])
    assert solution.hessian is not None and solution.interior is not None
    assert np.allclose(
        solution.hessian(np.array([[0.3, 0.6]])), [[[1.0, 1.0], [1.0, 1.0]]]
    )
    assert solution.interior.sum() == 1
    assert solution.unknowns == len(grid.free)
    assert solution.info["constraints"] > 0


def test_the_node_hessians_are_the_hessians_at_the_vertices():
    # A reproduced quartic: every cell's Hessian at a vertex is the exact one,
    # so each corner must be read at its own vertex.
    rng = np.random.default_rng(1)
    coefficients = rng.normal(size=3)
    w = np.array([0.5, 1.0])

    def u(x):
        s = x @ w
        return coefficients[0] + s**4 + np.sum(coefficients[1:] * x, axis=-1) * s

    def hessian(x):
        s = x @ w
        c = coefficients[1:]
        return (
            12 * s[..., None, None] ** 2 * np.outer(w, w)
            + np.outer(c, w)
            + np.outer(w, c)
        )

    def laplacian(x):
        return np.trace(hessian(x), axis1=-2, axis2=-1)

    problem = Problem("p", _unit(2), lambda x: np.ones(x.shape[:-1]), Dirichlet(u))
    space = SplineSpace(n=3, degree=4, smoothness=0)
    grid = space.discretize(problem)
    solution = space.solution(grid, space.solve_linear(grid, laplacian(grid.points)))
    assert solution.node_hessian is not None
    assert np.allclose(solution.node_hessian, hessian(grid.vertices), atol=1e-8)


def test_the_interpolant_boundary_meets_the_conditions_in_the_least_squares_sense():
    fit = SplineSpace(n=1, degree=3, boundary="fit").discretize(T35)
    interpolant = SplineSpace(n=1, degree=3, boundary="interpolant").discretize(T35)
    assert fit.constraint_values is not None and np.all(fit.constraint_values == 0)
    assert interpolant.constraint_values is not None
    assert np.max(np.abs(interpolant.constraint_values)) > 1e-6
    # The Lagrange interpolant of g at the boundary domain points is close.
    lam = bernstein.domain_points(3, 3)
    basis = bernstein.bernstein(lam, 3)
    x = np.einsum("pk,ekd->epd", lam, interpolant.vertices[interpolant.cells])
    target = np.zeros(interpolant.size)
    target[interpolant.dofs.ravel()] = np.linalg.solve(
        basis, _exact(T35)(x).T
    ).T.ravel()
    gap = np.abs(interpolant.boundary_values - target[interpolant.fixed])
    assert 0 < np.max(gap) < 0.05
    assert np.max(np.abs(fit.boundary_values - target[fit.fixed])) > np.max(gap)


def test_the_biharmonic_term_needs_c1():
    space = SplineSpace(n=1, degree=3, smoothness=0)
    grid = space.discretize(T1)
    with pytest.raises(ValueError, match="C\\^1"):
        space.solve_linear(grid, grid.f, biharmonic=1.0)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"n": 0}, "n"),
        ({"degree": 2}, "degree"),
        ({"degree": 1, "smoothness": 0}, "degree"),
        ({"smoothness": 2}, "smoothness"),
        ({"diagonal": "both"}, "diagonal"),
        ({"boundary": "exact"}, "boundary"),
        ({"penalty": 0.0}, "penalty"),
    ],
)
def test_the_space_rejects_invalid_parameters(options, match):
    with pytest.raises(ValueError, match=match):
        SplineSpace(**options)


def test_the_space_supports_dirichlet_problems_on_2d_and_3d_boxes():
    space = SplineSpace()
    assert space.supports(T1) and space.supports(T9)
    assert not space.supports(T8)  # a disk
    assert not space.supports(T10)  # 4D
    assert not space.supports(T12)  # not Dirichlet


def test_the_spline_function_errors_vanish_for_its_own_polynomial():
    u, laplacian, hessian = _polynomial(2, 3)
    problem = Problem("poly", _unit(2), lambda x: np.ones(x.shape[:-1]), Dirichlet(u))
    space = SplineSpace(n=2, degree=3)
    grid = space.discretize(problem)
    function = _spline(
        space.solution(grid, space.solve_linear(grid, laplacian(grid.points))).u
    )
    h = 1e-6

    def gradient(x):
        return np.stack(
            [(u(x + h * e) - u(x - h * e)) / (2 * h) for e in np.eye(2)], axis=-1
        )

    errors = function.errors(u, gradient, hessian)
    assert set(errors) == {"l2", "h1_semi", "h1", "h2_semi", "h2"}
    assert errors["l2"] < 1e-12 and errors["h1"] < 1e-8 and errors["h2"] < 1e-9
    shifted = function.errors(lambda x: u(x) + 1.0)
    assert np.isclose(shifted["l2"], 1.0) and set(shifted) == {"l2"}
    # Outside the box: the polynomial of the nearest cell, continued.
    assert np.isclose(function(np.array([[1.2, 0.5]]))[0], u(np.array([1.2, 0.5])))


def test_the_h2_error_is_the_full_norm():
    # The harmonic x1 x2 against x1 x2 + x1^2 / 2 on the unit square: the error
    # is x1^2 / 2, so L2^2 = 1/20, |.|_H1^2 = 1/3 and |.|_H2^2 = 1, and the
    # H^m norms are the full norms of the paper's Section 2.
    def u(x):
        return x[..., 0] * x[..., 1]

    problem = Problem("q", _unit(2), lambda x: np.ones(x.shape[:-1]), Dirichlet(u))
    space = SplineSpace(n=2, degree=3, smoothness=0)
    grid = space.discretize(problem)
    function = _spline(
        space.solution(grid, space.solve_linear(grid, np.zeros(grid.f.shape))).u
    )

    def exact(x):
        return u(x) + 0.5 * x[..., 0] ** 2

    def gradient(x):
        return np.stack([x[..., 1] + x[..., 0], x[..., 0]], axis=-1)

    def hessian(x):
        out = np.zeros((*x.shape[:-1], 2, 2))
        out[..., 0, 0] = 1.0
        out[..., 0, 1] = out[..., 1, 0] = 1.0
        return out

    errors = function.errors(exact, gradient, hessian)
    assert errors["l2"] == pytest.approx(np.sqrt(1 / 20))
    assert errors["h1_semi"] == pytest.approx(np.sqrt(1 / 3))
    assert errors["h1"] == pytest.approx(np.sqrt(1 / 20 + 1 / 3))
    assert errors["h2_semi"] == pytest.approx(1.0)
    assert errors["h2"] == pytest.approx(np.sqrt(1 / 20 + 1 / 3 + 1))


# The iterations


def _quadratic(dim):
    """u = |x|^2 / 2, f = 1: the iterations' fixed point is u itself."""

    def u(x):
        return 0.5 * np.sum(x**2, axis=-1)

    return Problem(
        "quadratic", _unit(dim), lambda x: np.ones(x.shape[:-1]), Dirichlet(u), exact=u
    )


@pytest.mark.parametrize(
    ("dim", "iteration"),
    [
        (2, SubharmonicIteration(scheme=SplineSpace(n=2, degree=3, smoothness=0))),
        (2, SubharmonicIteration(scheme=SplineSpace(n=2, degree=3), a=2.0)),
        (3, SubharmonicIteration(scheme=SplineSpace(n=1, degree=3, smoothness=0))),
        (2, VanishingMomentNewton(scheme=SplineSpace(n=2, degree=3))),
        (3, VanishingMomentNewton(scheme=SplineSpace(n=1, degree=4))),
    ],
)
def test_the_iterations_converge_to_a_quadratic_solution(dim, iteration):
    problem = _quadratic(dim)
    result = iteration.solve(problem)
    assert result.info["stop"] == "converged"
    x = RNG.random((40, dim))
    assert np.allclose(result.u(x), problem.exact(x), atol=1e-9)
    if isinstance(iteration, SubharmonicIteration):
        assert result.info["iterations"] > 1  # the printed start is not the solution


def test_the_start_weight_scales_the_poisson_start():
    # Laplace u = w f^(1/n): w = n solves the quadratic problem at once, the
    # printed default w = n^n does not.
    problem = _quadratic(2)
    space = SplineSpace(n=2, degree=3, smoothness=0)
    grid = space.discretize(problem)
    exact = SubharmonicIteration(scheme=space, start_weight=2.0).initial_guess(
        problem, grid
    )
    printed = SubharmonicIteration(scheme=space).initial_guess(problem, grid)
    x = RNG.random((20, 2))
    assert np.allclose(space.solution(grid, exact).u(x), problem.exact(x))
    assert not np.allclose(
        space.solution(grid, printed).u(x), problem.exact(x), atol=1e-2
    )
    quadruple = SubharmonicIteration(scheme=space, start_weight=4.0).initial_guess(
        problem, grid
    )
    assert np.allclose(quadruple, printed)


def test_the_natural_iteration_converges_faster_than_bfo():
    space = SplineSpace(n=2, degree=5, smoothness=0)
    natural = SubharmonicIteration(scheme=space, tol=1e-10).solve(T1)
    bfo = SubharmonicIteration(scheme=space, a=2.0, tol=1e-10).solve(T1)
    assert natural.info["iterations"] < bfo.info["iterations"]


def test_table_2_first_row():
    # Awanou 2015, Table 2, h = 1/2: L2 3.4383e-6, H1 8.8363e-5 (on the
    # positive diagonal; benchmarks/awanou_splines.md).
    result = SubharmonicIteration(
        scheme=SplineSpace(n=2, degree=5, smoothness=0)
    ).solve(T1)

    def gradient(x):
        return x * _exact(T1)(x)[..., None]

    errors = _spline(result.u).errors(_exact(T1), gradient)
    assert errors["l2"] == pytest.approx(3.4815e-6, rel=1e-3)
    assert errors["h1"] == pytest.approx(8.8278e-5, rel=1e-3)


def test_newton_on_t35():
    # Table 6, d = 4, h = 1/2; benchmarks/awanou_splines.md. (With d = 3 the
    # C^1 cubics that vanish on the boundary are zero: g_h is the solution.)
    result = VanishingMomentNewton(scheme=SplineSpace(n=2, degree=4), tol=1e-10).solve(
        T35
    )
    errors = _spline(result.u).errors(_exact(T35))
    assert result.info["stop"] == "converged" and result.info["iterations"] > 2
    assert errors["l2"] == pytest.approx(8.2388e-5, rel=1e-3)


@pytest.mark.parametrize("eps", [0.5, 0.2])
def test_vanishing_moment_newton_reproduces_its_exact_quadratic(eps):
    # u = eps^2 |x|^2 / (2 n) has det D^2 u = (eps^2 / n)^n = f, laplace^2 u = 0
    # and laplace u = eps^2 on the boundary: it solves the vanishing moment
    # problem itself, with every term of (3) (the eps^3 boundary term against
    # eps int laplace u laplace v), and lies in the space.
    dim = 2
    c = eps**2 / dim

    def u(x):
        return 0.5 * c * np.sum(x**2, axis=-1)

    problem = Problem(
        "vanishing moment quadratic",
        _unit(dim),
        lambda x: np.full(x.shape[:-1], c**dim),
        Dirichlet(u),
        exact=u,
    )
    result = VanishingMomentNewton(
        scheme=SplineSpace(n=2, degree=3), epsilon=eps, tol=1e-12
    ).solve(problem)
    assert result.info["stop"] == "converged"
    x = np.random.default_rng(0).random((40, dim))
    assert np.allclose(result.u(x), u(x), atol=1e-10)


def test_table_7_first_row():
    # Awanou 2015, Table 7, eps = 1e-1: L2 6.6870e-2, H1 3.9292e-1, H2 2.8852;
    # ours with the C^1 fit (benchmarks/awanou_splines.csv).
    alpha = 2.0 / 3.0  # T35: u = exp(alpha |x|^2 / 2)

    def gradient(x):
        return alpha * x * _exact(T35)(x)[..., None]

    def hessian(x):
        outer = x[..., :, None] * x[..., None, :]
        return alpha * (np.eye(3) + alpha * outer) * _exact(T35)(x)[..., None, None]

    result = VanishingMomentNewton(
        scheme=SplineSpace(n=2, degree=5), epsilon=0.1, tol=1e-10
    ).solve(T35)
    errors = _spline(result.u).errors(_exact(T35), gradient, hessian)
    assert result.info["stop"] == "converged" and result.info["iterations"] == 4
    assert errors["l2"] == pytest.approx(6.6867e-2, rel=1e-3)
    assert errors["h1"] == pytest.approx(3.9290e-1, rel=1e-3)
    assert errors["h2"] == pytest.approx(2.8858, rel=1e-3)


def test_the_vanishing_moment_term_moves_the_solution():
    space = SplineSpace(n=2, degree=3)
    plain = VanishingMomentNewton(scheme=space, tol=1e-10).solve(T1)
    moment = VanishingMomentNewton(scheme=space, epsilon=0.1, tol=1e-10).solve(T1)
    assert moment.info["stop"] == "converged"
    x = RNG.random((20, 2))
    gap = np.max(np.abs(moment.u(x) - plain.u(x)))
    assert 1e-3 < gap < 1.0


def test_newton_needs_c1_splines():
    with pytest.raises(ValueError, match="C\\^1"):
        VanishingMomentNewton(scheme=SplineSpace(n=1, degree=3, smoothness=0)).solve(T1)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"a": 0.0}, "a"),
        ({"start_weight": -1.0}, "start_weight"),
        ({"tol": 0.0}, "tol"),
    ],
)
def test_the_subharmonic_iteration_rejects_invalid_parameters(options, match):
    with pytest.raises(ValueError, match=match):
        SubharmonicIteration(scheme=SplineSpace(), **options)


def test_vanishing_moment_rejects_a_negative_epsilon():
    with pytest.raises(ValueError, match="epsilon"):
        VanishingMomentNewton(scheme=SplineSpace(), epsilon=-1.0)


def test_the_stop_record():
    space = SplineSpace(n=2, degree=3, smoothness=0)
    capped = SubharmonicIteration(scheme=space, max_iter=2).solve(T1)
    assert capped.info["stop"] == "max_iter" and capped.info["iterations"] == 2
    iteration = SubharmonicIteration(scheme=space)
    grid = space.discretize(T1)
    v = np.zeros(grid.size)
    assert iteration._next(grid, v, np.full(grid.size, np.nan)) is None
    assert iteration._next(grid, v, np.full(grid.size, 1e13)) is None
    _, update = iteration._next(grid, v, np.full(grid.size, 2.0))
    assert update == 2.0


def test_a_diverging_iteration_stops_with_its_last_iterate():
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Blowup(SubharmonicIteration):
        def step(self, problem, context, iterate):
            return self._next(context, iterate, iterate * 1e14)

    result = Blowup(scheme=SplineSpace(n=1, degree=2, smoothness=0)).solve(T1)
    assert result.info["stop"] == "diverged" and result.info["iterations"] == 0
    assert np.all(np.isfinite(result.u(np.array([[0.5, 0.5]]))))


def test_the_odd_root_keeps_the_sign():
    x = np.array([-8.0, 8.0])
    assert np.allclose(splines._root(x, 3), [-2.0, 2.0])
    assert np.allclose(splines._root(x, 2), [0.0, np.sqrt(8.0)])


# The preset


def test_the_preset_is_the_natural_iteration_on_c0_quintics():
    preset = SplineElement(n=2)
    assert SOLVERS["SplineElement"] is SplineElement
    assert preset.scheme == SplineSpace(n=2, degree=5, smoothness=0)
    assert preset.a is None and preset.start_weight is None
    reference = SubharmonicIteration(scheme=SplineSpace(n=2, smoothness=0)).solve(T1)
    result = preset.solve(T1)
    x = RNG.random((20, 2))
    assert np.allclose(result.u(x), reference.u(x))
    metrics = evaluate(result)
    assert metrics["max"] < 1e-4
    assert SplineElement().n == 16 and SplineElement().degree == 5


def test_the_preset_refuses_what_its_space_does_not_support():
    with pytest.raises(UnsupportedProblemError):
        SplineElement(n=2).solve(T8)


def test_the_preset_from_a_config():
    pytest.importorskip("jsonargparse")
    solver = from_config(
        {
            "class_path": "SplineElement",
            "init_args": {"n": 2, "smoothness": 1, "a": 2.0},
        }
    )
    assert isinstance(solver, SplineElement)
    assert solver.scheme.smoothness == 1 and solver.a == 2.0


def test_the_preset_solves_in_3d():
    result = SplineElement(n=1, degree=3).solve(T35)
    assert result.info["stop"] == "converged"
    assert evaluate(result)["max"] < 0.05


# The receipt


def _runner():
    """benchmarks/run_awanou_splines.py as a module."""
    path = Path(__file__).parent.parent / "benchmarks" / "run_awanou_splines.py"
    spec = importlib.util.spec_from_file_location("run_awanou_splines", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # its dataclasses look their module up in sys.modules
    with mock.patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


KEYS = ("table", "problem", "n", "degree", "smoothness", "diagonal", "boundary")
"""The columns of awanou_splines.csv that name a solve, with ``parameter``."""


def _solves(path):
    """The solves of a receipt CSV, in its order."""
    with path.open(newline="") as fh:
        return [
            (*(row[k] for k in KEYS), float(row["parameter"]))
            for row in csv.DictReader(fh)
        ]


def _main(runner, tmp_path, monkeypatch, *flags):
    """The solves of the CSV the runner's main writes, with each solve faked."""

    class Serial:  # the Pool, in this process
        def __init__(self, processes):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def imap_unordered(self, func, tasks):
            return map(func, tasks)

    def run(task):
        return dict(zip((*KEYS, "parameter", "load"), task[:9], strict=True))

    monkeypatch.setattr(runner, "Pool", Serial)
    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(runner, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_awanou_splines.py", "--no-mlflow", *flags])
    runner.main()
    return _solves(tmp_path / "awanou_splines.csv")


def test_the_runner_with_skip_blowups_writes_the_solves_of_the_receipt(
    tmp_path, monkeypatch
):
    runner = _runner()
    receipt = _solves(
        Path(__file__).parent.parent / "benchmarks" / "awanou_splines.csv"
    )
    assert len(set(receipt)) == 92
    assert _main(runner, tmp_path, monkeypatch, "--skip-blowups") == receipt
    every = _main(runner, tmp_path, monkeypatch)
    assert len(every) == 96
    assert {(s[0], s[2], s[5]) for s in set(every) - set(receipt)} == {
        (table, n, diagonal)
        for table, n in (("3 eps=1e-3", "32"), ("4 Newton", "64"))
        for diagonal in ("positive", "negative")
    }
