"""The checks for problems without an exact solution (ADR 0010, #102).

The definitions are tested on hand-built results; the comparison with the
true error on catalogue problems whose exact solution is known (T1, T2, T8,
T20), with the solvers.
"""

import dataclasses

import numpy as np
import pytest
from density import DENSITY
from density import exact as density_exact
from narrow import present
from rhs import CAP, CURVATURE, sphere

from maesolvers import (
    RHS,
    T1,
    T2,
    T8,
    T12,
    T20,
    Box,
    Dirichlet,
    FDMonotone,
    FDNewton,
    FDPoisson,
    Problem,
    Result,
    Transport,
)
from maesolvers.core.problem import f_of_x
from maesolvers.metrics import (
    equation_residual,
    evaluate,
    grid_refinement,
    shared_grid,
)

T1_EXACT = present(T1.exact)
T2_EXACT = present(T2.exact)
T12_EXACT = present(T12.exact)


def _t1_hessian(x):
    """Hessian of T1's ``exp(|x|^2 / 2)``: ``u (I + x x^T)``."""
    x = np.asarray(x, dtype=float)
    u = np.exp(0.5 * np.sum(x**2, axis=-1))
    return u[..., None, None] * (np.eye(2) + x[..., :, None] * x[..., None, :])


def _sphere_hessian(radius):
    """Hessian of ``-sqrt(R^2 - |x|^2)``: ``I / s + x x^T / s^3``, ``s = -u``."""

    def hessian(x):
        x = np.asarray(x, dtype=float)
        s = np.sqrt(radius**2 - np.sum(x**2, axis=-1))[..., None, None]
        return np.eye(2) / s + x[..., :, None] * x[..., None, :] / s**3

    return hessian


def _density_hessian(x):
    """Hessian of ``|x|^2 / 2 - cos(pi x1) cos(pi x2) / (5 pi^2)`` (tests/density.py)."""
    x = np.asarray(x, dtype=float)
    s1, c1 = np.sin(np.pi * x[..., 0]), np.cos(np.pi * x[..., 0])
    s2, c2 = np.sin(np.pi * x[..., 1]), np.cos(np.pi * x[..., 1])
    hess = np.empty((*x.shape[:-1], 2, 2))
    hess[..., 0, 0] = hess[..., 1, 1] = 1.0 + c1 * c2 / 5.0
    hess[..., 0, 1] = hess[..., 1, 0] = -s1 * s2 / 5.0
    return hess


def _identity(x):
    return np.broadcast_to(np.eye(2), (*np.shape(x)[:-1], 2, 2)).copy()


def _concave(x):
    """The concave solution ``(1 - |x|^2) / 2`` of T8."""
    return 0.5 * (1.0 - np.sum(np.asarray(x, dtype=float) ** 2, axis=-1))


# equation_residual: the definition


def test_the_exact_solution_has_no_residual():
    result = Result(T1, T1_EXACT, hessian=_t1_hessian)
    out = equation_residual(result)
    assert out["equation_residual_max"] < 1e-12
    assert out["equation_residual_rms"] <= out["equation_residual_max"]
    assert out["nonconvex_fraction"] == 0.0


def test_the_residual_is_det_minus_f_on_the_shared_grid():
    """The identity Hessian against T1's f: max and RMS of 1 - f over the grid."""
    grid = shared_grid(T1.domain)
    expected = 1.0 - f_of_x(T1)(grid)
    out = equation_residual(Result(T1, T1_EXACT, hessian=_identity))
    assert out["equation_residual_max"] == pytest.approx(np.max(np.abs(expected)))
    assert out["equation_residual_rms"] == pytest.approx(np.sqrt(np.mean(expected**2)))


def test_the_residual_comes_with_evaluate_s_convexity():
    """FDNewton's non-convex root on T2: the residual is at the solver's
    tolerance, as on a convex root, and only convexity, reported with it,
    shows the root is wrong; the error is ten million times the residual."""
    result = FDNewton(n=64).solve(T2)
    out = equation_residual(result)
    metrics = evaluate(result)
    assert out["nonconvex_fraction"] == metrics["nonconvex_fraction"] > 0.0
    assert out["eigmin"] == metrics["eigmin"] < 0.0
    assert out["equation_residual_max"] < 1e-9
    assert metrics["max"] > 1e7 * out["equation_residual_max"]


def test_the_concave_solution_of_t8_passes_both_checks_but_convexity():
    """Branch selection: the concave solution solves the equation and is the
    same at every grid, so neither check sees that it is wrong."""
    result = Result(T8, _concave, hessian=lambda x: -_identity(x))
    out = equation_residual(result)
    assert out["equation_residual_max"] == 0.0
    assert out["nonconvex_fraction"] == 1.0
    refinement = grid_refinement([result, result, result])
    assert refinement["refinement_max"] == 0.0
    assert np.isnan(refinement["refinement_order_max"])
    assert evaluate(result)["max"] > 0.99


def test_node_results_use_the_interior_mask_the_method_set():
    """At the method's interior nodes, as evaluate: a node the method counts
    as a boundary node is left out, whatever its Hessian, though the domain
    counts it as interior."""
    problem = Problem(
        "Q",
        Box((0.0, 0.0), (1.0, 1.0)),
        lambda x: np.ones(np.shape(x)[:-1]),
        Dirichlet(lambda x: 0.5 * np.sum(np.asarray(x) ** 2, axis=-1)),
    )
    axis = np.linspace(0.0, 1.0, 5)
    nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    values = 0.5 * np.sum(nodes**2, axis=-1)
    hess = _identity(nodes)
    interior = problem.domain.interior(nodes)
    outlier = np.flatnonzero(interior)[0]
    hess[outlier] = 3.0 * np.eye(2)  # det 9, residual 8, if it counted
    mask = interior.copy()
    mask[outlier] = False
    result = Result(
        problem,
        lambda x: 0.5 * np.sum(np.asarray(x) ** 2, axis=-1),
        nodes=nodes,
        values=values,
        node_hessian=hess,
        interior=mask,
    )
    assert equation_residual(result)["equation_residual_max"] == 0.0
    unmasked = dataclasses.replace(result, interior=None)
    assert equation_residual(unmasked)["equation_residual_max"] == pytest.approx(8.0)


def test_points_where_f_is_infinite_are_left_out():
    """T2's corner (1, 1) is on the shared grid and f is infinite there."""
    out = equation_residual(Result(T2, T2_EXACT, hessian=_identity))
    assert np.isfinite(out["equation_residual_max"])
    grid = shared_grid(T2.domain)
    with np.errstate(divide="ignore"):
        f = f_of_x(T2)(grid)
    finite = np.isfinite(f)
    assert not np.all(finite)
    assert out["equation_residual_max"] == pytest.approx(np.max(np.abs(1 - f[finite])))


def test_a_non_finite_hessian_anywhere_gives_nan():
    """Even at T2's corner, which the residual leaves out: as for convexity,
    a broken result is never reported as solving the equation."""

    def hessian(x):
        hess = _identity(x)
        hess[np.all(np.asarray(x) == 1.0, axis=-1)] = np.nan
        return hess

    out = equation_residual(Result(T2, T2_EXACT, hessian=hessian))
    assert np.isnan(out["equation_residual_max"])
    assert np.isnan(out["equation_residual_rms"])
    assert np.isnan(out["nonconvex_fraction"])


def test_a_result_without_a_hessian_has_no_residual():
    assert equation_residual(Result(T1, T1_EXACT)) == {}


def test_the_residual_of_an_rhs_takes_the_result_s_gradient():
    """F = (1 + |grad u|^2)^2 / R^2 on the sphere's own gradient; at p = 0 it
    would be 1 / R^2, off by up to (1 + 2 / 2)^2 = 4 times at (1, 1)."""
    result = Result(CURVATURE, sphere(2.0), hessian=_sphere_hessian(2.0))
    assert equation_residual(result)["equation_residual_max"] < 1e-8


def test_the_residual_of_fd_newton_on_an_rhs_in_u_is_its_tolerance():
    """F = (-u)^(-4) takes the node values, as the scheme does."""
    result = FDNewton(n=32).solve(CAP)
    assert result.info["converged"]
    out = equation_residual(result)
    assert out["equation_residual_max"] < 1e-9
    assert out["nonconvex_fraction"] == 0.0


def test_the_residual_of_fd_newton_on_an_rhs_in_grad_u_falls_with_h():
    """The residual takes grad u from the interpolant, not the scheme's own
    central differences, so it is the scheme's residual plus the effect of the
    two gradients' difference, which falls at second order."""
    residuals = [
        equation_residual(FDNewton(n=n).solve(CURVATURE))["equation_residual_max"]
        for n in (16, 32)
    ]
    assert 1e-4 < residuals[1] < residuals[0] / 2.5


def test_the_residual_of_a_transport_problem_divides_by_the_target_density():
    """det D^2 u = f / g(grad u); without g it would be off by g, up to e."""
    result = Result(DENSITY, density_exact, hessian=_density_hessian)
    assert equation_residual(result)["equation_residual_max"] < 1e-8


SQUARE = Box((0.0, 0.0), (1.0, 1.0))


def _quadratic(x):
    return 0.5 * np.sum(np.asarray(x, dtype=float) ** 2, axis=-1)


def _at_centre(x):
    """True at (1/2, 1/2), a point of the shared grid and, for the quadratic,
    of the gradient map there."""
    return np.all(np.abs(np.asarray(x) - 0.5) < 1e-9, axis=-1)


def _rhs_with(value):
    """F = 1, but ``value`` at (1/2, 1/2)."""
    return Problem(
        "rhs-at-centre",
        SQUARE,
        RHS(lambda x, u, p: np.where(_at_centre(x), value, 1.0), depends={"u"}),
        Dirichlet(_quadratic),
    )


def _density_with(value):
    """f = 1 and g = 1, but g = ``value`` at grad u = (1/2, 1/2)."""
    return Problem(
        "density-at-centre",
        SQUARE,
        lambda x: np.ones(np.shape(x)[:-1]),
        Transport(SQUARE, density=lambda y: np.where(_at_centre(y), value, 1.0)),
    )


@pytest.mark.parametrize(
    ("make", "value"),
    [
        (_rhs_with, np.inf),
        (_rhs_with, np.nan),
        (_density_with, 0.0),
        (_density_with, np.nan),
    ],
    ids=["rhs-infinite", "rhs-nan", "density-zero", "density-nan"],
)
def test_a_non_finite_f_of_an_rhs_or_a_density_gives_nan(make, value):
    """F infinite or NaN at one point, (1/2, 1/2): an RHS that is, or a target
    density that is 0 (F = f / 0) or NaN at grad u there. Unlike a non-finite
    f(x), it is not left out, since it may come from the result."""
    out = equation_residual(Result(make(value), _quadratic, hessian=_identity))
    assert np.isnan(out["equation_residual_max"])
    assert np.isnan(out["equation_residual_rms"])
    assert out["nonconvex_fraction"] == 0.0
    control = equation_residual(Result(make(1.0), _quadratic, hessian=_identity))
    assert control["equation_residual_max"] < 1e-12


# grid_refinement: the definition


def _perturbed(problem, n, scale=0.3):
    """The exact solution plus ``scale h^2 sin(pi x1) sin(pi x2)``, ``h = 1/n``."""

    def u(x):
        x = np.asarray(x, dtype=float)
        bump = np.sin(np.pi * x[..., 0]) * np.sin(np.pi * x[..., 1])
        return present(problem.exact)(x) + scale * bump / n**2

    return Result(problem, u)


def test_the_order_of_an_error_c_h_squared_is_two():
    results = [_perturbed(T1, n) for n in (8, 16, 32)]
    out = grid_refinement(results)
    assert out["refinement_order_max"] == pytest.approx(2.0, abs=1e-9)
    assert out["refinement_order_rms"] == pytest.approx(2.0, abs=1e-9)
    # The difference of the last two: 0.3 (1/16^2 - 1/32^2) sin sin, whose max
    # on the shared grid is at (1/2, 1/2), a grid point.
    grid = shared_grid(T1.domain)
    scale = 0.3 * (1 / 256 - 1 / 1024)
    last = scale * np.sin(np.pi * grid[:, 0]) * np.sin(np.pi * grid[:, 1])
    assert out["refinement_max"] == pytest.approx(scale)
    assert out["refinement_rms"] == pytest.approx(np.sqrt(np.mean(last**2)))
    # With two results, the same differences and no order.
    pair = grid_refinement(results[1:])
    assert set(pair) == {"refinement_max", "refinement_rms"}
    assert pair["refinement_max"] == pytest.approx(np.max(np.abs(last)))
    assert pair["refinement_rms"] == pytest.approx(np.sqrt(np.mean(last**2)))


def test_each_order_is_that_of_its_own_norm():
    """A difference that changes shape, from a constant to a ramp, falls by
    different factors in the max and RMS norms, so the two orders differ."""
    grid = shared_grid(T1.domain)
    ramp = 0.01 * grid[:, 0]
    results = [
        Result(T1, T1_EXACT),
        Result(T1, lambda x: T1_EXACT(x) + 0.04),
        Result(T1, lambda x: T1_EXACT(x) + 0.04 + 0.01 * np.asarray(x)[..., 0]),
    ]
    out = grid_refinement(results)
    ramp_max, ramp_rms = np.max(np.abs(ramp)), np.sqrt(np.mean(ramp**2))
    assert out["refinement_max"] == pytest.approx(ramp_max)
    assert out["refinement_rms"] == pytest.approx(ramp_rms)
    assert out["refinement_order_max"] == pytest.approx(np.log2(0.04 / ramp_max))
    assert out["refinement_order_rms"] == pytest.approx(np.log2(0.04 / ramp_rms))
    assert out["refinement_order_rms"] > out["refinement_order_max"] + 0.5


def test_the_order_follows_the_ratio():
    results = [_perturbed(T1, n) for n in (8, 24, 72)]
    out = grid_refinement(results, ratio=3.0)
    assert out["refinement_order_max"] == pytest.approx(2.0, abs=1e-9)
    assert out["refinement_order_rms"] == pytest.approx(2.0, abs=1e-9)


def test_the_difference_of_a_transport_problem_is_up_to_a_constant():
    results = [Result(T12, lambda x, c=c: T12_EXACT(x) + c) for c in (0.0, 1.0, 5.0)]
    assert grid_refinement(results)["refinement_max"] < 1e-12


def test_no_order_shows_from_equal_or_broken_solutions():
    exact = Result(T1, T1_EXACT)
    broken = Result(T1, lambda x: np.full(np.shape(x)[:-1], np.nan))
    out = grid_refinement([_perturbed(T1, 8), exact, exact])
    assert out["refinement_max"] == 0.0
    assert np.isnan(out["refinement_order_max"])
    out = grid_refinement([_perturbed(T1, 8), _perturbed(T1, 16), broken])
    assert np.isnan(out["refinement_max"])
    assert np.isnan(out["refinement_order_max"])


def test_grid_refinement_checks_its_arguments():
    results = [_perturbed(T1, n) for n in (8, 16, 32, 64)]
    with pytest.raises(ValueError, match="two or three"):
        grid_refinement(results[:1])
    with pytest.raises(ValueError, match="two or three"):
        grid_refinement(results)
    with pytest.raises(ValueError, match="same problem"):
        grid_refinement([results[0], Result(T2, T2_EXACT)])
    other = dataclasses.replace(T1)
    with pytest.raises(ValueError, match="same problem"):
        grid_refinement([results[0], Result(other, T1_EXACT)])
    with pytest.raises(ValueError, match="greater than 1"):
        grid_refinement(results[:3], ratio=1.0)


# The checks against the true error, on problems with an exact solution


def _chain(problem, solver, sizes):
    return [solver(n=n).solve(problem) for n in sizes]


def test_on_t1_the_difference_is_three_quarters_of_the_error():
    """Second order: the difference of n and 2n is (1 - 2^-2) of the error at
    n on the shared grid, and the order is the error's."""
    results = _chain(T1, FDNewton, (16, 32, 64))
    errors = [evaluate(r)["max_grid"] for r in results]
    out = grid_refinement(results)
    assert 0.7 < out["refinement_max"] / errors[1] < 0.8
    true_order = np.log2(errors[1] / errors[2])
    assert abs(out["refinement_order_max"] - true_order) < 0.05
    assert out["refinement_order_max"] > 1.9
    residual = equation_residual(results[-1])
    assert residual["equation_residual_max"] < 1e-9
    assert residual["nonconvex_fraction"] == 0.0


def test_on_t2_convexity_tells_fd_newton_s_roots_from_the_solution():
    """FDNewton's non-convex roots solve the equation as well as FDPoisson's
    convex solutions do, and convexity tells them apart. On these grids the
    refinement check does too, Newton's differences not falling where
    Poisson's do, but not on every grid (ADR 0010: at 32, 64, 128 the roots
    show the higher order)."""
    newton = _chain(T2, FDNewton, (16, 32, 64))
    poisson = _chain(T2, FDPoisson, (16, 32, 64))
    for result in (*newton, *poisson):
        assert equation_residual(result)["equation_residual_max"] < 1e-6
    assert all(equation_residual(r)["nonconvex_fraction"] > 0.0 for r in newton[1:])
    assert all(equation_residual(r)["nonconvex_fraction"] == 0.0 for r in poisson)
    assert grid_refinement(newton)["refinement_order_max"] < 0.25
    assert grid_refinement(poisson)["refinement_order_max"] > 0.4


def test_on_t8_the_check_measures_the_interpolant():
    """The 9-point scheme with Shortley-Weller stencils is exact on T8's
    quadratic, so the error on the shared grid is the interpolant's, and the
    refinement check follows it."""
    results = _chain(T8, FDNewton, (16, 32, 64))
    metrics = [evaluate(r) for r in results]
    assert all(m["max"] < 1e-12 for m in metrics)
    errors = [m["max_grid"] for m in metrics]
    out = grid_refinement(results)
    assert 0.5 * errors[1] < out["refinement_max"] <= errors[1] + errors[2]
    true_order = np.log2(errors[1] / errors[2])
    assert abs(out["refinement_order_max"] - true_order) < 0.2


def test_on_t20_the_poisson_iteration_s_order_is_the_error_s():
    """Convergent, at an order below 2 (f vanishes on a disk); the flat
    region's Hessian is non-convex at the level of rounding only."""
    results = _chain(T20, FDPoisson, (16, 32, 64))
    errors = [evaluate(r)["max_grid"] for r in results]
    out = grid_refinement(results)
    assert 0.5 * errors[1] < out["refinement_max"] < errors[1]
    assert out["refinement_order_max"] > 1.4
    assert np.log2(errors[1] / errors[2]) > 1.4
    residual = equation_residual(results[-1])
    assert residual["equation_residual_max"] < 1e-8
    assert residual["eigmin"] > -1e-6


@pytest.mark.parametrize("problem", [T1, T20], ids=["T1", "T20"])
def test_the_monotone_scheme_passes_the_refinement_check_not_the_residual(problem):
    """Characterisation, not a goal: the 17-point stencil's angular error
    does not fall with h, so the solutions converge, at second order, to a
    limit off the solution, and the differences fall below the error; the
    residual of the centred Hessian, which does not fall, shows it."""
    results = _chain(problem, FDMonotone, (16, 32, 64))
    errors = [evaluate(r)["max_grid"] for r in results]
    out = grid_refinement(results)
    assert out["refinement_order_max"] > 1.7
    assert np.log2(errors[1] / errors[2]) < 0.6
    assert out["refinement_max"] < 0.5 * errors[2]
    residuals = [equation_residual(r)["equation_residual_max"] for r in results]
    assert residuals[2] > max(residuals[0], 1e-2)
