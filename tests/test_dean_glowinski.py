"""The mixed finite-element methods of Dean-Glowinski 2006: kernels, part, iterations, presets.

The published numbers these methods reproduce are pinned in
``tests/test_reproduction.py``; ``benchmarks/dean_glowinski.md`` records the
reproduction.
"""

import subprocess
import sys

import numpy as np
import pytest
from narrow import present

from maesolvers import (
    SOLVERS,
    T1,
    T3,
    T8,
    T9,
    T12,
    T32,
    T33,
    AugmentedLagrangian,
    Box,
    Dirichlet,
    Disk,
    FEAugmentedLagrangian,
    FELeastSquares,
    LeastSquaresSplitting,
    MixedP1,
    Problem,
    UnsupportedProblemError,
    from_config,
)
from maesolvers.catalogue import T6
from maesolvers.core import f_of_x
from maesolvers.core.projections import monge_ampere_projection
from maesolvers.fem.dean_glowinski import hessian_operators, least_squares_step
from maesolvers.metrics import evaluate

skfem = pytest.importorskip("skfem")

from maesolvers.fem import box_mesh, disk_mesh  # noqa: E402

pytestmark = pytest.mark.fem

UNIT_SQUARE = Box((0.0, 0.0), (1.0, 1.0))


def _mesh_arrays(mesh):
    vertices = np.asarray(mesh.p).T
    boundary = np.asarray(mesh.boundary_nodes())
    interior = np.setdiff1d(np.arange(len(vertices)), boundary)
    return vertices, np.asarray(mesh.t).T, interior


def _cofactor(q):
    return np.stack(
        [
            np.stack([q[:, 1, 1], -q[:, 0, 1]], -1),
            np.stack([-q[:, 0, 1], q[:, 0, 0]], -1),
        ],
        -2,
    )


def _quadratic_problem(m, name="QUAD"):
    """``u = <x, M x> / 2 + x_1 - 2 x_2`` on the unit square, ``f = det M``."""
    m = np.asarray(m, dtype=float)

    def u(x):
        return 0.5 * np.einsum("...i,ij,...j->...", x, m, x) + x[..., 0] - 2 * x[..., 1]

    def f(x):
        return np.full(x.shape[:-1], np.linalg.det(m))

    return Problem(name, UNIT_SQUARE, f, Dirichlet(u), exact=u)


QUADRATIC = _quadratic_problem([[2.0, 0.5], [0.5, 1.0]])


# The discrete Hessian, eqs. (55)-(56)


@pytest.mark.parametrize("box", [UNIT_SQUARE, Box((-1.0, 0.0), (1.0, 0.5))])
def test_the_operators_are_the_finite_differences_59_to_61(box):
    n = 6
    vertices, triangles, interior = _mesh_arrays(box_mesh(box, n))
    ops = hessian_operators(vertices, triangles, interior)
    hx, hy = (np.asarray(box.hi) - np.asarray(box.lo)) / n
    index = {
        (round((x - box.lo[0]) / hx), round((y - box.lo[1]) / hy)): k
        for k, (x, y) in enumerate(vertices)
    }
    u = np.random.default_rng(0).standard_normal(len(vertices))

    def at(i, j):
        return u[index[i, j]]

    xx, yy, xy = ops.dxx @ u, ops.dyy @ u, ops.dxy @ u
    for row, k in enumerate(interior):
        x, y = vertices[k]
        i, j = round((x - box.lo[0]) / hx), round((y - box.lo[1]) / hy)
        assert xx[row] == pytest.approx(
            (at(i + 1, j) + at(i - 1, j) - 2 * at(i, j)) / hx**2, abs=1e-9
        )
        assert yy[row] == pytest.approx(
            (at(i, j + 1) + at(i, j - 1) - 2 * at(i, j)) / hy**2, abs=1e-9
        )
        # (61), the diagonal of Fig. 2 from the lowest to the highest corner
        cross = (at(i + 1, j + 1) + at(i - 1, j - 1) + 2 * at(i, j)) - (
            at(i + 1, j) + at(i - 1, j) + at(i, j + 1) + at(i, j - 1)
        )
        assert xy[row] == pytest.approx(cross / (2 * hx * hy), abs=1e-9)
    # A_k / 3: six triangles of area hx hy / 2 around each interior vertex.
    np.testing.assert_allclose(ops.weights, hx * hy)


def test_the_operators_are_exact_on_quadratics_on_a_uniform_mesh():
    vertices, triangles, interior = _mesh_arrays(
        box_mesh(Box((0.0, 0.0), (2.0, 1.0)), 7)
    )
    ops = hessian_operators(vertices, triangles, interior)
    m = np.array([[1.5, -0.7], [-0.7, 0.4]])
    u = 0.5 * np.einsum("ki,ij,kj->k", vertices, m, vertices) + 3 * vertices[:, 1]
    np.testing.assert_allclose(ops.dxx @ u, m[0, 0], atol=1e-10)
    np.testing.assert_allclose(ops.dyy @ u, m[1, 1], atol=1e-10)
    np.testing.assert_allclose(ops.dxy @ u, m[0, 1], atol=1e-10)


def test_the_weights_are_a_third_of_the_area_around_each_vertex():
    vertices, triangles, interior = _mesh_arrays(disk_mesh(Disk((0.3, -0.2), 0.8), 8))
    ops = hessian_operators(vertices, triangles, interior)
    corners = vertices[triangles]
    edges = corners[:, 1:] - corners[:, :1]
    area = 0.5 * np.abs(np.linalg.det(edges))
    star = np.array([area[np.any(triangles == k, axis=1)].sum() for k in interior])
    np.testing.assert_allclose(ops.weights, star / 3)
    assert ops.weights.sum() == pytest.approx(
        area.sum() - _boundary_mass(triangles, area, interior)
    )
    # Linear functions have zero discrete Hessian on any triangulation.
    u = 2.0 * vertices[:, 0] - vertices[:, 1] + 0.5
    for op in (ops.dxx, ops.dyy, ops.dxy):
        np.testing.assert_allclose(op @ u, 0.0, atol=1e-10)


def _boundary_mass(triangles, area, interior):
    inside = np.isin(triangles, interior)
    return np.sum(area[:, None] / 3 * ~inside)


def test_the_operators_reject_bad_meshes():
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
    with pytest.raises(ValueError, match="degenerate"):
        hessian_operators(vertices, np.array([[0, 1, 3]]), np.array([0]))
    with pytest.raises(ValueError, match="shape"):
        hessian_operators(vertices[:, :1], np.array([[0, 1, 2]]), np.array([0]))
    with pytest.raises(ValueError, match="belong"):
        hessian_operators(vertices, np.array([[0, 1, 2]]), np.array([3]))


# The local steps


def _symmetric(count, seed, positive=True):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((count, 2, 2))
    m = a @ np.swapaxes(a, 1, 2) + 0.2 * np.eye(2)
    return m if positive else -m


@pytest.mark.parametrize("tau", [1e-3, 0.01, 1.0, 16.0])
def test_the_least_squares_step_solves_132(tau):
    p = np.concatenate(
        [_symmetric(200, 5), _symmetric(50, 6, positive=False), np.zeros((1, 2, 2))]
    )
    f = np.random.default_rng(7).uniform(0.0, 3.0, len(p))
    q = least_squares_step(p, f, tau)
    det = np.linalg.det(q)
    residual = q + tau * (det - f)[:, None, None] * _cofactor(q) - p
    scale = 1.0 + tau * (1.0 + np.abs(p).max()) ** 3
    assert np.abs(residual).max() <= 1e-10 * scale
    np.testing.assert_allclose(q, np.swapaxes(q, 1, 2))


def test_the_least_squares_step_keeps_a_matrix_with_determinant_f():
    p = _symmetric(30, 8)
    np.testing.assert_allclose(
        least_squares_step(p, np.linalg.det(p), 4.0), p, atol=1e-12
    )


def test_the_least_squares_step_moves_towards_determinant_f():
    p = _symmetric(30, 9)
    f = 2.0 * np.linalg.det(p)
    q = least_squares_step(p, f, 0.05)
    gap_before = np.abs(np.linalg.det(p) - f)
    gap_after = np.abs(np.linalg.det(q) - f)
    assert np.all(gap_after < gap_before)


def test_the_least_squares_step_checks_its_input():
    with pytest.raises(ValueError, match="tau"):
        least_squares_step(np.eye(2)[None], np.ones(1), 0.0)
    with pytest.raises(ValueError, match="shape"):
        least_squares_step(np.eye(3)[None], np.ones(1), 1.0)
    with pytest.raises(ValueError, match="finite"):
        least_squares_step(np.eye(2)[None], np.array([np.inf]), 1.0)


# The part


def test_the_part_supports_2d_boxes_and_disks_with_dirichlet_data():
    part = MixedP1()
    assert part.supports(T1) and part.supports(T8) and part.supports(T32)
    for problem in (T9, T12, T6):
        assert not part.supports(problem)
        with pytest.raises(UnsupportedProblemError):
            MixedP1(n=4).discretize(problem)


def test_the_part_reads_f_at_the_interior_vertices_only():
    grid = MixedP1(n=8).discretize(T33)  # f is infinite at the corner (0, 0)
    np.testing.assert_allclose(grid.f, f_of_x(T33)(grid.vertices[grid.interior]))
    np.testing.assert_allclose(grid.g, present(T33.exact)(grid.vertices[grid.boundary]))
    assert len(grid.interior) == 7**2 and len(grid.vertices) == 9**2


def test_an_f_infinite_at_an_interior_vertex_is_refused():
    problem = Problem(
        "SINGULAR",
        Box((-1.0, -1.0), (1.0, 1.0)),
        lambda x: np.sum(x**2, axis=-1) ** -0.5,
        Dirichlet(lambda x: np.sum(x**2, axis=-1) ** 0.75),
    )
    with pytest.raises(ValueError, match="finite and non-negative"):
        MixedP1(n=4).discretize(problem)


@pytest.mark.parametrize(("start", "sign"), [("convex", 1.0), ("concave", -1.0)])
def test_the_start_solves_the_lumped_poisson_problem_76(start, sign):
    part = MixedP1(n=10)
    grid = part.discretize(T1)
    u = part.start(grid, start)
    hessian = grid.hessian(u)
    np.testing.assert_allclose(
        hessian[:, 0, 0] + hessian[:, 1, 1], sign * np.sqrt(grid.f), rtol=1e-10
    )
    np.testing.assert_allclose(u[grid.boundary], grid.g)


def test_an_unknown_start_is_refused():
    part = MixedP1(n=4)
    with pytest.raises(ValueError, match="start"):
        part.start(part.discretize(T1), "flat")  # ty: ignore[invalid-argument-type]


def test_the_solution_carries_the_discrete_hessian_at_the_interior_vertices():
    part = MixedP1(n=6)
    grid = part.discretize(QUADRATIC)
    u = present(QUADRATIC.exact)(grid.vertices)
    solution = part.solution(grid, u, {"note": 1})
    hessian = present(solution.node_hessian)
    np.testing.assert_allclose(hessian[grid.interior], grid.hessian(u))
    assert np.all(np.isnan(hessian[grid.boundary]))
    np.testing.assert_allclose(present(solution.values), u)
    assert solution.unknowns == len(grid.interior) and solution.info == {"note": 1}


def test_the_grid_norm_is_the_lumped_norm_70():
    grid = MixedP1(n=5).discretize(T1)
    values = np.arange(len(grid.interior), dtype=float)
    assert grid.norm(values) == pytest.approx(np.sqrt(np.sum(grid.weights * values**2)))
    matrices = np.broadcast_to([[1.0, 2.0], [2.0, 3.0]], (len(grid.interior), 2, 2))
    # The Frobenius norm counts the off-diagonal entry twice.
    assert grid.norm(matrices) == pytest.approx(np.sqrt(18.0 * grid.weights.sum()))


# The augmented Lagrangian


def _al_context(solver, problem):
    context = solver.setup(problem)
    return context, solver.initial_guess(problem, context)


@pytest.mark.parametrize(
    "solver",
    [
        AugmentedLagrangian(mixed=MixedP1(n=8)),
        AugmentedLagrangian(mixed=MixedP1(n=8), r=3.0, start="concave"),
    ],
    ids=["default", "r3-concave"],
)
def test_an_augmented_lagrangian_step_is_73_to_75(solver):
    context, state = _al_context(solver, T1)
    grid = context.grid
    state = solver.step(T1, context, state)[0]  # a step away from the start
    new, measure = solver.step(T1, context, state)
    r = solver.r
    # (73): the projection of D^2_h psi^{n-1} + lambda^n / r onto the
    # positive semidefinite matrices with determinant f.
    target = grid.hessian(state.u) + state.multiplier / r
    np.testing.assert_allclose(new.p, monge_ampere_projection(target, grid.f))
    np.testing.assert_allclose(np.linalg.det(new.p), grid.f, rtol=1e-10)
    # (74): psi^n minimises the augmented Lagrangian (65) over the interior
    # values, so its gradient there vanishes.
    ops = grid.operators
    w = grid.weights
    hessian = grid.hessian(new.u)
    laplace = hessian[:, 0, 0] + hessian[:, 1, 1]
    gap = hessian - new.p
    weight = r * gap + state.multiplier
    gradient = (
        (ops.dxx + ops.dyy).T @ (w * laplace)
        + ops.dxx.T @ (w * weight[:, 0, 0])
        + ops.dyy.T @ (w * weight[:, 1, 1])
        + 2 * ops.dxy.T @ (w * weight[:, 0, 1])
    )
    assert np.abs(gradient[grid.interior]).max() < 1e-8 * np.abs(gradient).max()
    np.testing.assert_allclose(new.u[grid.boundary], grid.g)
    # (75), and the measure (93).
    np.testing.assert_allclose(new.multiplier, state.multiplier + r * gap)
    assert measure == pytest.approx(grid.norm(gap))


def test_the_augmented_lagrangian_starts_from_the_poisson_start():
    for start in ("convex", "concave"):
        solver = AugmentedLagrangian(mixed=MixedP1(n=6), start=start)
        context, state = _al_context(solver, T1)
        np.testing.assert_allclose(state.u, solver.mixed.start(context.grid, start))
        assert not np.any(state.multiplier)


def test_the_augmented_lagrangian_is_exact_on_a_quadratic():
    result = AugmentedLagrangian(mixed=MixedP1(n=8)).solve(QUADRATIC)
    assert result.info["converged"]
    np.testing.assert_allclose(
        present(result.values),
        present(QUADRATIC.exact)(present(result.nodes)),
        atol=1e-6,
    )


def test_the_augmented_lagrangian_stops_on_its_tolerance():
    loose = AugmentedLagrangian(mixed=MixedP1(n=8), tol=1e-3).solve(T1)
    history = loose.info["history"]
    assert loose.info["converged"] and history[-1] <= 1e-3 < history[-2]
    fixed = AugmentedLagrangian(mixed=MixedP1(n=8), tol=0.0, max_iter=7).solve(T1)
    assert fixed.info["iterations"] == 7 and not fixed.info["converged"]


def test_the_augmented_lagrangian_reports_the_residual_gap_and_multiplier():
    solver = AugmentedLagrangian(mixed=MixedP1(n=8), max_iter=5, tol=0.0)
    context, state = _al_context(solver, T1)
    for _ in range(5):
        state = solver.step(T1, context, state)[0]
    grid = context.grid
    info = solver.solve(T1).info
    hessian = grid.hessian(state.u)
    assert info["residual"] == pytest.approx(grid.norm(np.linalg.det(hessian) - grid.f))
    assert info["gap"] == pytest.approx(grid.norm(hessian - state.p))
    assert info["gap"] == pytest.approx(info["history"][-1])
    assert info["multiplier"] == pytest.approx(grid.norm(state.multiplier))


def test_the_augmented_lagrangian_from_the_papers_start_reaches_the_convex_solution():
    # The paper starts from -laplace u = sqrt f (Table 1): the projection
    # pulls the concave start onto the convex branch.
    concave = AugmentedLagrangian(mixed=MixedP1(n=8), start="concave").solve(T1)
    convex = AugmentedLagrangian(mixed=MixedP1(n=8)).solve(T1)
    assert concave.info["converged"] and convex.info["converged"]
    np.testing.assert_allclose(
        present(concave.values), present(convex.values), atol=1e-6
    )
    assert evaluate(concave)["nonconvex_fraction"] == 0.0


# The least-squares splitting


@pytest.mark.parametrize(
    "solver",
    [
        LeastSquaresSplitting(mixed=MixedP1(n=8)),
        LeastSquaresSplitting(mixed=MixedP1(n=8), tau=2.0, start="concave"),
    ],
    ids=["default", "tau2-concave"],
)
def test_a_least_squares_step_is_130_and_131(solver):
    context = solver.setup(T32)
    grid = context.grid
    state = solver.initial_guess(T32, context)
    new, measure = solver.step(T32, context, state)
    # (130): the local step from p^n = D^2_h psi^n.
    half = least_squares_step(grid.hessian(state.u), grid.f, solver.tau)
    np.testing.assert_allclose(new.half, half)
    # (131), (134): D^2_h psi^{n+1} is the closest to p^{n+1/2}.
    ops, w = grid.operators, grid.weights
    gap = grid.hessian(new.u) - half
    gradient = (
        ops.dxx.T @ (w * gap[:, 0, 0])
        + ops.dyy.T @ (w * gap[:, 1, 1])
        + 2 * ops.dxy.T @ (w * gap[:, 0, 1])
    )
    assert np.abs(gradient[grid.interior]).max() < 1e-8 * np.abs(gradient).max()
    np.testing.assert_allclose(new.u[grid.boundary], grid.g)
    # The measure: the speed of the flow in pseudo-time.
    change = grid.norm((new.u - state.u)[grid.interior])
    assert measure == pytest.approx(change / solver.tau)


def test_the_least_squares_splitting_starts_from_the_poisson_start():
    for start in ("convex", "concave"):
        solver = LeastSquaresSplitting(mixed=MixedP1(n=6), start=start)
        context = solver.setup(T1)
        state = solver.initial_guess(T1, context)
        np.testing.assert_allclose(state.u, solver.mixed.start(context.grid, start))
        np.testing.assert_allclose(state.half, context.grid.hessian(state.u))


def test_the_least_squares_splitting_converges_on_the_sphere():
    result = LeastSquaresSplitting(mixed=MixedP1(n=16), tau=1.0).solve(T32)
    history = result.info["history"]
    assert result.info["converged"] and history[-1] <= 1e-6 < history[-2]
    error = result.values - present(T32.exact)(present(result.nodes))
    assert np.abs(error).max() < 1e-4
    # Stopping on the rate leaves the gap and the residual above it, so they
    # are bounded loosely.
    assert result.info["gap"] < 1e-4 and result.info["residual"] < 1e-4


def test_the_least_squares_rate_does_not_depend_on_tau_at_a_fixed_point():
    # Near a fixed point, for small tau, the change in a step is tau times
    # the speed of the flow.
    rates = []
    for tau in (1e-3, 2e-3):
        solver = LeastSquaresSplitting(mixed=MixedP1(n=8), tau=tau, tol=0.0, max_iter=1)
        context = solver.setup(QUADRATIC)
        grid = context.grid
        exact = present(QUADRATIC.exact)(grid.vertices)
        u = exact.copy()
        u[grid.interior] += 1e-6 * np.sin(np.pi * grid.vertices[grid.interior, 0])
        state = solver.initial_guess(QUADRATIC, context)._replace(u=u)
        rates.append(solver.step(QUADRATIC, context, state)[1])
    assert rates[0] == pytest.approx(rates[1], rel=0.02)


def test_the_least_squares_splitting_runs_max_iter_steps_without_a_tolerance():
    result = LeastSquaresSplitting(mixed=MixedP1(n=8), tol=0.0, max_iter=6).solve(T1)
    assert result.info["iterations"] == 6 and not result.info["converged"]


def test_the_least_squares_splitting_reports_the_gap_to_the_last_local_step():
    solver = LeastSquaresSplitting(mixed=MixedP1(n=8), max_iter=3, tol=0.0)
    context = solver.setup(T1)
    state = solver.initial_guess(T1, context)
    for _ in range(3):
        state = solver.step(T1, context, state)[0]
    grid = context.grid
    info = solver.solve(T1).info
    assert info["iterations"] == 3 and not info["converged"]
    hessian = grid.hessian(state.u)
    assert info["gap"] == pytest.approx(grid.norm(hessian - state.half))
    assert info["residual"] == pytest.approx(grid.norm(np.linalg.det(hessian) - grid.f))


# The presets


@pytest.mark.parametrize(
    ("preset", "composed"),
    [
        (
            FEAugmentedLagrangian(n=10, r=2.0, max_iter=30),
            AugmentedLagrangian(mixed=MixedP1(n=10), r=2.0, max_iter=30),
        ),
        (
            FELeastSquares(n=10, tau=0.5, max_iter=30),
            LeastSquaresSplitting(mixed=MixedP1(n=10), tau=0.5, max_iter=30),
        ),
    ],
    ids=["FEAugmentedLagrangian", "FELeastSquares"],
)
def test_a_preset_is_its_iteration_on_mixed_p1(preset, composed):
    assert preset.mixed == composed.mixed
    a, b = preset.solve(T1), composed.solve(T1)
    np.testing.assert_array_equal(a.values, b.values)
    assert a.info["history"] == b.info["history"]
    assert "mixed" not in preset.hparams["init_args"]
    assert preset.hparams["init_args"]["n"] == 10


def test_the_presets_are_registered_with_their_defaults():
    assert SOLVERS["FEAugmentedLagrangian"] is FEAugmentedLagrangian
    assert SOLVERS["FELeastSquares"] is FELeastSquares
    al, ls = FEAugmentedLagrangian(), FELeastSquares()
    assert (al.n, al.r, al.tol, al.max_iter, al.start) == (
        64,
        1.0,
        1e-6,
        1000,
        "convex",
    )
    assert (ls.n, ls.tau, ls.tol, ls.max_iter, ls.start) == (
        64,
        0.01,
        1e-6,
        2000,
        "convex",
    )
    for preset in (al, ls):
        assert preset.domains == (Box, Disk) and preset.dims == (2,)
        assert preset.boundaries == (Dirichlet,)
        assert preset.supports(T1) and preset.supports(T8)
        assert not preset.supports(T9) and not preset.supports(T12)


def test_the_presets_build_from_a_configuration():
    pytest.importorskip("jsonargparse")
    config = {"class_path": "FELeastSquares", "init_args": {"n": 12, "tau": 0.5}}
    assert from_config(config) == FELeastSquares(n=12, tau=0.5)
    composed = AugmentedLagrangian(mixed=MixedP1(n=6), start="concave")
    assert from_config(composed.hparams) == composed


def test_the_presets_solve_on_the_disk_and_measure_convexity():
    result = FEAugmentedLagrangian(n=12).solve(T8)
    metrics = evaluate(result)
    assert result.info["converged"]
    assert metrics["max"] < 1e-2 and metrics["nonconvex_fraction"] == 0.0
    assert np.isfinite(metrics["eigmin"])


@pytest.mark.parametrize("preset", [FEAugmentedLagrangian, FELeastSquares])
def test_the_presets_are_second_order_on_the_disk(preset):
    # On the ring mesh of disk_mesh the stars of the vertices differ in area,
    # so these pin the weight 1/(A_k/3) of eqs. (55)-(56) vertex by vertex: a
    # common weight, the median, makes the max error 10.3 times larger at n = 8
    # and 16, the RMS error 7.4 and 8.4 times, and the order 1.73 (log
    # w4-splines-dg-disk-explore.log on a100server).
    rms = {}
    for n, max_error, rms_error in ((8, 2.09e-3, 8.99e-4), (16, 7.59e-4, 2.36e-4)):
        result = preset(n=n).solve(T8)
        metrics = evaluate(result)
        assert result.info["converged"]
        assert metrics["max"] == pytest.approx(max_error, rel=1e-2)
        assert metrics["rms"] == pytest.approx(rms_error, rel=1e-2)
        rms[n] = metrics["rms"]
    assert np.log2(rms[8] / rms[16]) > 1.9


@pytest.mark.parametrize(
    "kwargs",
    [{"n": 1}, {"tol": -1.0}, {"max_iter": 0}],
)
@pytest.mark.parametrize("preset", [FEAugmentedLagrangian, FELeastSquares])
def test_the_common_parameters_are_checked(preset, kwargs):
    with pytest.raises(ValueError):
        preset(**kwargs)


def test_the_method_parameters_are_checked():
    with pytest.raises(ValueError, match="r must be positive"):
        FEAugmentedLagrangian(r=0.0)
    with pytest.raises(ValueError, match="tau must be positive"):
        FELeastSquares(tau=-1.0)
    for preset in (FEAugmentedLagrangian, FELeastSquares):
        with pytest.raises(ValueError, match="start"):
            preset(start="flat")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="instance"):
        AugmentedLagrangian(mixed=MixedP1)  # ty: ignore[invalid-argument-type]


def test_t3_and_t33_need_no_value_of_f_at_the_corner():
    for problem in (T3, T33):
        result = FEAugmentedLagrangian(n=8).solve(problem)
        assert np.all(np.isfinite(present(result.values)))


def test_a_solve_without_scikit_fem_or_torch_names_the_extra():
    code = """
import sys
for name in ("skfem", "torch", "lightning"):
    sys.modules[name] = None  # import fails
from maesolvers import T1, FEAugmentedLagrangian, FELeastSquares
for preset in (FEAugmentedLagrangian(n=4), FELeastSquares(n=4)):
    assert preset.supports(T1)
    try:
        preset.solve(T1)
    except ImportError as error:
        assert "fem extra" in str(error)
    else:
        raise AssertionError("no ImportError")
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
