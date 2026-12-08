"""The vanishing moment method of Feng-Neilan 2011 on Argyris elements (issue #36).

The first test of each part is an exact one: ``u = x^4 + y^2`` lies in the
Argyris space, and with ``f = 24 x^2 - 24 eps`` and ``laplace u = 12 x^2 + 2``
on the boundary (the boundary condition of the paper's Test 2) it solves the
regularised equation for every ``eps``, so the discrete solution is ``u``
itself up to rounding. The sign of every term of the residual, the boundary
term, the set of fixed degrees of freedom and the Jacobian each break it.
``benchmarks/feng_neilan.md`` holds the reproduction of the paper's tables.
"""

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

skfem = pytest.importorskip("skfem")

from maesolvers import (  # noqa: E402
    SOLVERS,
    T1,
    T8,
    T9,
    T12,
    T25,
    ArgyrisMoment,
    Box,
    Callback,
    Dirichlet,
    FEVanishingMoment,
    MomentContinuation,
    Problem,
    UnsupportedProblemError,
)
from maesolvers.fem import argyris_basis, argyris_solution, box_mesh  # noqa: E402
from maesolvers.fem.argyris import (  # noqa: E402
    ArgyrisElement,
    boundary_basis,
    dof_scale,
    load,
    project_trace,
    trace_dofs,
)
from maesolvers.fem.moment import PAPER_SCHEDULE, Level  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402

pytestmark = pytest.mark.fem

UNIT_SQUARE = Box((0.0, 0.0), (1.0, 1.0))


def quartic(x):
    return x[..., 0] ** 4 + x[..., 1] ** 2


def quartic_laplacian(x):
    return 12.0 * x[..., 0] ** 2 + 2.0


def quartic_problem(epsilon, domain=UNIT_SQUARE):
    """``u = x^4 + y^2``, which solves ``-eps laplace^2 u + det D^2 u = 24 x^2 - 24 eps``."""

    def f(x):
        return 24.0 * x[..., 0] ** 2 - 24.0 * epsilon

    return Problem("quartic", domain, f, Dirichlet(quartic), exact=quartic)


def quartic_solve(epsilon, n, schedule=PAPER_SCHEDULE, domain=UNIT_SQUARE):
    """The scheme's discrete solution with ``laplace u = 12 x^2 + 2`` on the boundary."""
    problem = quartic_problem(epsilon, domain)
    scheme = ArgyrisMoment(n=n, epsilon=epsilon)
    grid = scheme.discretize(problem, laplacian=quartic_laplacian)
    trace = MomentContinuation(scheme=scheme, schedule=schedule).run(problem, grid, ())
    return scheme, grid, trace


# The element -----------------------------------------------------------------


def _project(basis, u, h):
    """The L2 projection of ``u`` onto the basis, in equilibrated unknowns."""

    @skfem.BilinearForm
    def mass(a, b, w):
        return a * b

    d = dof_scale(basis, h)
    scaled = sp.diags_array(d) @ sp.csr_array(mass.assemble(basis)) @ sp.diags_array(d)
    return d * spsolve(sp.csc_array(scaled), d * load(basis, u))


def _quintic(x):
    return x[..., 0] ** 5 - 2.0 * x[..., 0] ** 2 * x[..., 1] ** 3 + x[..., 1] + 0.5


def test_the_local_element_reproduces_a_quintic_where_scikit_fems_loses_digits():
    """Finding 1: scikit-fem's global monomials lose digits like h^-5."""
    mesh = box_mesh(UNIT_SQUARE, 32)
    ours = argyris_basis(mesh)
    stock = skfem.Basis(mesh, skfem.ElementTriArgyris(), intorder=11)
    vertices = np.asarray(mesh.p).T
    for basis, bound in [(ours, 1e-9), (stock, None)]:
        dofs = _project(basis, _quintic, 1 / 32)
        error = np.max(np.abs(dofs[basis.nodal_dofs[0]] - _quintic(vertices)))
        if bound is None:
            assert error > 1e-8  # the finding: at n = 32 the stock basis misses
        else:
            assert error < bound


def test_the_hessian_is_the_second_derivative_of_the_value():
    mesh = box_mesh(UNIT_SQUARE, 3)
    basis = argyris_basis(mesh)
    assert isinstance(basis.elem, ArgyrisElement)
    assert basis.N == 6 * 16 + 3 * 9 + 2 * 3
    dofs = np.random.default_rng(0).random(basis.N)
    solution = argyris_solution(basis, dofs)
    points = np.array([[0.31, 0.47], [0.8, 0.15]])  # inside cells, off their edges
    step = 1e-5
    for k in range(2):
        e = np.zeros(2)
        e[k] = step
        u, hessian = solution.u, solution.hessian
        assert hessian is not None
        second = (u(points + e) - 2 * u(points) + u(points - e)) / step**2
        np.testing.assert_allclose(second, hessian(points)[:, k, k], rtol=1e-4)
    # The cell quadrature's Hessian is the same polynomial's.
    field = basis.interpolate(dofs)
    assert isinstance(field, skfem.DiscreteField)
    at_quadrature = np.asarray(field.hess)
    x = np.moveaxis(np.asarray(basis.mapping.F(basis.X)), 0, -1)
    np.testing.assert_allclose(
        np.moveaxis(at_quadrature, (0, 1), (-2, -1))[:4],
        hessian(x[:4]),
        rtol=1e-9,
        atol=1e-9,
    )


def test_an_element_holds_the_bases_of_one_mesh():
    element = ArgyrisElement()
    skfem.Basis(box_mesh(UNIT_SQUARE, 2), element)
    with pytest.raises(ValueError, match="one mesh"):
        skfem.Basis(box_mesh(UNIT_SQUARE, 3), element)


def test_argyris_basis_refuses_a_curved_mesh():
    curved = skfem.MeshTri2.init_circle(1)
    with pytest.raises(TypeError, match="affine mesh of triangles"):
        argyris_basis(curved)


@pytest.mark.parametrize("n", [2, 5])
def test_the_trace_dofs_are_the_tangential_ones(n):
    basis = argyris_basis(box_mesh(Box((0.0, -1.0), (2.0, 1.0)), n))
    fixed = trace_dofs(basis)
    # 3 per boundary vertex, 5 at each of the 4 corners.
    assert len(fixed) == 3 * (4 * n - 4) + 5 * 4
    nodal = np.asarray(basis.nodal_dofs)
    corner = 0  # the vertex (0, -1)
    assert np.allclose(basis.mesh.p[:, corner], (0.0, -1.0))
    assert set(nodal[[0, 1, 2, 3, 5], corner]) <= set(fixed)
    assert nodal[4, corner] not in fixed  # u_xy is free at a corner
    side = next(  # a vertex inside the side x = 0
        v
        for v in range(basis.mesh.p.shape[1])
        if basis.mesh.p[0, v] == 0.0 and abs(basis.mesh.p[1, v]) < 1.0
    )
    assert {nodal[0, side], nodal[2, side], nodal[5, side]} <= set(fixed)
    assert not {nodal[1, side], nodal[3, side], nodal[4, side]} & set(fixed)
    assert not set(np.asarray(basis.facet_dofs)[0]) & set(fixed)


def test_trace_dofs_refuse_a_slanted_boundary():
    mesh = skfem.MeshTri(
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), np.array([[0], [1], [2]])
    )
    with pytest.raises(ValueError, match="parallel to the axes"):
        trace_dofs(argyris_basis(mesh))


def test_dof_scale_is_h_to_minus_the_order():
    basis = argyris_basis(box_mesh(UNIT_SQUARE, 2))
    scale = dof_scale(basis, 0.5)
    nodal = np.asarray(basis.nodal_dofs)
    for k, order in enumerate([0, 1, 1, 2, 2, 2]):
        assert np.all(scale[nodal[k]] == 0.5**-order)
    assert np.all(scale[np.asarray(basis.facet_dofs)[0]] == 2.0)


def test_the_trace_projection_reproduces_quintic_data():
    basis = argyris_basis(box_mesh(UNIT_SQUARE, 4))
    fixed = trace_dofs(basis)
    values = project_trace(
        boundary_basis(basis), _quintic, fixed, dof_scale(basis, 0.25)
    )
    dofs = np.zeros(basis.N)
    dofs[fixed] = values
    solution = argyris_solution(basis, dofs)
    t = np.linspace(0.0, 1.0, 7)
    edge = np.stack([t, np.zeros_like(t)], axis=-1)
    for points in (edge, edge[:, ::-1], 1.0 - edge, 1.0 - edge[:, ::-1]):
        np.testing.assert_allclose(solution.u(points), _quintic(points), atol=1e-11)


# The solution fields ------------------------------------------------------------


def test_the_solution_of_a_quartic_is_exact_everywhere():
    scheme, grid, trace = quartic_solve(0.0, 6)
    solution = scheme.solution(grid, trace.state)
    nodes = solution.nodes
    assert nodes.shape == (49, 2)
    np.testing.assert_allclose(solution.values, quartic(nodes), atol=1e-11)
    expected = np.zeros((len(nodes), 2, 2))
    expected[:, 0, 0] = 12.0 * nodes[:, 0] ** 2
    expected[:, 1, 1] = 2.0
    np.testing.assert_allclose(solution.node_hessian, expected, atol=1e-7)
    rng = np.random.default_rng(1)
    points = rng.random((20, 2))
    np.testing.assert_allclose(solution.u(points), quartic(points), atol=1e-11)
    hess = solution.hessian(points)
    assert hess.shape == (20, 2, 2)
    np.testing.assert_allclose(hess[:, 0, 0], 12.0 * points[:, 0] ** 2, atol=1e-8)
    np.testing.assert_allclose(hess[:, 0, 1], 0.0, atol=1e-8)
    assert solution.interior.sum() == 25
    assert solution.unknowns == len(grid.free)
    assert solution.info == {"mesh_size": 1.0 / 6}


def test_argyris_solution_refuses_other_elements_and_a_wrong_size():
    mesh = box_mesh(UNIT_SQUARE, 2)
    with pytest.raises(TypeError, match="Argyris"):
        argyris_solution(skfem.Basis(mesh, skfem.ElementTriP2()), np.zeros(25))
    with pytest.raises(ValueError, match="shape"):
        argyris_solution(argyris_basis(mesh), np.zeros(3))


# The scheme ------------------------------------------------------------------


@pytest.mark.parametrize("epsilon", [0.0, 0.01, 0.6])
def test_the_scheme_solves_the_quartic_to_rounding(epsilon):
    scheme, grid, trace = quartic_solve(epsilon, 8)
    assert trace.converged
    solution = scheme.solution(grid, trace.state)
    np.testing.assert_allclose(solution.values, quartic(solution.nodes), atol=1e-11)


def test_the_scheme_solves_the_quartic_on_another_box():
    box = Box((-0.5, 0.0), (1.0, 1.0))
    scheme, grid, trace = quartic_solve(0.02, 6, domain=box)
    assert grid.h == pytest.approx(0.25)
    solution = scheme.solution(grid, trace.state)
    np.testing.assert_allclose(solution.values, quartic(solution.nodes), atol=1e-10)


def test_newton_converges_quadratically_at_each_level():
    _, _, trace = quartic_solve(0.01, 8)
    # From 0.75 to 0.01 the schedule has 7 levels, then the target: at most 6
    # steps each, the last one below tol.
    assert len(trace.info["levels"]) == 8
    assert all(level["iterations"] <= 6 for level in trace.info["levels"])
    assert trace.history[-1] <= 1e-8


def test_newton_converges_quadratically_at_each_level_on_t1():
    """The same on T1, whose ``u_xy`` does not vanish (issue #137).

    The quartic's ``u_xy = 0`` hides a Jacobian that drops the cross terms
    ``u_xy w_xy`` of the cofactor; here each level takes 3 or 4 steps.
    """
    scheme = ArgyrisMoment(n=8, epsilon=0.01)
    grid = scheme.discretize(T1)
    trace = MomentContinuation(scheme=scheme).run(T1, grid, ())
    assert len(trace.info["levels"]) == 8
    assert all(level["iterations"] <= 6 for level in trace.info["levels"])
    assert trace.history[-1] <= 1e-8


def test_the_jacobian_is_the_derivative_of_the_residual():
    problem = quartic_problem(0.05)
    scheme = ArgyrisMoment(n=4, epsilon=0.05)
    grid = scheme.discretize(problem)
    rng = np.random.default_rng(2)
    v = scheme.start(grid) + 0.1 * rng.standard_normal(len(grid.free))
    direction = rng.standard_normal(len(grid.free))
    for epsilon in (0.05, 0.0):
        jacobian = scheme.jacobian(grid, v, epsilon)
        t = 1e-6
        difference = (
            scheme.residual(grid, v + t * direction, epsilon)
            - scheme.residual(grid, v - t * direction, epsilon)
        ) / (2 * t)
        np.testing.assert_allclose(
            jacobian @ direction, difference, atol=1e-6 * np.max(np.abs(difference))
        )


def test_the_methods_boundary_condition_is_laplace_u_equal_to_eps():
    """With no ``laplacian`` the boundary term is that of ``laplace u = eps``."""
    problem = quartic_problem(0.1)
    scheme = ArgyrisMoment(n=4, epsilon=0.1)
    grid = scheme.discretize(problem)
    rng = np.random.default_rng(3)
    v = rng.standard_normal(len(grid.free))
    for epsilon in (0.1, 0.3):
        constant = scheme.discretize(
            problem, laplacian=lambda x, e=epsilon: np.full(x.shape[:-1], e)
        )
        residual = scheme.residual(grid, v, epsilon)
        np.testing.assert_allclose(
            residual,
            scheme.residual(constant, v, epsilon),
            atol=1e-12 * np.max(np.abs(residual)),
        )
    assert grid.moment_is_epsilon and not constant.moment_is_epsilon


def test_the_boundary_term_enters_the_residual_with_its_sign():
    """``-eps (lap u, lap v) + (det, v) = (f, v) - eps <phi, dv/dnu>``, term by term."""
    problem = quartic_problem(0.2)
    scheme = ArgyrisMoment(n=3, epsilon=0.2)
    grid = scheme.discretize(problem)
    v = np.zeros(len(grid.free))
    x = grid.dofs(v)
    from maesolvers.fem.argyris import monge_ampere_vector

    expected = (
        -0.2 * (grid.bilaplacian @ x)
        + monge_ampere_vector(grid.basis, x)[grid.free]
        - grid.load
        + 0.2 * 0.2 * grid.moment
    )
    np.testing.assert_allclose(
        scheme.residual(grid, v, 0.2),
        grid.scale * expected,
        atol=1e-12 * np.max(np.abs(grid.scale * expected)),
    )
    assert np.max(np.abs(grid.moment)) > 0.1


@pytest.mark.parametrize(
    ("n", "box", "h"), [(8, UNIT_SQUARE, 1 / 8), (4, Box((0.0, 0.0), (2.0, 1.0)), 0.5)]
)
def test_the_default_eps_is_h_squared(n, box, h):
    scheme = ArgyrisMoment(n=n)
    grid = scheme.discretize(quartic_problem(0.0, box))
    assert grid.h == h
    assert scheme.regularization(grid) == pytest.approx(h**2)
    given = ArgyrisMoment(n=n, epsilon=0.3)
    assert given.regularization(given.discretize(quartic_problem(0.0, box))) == 0.3


def test_the_start_solves_the_poisson_equation():
    """``laplace u = 2 sqrt f``: for T25, ``2 sqrt(24) x``, whose solution is cubic."""

    def u(x: np.ndarray) -> np.ndarray:
        return 2.0 * np.sqrt(24.0) * x[..., 0] ** 3 / 6.0 + x[..., 1]

    problem = Problem(
        "cubic", UNIT_SQUARE, lambda x: 24.0 * x[..., 0] ** 2, Dirichlet(u), exact=u
    )
    scheme = ArgyrisMoment(n=4)
    grid = scheme.discretize(problem)
    solution = scheme.solution(grid, scheme.start(grid))
    assert solution.nodes is not None and solution.values is not None
    np.testing.assert_allclose(solution.values, u(solution.nodes), atol=1e-10)


def test_rhs_reads_f_at_the_free_degrees_of_freedom():
    """``f`` at a vertex for its value and derivatives, at an edge's midpoint for ``u_n``.

    Off the default path (``MomentContinuation`` does not call it), as the
    right-hand side that ``Newton`` and ``PoissonIteration`` read (issue #137).
    """

    def f(x: np.ndarray) -> np.ndarray:
        return 1.0 + x[..., 0] + 3.0 * x[..., 1] ** 2

    problem = Problem("f", UNIT_SQUARE, f, Dirichlet(quartic), exact=quartic)
    scheme = ArgyrisMoment(n=3)
    grid = scheme.discretize(problem)
    basis, mesh = grid.basis, grid.basis.mesh
    nodal, facet = np.asarray(basis.nodal_dofs), np.asarray(basis.facet_dofs)
    location = np.full((basis.N, 2), np.nan)
    location[nodal] = mesh.p.T  # the six degrees of freedom of each vertex
    location[facet[0]] = mesh.p[:, mesh.facets].mean(axis=1).T
    assert np.isin(nodal, grid.free).any() and np.isin(facet, grid.free).any()
    np.testing.assert_allclose(
        scheme.rhs(grid), f(location[grid.free]), rtol=0, atol=1e-14
    )


def test_the_scheme_supports_2d_boxes_with_dirichlet_data_only():
    scheme = ArgyrisMoment()
    assert scheme.supports(T1) and scheme.supports(T25)
    assert not scheme.supports(T8)  # a disk
    assert not scheme.supports(T9)  # 3D
    assert not scheme.supports(T12)  # transport


@pytest.mark.parametrize(("name", "value"), [("n", 1), ("epsilon", -1e-3)])
def test_the_scheme_checks_its_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        ArgyrisMoment(**{name: value})


# The iteration ---------------------------------------------------------------


def test_the_continuation_descends_the_schedule_above_the_target():
    grid = ArgyrisMoment(n=4, epsilon=0.01).discretize(T1)
    iteration = MomentContinuation(scheme=ArgyrisMoment(n=4, epsilon=0.01))
    assert iteration.epsilons(grid) == (
        0.75,
        0.5,
        0.1,
        0.075,
        0.05,
        0.025,
        0.0125,
        0.01,
    )
    alone = MomentContinuation(scheme=ArgyrisMoment(n=4, epsilon=0.01), schedule=())
    assert alone.epsilons(grid) == (0.01,)
    bigger = ArgyrisMoment(n=4, epsilon=1.0)
    assert MomentContinuation(scheme=bigger).epsilons(bigger.discretize(T1)) == (1.0,)
    listed = ArgyrisMoment(n=4, epsilon=0.075)  # a target in the schedule, once
    assert MomentContinuation(scheme=listed).epsilons(listed.discretize(T1)) == (
        0.75,
        0.5,
        0.1,
        0.075,
    )


@pytest.mark.parametrize("schedule", [(0.5, 0.5), (0.1, 0.5), (0.5, 0.0), (0.5, -1.0)])
def test_the_schedule_must_decrease_and_stay_positive(schedule):
    with pytest.raises(ValueError, match="schedule"):
        MomentContinuation(scheme=ArgyrisMoment(), schedule=schedule)


def test_each_level_starts_from_the_one_before():
    """``u = |x|^2 / 2 + (x^3 - 3 x y^2) / 10`` has ``laplace^2 u = 0``: every level's solution."""

    def u(x: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum(x**2, axis=-1) + 0.1 * (
            x[..., 0] ** 3 - 3.0 * x[..., 0] * x[..., 1] ** 2
        )

    def f(x):
        return 1.0 - 0.36 * np.sum(x**2, axis=-1)

    problem = Problem("cubic", UNIT_SQUARE, f, Dirichlet(u), exact=u)
    scheme = ArgyrisMoment(n=4, epsilon=0.0)
    grid = scheme.discretize(problem, laplacian=lambda x: np.full(x.shape[:-1], 2.0))
    iteration = MomentContinuation(scheme=scheme, schedule=(0.5, 0.1))
    levels = list(iteration.levels(problem, grid))
    assert [e for e, _ in levels] == [0.5, 0.1, 0.0]
    assert levels[0][1].iterations >= 2
    # From the second level on, the start is the level's solution: one step
    # that changes nothing.
    assert [t.iterations for _, t in levels[1:]] == [1, 1]
    solution = scheme.solution(grid, levels[-1][1].state)
    assert solution.nodes is not None and solution.values is not None
    np.testing.assert_allclose(solution.values, u(solution.nodes), atol=1e-10)


def test_the_levels_stop_at_the_first_that_does_not_converge():
    problem = quartic_problem(0.0)
    scheme = ArgyrisMoment(n=4, epsilon=0.0)
    grid = scheme.discretize(problem, laplacian=quartic_laplacian)
    iteration = MomentContinuation(scheme=scheme, schedule=(0.5, 0.1), max_iter=1)
    levels = list(iteration.levels(problem, grid))
    assert len(levels) == 1 and not levels[0][1].converged
    trace = iteration.run(problem, grid, ())
    assert not trace.converged and trace.info["stop"] == "max_iter"
    assert trace.info["levels"] == (
        {"epsilon": 0.5, "iterations": 1, "converged": False},
    )


@pytest.mark.parametrize("broken", ["residual", "jacobian"])
def test_a_step_that_is_not_finite_stops_as_diverged(monkeypatch, broken):
    problem = quartic_problem(0.0)
    scheme = ArgyrisMoment(n=3, epsilon=0.0)
    grid = scheme.discretize(problem)
    iteration = MomentContinuation(scheme=scheme, schedule=(0.5,))
    size = len(grid.free)
    if broken == "residual":  # an overflow
        monkeypatch.setattr(
            ArgyrisMoment, "residual", lambda self, grid, v, e: np.full(size, np.inf)
        )
    else:  # a singular Jacobian
        monkeypatch.setattr(
            ArgyrisMoment,
            "jacobian",
            lambda self, grid, v, e: sp.csc_array((size, size)),
        )
    trace = iteration.run(problem, grid, ())
    assert trace.iterations == 0 and not trace.converged
    assert trace.info["stop"] == "diverged"
    assert len(trace.info["levels"]) == 1


def test_the_callbacks_see_every_step_numbered_across_levels():
    class Record(Callback):
        def __init__(self):
            self.steps = []

        def on_step_end(self, solver, step, metrics):
            self.steps.append((step, metrics["epsilon"], metrics["update"]))

    record = Record()
    result = FEVanishingMoment(n=4, schedule=(0.5, 0.1)).solve(T1, callbacks=[record])
    steps = [s for s, _, _ in record.steps]
    assert steps == list(range(1, result.info["iterations"] + 1))
    epsilons = [e for _, e, _ in record.steps]
    assert epsilons[0] == 0.5 and epsilons[-1] == pytest.approx(1 / 16)
    assert [u for _, _, u in record.steps] == list(result.info["history"])


def test_the_step_measure_is_the_largest_change_of_a_scaled_unknown():
    problem = quartic_problem(0.1)
    scheme = ArgyrisMoment(n=3, epsilon=0.1)
    grid = scheme.discretize(problem)
    iteration = MomentContinuation(scheme=scheme)
    v = scheme.start(grid)
    step = iteration.step(problem, Level(grid, 0.1), v)
    assert step is not None
    new, change = step
    assert change == pytest.approx(np.max(np.abs(new - v)))
    assert not iteration.converged(problem, Level(grid, 0.1), 2e-8)
    assert iteration.converged(problem, Level(grid, 0.1), 1e-8)


# The preset ------------------------------------------------------------------


def test_the_preset_is_the_continuation_on_the_scheme():
    preset = FEVanishingMoment(n=6, epsilon=1e-3, tol=1e-9, max_iter=7)
    assert preset.scheme == ArgyrisMoment(n=6, epsilon=1e-3)
    assert preset.schedule == PAPER_SCHEDULE
    assert (preset.max_iter, preset.tol) == (7, 1e-9)
    assert (FEVanishingMoment().max_iter, FEVanishingMoment().tol) == (20, 1e-8)
    assert preset.hparams["init_args"] == {
        "n": 6,
        "epsilon": 1e-3,
        "schedule": PAPER_SCHEDULE,
        "max_iter": 7,
        "tol": 1e-9,
    }
    assert FEVanishingMoment().scheme == ArgyrisMoment(n=32, epsilon=None)
    assert SOLVERS["FEVanishingMoment"] is FEVanishingMoment


def test_the_preset_solves_t1_through_result_and_evaluate():
    result = FEVanishingMoment(n=6).solve(T1)
    info = result.info
    assert info["converged"] and info["stop"] == "converged"
    assert info["epsilon"] == pytest.approx(1 / 36)
    assert [level["epsilon"] for level in info["levels"]] == [
        0.75,
        0.5,
        0.1,
        0.075,
        0.05,
        pytest.approx(1 / 36),
    ]
    assert info["iterations"] == sum(level["iterations"] for level in info["levels"])
    assert info["unknowns"] == 6 * 49 + 3 * 36 + 2 * 6 - (12 * 6 + 8)
    metrics = evaluate(result)
    # At eps = 1/36 the regularised solution is about 0.05 from T1's.
    assert 0.01 < metrics["max"] < 0.1
    assert metrics["max_grid"] < 0.1


def test_the_error_falls_with_eps_and_vanishes_with_it():
    errors = [
        evaluate(FEVanishingMoment(n=6, epsilon=e).solve(T1))["max"]
        for e in (0.1, 0.01, 0.0)
    ]
    assert errors[0] > 3 * errors[1] > 3 * errors[2]
    assert errors[2] < 1e-6  # eps = 0: the Galerkin form of det D^2 u = f


def test_the_preset_refuses_what_its_scheme_does_not_support():
    preset = FEVanishingMoment(n=4)
    for problem in (T8, T9, T12):
        assert not preset.supports(problem)
        with pytest.raises(UnsupportedProblemError):
            preset.solve(problem)


def test_a_result_reruns_from_its_hparams():
    pytest.importorskip("jsonargparse")
    from maesolvers import from_config

    solver = FEVanishingMoment(n=4, epsilon=0.05, schedule=(0.5,))
    rebuilt = from_config(solver.solve(T1).hparams)
    assert rebuilt == solver
    composed = MomentContinuation(
        scheme=ArgyrisMoment(n=4, epsilon=0.05), schedule=(0.5,)
    )
    assert from_config(composed.hparams) == composed
    assert isinstance(rebuilt, FEVanishingMoment)
    assert dataclasses.asdict(rebuilt.scheme) == {"n": 4, "epsilon": 0.05}
