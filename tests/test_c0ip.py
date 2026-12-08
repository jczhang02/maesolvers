"""The C0 interior penalty method (issue #37): the assembly, the iteration, the preset.

The parts against values computed here independently of their code:

- the exact second derivatives that the elements add to scikit-fem's, on
  every monomial of their degree, on a square, a disk and a cube;
- the interior facets seen from both sides, which the jump terms need;
- the residual: zero at the interpolant of a quadratic solution (the patch
  test), and its Jacobian against central differences at a rough iterate;
- the Jacobian at a quadratic: Nitsche's matrix for
  ``-div(cof(D^2 u) grad .)``, assembled here (the paper's Remark 2.2);
- the moment matrix: symmetric, positive semidefinite with the affine
  functions as its kernel, and consistent with ``laplace^2`` on the basis
  functions away from the boundary, which needs its facet terms, and linear
  in the penalty through the gradient jumps on the interior facets.

Then Newton's method: quadratic convergence from the exact interpolant, its
relative step, the order of the error, the stages of the continuation (the
last one decides whether a run converged), and the preset's parameters,
support and configuration.
"""

import dataclasses
import itertools

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from maesolvers import (  # noqa: E402
    SOLVERS,
    T1,
    T2,
    T3,
    T8,
    T9,
    T10,
    T12,
    T26,
    T27,
    T28,
    Box,
    Dirichlet,
    Disk,
    Ellipse,
    Newton,
    Problem,
    Standard9,
    T26b,
    UnsupportedProblemError,
    from_config,
)
from maesolvers.fem import C0IP, FEC0IP, MomentNewton, box_mesh, disk_mesh  # noqa: E402
from maesolvers.fem import penalty as P  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402

pytestmark = pytest.mark.fem

RNG = np.random.default_rng(0)
MESHES = {
    "square": lambda: box_mesh(Box((0.0, 0.0), (1.0, 1.0)), 3),
    "disk": lambda: disk_mesh(Disk((0.2, -0.1), 1.3), 4),
    "cube": lambda: box_mesh(Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 2),
}
CASES = [
    (name, k)
    for name in MESHES
    for (d, k) in sorted(P.ELEMENTS)
    if d == (3 if name == "cube" else 2)
]


def _monomial(e):
    return lambda x: np.prod(x ** np.asarray(e), axis=-1)


def _monomial_hessian(e, x):
    d = len(e)
    out = np.zeros((d, d, *x.shape[:-1]))
    for a in range(d):
        for b in range(d):
            f = list(e)
            first = f[a]
            f[a] -= 1
            second = f[b]
            f[b] -= 1
            if first > 0 and second > 0:
                out[a, b] = first * second * np.prod(x ** np.asarray(f), axis=-1)
    return out


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_the_elements_have_the_exact_hessian_of_every_monomial(mesh, k):
    mesh = MESHES[mesh]()
    element = P.ELEMENTS[(mesh.dim(), k)]()
    basis = skfem.Basis(mesh, element, intorder=2 * k + 2)
    x = np.moveaxis(np.asarray(basis.global_coordinates()), 0, -1)
    assert len(P.exponents(mesh.dim(), k)) == basis.Nbfun
    for e in P.exponents(mesh.dim(), k):
        field = basis.interpolate(_monomial(e)(np.asarray(basis.doflocs).T))
        assert np.allclose(field.hess, _monomial_hessian(e, x), atol=1e-9)
        assert np.allclose(field, _monomial(e)(x), atol=1e-12)


def test_the_second_derivative_table_refuses_an_incomplete_element():
    with pytest.raises(ValueError, match="Lagrange"):
        P.second_derivative_table(skfem.ElementQuad2)


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_both_sides_of_an_interior_facet_meet(mesh, k):
    disc = P.Discretization(MESHES[mesh](), k, 100.0, _one, _zero)
    side0, side1 = disc.inner
    x = RNG.standard_normal(disc.size)
    u0, u1 = P._trace(side0, x), P._trace(side1, x)
    points = np.asarray(side0.global_coordinates())
    assert np.allclose(points, side1.global_coordinates())
    assert np.allclose(side0.normals, side1.normals)
    # The normal points out of the side-0 cell.
    mesh = side0.mesh
    centroid = mesh.p[:, mesh.t[:, side0.tind]].mean(axis=1)
    outward = np.einsum("ifq,if->fq", side0.normals, points.mean(axis=-1) - centroid)
    assert np.all(outward > 0)
    # A continuous function: equal traces, a gradient jump along the normal.
    assert np.allclose(u0, u1, atol=1e-12)
    jump = np.asarray(u0.grad - u1.grad)
    normal = np.einsum("ifq,ifq->fq", jump, side0.normals)
    assert np.allclose(jump, normal * side0.normals, atol=1e-10)
    assert np.max(np.abs(normal)) > 1e-3


def test_the_penalty_reads_the_facets_diameters():
    mesh = box_mesh(Box((0.0, 0.0), (2.0, 1.0)), 2)  # cells 1 by 1/2
    disc = P.Discretization(mesh, 2, 100.0, _one, _zero)
    corners = mesh.p[:, mesh.facets[:, disc.outer.find]]
    lengths = np.linalg.norm(corners[:, 0] - corners[:, 1], axis=0)
    assert np.allclose(disc.outer_he, lengths[:, None])
    assert sorted(set(np.round(lengths, 12))) == [0.5, 1.0]
    cube = box_mesh(Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 1)
    diameters = P._facet_diameters(cube, np.arange(cube.facets.shape[1]))
    corners = cube.p[:, cube.facets]  # (3, 3, facets)
    longest = np.max(
        [
            np.linalg.norm(corners[:, i] - corners[:, j], axis=0)
            for i, j in ((0, 1), (0, 2), (1, 2))
        ],
        axis=0,
    )
    assert np.allclose(diameters, longest)
    assert sorted(set(np.round(diameters, 12))) == [
        np.round(np.sqrt(2.0), 12),
        np.round(np.sqrt(3.0), 12),
    ]


def _one(x):
    return np.ones(x.shape[:-1])


def _zero(x):
    return np.zeros(x.shape[:-1])


def _quadratic(dim):
    """A convex quadratic with all its coefficients nonzero, and its Hessian."""
    m = RNG.standard_normal((dim, dim))
    m = m @ m.T + dim * np.eye(dim)
    c = RNG.standard_normal(dim)
    return m, lambda x: 0.5 * np.einsum("...i,ij,...j->...", x, m, x) + x @ c + 0.3


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_the_residual_vanishes_at_a_quadratic_solution(mesh, k):
    m, u = _quadratic(3 if mesh == "cube" else 2)
    f = np.linalg.det(m)
    disc = P.Discretization(
        MESHES[mesh](), k, 100.0, lambda x: np.full(x.shape[:-1], f), u
    )
    assert np.max(np.abs(disc.residual(disc.interpolate(u)))) < 1e-10 * f
    # and not at a different one, nor with other data
    assert np.max(np.abs(disc.residual(disc.interpolate(u) + 0.01))) > 1e-3
    other = P.Discretization(
        MESHES[mesh](), k, 100.0, lambda x: np.full(x.shape[:-1], f), _zero
    )
    assert np.max(np.abs(other.residual(disc.interpolate(u)))) > 1e-3


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_the_jacobian_is_the_derivative_of_the_residual(mesh, k):
    dim = 3 if mesh == "cube" else 2
    _, u = _quadratic(dim)

    def g(x):
        return u(x) + 0.1 * np.sin(3.0 * x[..., 0])

    def f(x):
        return 1.0 + x[..., 0] ** 2

    disc = P.Discretization(MESHES[mesh](), k, 100.0, f, g)
    x = disc.interpolate(u) + 0.05 * RNG.standard_normal(disc.size)
    direction = RNG.standard_normal(disc.size)
    t = 1e-6
    central = (disc.residual(x + t * direction) - disc.residual(x - t * direction)) / (
        2 * t
    )
    error = np.max(np.abs(disc.jacobian(x) @ direction - central))
    assert error < 1e-7 * np.max(np.abs(central))


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_the_jacobian_at_a_quadratic_is_nitsches_matrix(mesh, k):
    """Remark 2.2: at u the linearisation is Nitsche's method for -div(cof grad)."""
    dim = 3 if mesh == "cube" else 2
    m, u = _quadratic(dim)
    f = np.linalg.det(m)
    sigma = 70.0
    disc = P.Discretization(
        MESHES[mesh](), k, sigma, lambda x: np.full(x.shape[:-1], f), u
    )
    c = np.linalg.det(m) * np.linalg.inv(m)  # cof of a symmetric matrix

    @skfem.BilinearForm
    def stiffness(du, v, w):
        return np.einsum("ij,i...,j...->...", c, du.grad, v.grad)

    @skfem.BilinearForm
    def nitsche(du, v, w):
        flux_u = np.einsum("i...,ij,j...->...", w.n, c, du.grad)
        flux_v = np.einsum("i...,ij,j...->...", w.n, c, v.grad)
        return -flux_u * v - flux_v * du + sigma / w["he"] * du * v

    expected = stiffness.assemble(disc.basis) + nitsche.assemble(
        disc.outer, he=disc.outer_he
    )
    jacobian = disc.jacobian(disc.interpolate(u))
    assert abs(jacobian - expected).max() < 1e-9 * abs(expected).max()


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_the_moment_matrix_is_a_biharmonic_form(mesh, k):
    mesh = MESHES[mesh]()
    dim = mesh.dim()
    disc = P.Discretization(mesh, k, 100.0, _one, _zero)
    a = disc.moment()
    assert abs(a - a.T).max() < 1e-10 * abs(a).max()
    assert disc.moment() is a  # assembled once
    if disc.size <= 400:
        eigenvalues = np.linalg.eigvalsh(a.toarray())
        scale = eigenvalues[-1]
        assert np.sum(np.abs(eigenvalues) < 1e-11 * scale) == dim + 1
        assert eigenvalues[0] > -1e-11 * scale
    for affine in (_one, lambda x: x[..., 0] - 2.0 * x[..., -1]):
        assert np.max(np.abs(a @ disc.interpolate(affine))) < 1e-9 * abs(a).max()


def test_the_moment_matrix_is_consistent_with_the_bilaplacian():
    """``A_h(u, v) = int laplace^2 u v`` for a smooth ``u`` and ``v`` away from the boundary.

    With quartic elements a quartic ``u`` is its own interpolant, so the
    identity is exact; it holds only with the facet terms, since ``v`` has
    gradient jumps on the interior facets.
    """
    mesh = box_mesh(Box((0.0, 0.0), (1.0, 1.0)), 4)
    disc = P.Discretization(mesh, 4, 100.0, _one, _zero)

    def u(x):
        return x[..., 0] ** 4 + 2.0 * x[..., 0] ** 2 * x[..., 1] ** 2 - x[..., 1] ** 3

    bilaplacian = 24.0 + 2.0 * 2.0 * 4.0  # u_xxxx + 2 u_xxyy + u_yyyy

    @skfem.LinearForm
    def mass(v, w):
        return v

    integrals = np.asarray(mass.assemble(disc.basis))
    boundary_cells = np.unique(mesh.f2t[0, mesh.boundary_facets()])
    near = np.unique(disc.basis.element_dofs[:, boundary_cells])
    away = np.setdiff1d(np.arange(disc.size), near)
    assert len(away) > 50
    product = disc.moment() @ disc.interpolate(u)
    assert np.allclose(product[away], bilaplacian * integrals[away], atol=1e-8)


@pytest.mark.parametrize(("problem", "sigma"), [(T1, 100.0), (T9, 150.0)])
def test_the_moment_matrix_reads_the_penalty(problem, sigma):
    """``A_h`` at two penalties differs by their difference times the jump term.

    The preset's grid carries the papers' penalty in the problem's dimension,
    and its ``A_h`` is that of a discretisation at another penalty plus the
    difference times ``sum_e int_e [[d_n u]] [[d_n v]] / h_e`` over the
    interior facets, assembled here.
    """
    grid = FEC0IP(n=2).setup(problem)
    assert grid.penalty == sigma
    other = P.Discretization(grid.basis.mesh, 2, 40.0, _one, _zero)

    @skfem.BilinearForm
    def normal_derivatives(du, v, w):
        return (
            np.einsum("i...,i...->...", du.grad, w.n)
            * np.einsum("i...,i...->...", v.grad, w.n)
            / w["he"]
        )

    sides = ((0, 1.0), (1, -1.0))
    jumps = sum(
        s
        * t
        * normal_derivatives.assemble(grid.inner[a], grid.inner[b], he=grid.inner_he)
        for (a, s), (b, t) in itertools.product(sides, repeat=2)
    )
    assert abs(jumps).max() > 1.0
    difference = grid.moment() - other.moment()
    expected = (sigma - 40.0) * jumps
    assert abs(difference - expected).max() < 1e-10 * abs(expected).max()


@pytest.mark.parametrize(("mesh", "k"), CASES)
def test_boundary_data_of_degree_2k_enter_the_residual_exactly(mesh, k):
    """The facets' quadrature, of order ``3k``, integrates the data ``g`` exactly.

    ``g`` enters the residual only through the boundary terms
    ``int_e (cof(D^2 u_h) grad v . n) g - sigma / h_e int_e g v``, whose
    integrands have degree at most ``3k`` for a quadratic ``u_h`` and a ``g`` of
    degree ``2k``; they are assembled here at a far higher order. A facet
    quadrature of order ``2k``, which still integrates the polynomial parts of
    the residual exactly at every degree here, misses them by about ``1e-6``
    to ``1e-4`` (#145).
    """
    mesh = MESHES[mesh]()
    dim = mesh.dim()
    m, u = _quadratic(dim)
    direction = np.array([0.7, -1.1, 0.9][:dim])

    def g(x):
        return (0.4 + x @ direction) ** (2 * k)

    with_data = P.Discretization(mesh, k, 100.0, _one, g)
    without = P.Discretization(mesh, k, 100.0, _one, _zero)
    x = with_data.interpolate(u)
    measured = with_data.residual(x) - without.residual(x)
    c = np.linalg.det(m) * np.linalg.inv(m)  # cof of the constant Hessian

    @skfem.LinearForm
    def data(v, w):
        flux = np.einsum("i...,ij,j...->...", w.n, c, v.grad)
        value = g(np.moveaxis(np.asarray(w.x), 0, -1))
        return flux * value - 100.0 / w["he"] * value * v

    fine = skfem.FacetBasis(
        mesh,
        with_data.basis.elem,
        intorder=30 if dim == 2 else 19,
        dofs=with_data.basis.dofs,
    )
    he = np.repeat(
        P._facet_diameters(mesh, fine.find)[:, None], fine.X.shape[-1], axis=1
    )
    expected = np.asarray(data.assemble(fine, he=he))
    assert np.max(np.abs(expected)) > 1.0
    assert np.max(np.abs(measured - expected)) < 1e-11 * np.max(np.abs(expected))


def test_the_discretisation_refuses_a_curved_mesh_and_a_missing_degree():
    with pytest.raises(TypeError, match="affine"):
        P.Discretization(skfem.MeshTri2.init_circle(1), 2, 100.0, _one, _zero)
    with pytest.raises(ValueError, match="degree 3 in 3D"):
        P.Discretization(MESHES["cube"](), 3, 100.0, _one, _zero)


def test_the_poisson_start_meets_the_data_and_has_the_laplacian():
    m, u = _quadratic(2)
    f = np.linalg.det(m)
    mesh = box_mesh(Box((0.0, 0.0), (1.0, 1.0)), 4)
    # u is a solution when its Hessian is a multiple of the identity
    disc = P.Discretization(
        mesh, 2, 100.0, lambda x: np.full(x.shape[:-1], 4.0), _squared
    )
    assert np.allclose(disc.poisson(), disc.interpolate(_squared), atol=1e-12)
    other = P.Discretization(mesh, 2, 100.0, lambda x: np.full(x.shape[:-1], f), u)
    start = other.poisson()
    boundary = disc.basis.get_dofs().flatten()
    assert np.allclose(start[boundary], other.interpolate(u)[boundary])
    assert not np.allclose(start, other.interpolate(u), atol=1e-3)


def _squared(x):
    return np.sum(x**2, axis=-1)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_poisson_start_solves_as_the_scheme_says_and_reports_it(dim):
    box = Box((0.0,) * dim, (1.0,) * dim)
    problem = Problem("start", box, _one, Dirichlet(_squared), note="")
    n = 4 if dim == 2 else 2
    direct = MomentNewton(scheme=C0IP(n=n), epsilons=(0.0,), max_iter=1)
    grid = direct.setup(problem)
    reference = grid.poisson()
    assert grid.poisson_report == {"solver": "direct"}  # "auto" on a small mesh
    for solver in ("cg-jacobi", "cg-ilu"):
        scheme = C0IP(n=n, poisson_solver=solver, poisson_rtol=1e-12)
        grid = scheme.discretize(problem)
        assert grid.poisson_report is None
        np.testing.assert_allclose(grid.poisson(), reference, rtol=0, atol=1e-9)
        report = grid.poisson_report
        assert report["solver"] == solver and report["rtol"] == 1e-12
        assert report["converged"] and report["residual"] < 1e-11  # rtol, to rounding
    loose = C0IP(n=n, poisson_solver="cg-jacobi", poisson_rtol=1e-2).discretize(problem)
    loose.poisson()
    assert 1e-12 < loose.poisson_report["residual"] < 1.01e-2


def test_a_result_from_the_poisson_start_records_its_solve():
    scheme = C0IP(n=4, poisson_solver="cg-jacobi")
    result = MomentNewton(scheme=scheme, epsilons=(0.0,), max_iter=1).solve(T1)
    assert result.info["poisson"]["solver"] == "cg-jacobi"
    assert result.info["poisson"]["rtol"] == 1e-10
    assert result.info["poisson"]["converged"]
    assert FEC0IP(n=4, epsilons=(0.0,), max_iter=1).solve(T1).info["poisson"] == {
        "solver": "direct"
    }
    quadratic = FEC0IP(n=4, epsilons=(0.0,), max_iter=1, start="quadratic")
    assert "poisson" not in quadratic.solve(T1).info


def test_the_scheme_checks_its_poisson_solve():
    from typing import get_args

    from maesolvers.fem import c0ip
    from maesolvers.fem.linear import POISSON_SOLVERS

    assert get_args(c0ip.PoissonSolve) == POISSON_SOLVERS
    with pytest.raises(ValueError, match="poisson_solver must be one of"):
        C0IP(poisson_solver="lu")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="poisson_rtol"):
        C0IP(poisson_rtol=0.0)
    assert type(C0IP(poisson_rtol=np.float64(1e-6)).poisson_rtol) is float
    assert FEC0IP().scheme.poisson_solver == "auto"
    assert "poisson_solver" not in FEC0IP().hparams["init_args"]


# The iteration and the preset


def test_newton_converges_quadratically_from_the_solution():
    solver = FEC0IP(n=8)
    grid = solver.setup(T1)
    exact = T1.exact
    assert exact is not None
    x = solver.scheme.interpolate(grid, exact)
    steps = []
    for _ in range(4):
        stepped = solver.newton_step(grid, x, 0.0)
        assert stepped is not None
        x, step = stepped
        steps.append(step)
    assert steps[0] < 1e-3
    assert steps[1] < 1e3 * steps[0] ** 2 and steps[2] < 1e3 * steps[1] ** 2
    assert steps[3] < 1e-12


def test_the_error_falls_with_the_cube_of_h_on_t1():
    errors = [evaluate(FEC0IP(n=n, epsilons=(0.0,)).solve(T1))["max"] for n in (8, 16)]
    assert errors[0] < 1e-3
    assert 5.0 < errors[0] / errors[1] < 10.0


def test_a_run_reports_its_stages_and_converges_on_every_one():
    result = FEC0IP(n=6).solve(T3)
    stages = result.info["stages"]
    assert [s["epsilon"] for s in stages] == [1e-2, 1e-4, 1e-6, 0.0]
    assert [s["epsilon"] for s in FEC0IP(n=2).solve(T9).info["stages"]] == [
        1e-1,
        1e-3,
        1e-5,
        1e-7,
        0.0,
    ]
    assert all(s["converged"] for s in stages)
    info = result.info
    assert info["iterations"] == sum(s["iterations"] for s in stages)
    assert len(info["history"]) == info["iterations"]
    assert info["converged"] and info["stop"] == "converged"
    assert info["unknowns"] == FEC0IP(n=6).setup(T3).size
    assert evaluate(result)["max"] < 1e-2


def test_a_stage_solves_the_regularised_equations():
    """A stage at eps > 0 ends at a root of eps A_h u + F_h(u), not of F_h."""
    solver = FEC0IP(n=6, epsilons=(1e-2,))
    grid = solver.setup(T1)
    trace = solver.run(T1, grid, ())
    assert trace.converged
    x = trace.state
    scale = np.max(np.abs(grid.residual(x)))
    assert scale > 1e-4
    assert np.max(np.abs(grid.residual(x) + 1e-2 * (grid.moment() @ x))) < 1e-8 * scale


@pytest.mark.parametrize(("degree", "bound"), [(3, 4e-4), (4, 7e-5)])
def test_cubic_and_quartic_elements_solve_t1_through_solve_and_evaluate(degree, bound):
    """P3 and P4 through ``solve``, ``fem.solution`` and ``evaluate`` (issue #145).

    At ``n = 4`` the errors are ``3.0e-4`` and ``5.3e-5``, against ``3.5e-3``
    for P2; the solution carries no Hessian above degree 2, so ``evaluate``
    reports no convexity measure.
    """
    result = FEC0IP(n=4, degree=degree).solve(T1)
    assert result.info["converged"] and result.info["stop"] == "converged"
    assert result.node_hessian is None and result.hessian is None
    assert result.info["unknowns"] == (degree * 4 + 1) ** 2
    assert result.values is not None and result.values.shape == (25,)
    metrics = evaluate(result)
    assert metrics["max"] < bound and metrics["max_grid"] < bound
    assert not {"nonconvex_fraction", "eigmin"} & set(metrics)


def test_the_papers_start_converges_on_a_coarse_mesh():
    result = FEC0IP(n=8, start="quadratic").solve(T1)
    assert result.info["converged"]
    poisson = FEC0IP(n=8).solve(T1)
    assert evaluate(result)["max"] == pytest.approx(evaluate(poisson)["max"], rel=1e-6)


def test_the_papers_start_is_the_squared_norm_at_the_nodes():
    solver = FEC0IP(n=4, start="quadratic")
    grid = solver.setup(T3)
    squared = np.sum(np.asarray(grid.basis.doflocs).T ** 2, axis=-1)
    assert np.allclose(solver.initial_guess(T3, grid), squared)
    assert not np.allclose(FEC0IP(n=4).initial_guess(T3, grid), squared)


def test_a_stage_that_runs_out_of_steps_hands_on_and_the_run_says_so():
    result = FEC0IP(n=6, max_iter=1).solve(T1)
    assert [s["iterations"] for s in result.info["stages"]] == [1, 1, 1, 1]
    assert not result.info["converged"] and result.info["stop"] == "max_iter"


def test_the_last_stage_decides_whether_a_run_converged():
    """A stage at the cap hands on, and the run converges if the last stage does.

    The first stage, at a tiny ``eps``, does nearly all of Newton's work from
    the Poisson start and is cut one step short (its steps fall to about
    ``5e-7`` and would reach ``3e-12`` with one more); the last starts next to
    its root and converges in two (``3e-8``, then ``1e-12``).
    """
    result = FEC0IP(n=4, epsilons=(1e-8, 0.0), max_iter=3).solve(T1)
    first, last = result.info["stages"]
    assert first["iterations"] == 3 and not first["converged"]
    assert last["converged"] and last["iterations"] < 3
    assert result.info["converged"] and result.info["stop"] == "converged"


@pytest.mark.parametrize("problem", [T26, T8])
def test_a_newton_step_is_measured_relative_to_the_new_iterate(problem):
    """The measure is ``max |du| / max(1, max |u|)``, ``u`` the new iterate.

    T26's ``u`` reaches about 64, T8's at most ``1/2``.
    """
    solver = FEC0IP(n=4)
    grid = solver.setup(problem)
    exact = problem.exact
    assert exact is not None
    x = solver.scheme.interpolate(grid, exact)
    stepped = solver.newton_step(grid, x, 0.0)
    assert stepped is not None
    new, measure = stepped
    step, size = np.max(np.abs(new - x)), np.max(np.abs(new))
    assert step > 1e-3
    assert (size > 10.0) if problem is T26 else (size < 1.0)
    assert measure == pytest.approx(step / max(1.0, size), rel=1e-12)


def test_a_singular_jacobian_stops_the_run_as_diverged():
    # f = 0 and g = 0: the start is 0, whose cofactor matrix is 0, so the
    # Jacobian at eps = 0 is the boundary penalty alone: singular.
    problem = Problem(
        "flat", Box((0.0, 0.0), (1.0, 1.0)), _zero, Dirichlet(_zero), note=""
    )
    result = FEC0IP(n=3, epsilons=(0.0,)).solve(problem)
    assert result.info["stop"] == "diverged" and not result.info["converged"]


def test_the_preset_is_the_iteration_on_the_scheme():
    preset = FEC0IP(n=12, degree=3, penalty=50.0, tol=1e-9, max_iter=7)
    assert preset.scheme == C0IP(n=12, degree=3, penalty=50.0)
    assert (preset.tol, preset.max_iter, preset.start) == (1e-9, 7, "poisson")
    assert preset.epsilons is None
    assert preset.schedule(T1) == (1e-2, 1e-4, 1e-6, 0.0)
    assert preset.schedule(T9) == (1e-1, 1e-3, 1e-5, 1e-7, 0.0)
    assert FEC0IP(epsilons=(0.5, 0)).schedule(T9) == (0.5, 0.0)
    iteration = MomentNewton(scheme=preset.scheme, tol=1e-9, max_iter=7)
    assert {
        f.name: getattr(iteration, f.name) for f in dataclasses.fields(iteration)
    } == {
        f.name: getattr(preset, f.name)
        for f in dataclasses.fields(preset)
        if f.name in {g.name for g in dataclasses.fields(iteration)}
    }
    assert FEC0IP().scheme == C0IP(n=32, degree=2, penalty=None)
    assert FEC0IP(n=2).setup(T1).penalty == 100.0
    assert FEC0IP(n=2).setup(T9).penalty == 150.0
    assert FEC0IP(n=2, penalty=40).setup(T9).penalty == 40.0
    assert SOLVERS["FEC0IP"] is FEC0IP


def test_the_preset_is_configured_from_its_signature():
    pytest.importorskip("jsonargparse")
    config = {"class_path": "FEC0IP", "init_args": {"n": 8, "epsilons": [0.1, 0.0]}}
    assert from_config(config) == FEC0IP(n=8, epsilons=(0.1, 0.0))
    nested = {
        "class_path": "MomentNewton",
        "init_args": {"scheme": {"class_path": "C0IP", "init_args": {"degree": 4}}},
    }
    assert from_config(nested) == MomentNewton(scheme=C0IP(degree=4))
    solve = {"degree": 4, "poisson_solver": "cg-ilu", "poisson_rtol": 1e-8}
    scheme = {"class_path": "C0IP", "init_args": solve}
    assert from_config(
        {"class_path": "MomentNewton", "init_args": {"scheme": scheme}}
    ) == MomentNewton(scheme=C0IP(degree=4, poisson_solver="cg-ilu", poisson_rtol=1e-8))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 0}, "n"),
        ({"degree": 1}, "degree"),
        ({"degree": 5}, "degree"),
        ({"penalty": 0.0}, "penalty"),
        ({"epsilons": (1e-2, -1.0)}, "epsilons"),
        ({"epsilons": ()}, "epsilons"),
        ({"start": "zero"}, "start"),
        ({"tol": 0.0}, "tol"),
        ({"max_iter": 0}, "max_iter"),
    ],
)
def test_the_preset_checks_its_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FEC0IP(**kwargs)


@pytest.mark.parametrize(
    ("degree", "problem", "supported"),
    [
        (2, T1, True),
        (2, T26b, True),
        (2, T9, True),
        (2, T28, True),
        (3, T26, True),
        (4, T3, True),
        (3, T9, False),  # no cubic tetrahedron in scikit-fem 12
        (2, T27, False),  # an ellipsoid: curved tetrahedra are #158
        (2, T12, False),  # a transport boundary condition
        (2, T10, False),  # 4D
    ],
)
def test_the_preset_supports_dirichlet_problems_on_boxes_and_disks(
    degree, problem, supported
):
    solver = FEC0IP(n=2, degree=degree)
    assert solver.supports(problem) is supported
    if not supported:
        with pytest.raises(UnsupportedProblemError):
            solver.solve(problem)


def test_an_ellipse_is_refused():
    problem = Problem(
        "ellipse", Ellipse((0.0, 0.0), (2.0, 1.0)), _one, Dirichlet(_zero), note=""
    )
    assert not C0IP().supports(problem)


def test_the_iteration_needs_a_scheme_with_the_moment_form():
    with pytest.raises(TypeError, match="moment, interpolate, poisson"):
        MomentNewton(scheme=Standard9(n=8)).solve(T1)
    assert not isinstance(Newton(scheme=Standard9()), MomentNewton)


def test_t2_with_its_infinite_corner_hessian_does_not_converge():
    """A known limit (docs/methods/c0ip.md): sigma = 100 is too small there."""
    result = FEC0IP(n=8, epsilons=(0.0,), max_iter=8).solve(T2)
    assert not result.info["converged"]
