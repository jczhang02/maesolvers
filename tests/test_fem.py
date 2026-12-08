"""The finite-element infrastructure (issue #35): meshes, Lagrange spaces, the FE result.

The smoke test of the issue: a quadratic exact solution, which P2 elements
reproduce exactly, goes through the finite-element ``Result`` and
``evaluate`` with every error at the rounding level, on a 2D and a 3D box
and on a disk, where the shared grid reaches past the inscribed polygon.
The convergence orders of the Poisson solve are checked with loose bounds at
small ``n``; ``benchmarks/fem_poisson.md`` records them up to large ``n``.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from maesolvers import (  # noqa: E402
    T1,
    T9,
    Box,
    BoxGrid,
    CutQuarterDisk,
    Dirichlet,
    Disk,
    Problem,
    Result,
    Solver,
    Trace,
)
from maesolvers.fem import (  # noqa: E402
    box_mesh,
    disk_mesh,
    domain_mesh,
    interpolant,
    lagrange_basis,
    poisson,
    solution,
)
from maesolvers.metrics import evaluate, shared_grid  # noqa: E402

pytestmark = pytest.mark.fem

UNIT_SQUARE = Box((0.0, 0.0), (1.0, 1.0))
UNIT_CUBE = Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
OFF_DISK = Disk((0.2, -0.1), 0.7)


def _volumes(mesh):
    corners = np.asarray(mesh.p).T[np.asarray(mesh.t).T]
    edges = corners[:, 1:] - corners[:, :1]
    return np.abs(np.linalg.det(edges)) / np.prod(np.arange(1, edges.shape[1] + 1))


def _min_angle(mesh):
    corners = np.asarray(mesh.p).T[np.asarray(mesh.t).T]
    angles = []
    for i in range(3):
        a = corners[:, (i + 1) % 3] - corners[:, i]
        b = corners[:, (i + 2) % 3] - corners[:, i]
        cos = (
            np.sum(a * b, -1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
        )
        angles.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return float(np.min(angles))


def _quadratic(hessian, slope, constant=0.1):
    """The field x . H x / 2 + slope . x + constant."""
    hessian, slope = np.asarray(hessian), np.asarray(slope)

    def u(x):
        x = np.asarray(x, dtype=float)
        return (
            0.5 * np.einsum("...i,ij,...j->...", x, hessian, x) + x @ slope + constant
        )

    return u


def _inside(mesh, rng, per_cell=1):
    """Random points inside the cells of a mesh, ``per_cell`` in each."""
    corners = np.asarray(mesh.p).T[np.asarray(mesh.t).T]
    weights = rng.dirichlet(np.ones(corners.shape[1]), size=(per_cell, len(corners)))
    return np.einsum("pck,ckd->pcd", weights, corners).reshape(-1, corners.shape[-1])


def _outside(mesh, points):
    """The points that lie in no cell of a 2D mesh (scikit-fem's own test)."""
    corners = np.asarray(mesh.p).T[np.asarray(mesh.t).T]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]

    def side(p, q, r):
        return (q[:, 0] - p[:, 0]) * (r[:, None, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (
            r[:, None, 0] - p[:, 0]
        )

    s1, s2, s3 = side(a, b, points), side(b, c, points), side(c, a, points)
    tol = 1e-14
    inside = ((s1 >= -tol) & (s2 >= -tol) & (s3 >= -tol)) | (
        (s1 <= tol) & (s2 <= tol) & (s3 <= tol)
    )
    return points[~np.any(inside, axis=1)]


# Meshes ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 8])
def test_the_2d_box_mesh_has_the_grid_nodes_in_their_order(n):
    box = Box((-1.0, 0.0), (1.0, 0.5))
    mesh = box_mesh(box, n)
    grid = BoxGrid(box, n)
    np.testing.assert_array_equal(np.asarray(mesh.p).T, grid.nodes)
    assert mesh.t.shape == (3, 2 * n**2)
    assert np.sum(_volumes(mesh)) == pytest.approx(1.0, rel=1e-14)
    on_boundary = np.zeros(len(grid.nodes), dtype=bool)
    on_boundary[mesh.boundary_nodes()] = True
    np.testing.assert_array_equal(on_boundary, ~grid.interior)


@pytest.mark.parametrize("n", [2, 4])
def test_the_3d_box_mesh_has_the_grid_nodes(n):
    mesh = box_mesh(UNIT_CUBE, n)
    grid = BoxGrid(UNIT_CUBE, n)
    vertices = np.asarray(mesh.p).T
    order = np.lexsort(vertices.T[::-1])
    np.testing.assert_array_equal(vertices[order], grid.nodes)
    assert mesh.t.shape == (4, 6 * n**3)
    assert np.sum(_volumes(mesh)) == pytest.approx(1.0, rel=1e-14)
    assert len(mesh.boundary_nodes()) == (n + 1) ** 3 - (n - 1) ** 3


@pytest.mark.parametrize("n", [2, 3, 8, 9, 16])
def test_the_disk_mesh_has_rings_two_radii_over_n_apart(n):
    rings = (n + 1) // 2
    mesh = disk_mesh(OFF_DISK, n)
    vertices = np.asarray(mesh.p).T
    assert len(vertices) == 1 + 3 * rings * (rings + 1)
    assert mesh.t.shape == (3, 6 * rings**2)
    radius = np.linalg.norm(vertices - OFF_DISK.center, axis=-1)
    boundary = np.asarray(mesh.boundary_nodes())
    assert len(boundary) == 6 * rings
    np.testing.assert_allclose(radius[boundary], OFF_DISK.radius, rtol=1e-14)
    np.testing.assert_allclose(
        np.unique(np.round(radius / OFF_DISK.radius * rings, 9)), np.arange(rings + 1)
    )
    sides = 6 * rings  # the inscribed polygon
    polygon = sides / 2 * OFF_DISK.radius**2 * np.sin(2 * np.pi / sides)
    assert np.sum(_volumes(mesh)) == pytest.approx(polygon, rel=1e-12)
    assert _min_angle(mesh) > 40.0


def test_domain_mesh_dispatches_and_refuses_other_domains():
    np.testing.assert_array_equal(
        domain_mesh(UNIT_SQUARE, 4).p, box_mesh(UNIT_SQUARE, 4).p
    )
    np.testing.assert_array_equal(domain_mesh(OFF_DISK, 4).p, disk_mesh(OFF_DISK, 4).p)
    with pytest.raises(TypeError, match="Box or a Disk, got CutQuarterDisk"):
        domain_mesh(CutQuarterDisk(), 4)
    for box in (Box((0.0,), (1.0,)), Box((0.0,) * 4, (1.0,) * 4)):
        with pytest.raises(ValueError, match="2D or 3D box"):
            domain_mesh(box, 4)
    assert box_mesh(UNIT_SQUARE, 1).t.shape == (3, 2)
    assert box_mesh(UNIT_CUBE, 1).t.shape == (4, 6)
    with pytest.raises(ValueError, match="n must be at least 1"):
        box_mesh(UNIT_SQUARE, 0)
    with pytest.raises(TypeError, match="n must be an integer"):
        disk_mesh(OFF_DISK, 2.5)  # ty: ignore[invalid-argument-type]


def test_lagrange_basis_takes_degree_1_or_2_on_triangles_and_tetrahedra():
    expected = {
        (2, 1): skfem.ElementTriP1,
        (2, 2): skfem.ElementTriP2,
        (3, 1): skfem.ElementTetP1,
        (3, 2): skfem.ElementTetP2,
    }
    for (dim, degree), element in expected.items():
        mesh = box_mesh(UNIT_SQUARE if dim == 2 else UNIT_CUBE, 2)
        assert type(lagrange_basis(mesh, degree).elem) is element
    assert type(lagrange_basis(box_mesh(UNIT_SQUARE, 2)).elem) is skfem.ElementTriP2
    with pytest.raises(ValueError, match="degree must be 1 or 2, got 3"):
        lagrange_basis(box_mesh(UNIT_SQUARE, 2), 3)
    with pytest.raises(TypeError, match="triangles or tetrahedra, got MeshQuad1"):
        lagrange_basis(skfem.MeshQuad(), 1)
    # The curved meshes subclass MeshTri1 and MeshTet1 but are not affine.
    for curved in (skfem.MeshTri2.init_circle(1), skfem.MeshTet2.init_ball(1)):
        name = type(curved).__name__
        with pytest.raises(TypeError, match=f"affine .* cells, got {name}"):
            lagrange_basis(curved, 2)


# The interpolant -------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("domain", [UNIT_SQUARE, OFF_DISK, UNIT_CUBE])
def test_the_interpolant_is_scikit_fems_function_inside_the_mesh(domain, degree):
    rng = np.random.default_rng(0)
    basis = lagrange_basis(domain_mesh(domain, 4), degree)
    dofs = rng.normal(size=basis.N)
    points = _inside(basis.mesh, rng, per_cell=2)
    ours = interpolant(basis, dofs)(points)
    theirs = basis.interpolator(dofs)(points.T)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_the_interpolant_is_a_field():
    basis = lagrange_basis(box_mesh(UNIT_SQUARE, 4), 2)
    u = interpolant(basis, np.arange(basis.N, dtype=float))
    grid = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 2, indexing="ij"), axis=-1)
    assert u(grid).shape == (5, 5)
    assert u(np.array([0.5, 0.25])).shape == ()
    assert u(np.zeros((0, 2))).shape == (0,)
    np.testing.assert_allclose(u(grid.reshape(-1, 2)), u(grid).ravel())
    with pytest.raises(ValueError, match=r"points must have shape \(\.\.\., 2\)"):
        u(np.zeros((3, 3)))


@pytest.mark.parametrize("degree", [1, 2])
def test_past_the_polygon_the_interpolant_continues_the_boundary_cell(degree):
    # The shared grid of a disk reaches into the slivers between the inscribed
    # polygon and the circle; a field of the element's degree is exact there.
    mesh = disk_mesh(OFF_DISK, 8)
    grid = shared_grid(OFF_DISK)
    outside = _outside(mesh, grid)
    assert len(outside) > 0
    basis = lagrange_basis(mesh, degree)
    exact = _quadratic(
        [[1.0, 0.4], [0.4, 0.5]] if degree == 2 else np.zeros((2, 2)), [0.3, -1.2]
    )
    dofs = exact(np.asarray(basis.doflocs).T)
    u = interpolant(basis, dofs)
    np.testing.assert_allclose(u(outside), exact(outside), rtol=0, atol=1e-13)
    np.testing.assert_allclose(u(grid), exact(grid), rtol=0, atol=1e-13)


def test_a_point_past_a_boundary_edge_takes_that_edges_cell():
    # P1 on a coarse disk: past the midpoint of a boundary edge the function
    # is the linear extension of the one cell on that edge.
    mesh = disk_mesh(Disk((0.0, 0.0), 1.0), 2)  # the hexagon
    basis = lagrange_basis(mesh, 1)
    rng = np.random.default_rng(1)
    dofs = rng.normal(size=basis.N)
    u = interpolant(basis, dofs)
    vertices = np.asarray(mesh.p).T
    for a, b in np.asarray(mesh.facets).T[mesh.boundary_facets()]:
        midpoint = 0.5 * (vertices[a] + vertices[b])
        beyond = midpoint * 1.05  # into the sliver, inside the unit circle
        # The cell on the edge is the triangle with the centre (vertex 0).
        p0, pa, pb = vertices[0], vertices[a], vertices[b]
        xi = np.linalg.solve(np.stack([pa - p0, pb - p0], axis=1), beyond - p0)
        expected = dofs[0] + xi[0] * (dofs[a] - dofs[0]) + xi[1] * (dofs[b] - dofs[0])
        assert u(beyond) == pytest.approx(expected, abs=1e-13)


def test_the_interpolant_gives_the_same_values_in_blocks(monkeypatch):
    from maesolvers.fem import functions

    basis = lagrange_basis(disk_mesh(OFF_DISK, 8), 2)
    dofs = np.random.default_rng(2).normal(size=basis.N)
    points = shared_grid(OFF_DISK)
    whole = interpolant(basis, dofs)(points)
    monkeypatch.setattr(functions, "_PAIRS_PER_BLOCK", 100)  # 6 points, or 1 outside
    np.testing.assert_array_equal(interpolant(basis, dofs)(points), whole)


@pytest.mark.parametrize(("domain", "n"), [(UNIT_SQUARE, 8), (UNIT_CUBE, 4)])
def test_a_point_its_nearest_cells_miss_is_found_among_every_cell(
    domain, n, monkeypatch
):
    # On the meshes of domain_mesh the cells of the 16 or 48 nearest centroids
    # hold every point inside the mesh. With two, some points near the corners
    # of the box's right-angled cells lie in neither (on the disk's
    # near-equilateral cells hardly any), and only the search over every cell
    # finds their cell.
    # With as many pairs per block as there are cells, the search over every
    # cell takes one missed point at a time, so a block of points that the
    # nearest cells miss more than once needs it to run over several blocks.
    from maesolvers.fem import functions

    monkeypatch.setattr(functions, "_CANDIDATES", {2: 2, 3: 2})
    rng = np.random.default_rng(3)
    basis = lagrange_basis(domain_mesh(domain, n), 2)
    cells = basis.mesh.t.shape[1]
    monkeypatch.setattr(functions, "_PAIRS_PER_BLOCK", cells)
    dofs = rng.normal(size=basis.N)
    points = _inside(basis.mesh, rng, per_cell=2)
    locator = functions._Locator(basis.mesh)
    _, nearest = locator.tree.query(points, k=locator.candidates)
    best = locator._score(points, nearest).max(axis=1)
    missed = best < -functions._INSIDE
    assert np.any(missed)  # the nearest cells miss some points
    block = cells // locator.candidates  # the points of find's blocks
    per_block = np.add.reduceat(missed, np.arange(0, len(points), block))
    assert per_block.max() > 1  # the search over every cell needs a second block
    ours = interpolant(basis, dofs)(points)
    theirs = basis.interpolator(dofs)(points.T)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


# The finite-element Solution -------------------------------------------------


@pytest.mark.parametrize("domain", [OFF_DISK, UNIT_CUBE])
def test_solution_of_a_quadratic_has_its_hessian_at_every_vertex(domain):
    hess = (
        np.array([[2.0, 0.7], [0.7, 1.0]])
        if domain.dim == 2
        else np.array([[2.0, 0.7, -0.3], [0.7, 1.0, 0.2], [-0.3, 0.2, 1.5]])
    )
    exact = _quadratic(hess, np.linspace(-0.5, 0.5, domain.dim))
    basis = lagrange_basis(domain_mesh(domain, 4), 2)
    s = solution(basis, exact(np.asarray(basis.doflocs).T))
    mesh = basis.mesh
    vertices = np.asarray(mesh.p).T
    assert s.nodes is not None
    assert s.values is not None
    assert s.node_hessian is not None
    assert s.interior is not None
    assert s.hessian is not None
    np.testing.assert_array_equal(s.nodes, vertices)
    np.testing.assert_allclose(s.values, exact(vertices), rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        s.node_hessian, np.broadcast_to(hess, s.node_hessian.shape), atol=1e-11
    )
    points = shared_grid(domain)
    np.testing.assert_allclose(
        s.hessian(points), np.broadcast_to(hess, (len(points), *hess.shape)), atol=1e-11
    )
    on_boundary = np.zeros(len(vertices), dtype=bool)
    on_boundary[mesh.boundary_nodes()] = True
    np.testing.assert_array_equal(s.interior, ~on_boundary)
    assert s.unknowns == basis.N - basis.get_dofs().flatten().size
    np.testing.assert_allclose(s.u(points), exact(points), rtol=0, atol=1e-13)


def _p2_cell_hessians(basis, dofs):
    """The Hessian of a 2D P2 function on each cell, fitted through its six dofs."""
    hessians = []
    for dof in np.asarray(basis.element_dofs).T:
        x, y = np.asarray(basis.doflocs)[:, dof]
        x, y = x - x.mean(), y - y.mean()
        monomials = np.stack([np.ones(6), x, y, x * x, x * y, y * y], axis=1)
        a, b, c = np.linalg.solve(monomials, dofs[dof])[3:]
        hessians.append([[2 * a, b], [b, 2 * c]])
    return np.array(hessians)


def test_the_vertex_hessian_is_the_volume_weighted_mean_of_its_cells():
    # Random P2 dofs, so the cell Hessians differ; and the cells around a
    # vertex of the first ring differ in area, so an unweighted mean fails.
    mesh = disk_mesh(OFF_DISK, 4)
    basis = lagrange_basis(mesh, 2)
    dofs = np.random.default_rng(3).normal(size=basis.N)
    s = solution(basis, dofs)
    assert s.node_hessian is not None
    assert s.hessian is not None
    cell = _p2_cell_hessians(basis, dofs)
    scale = np.max(np.abs(cell))
    centroids = np.asarray(mesh.p).T[np.asarray(mesh.t).T].mean(axis=1)
    np.testing.assert_allclose(s.hessian(centroids), cell, rtol=0, atol=1e-9 * scale)
    volume = _volumes(mesh)
    t = np.asarray(mesh.t)
    gap = 0.0
    for vertex in range(t.max() + 1):
        around = np.flatnonzero(np.any(t == vertex, axis=0))
        weights = volume[around] / volume[around].sum()
        weighted = np.einsum("c,cij->ij", weights, cell[around])
        np.testing.assert_allclose(
            s.node_hessian[vertex], weighted, rtol=0, atol=1e-9 * scale
        )
        gap = max(gap, np.max(np.abs(cell[around].mean(axis=0) - weighted)))
    assert gap > 1e-3 * scale  # so an unweighted mean would fail


def test_solution_of_degree_1_has_no_hessian_and_takes_unknowns_and_info():
    basis = lagrange_basis(box_mesh(UNIT_SQUARE, 4), 1)
    s = solution(basis, np.zeros(basis.N), unknowns=7, info={"degree": 1})
    assert s.node_hessian is None
    assert s.hessian is None
    assert s.unknowns == 7
    assert dict(s.info) == {"degree": 1}
    assert solution(basis, np.zeros(basis.N)).unknowns == 9  # (n - 1)^2


def test_solution_refuses_other_elements_and_a_wrong_size():
    mesh = box_mesh(UNIT_SQUARE, 2)
    with pytest.raises(ValueError, match=r"dofs must have shape \(25,\)"):
        solution(lagrange_basis(mesh, 2), np.zeros(9))
    for element in (skfem.ElementTriP0(), skfem.ElementTriMorley()):
        basis = skfem.Basis(mesh, element)
        with pytest.raises(TypeError, match="needs Lagrange elements"):
            solution(basis, np.zeros(basis.N))
    quad = skfem.Basis(skfem.MeshQuad(), skfem.ElementQuad1())
    with pytest.raises(TypeError, match="triangles or tetrahedra, got MeshQuad1"):
        interpolant(quad, np.zeros(quad.N))


@pytest.mark.parametrize("dim", [2, 3])
def test_solution_refuses_a_curved_mesh(dim):
    # MeshTri2 and MeshTet2 subclass MeshTri1 and MeshTet1, but their points
    # include the edge nodes and their cells are not affine: solution would
    # return more nodes than values, and NaN vertex Hessians.
    if dim == 2:
        mesh, element = skfem.MeshTri2.init_circle(3), skfem.ElementTriP2()
    else:
        mesh, element = skfem.MeshTet2.init_ball(1), skfem.ElementTetP2()
    basis = skfem.Basis(mesh, element)
    dofs = np.zeros(basis.N)
    match = f"affine .* cells, got {type(mesh).__name__}"
    with pytest.raises(TypeError, match=match):
        solution(basis, dofs)
    with pytest.raises(TypeError, match=match):
        interpolant(basis, dofs)


def test_the_dofs_are_copied():
    basis = lagrange_basis(box_mesh(UNIT_SQUARE, 2), 1)
    dofs = np.zeros(basis.N)
    u = interpolant(basis, dofs)
    s = solution(basis, dofs)
    dofs += 1.0
    assert u(np.array([0.5, 0.5])) == 0.0
    assert s.values is not None
    assert np.all(s.values == 0.0)


# Through Solver, Result and evaluate ----------------------------------------


@dataclass(frozen=True, kw_only=True)
class PoissonStart(Solver):
    """The Poisson start ``laplace u = d f^(1/d)`` on Lagrange elements."""

    domains: ClassVar = (Box, Disk)
    boundaries: ClassVar = (Dirichlet,)

    n: int = 8
    degree: int = 2

    def setup(self, problem):
        return lagrange_basis(domain_mesh(problem.domain, self.n), self.degree)

    def run(self, problem, context, callbacks):
        assert isinstance(problem.boundary, Dirichlet)
        d = problem.dim
        dofs = poisson(
            context, lambda x: d * problem.f(x) ** (1 / d), problem.boundary.g
        )
        return Trace(dofs, iterations=1, converged=True)

    def finalize(self, problem, context, state):
        return solution(context, state, info={"degree": self.degree})


def _quadratic_problem(domain):
    """``u = |x|^2 + slope . x + 0.1``, ``f = 2^d``: the Poisson start is ``u``."""
    exact = _quadratic(2.0 * np.eye(domain.dim), np.linspace(0.3, -0.6, domain.dim))
    f = 2.0**domain.dim
    return Problem(
        "quadratic",
        domain,
        lambda x: np.full(np.shape(x)[:-1], f),
        Dirichlet(exact),
        exact=exact,
    )


@pytest.mark.parametrize("domain", [UNIT_SQUARE, OFF_DISK, UNIT_CUBE])
def test_p2_reproduces_a_quadratic_through_result_and_evaluate(domain):
    problem = _quadratic_problem(domain)
    result = PoissonStart(n=4).solve(problem)
    assert isinstance(result, Result)
    metrics = evaluate(result)
    for key in ("max", "rms", "max_grid", "rms_grid"):
        assert metrics[key] < 1e-12, key
    assert metrics["nonconvex_fraction"] == 0.0
    assert metrics["eigmin"] == pytest.approx(2.0, abs=1e-9)
    assert metrics["eigmin_exact"] == pytest.approx(2.0, abs=1e-6)
    assert metrics["unknowns"] == result.info["unknowns"]
    assert result.info["degree"] == 2
    assert result.hparams["init_args"] == {"n": 4, "degree": 2}
    assert result.nodes is not None
    assert result.interior is not None
    assert len(result.nodes) == len(domain_mesh(domain, 4).p.T)


def test_p1_has_no_hessian_through_evaluate():
    metrics = evaluate(PoissonStart(n=4, degree=1).solve(_quadratic_problem(OFF_DISK)))
    assert "nonconvex_fraction" not in metrics
    assert {"max", "rms", "max_grid", "rms_grid"} <= set(metrics)


def _poisson_errors(problem, degree, sizes):
    """``max`` and ``max_grid`` of the Poisson solve with the exact solution's Laplacian."""
    assert problem.exact is not None
    d = problem.dim

    def laplacian(x):  # of exp(|x|^2 / 2), the exact solution of T1 and T9
        r2 = np.sum(x**2, axis=-1)
        return (d + r2) * np.exp(r2 / 2)

    out = []
    for n in sizes:
        basis = lagrange_basis(domain_mesh(problem.domain, n), degree)
        s = solution(basis, poisson(basis, laplacian, problem.exact))
        result = Result(
            problem, s.u, nodes=s.nodes, values=s.values, interior=s.interior
        )
        metrics = evaluate(result)
        out.append((metrics["max"], metrics["max_grid"]))
    return np.array(out)


EXPDISK = Problem("expdisk", Disk((0.0, 0.0), 1.0), T1.f, T1.boundary, exact=T1.exact)
"""T1's solution on the unit disk, as in benchmarks/run_fem_poisson.py."""


# Bounds below the orders of benchmarks/fem_poisson.md at the same n: P1 at
# 1.9 to 2.0 in 2D and 1.6 to 1.7 at n = 4 to 8 in 3D, P2 at 2.8 to 3.8 in 2D
# and 2.7 to 3.2 in 3D (max at the vertices, then max_grid).
@pytest.mark.parametrize(
    ("problem", "degree", "sizes", "order"),
    [
        (T1, 1, (16, 32), 1.8),
        (T1, 2, (16, 32), 2.7),
        (EXPDISK, 1, (16, 32), 1.8),
        (EXPDISK, 2, (16, 32), 2.7),
        (T9, 1, (4, 8), 1.5),
        (T9, 2, (4, 8), 2.5),
    ],
)
def test_the_poisson_solve_converges_at_the_elements_order(
    problem, degree, sizes, order
):
    errors = _poisson_errors(problem, degree, sizes)
    rates = np.log2(errors[0] / errors[1])
    assert np.all(rates > order), rates


# The linear solve of poisson ------------------------------------------------


def _exp_laplacian(x):
    """The Laplacian of ``exp(|x|^2 / 2)``, the exact solution of T1 and T9."""
    r2 = np.sum(x**2, axis=-1)
    return (x.shape[-1] + r2) * np.exp(r2 / 2)


def _exp(x):
    """``exp(|x|^2 / 2)``, the exact solution of T1 and T9."""
    return np.exp(np.sum(x**2, axis=-1) / 2)


def _solve(basis, **kwargs):
    """The Poisson solve of T1 or T9's solution on the basis, and its report."""
    report: dict = {}
    x = poisson(basis, _exp_laplacian, _exp, report=report, **kwargs)
    return x, report


@pytest.mark.parametrize("solver", ["cg-jacobi", "cg-ilu"])
@pytest.mark.parametrize(("domain", "n"), [(OFF_DISK, 8), (UNIT_CUBE, 4)])
def test_conjugate_gradients_agree_with_the_direct_solve(domain, n, solver):
    basis = lagrange_basis(domain_mesh(domain, n), 2)
    direct, report = _solve(basis, solver="direct")
    assert report == {"solver": "direct"}
    x, report = _solve(basis, solver=solver, rtol=1e-12)
    assert set(report) == {"solver", "rtol", "iterations", "converged", "residual"}
    assert report["solver"] == solver and report["rtol"] == 1e-12
    assert report["converged"] and report["residual"] < 1e-11  # rtol, to rounding
    assert report["iterations"] >= 1
    np.testing.assert_allclose(x, direct, rtol=0, atol=1e-10)


def test_auto_is_the_direct_solve_in_2d_and_up_to_the_limit_in_3d(monkeypatch):
    from maesolvers.fem import linear

    plane = lagrange_basis(domain_mesh(UNIT_SQUARE, 8), 2)
    cube = lagrange_basis(domain_mesh(UNIT_CUBE, 4), 2)
    for basis in (plane, cube):
        x, report = _solve(basis)
        assert report == {"solver": "direct"}
        assert np.array_equal(x, _solve(basis, solver="direct")[0])
    monkeypatch.setattr(linear, "DIRECT_LIMIT", cube.N)
    assert _solve(cube)[1] == {"solver": "direct"}  # at the limit
    monkeypatch.setattr(linear, "DIRECT_LIMIT", cube.N - 1)
    assert _solve(cube)[1]["solver"] == "cg-jacobi"
    monkeypatch.setattr(linear, "DIRECT_LIMIT", 0)
    assert _solve(cube)[1]["solver"] == "cg-jacobi"
    assert _solve(plane)[1] == {"solver": "direct"}  # in 2D whatever the size


def test_auto_takes_conjugate_gradients_above_1e5_dofs_in_3d():
    # The limit as shipped, not patched: every earlier 3D receipt (up to P2 on
    # the cube at n = 20, 68921 dofs) stays direct, and so bit for bit; P2 at
    # n = 32 (274625 dofs), whose direct solve never finished, does not.
    from maesolvers.fem import linear

    def auto(dim, dofs):
        mesh = SimpleNamespace(dim=lambda: dim)
        return linear._resolve(cast(Any, SimpleNamespace(mesh=mesh, N=dofs)), "auto")

    assert [auto(3, n) for n in (35_937, 68_921, 100_000)] == ["direct"] * 3
    assert [auto(3, n) for n in (100_001, 274_625)] == ["cg-jacobi"] * 2
    assert auto(2, 274_625) == "direct"


def test_conjugate_gradients_get_the_tolerance_and_the_preconditioner(monkeypatch):
    from scipy.sparse.linalg import LinearOperator, cg

    from maesolvers.fem import linear

    calls = []

    def spy(matrix, b, **kwargs):
        calls.append((matrix, kwargs))
        return cg(matrix, b, **kwargs)

    monkeypatch.setattr(linear, "cg", spy)
    basis = lagrange_basis(domain_mesh(UNIT_CUBE, 4), 2)
    report = _solve(basis, solver="cg-jacobi", rtol=1e-3)[1]
    (matrix, kwargs), *_ = calls
    assert kwargs["rtol"] == 1e-3 and kwargs["atol"] == 0.0
    jacobi = kwargs["M"]
    np.testing.assert_array_equal(
        jacobi @ np.ones(matrix.shape[0]), 1.0 / matrix.diagonal()
    )
    tight = _solve(basis, solver="cg-jacobi")[1]
    assert calls[1][1]["rtol"] == 1e-10
    assert report["iterations"] < tight["iterations"]
    assert 1e-10 < report["residual"] < 1.01e-3
    _solve(basis, solver="cg-ilu")
    ilu = calls[2][1]["M"]
    assert isinstance(ilu, LinearOperator)
    r = np.random.default_rng(4).normal(size=matrix.shape[0])
    # Closer to the inverse than the diagonal is: one application leaves less
    # of a residual.
    left = np.linalg.norm(r - matrix @ (ilu @ r))
    assert left < 0.5 * np.linalg.norm(r - matrix @ (jacobi @ r))


def test_conjugate_gradients_that_stop_short_warn_and_report_it(monkeypatch):
    from maesolvers.fem import linear

    monkeypatch.setattr(linear, "_MAX_STEPS", 2)
    basis = lagrange_basis(domain_mesh(UNIT_CUBE, 4), 2)
    with pytest.warns(RuntimeWarning, match="stopped after 2 steps"):
        x, report = _solve(basis, solver="cg-jacobi")
    assert not report["converged"] and report["iterations"] == 2
    assert report["residual"] > 1e-10
    assert np.all(np.isfinite(x))


def test_poisson_refuses_an_unknown_solver_or_a_tolerance_not_positive():
    basis = lagrange_basis(domain_mesh(UNIT_SQUARE, 2), 1)
    with pytest.raises(ValueError, match="solver must be one of"):
        poisson(basis, _exp_laplacian, _exp, solver="lu")  # ty: ignore[invalid-argument-type]
    for rtol in (0.0, -1e-3, float("nan")):
        with pytest.raises(ValueError, match="rtol must be positive"):
            poisson(basis, _exp_laplacian, _exp, solver="cg-jacobi", rtol=rtol)


def test_the_poisson_solvers_are_the_literal_type():
    from typing import get_args

    from maesolvers.fem import linear

    assert get_args(linear.PoissonSolver) == linear.POISSON_SOLVERS


@pytest.mark.parametrize(
    "n", [8, pytest.param(16, marks=pytest.mark.slow, id="16-slow")]
)
def test_conjugate_gradients_agree_with_the_direct_solve_on_t9(n):
    # The controls of the receipt's iterative rows (fem_poisson.md, Finding 4):
    # P2 on T9, where the direct solve takes under a second at n = 8 and
    # 18 to 95 s at n = 16. The receipt's largest difference is 1.0e-9.
    basis = lagrange_basis(domain_mesh(T9.domain, n), 2)
    direct = _solve(basis, solver="direct")[0]
    for solver in ("cg-jacobi", "cg-ilu"):
        x, report = _solve(basis, solver=solver)
        assert report["converged"]
        np.testing.assert_allclose(x, direct, rtol=0, atol=1e-8)


# The receipt's script --------------------------------------------------------


def _receipt():
    """benchmarks/run_fem_poisson.py as a module."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "benchmarks" / "run_fem_poisson.py"
    spec = importlib.util.spec_from_file_location("run_fem_poisson", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_receipt_logs_every_number_and_raises_on_other_columns():
    receipt = _receipt()
    row = {"problem": "T9", "dofs": np.int32(729), "max": np.float32(0.5), "n": 4}
    params = {"problem": "T9", "n": 4}
    assert receipt.metrics(row, params) == {"dofs": 729.0, "max": 0.5, "n": 4.0}
    assert all(type(v) is float for v in receipt.metrics(row, params).values())
    with pytest.raises(TypeError, match="column stop = 'converged'"):
        receipt.metrics({**row, "stop": "converged"}, params)
    with pytest.raises(TypeError, match="column ok"):
        receipt.metrics({**row, "ok": np.bool_(True)}, params)


def test_the_receipt_merges_its_rows_by_problem_degree_n_and_solver():
    receipt = _receipt()

    def row(problem, n, solver, value):
        return {
            "problem": problem,
            "degree": 2,
            "n": n,
            "solver": solver,
            "max": value,
        }

    kept = [
        {k: str(v) for k, v in row(p, n, "direct", 0.0).items()}
        for p, n in (("T1", 8), ("T9", 8), ("T9", 16), ("T8", 8))
    ]
    new = [row("T9", 16, "direct", 1.0), row("T9", 8, "cg-jacobi", 2.0)]
    merged = receipt.merge(kept, new)
    assert [(r["problem"], r["n"], r["solver"], r["max"]) for r in merged] == [
        ("T1", "8", "direct", "0.0"),
        ("T9", "8", "direct", "0.0"),
        ("T9", 16, "direct", 1.0),
        ("T9", 8, "cg-jacobi", 2.0),
        ("T8", "8", "direct", "0.0"),
    ]
    assert receipt.merge(kept, [row("T3", 8, "direct", 3.0)])[-1]["problem"] == "T3"
    with pytest.raises(ValueError, match="columns"):
        receipt.merge(kept, [{"problem": "T9"}])


def test_the_receipt_selects_its_cases_by_problem_and_solver():
    receipt = _receipt()
    assert receipt.selected([]) == receipt.CASES
    cases = receipt.selected(["T9:cg-jacobi"])
    assert [(c[0].name, c[3], c[2]) for c in cases] == [
        ("T9", "cg-jacobi", {2: (8, 16, 32)})
    ]
    with pytest.raises(ValueError, match="no case"):
        receipt.selected(["T9:lu"])
