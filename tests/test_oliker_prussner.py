"""The Oliker-Prussner discretisation: its kernels, scheme, iteration and preset."""

from typing import Literal

import numpy as np
import pytest
import scipy.sparse as sp
from narrow import present
from scipy.spatial import Voronoi

from maesolvers import (
    SOLVERS,
    T1,
    T2,
    T8,
    T9,
    T12,
    T20,
    T34,
    Box,
    Callback,
    ConvexPolygon,
    Dirichlet,
    Disk,
    Newton,
    NodalSweep,
    OlikerPrussner,
    OlikerPrussnerNewton,
    Problem,
    SweepNewton,
    T34b,
    UnsupportedProblemError,
)
from maesolvers.classical.oliker_prussner import (
    _orient_slivers,
    _true_edges,
    convex_envelope,
    lattice_nodes,
    lower_hull,
    measure_jacobian,
    ring_nodes,
    subgradient_measure,
    sweep,
)
from maesolvers.core.problem import f_of_x
from maesolvers.metrics import evaluate


def _hexagon() -> ConvexPolygon:
    domain = T34.domain
    assert isinstance(domain, ConvexPolygon)
    return domain


HEXAGON = _hexagon()
SQUARE = Box((0.0, 0.0), (1.0, 1.0))


def _jittered(seed: int, n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Lattice nodes of the unit square, the interior ones moved at random."""
    nodes, boundary = lattice_nodes(SQUARE, n)
    rng = np.random.default_rng(seed)
    moved = nodes.copy()
    moved[~boundary] += rng.uniform(-0.2, 0.2, size=(int((~boundary).sum()), 2)) / n
    return moved, boundary


def _voronoi_areas(nodes: np.ndarray) -> np.ndarray:
    """Area of each node's Voronoi cell, nan where it is unbounded."""
    vor = Voronoi(nodes)
    out = np.full(len(nodes), np.nan)
    for i, region in enumerate(vor.point_region):
        corners = vor.regions[region]
        if -1 in corners or not corners:
            continue
        p = vor.vertices[corners]
        centre = p.mean(axis=0)
        order = np.argsort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))
        p = p[order]
        x, y = p[:, 0], p[:, 1]
        out[i] = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return out


# Node sets


def test_ring_nodes_are_the_papers_figures():
    nodes, boundary = ring_nodes(HEXAGON, 4)
    angles = np.arange(6) * np.pi / 3.0
    hexagon = np.column_stack([np.cos(angles), np.sin(angles)])
    np.testing.assert_allclose(nodes[:6], hexagon, atol=1e-15)  # Fig. 1, nodes 1-6
    np.testing.assert_allclose(nodes[6:12], hexagon / 2.0, atol=1e-15)  # 7-12
    np.testing.assert_allclose(nodes[12], 0.0, atol=1e-15)  # 13
    assert boundary.tolist() == [True] * 6 + [False] * 7
    nodes, boundary = ring_nodes(HEXAGON, 8)  # Fig. 2: 25 nodes, 4 rings
    assert len(nodes) == 25 and boundary.sum() == 6
    radii = np.linalg.norm(nodes, axis=1)
    np.testing.assert_allclose(
        radii, np.repeat([1.0, 0.75, 0.5, 0.25, 0.0], [6] * 4 + [1]), atol=1e-15
    )


def test_lattice_nodes_on_a_box_are_the_box_grid():
    nodes, boundary = lattice_nodes(SQUARE, 4)
    assert len(nodes) == 25 and int((~boundary).sum()) == 9
    assert np.all(nodes[~boundary] > 0.0) and np.all(nodes[~boundary] < 1.0)


@pytest.mark.parametrize("domain", [Disk((0.0, 0.0), 1.0), HEXAGON])
def test_lattice_nodes_keep_half_a_cell_from_the_boundary(domain):
    n = 16
    nodes, boundary = lattice_nodes(domain, n)
    box = domain.bbox
    h = min(np.subtract(box.hi, box.lo)) / n
    # on the hexagon some lattice nodes lie half a cell from a side, up to rounding
    assert np.all(domain.boundary_distance(nodes[~boundary]) > 0.5 * h * (1.0 - 1e-12))
    np.testing.assert_allclose(
        domain.boundary_distance(nodes[boundary]), 0.0, atol=1e-12
    )
    rim = nodes[boundary]
    gaps = np.linalg.norm(rim - np.roll(rim, -1, axis=0), axis=1)
    assert gaps.max() <= h + 1e-12
    if isinstance(domain, ConvexPolygon):
        for corner in domain.vertices:
            assert np.min(np.linalg.norm(rim - corner, axis=1)) < 1e-15


# The lower hull and the measure


def test_lower_hull_faces_are_counterclockwise_with_consistent_neighbours():
    nodes, boundary = _jittered(0)
    hull = lower_hull(nodes, np.sum(nodes**2, axis=1), boundary)
    p = nodes[hull.triangles]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    turn = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert np.all(turn > 0.0)
    for face, across in enumerate(hull.neighbors):
        for k, other in enumerate(across):
            if other < 0:
                continue
            assert face in hull.neighbors[other]
            shared = set(hull.triangles[face]) - {hull.triangles[face, k]}
            assert shared <= set(hull.triangles[other])
    # every node a corner, and the faces tile the square
    assert set(hull.triangles.ravel()) == set(range(len(nodes)))
    assert 0.5 * turn.sum() == pytest.approx(1.0, rel=1e-12)


def _consistent(hull) -> bool:
    """Whether every edge between two faces runs one way in each of them."""
    t, nb = hull.triangles, hull.neighbors
    for face in range(len(t)):
        for k in range(3):
            other = nb[face, k]
            if other < 0:
                continue
            u, v = t[face, (k + 1) % 3], t[face, (k + 2) % 3]
            row = list(t[other])
            if row[(row.index(u) + 1) % 3] == v:
                return False
    return True


def test_slivers_take_their_plane_and_their_neighbours_orientation():
    """Qhull's triangulation of a nearly flat polygon can leave a face of zero area.

    On these nodes (scipy's Qhull, a lattice of n = 4 with values flat to
    1e-13 on half of it) one face has three collinear corners; its gradient
    is the polygon's plane, its corners run against its neighbours', and the
    measure and the envelope stay finite and equal those of the exact data.
    """
    nodes, boundary = lattice_nodes(SQUARE, 4)
    exact = np.maximum(0.0, nodes[:, 0] + nodes[:, 1] - 1.0)
    values = exact + 1e-13 * np.random.default_rng(126).standard_normal(len(nodes))
    hull = lower_hull(nodes, values, boundary)
    # every face, the sliver too, lies in one of the two planes
    flat = np.linalg.norm(hull.gradients, axis=1) < 1e-9
    tilted = np.linalg.norm(hull.gradients - 1.0, axis=1) < 1e-9
    assert np.all(flat | tilted)
    assert _consistent(hull)
    np.testing.assert_allclose(
        subgradient_measure(nodes, values, boundary),
        subgradient_measure(nodes, exact, boundary),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        convex_envelope(nodes, values, boundary), exact, atol=1e-12
    )


def test_a_sliver_is_oriented_from_its_oriented_neighbour():
    # faces: 0 = (0, 1, 2) oriented; 1 = the sliver (3, 1, 0) across edge 0-1
    triangles = np.array([[0, 1, 2], [3, 1, 0]])
    neighbors = np.array([[-1, -1, 1], [0, -1, -1]])
    _orient_slivers(triangles, neighbors, np.array([1]))
    # face 0 runs 0 -> 1, so the sliver runs 1 -> 0: (3, 1, 0) stays
    assert triangles[1].tolist() == [3, 1, 0]
    triangles = np.array([[0, 1, 2], [3, 0, 1]])
    neighbors = np.array([[-1, -1, 1], [0, -1, -1]])
    _orient_slivers(triangles, neighbors, np.array([1]))
    assert triangles[1].tolist() == [3, 1, 0]
    assert neighbors[1].tolist() == [0, -1, -1]


def test_lower_hull_gradients_of_affine_data_are_its_slope():
    nodes, boundary = _jittered(1)
    hull = lower_hull(nodes, 2.0 - 3.0 * nodes[:, 0] + 0.5 * nodes[:, 1], boundary)
    np.testing.assert_allclose(hull.gradients, [[-3.0, 0.5]] * len(hull.gradients))


def test_the_measure_of_half_the_square_norm_is_the_voronoi_area():
    nodes, boundary = _jittered(2)
    area = subgradient_measure(nodes, 0.5 * np.sum(nodes**2, axis=1), boundary)
    voronoi = _voronoi_areas(nodes)
    np.testing.assert_allclose(area[~boundary], voronoi[~boundary], rtol=1e-10)
    assert np.all(area[boundary] == 0.0)


def test_the_measure_of_a_quadratic_on_a_lattice_is_det_times_the_cell():
    """Nochetto-Zhang 2019: exact away from the boundary on translation invariant nodes."""
    n = 10
    nodes, boundary = lattice_nodes(SQUARE, n)
    m = np.array([[2.0, 0.7], [0.7, 1.0]])
    values = 0.5 * np.einsum("ij,jk,ik->i", nodes, m, nodes)
    area = subgradient_measure(nodes, values, boundary)
    deep = np.all((nodes > 2.5 / n) & (nodes < 1.0 - 2.5 / n), axis=1)
    np.testing.assert_allclose(area[deep], np.linalg.det(m) / n**2, rtol=1e-10)


def test_a_node_above_the_hull_has_no_measure_and_is_lowered_onto_it():
    nodes, boundary = lattice_nodes(SQUARE, 4)
    values = np.sum(nodes**2, axis=1)
    centre = int(np.flatnonzero(np.all(nodes == 0.5, axis=1))[0])
    raised = values.copy()
    raised[centre] += 1.0
    assert subgradient_measure(nodes, raised, boundary)[centre] == 0.0
    lowered = convex_envelope(nodes, raised, boundary)
    # the four neighbours at h = 1/4 are corners; the centre falls onto their plane
    assert lowered[centre] == pytest.approx(values[centre] + 1.0 / 16.0, rel=1e-12)
    np.testing.assert_array_equal(np.delete(lowered, centre), np.delete(values, centre))
    assert np.all(lowered <= raised)


def test_the_envelope_never_raises_a_node_and_keeps_the_boundary():
    nodes, boundary = _jittered(3)
    values = np.random.default_rng(3).normal(size=len(nodes))
    lowered = convex_envelope(nodes, values, boundary)
    assert np.all(lowered <= values + 1e-15)
    np.testing.assert_array_equal(lowered[boundary], values[boundary])
    # convex: the envelope of the envelope is itself
    np.testing.assert_allclose(convex_envelope(nodes, lowered, boundary), lowered)


def test_the_jacobian_is_the_derivative_of_the_measure():
    nodes, boundary = _jittered(4)
    rng = np.random.default_rng(4)
    values = np.exp(np.sum(nodes**2, axis=1) / 2.0) + 1e-3 * rng.normal(size=len(nodes))
    values = convex_envelope(nodes, values, boundary)
    hull = lower_hull(nodes, values, boundary)
    jac = measure_jacobian(nodes, hull).toarray()
    assert np.allclose(jac, jac.T) and np.allclose(jac.sum(axis=1), 0.0)
    eps = 1e-7
    for j in np.flatnonzero(~boundary)[:6]:
        up, down = values.copy(), values.copy()
        up[j] += eps
        down[j] -= eps
        fd = (
            subgradient_measure(nodes, up, boundary)
            - subgradient_measure(nodes, down, boundary)
        ) / (2 * eps)
        np.testing.assert_allclose(fd[~boundary], jac[~boundary, j], atol=1e-6)


# One run of the first algorithm


def test_one_sweep_solves_a_single_unknown():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.4, 0.55]])
    boundary = np.array([True, True, True, True, False])
    values = np.array([0.0, 0.0, 0.0, 0.0, 5.0])  # one flat face below the node
    mu = np.array([0.0, 0.0, 0.0, 0.0, 0.8])
    new = sweep(nodes, values, boundary, mu)
    assert subgradient_measure(nodes, new, boundary)[4] == pytest.approx(0.8, rel=1e-12)
    np.testing.assert_array_equal(new[:4], values[:4])
    assert new[4] < 0.0


def test_one_sweep_solves_a_node_on_a_fold():
    """Section 2.4, type (2): on the edge between two faces, the corners of both."""
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    boundary = np.array([True, True, True, True, False])
    values = np.abs(nodes[:, 0] - nodes[:, 1])  # |x - y|: the centre on its fold
    # lowered by d, the four faces have gradients (1, -1 - 2d), (1 + 2d, -1),
    # (-1, 1 + 2d) and (-1 - 2d, 1): a measure of 8 d (1 + d)
    mu = np.array([0.0, 0.0, 0.0, 0.0, 8.0 * 0.1 * 1.1])
    new = sweep(nodes, values, boundary, mu)
    assert new[4] == pytest.approx(-0.1, rel=1e-12)
    assert subgradient_measure(nodes, new, boundary)[4] == pytest.approx(
        0.88, rel=1e-12
    )


def test_a_sweep_drops_a_neighbour_that_leaves_the_hull():
    """3.4.2(c): lowered far enough, the centre cuts its neighbour w off the hull."""
    nodes = np.array(
        [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [0.0, 0.0], [0.0, -0.5]]
    )
    boundary = np.array([True, True, True, True, False, False])
    values = np.sum(nodes**2, axis=1)  # w = (0, -1/2) at 1/4, a strict corner
    mu = np.array([0.0, 0.0, 0.0, 0.0, 32.0, 0.0])
    new = sweep(nodes, values, boundary, mu)
    # w leaves at depth 3/2, where it meets the plane of the centre and
    # (-1, -1), (1, -1); with the four corners alone the measure is
    # 2 (2 + depth)^2 = 32 at depth 2, and w falls onto that plane, at 0.
    assert new[4] == pytest.approx(-2.0, rel=1e-12)
    assert new[5] == pytest.approx(0.0, abs=1e-12)
    assert subgradient_measure(nodes, new, boundary)[4] == pytest.approx(
        32.0, rel=1e-12
    )


def test_sweeps_from_the_boundary_envelope_decrease_and_stay_below_the_masses():
    """Theorems 3.4 and 3.5: monotone from below; the measures never exceed the masses."""
    scheme = OlikerPrussner(n=8, layout="rings")
    grid = scheme.discretize(T34b)
    v = scheme.initial(grid)
    np.testing.assert_allclose(scheme.measure(grid, v), 0.0, atol=1e-14)
    for _ in range(12):
        new = scheme.sweep(grid, v)
        assert np.all(new <= v + 1e-14)
        assert np.all(scheme.measure(grid, new) <= grid.masses * (1 + 1e-9) + 1e-14)
        v = new


@pytest.mark.parametrize("adjacency", ["edges", "triangulation"])
def test_sweeps_converge_to_the_newton_solution(adjacency):
    scheme = OlikerPrussner(n=4, layout="rings", adjacency=adjacency)
    swept = NodalSweep(scheme=scheme, tol=1e-12, max_iter=500).solve(T34b)
    solved = Newton(scheme=scheme).solve(T34b)
    assert swept.info["converged"] and solved.info["converged"]
    assert swept.values is not None and solved.values is not None
    np.testing.assert_allclose(swept.values, solved.values, atol=1e-8)


# The paper's Table 1 (benchmarks/oliker_prussner.md): sweeps from the
# envelope of the boundary data with the masses of the exact nodal values.


def _paper_run(
    problem: Problem, n: int, adjacency: Literal["edges", "triangulation"], sweeps: int
) -> list[float]:
    probe = OlikerPrussner(n=n, layout="rings")
    nodes, boundary = probe.nodes(problem)
    assert problem.exact is not None
    exact = problem.exact(nodes)
    masses = tuple(subgradient_measure(nodes, exact, boundary)[~boundary])
    scheme = OlikerPrussner(n=n, layout="rings", masses=masses, adjacency=adjacency)
    grid = scheme.discretize(problem)
    v = scheme.initial(grid)
    errors = []
    for _ in range(sweeps):
        v = scheme.sweep(grid, v)
        errors.append(float(np.max(np.abs(v - exact[~boundary]))))
    return errors


def test_the_exact_nodal_values_are_the_fixed_point_of_their_masses():
    errors = _paper_run(T34b, 4, "edges", 80)
    assert errors[-1] < 1e-12


def test_the_runs_of_example_1_match_table_1_to_the_order_of_magnitude():
    errors = _paper_run(T34, 4, "edges", 25)
    published = {5: 1.1e-1, 10: 1.6e-2, 15: 2.4e-3, 20: 3.5e-4, 25: 5.2e-5}
    for m, value in published.items():
        assert 0.5 <= errors[m - 1] / value <= 2.0
    # the ones this implementation gives, as in benchmarks/oliker_prussner_table1.csv
    assert float(f"{errors[4]:.2e}") == 9.66e-2
    assert float(f"{errors[24]:.2e}") == 4.71e-5


# The scheme


def test_the_scheme_is_exact_on_the_square_norm_with_any_nodes():
    result = OlikerPrussnerNewton(n=12).solve(T34)
    assert result.info["converged"]
    assert evaluate(result)["max"] < 1e-12


def test_the_scheme_solves_t8_on_the_disk_exactly():
    result = OlikerPrussnerNewton(n=10).solve(T8)
    assert result.info["converged"] and evaluate(result)["max"] < 1e-12


def test_the_default_masses_are_f_times_the_voronoi_cell():
    scheme = OlikerPrussner(n=6)
    grid = scheme.discretize(T1)
    np.testing.assert_allclose(grid.cells, 1.0 / 36.0, rtol=1e-12)
    np.testing.assert_allclose(grid.masses, grid.f / 36.0, rtol=1e-12)
    np.testing.assert_allclose(grid.f, f_of_x(T1)(grid.nodes[grid.unknown]))


def test_the_residual_and_its_jacobian():
    scheme = OlikerPrussner(n=6)
    grid = scheme.discretize(T1)
    exact = present(T1.exact)(grid.nodes[grid.unknown])
    r = scheme.residual(grid, exact)
    measure = scheme.measure(grid, exact)
    np.testing.assert_allclose(r, (measure - grid.masses) * 36.0, rtol=1e-12)
    jac = scheme.jacobian(grid, exact).toarray()
    eps = 1e-7
    for j in range(0, len(exact), 5):
        e = np.zeros(len(exact))
        e[j] = eps
        fd = (scheme.residual(grid, exact + e) - scheme.residual(grid, exact - e)) / (
            2 * eps
        )
        floor = scheme.jacobian_floor * grid.laplacian[grid.unknown][:, grid.unknown]
        np.testing.assert_allclose(
            fd, jac[:, j] - 36.0 * floor.toarray()[:, j], rtol=1e-5, atol=1e-4
        )


def test_solve_laplace_is_exact_on_the_square_norm():
    """The finite-volume Laplacian on Voronoi cells is exact on |x|^2."""
    scheme = OlikerPrussner(n=10)
    grid = scheme.discretize(T34)
    v = scheme.solve_laplace(grid, np.full(len(grid.unknown), 4.0))
    np.testing.assert_allclose(
        v, np.sum(grid.nodes[grid.unknown] ** 2, axis=1), atol=1e-12
    )


def test_strict_counts_the_nodes_without_mass():
    scheme = OlikerPrussner(n=16)
    grid = scheme.discretize(T20)
    flat = grid.masses == 0.0
    assert flat.any()
    assert np.all(
        scheme.strict(grid, present(T20.exact)(grid.nodes[grid.unknown]))[flat]
    )
    v = scheme.initial(grid)  # the envelope of the boundary data: flat inside
    assert not np.any(scheme.strict(grid, v)[~flat])


def test_a_node_with_two_true_edges_is_not_strict():
    """On ``|x_1 - 1/2|`` the centre, lowered below the crease by 1e-11.

    ``_FLAT`` bounds the jump of the gradients across an edge, not a height:
    lowering the centre by 1e-11 turns the gradients of its faces by about
    1e-11 / h = 4e-11, below ``_FLAT * (1 + max |g|)`` = 2e-9, so the faces on
    either side of the crease stay coplanar to within ``_FLAT``. The centre
    becomes a corner of the hull whose only true edges run along the crease,
    to (1/2, 0) and (1/2, 1): its subdifferential is a sliver of area 8e-11,
    and two true edges are not the three of a strict corner. Lowered by 1e-3
    more, it is one.
    """
    crease = Problem(
        "crease",
        SQUARE,
        lambda x: np.ones(x.shape[:-1]),
        Dirichlet(lambda x: np.abs(x[..., 0] - 0.5)),
    )
    scheme = OlikerPrussner(n=4)
    grid = scheme.discretize(crease)
    x = grid.nodes[grid.unknown]
    centre = int(np.flatnonzero(np.all(x == 0.5, axis=1))[0])
    z = np.abs(x[:, 0] - 0.5)
    z[centre] -= 1e-11
    hull = lower_hull(grid.nodes, grid.full(z), grid.boundary)
    owner, other = _true_edges(hull)
    ends = grid.nodes[other[owner == grid.unknown[centre]]]
    assert sorted(ends.tolist()) == [[0.5, 0.0], [0.5, 1.0]]
    assert not np.any(scheme.strict(grid, z))
    z[centre] -= 1e-3
    assert np.flatnonzero(scheme.strict(grid, z)).tolist() == [centre]


def test_the_solution_is_the_envelope_piecewise_linear():
    scheme = OlikerPrussner(n=6)
    grid = scheme.discretize(T8)
    v = present(T8.exact)(grid.nodes[grid.unknown])
    v[0] += 1.0  # above the envelope
    solution = scheme.solution(grid, v)
    assert solution.values is not None and solution.nodes is not None
    np.testing.assert_allclose(solution.values[grid.unknown], scheme.envelope(grid, v))
    np.testing.assert_allclose(solution.u(solution.nodes), solution.values, atol=1e-14)
    assert solution.hessian is None and solution.node_hessian is None
    # between the nodes, linear on a face; past the boundary nodes, convex
    a, b = solution.nodes[grid.unknown[1]], solution.nodes[grid.unknown[2]]
    mid = solution.u((a + b) / 2.0)
    assert (
        mid <= (solution.values[grid.unknown[1]] + solution.values[grid.unknown[2]]) / 2
    )
    # Beyond the chord between the boundary nodes at angles 0 and 2 pi / 19,
    # outside the hull, the largest plane is the one of the face on that
    # chord, through the interior node (2/3, 0) at -5/18 and the two boundary
    # nodes at 0: gradient (5/6, (5/6) tan(pi / 19)).
    outside = 0.999 * np.array([np.cos(np.pi / 19), np.sin(np.pi / 19)])
    assert float(solution.u(outside)) == pytest.approx(
        5.0 / 6.0 * (0.999 / np.cos(np.pi / 19) - 1.0), rel=1e-12
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 1}, "n"),
        ({"layout": "hexagons"}, "layout"),
        ({"adjacency": "delaunay"}, "adjacency"),
        ({"masses": (1.0, -1.0)}, "nonnegative"),
        ({"jacobian_floor": -1.0}, "jacobian_floor"),
    ],
)
def test_the_scheme_checks_its_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        OlikerPrussner(**kwargs)


def test_the_scheme_refuses_bad_data():
    with pytest.raises(ValueError, match="interior nodes"):
        OlikerPrussner(n=4, masses=(1.0, 2.0)).discretize(T1)
    negative = Problem(
        "negative",
        SQUARE,
        lambda x: -np.ones(x.shape[:-1]),
        Dirichlet(lambda x: x[..., 0]),
    )
    with pytest.raises(ValueError, match="f >= 0"):
        OlikerPrussner(n=4).discretize(negative)


def test_the_supported_problems():
    lattice, rings = OlikerPrussner(), OlikerPrussner(layout="rings")
    assert lattice.supports(T1) and lattice.supports(T8) and lattice.supports(T34)
    assert not lattice.supports(T9) and not lattice.supports(T12)
    assert rings.supports(T34) and not rings.supports(T1) and not rings.supports(T8)
    with pytest.raises(UnsupportedProblemError):
        rings.discretize(T1)


# The iteration and the preset


def test_nodal_sweep_stops_when_every_node_is_strict():
    scheme = OlikerPrussner(n=8)
    result = NodalSweep(scheme=scheme, until_strict=True).solve(T1)
    assert result.info["converged"] and result.info["strict"]
    assert result.info["iterations"] == 2
    short = NodalSweep(scheme=scheme, until_strict=True, max_iter=1).solve(T1)
    assert not short.info["converged"] and not short.info["strict"]


class _Steps(Callback):
    def __init__(self) -> None:
        self.steps: list[int] = []

    def on_step_end(self, solver, step, metrics) -> None:
        self.steps.append(step)


def test_sweep_newton_falls_back_on_runs_where_newton_stops():
    """Two steps cannot converge on T1 from the Poisson start: one fallback, then two more."""
    scheme = OlikerPrussner(n=8)
    steps = _Steps()
    result = SweepNewton(scheme=scheme, max_iter=2).solve(T1, callbacks=[steps])
    assert result.info["newton_rounds"] == (2, 2)
    assert len(result.info["fallback_sweeps"]) == 1
    assert result.info["fallback_sweeps"][0] >= 1
    assert result.info["iterations"] == 4 and len(result.info["history"]) == 4
    assert steps.steps == [1, 2, 3, 4]
    alone = SweepNewton(scheme=scheme, max_iter=2, fallbacks=0).solve(T1)
    assert alone.info["newton_rounds"] == (2,) and alone.info["fallback_sweeps"] == ()
    assert not alone.info["converged"]


def test_the_fallback_runs_until_every_node_is_strict_or_sweeps_runs():
    """T2 at the default n: Newton cannot start, the fallback takes 7 runs, then 6 steps.

    The T2 row of the comparison table rests on such a fallback, of 142 runs.
    """
    result = OlikerPrussnerNewton().solve(T2)
    assert result.info["converged"]
    assert result.info["fallback_sweeps"] == (7,)
    assert result.info["newton_rounds"] == (0, 6)
    # One run short of strict: the cap stops the fallback (one Newton step keeps it cheap).
    capped = OlikerPrussnerNewton(sweeps=6, max_iter=1).solve(T2)
    assert capped.info["fallback_sweeps"] == (6,)
    assert capped.info["newton_rounds"] == (0, 1)
    assert not capped.info["converged"]


def test_sweep_newton_runs_from_the_last_iterate_lowered_onto_its_envelope():
    scheme = OlikerPrussner(n=8)
    grid = scheme.discretize(T2)
    iterate = scheme.solve_laplace(grid, 2.0 * np.sqrt(grid.f))
    iterate[len(iterate) // 2] += 1.0  # far above the envelope
    solver = SweepNewton(scheme=scheme, max_iter=1, sweeps=1)
    trace = solver.run_from(T2, grid, (), iterate)
    first = Newton(scheme=scheme, max_iter=1).run_from(T2, grid, (), iterate)
    runs = NodalSweep(scheme=scheme, max_iter=1, until_strict=True)
    swept = runs.run_from(T2, grid, (), scheme.envelope(grid, first.state))
    second = Newton(scheme=scheme, max_iter=1).run_from(T2, grid, (), swept.state)
    np.testing.assert_array_equal(trace.state, second.state)
    assert trace.info["fallback_sweeps"] == (1,)


def test_a_converged_newton_takes_no_fallback():
    result = SweepNewton(scheme=OlikerPrussner(n=8)).solve(T1)
    assert result.info["converged"]
    assert result.info["fallback_sweeps"] == ()
    assert result.info["newton_rounds"] == (result.info["iterations"],)


def test_sweep_newton_declares_no_form_beyond_f_of_x():
    # Newton declares rhs_u and rhs_gradient; the runs of the fallback do not.
    assert SweepNewton.forms == frozenset()
    assert OlikerPrussnerNewton(n=4).handled_forms() == frozenset()


def test_sweep_newton_checks_its_parameters():
    with pytest.raises(ValueError, match="sweeps"):
        SweepNewton(scheme=OlikerPrussner(n=4), sweeps=0)
    with pytest.raises(ValueError, match="fallbacks"):
        SweepNewton(scheme=OlikerPrussner(n=4), fallbacks=-1)


def test_the_preset_is_sweep_newton_on_the_scheme():
    preset = OlikerPrussnerNewton(n=8, sweeps=7, jacobian_floor=1e-2)
    assert SOLVERS["OlikerPrussnerNewton"] is OlikerPrussnerNewton
    assert isinstance(preset, SweepNewton) and preset.start is None
    assert preset.scheme == OlikerPrussner(n=8, jacobian_floor=1e-2)
    assert (preset.max_iter, preset.sweeps, preset.fallbacks) == (100, 7, 1)
    assert not preset.supports(T12) and not preset.supports(T9)


@pytest.mark.parametrize(("problem", "n", "bound"), [(T1, 16, 4e-4), (T2, 16, 8e-4)])
def test_the_preset_converges_within_a_bound_on_smooth_data_at_one_n(problem, n, bound):
    result = OlikerPrussnerNewton(n=n).solve(problem)
    assert result.info["converged"]
    assert evaluate(result)["max"] < bound


def test_the_preset_converges_where_f_vanishes():
    result = OlikerPrussnerNewton(n=16).solve(T20)
    assert result.info["converged"]
    assert evaluate(result)["max"] < 1e-3


def test_the_preset_rebuilds_from_its_hparams():
    jsonargparse = pytest.importorskip("jsonargparse")
    solver = OlikerPrussnerNewton(n=10, layout="rings", adjacency="triangulation")
    parser = jsonargparse.ArgumentParser(exit_on_error=False)
    parser.add_class_arguments(OlikerPrussnerNewton, "solver")
    config = parser.parse_object({"solver": solver.hparams["init_args"]})
    assert parser.instantiate(config).solver == solver


def test_the_jacobian_is_sparse_and_negative_definite():
    scheme = OlikerPrussner(n=6)
    grid = scheme.discretize(T1)
    jac = scheme.jacobian(grid, present(T1.exact)(grid.nodes[grid.unknown]))
    assert sp.issparse(jac)
    assert np.all(np.linalg.eigvalsh((jac + jac.T).toarray() / 2.0) < 0.0)
