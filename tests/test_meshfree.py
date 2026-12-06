"""The meshfree scheme of Froese 2017: its kernels, the scheme and the preset."""

import math

import numpy as np
import pytest
from narrow import present
from rhs import CAP, CURVATURE, MIXED_SQUARE

import maesolvers.classical.meshfree as meshfree
from maesolvers import (
    SOLVERS,
    T1,
    T8,
    T9,
    T12,
    T59,
    T60,
    Box,
    Dirichlet,
    Disk,
    DiskUnionSquare,
    FDMeshfree,
    HalfDisk,
    Meshfree,
    Newton,
    Problem,
    UnsupportedProblemError,
)
from maesolvers.classical.meshfree import (
    frame_count,
    gradient_weights,
    point_cloud,
    quadrant_neighbours,
    search_radius,
    second_difference_weights,
    stencil_directions,
    upwind_gradient,
)
from maesolvers.core.problem import RHS
from maesolvers.metrics import evaluate


def _hemisphere_with_data(name, g):
    """T60's equation and exact solution, with other Dirichlet data."""
    return Problem(name, HalfDisk(), T60.f, Dirichlet(g), exact=T60.exact)


def _shifted(x):
    """The data of the paper's Section 6.4.3: the hemisphere plus ``x / 4``."""
    return -np.sqrt(np.maximum(1.0 - np.sum(x**2, axis=-1), 0.0)) + x[..., 0] / 4.0


NONCONTINUOUS = _hemisphere_with_data("non-continuous", _shifted)
"""The third example of Froese 2017, Table 1: data the solution does not attain."""


def _on_half_disk(g, f=1.0):
    """A problem on the half disk with data ``g`` and a constant ``f``."""

    def constant(x):
        return np.full(np.shape(x)[:-1], float(f))

    return Problem("half-disk", HalfDisk(), constant, Dirichlet(g))


# The kernels


@pytest.mark.parametrize(
    ("h", "frames"),
    [
        (2.0**-3, 2),
        (2.0**-4, 2),
        (2.0**-5, 3),
        (2.0**-6, 3),
        (2.0**-7, 4),
        (1.0, 1),
        (1.0 / 81.0, 3),  # 81^(1/4) = 3 exactly: not rounded up to 4
        (0.5, 2),
    ],
)
def test_the_frame_count_is_h_to_the_minus_quarter_rounded_up(h, frames):
    assert frame_count(h) == frames


def test_the_search_radius_is_the_papers():
    # At dtheta = pi/2: 1 + cos(pi/4) cot(pi/4) + sin(pi/4) = 1 + sqrt 2.
    assert search_radius(0.1, np.pi / 2) == pytest.approx(0.1 * (1 + np.sqrt(2)))
    half = np.pi / 16
    expected = 0.25 * (1 + np.cos(half) / np.tan(half) + np.sin(half))
    assert search_radius(0.25, np.pi / 8) == pytest.approx(expected, rel=1e-15)


def test_the_directions_pair_into_frames_a_right_angle_apart():
    np.testing.assert_allclose(
        stencil_directions(2), [np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
    )
    angles = stencil_directions(3)
    np.testing.assert_allclose(angles[3:] - angles[:3], np.pi / 2)
    with pytest.raises(ValueError, match="frames"):
        stencil_directions(0)


def test_the_half_disk_cloud_is_figure_3():
    """At h = 2^-3: the 81 grid points, 93 points on the side, 187 on the arc."""
    nodes, interior, h = point_cloud(HalfDisk(), 8)
    assert h == 0.125 and interior.sum() == 81 and (~interior).sum() == 93 + 185
    assert np.all(interior[:81]) and not np.any(interior[81:])
    # The grid points: every lattice point at least h/2 inside the half disk.
    i, j = np.meshgrid(np.arange(9), np.arange(17), indexing="ij")
    lattice = np.stack([i * h, -1 + j * h], axis=-1).reshape(-1, 2)
    distance = np.minimum(lattice[:, 0], 1 - np.linalg.norm(lattice, axis=-1))
    np.testing.assert_array_equal(nodes[:81], lattice[distance >= h / 2])
    boundary = nodes[81:]
    side = boundary[boundary[:, 0] == 0.0]
    np.testing.assert_allclose(side[:, 1], np.linspace(-1, 1, 93), atol=1e-15)
    arc = boundary[boundary[:, 0] > 0.0]
    np.testing.assert_allclose(np.linalg.norm(arc, axis=-1), 1.0, atol=1e-15)
    angles = np.arctan2(arc[:, 1], arc[:, 0])
    np.testing.assert_allclose(np.diff(angles), np.pi / 186, atol=1e-14)
    assert angles[0] == pytest.approx(-np.pi / 2 + np.pi / 186)


def test_the_clearance_and_the_density_set_the_cloud():
    nodes, interior, _ = point_cloud(HalfDisk(), 8, clearance=0.0, boundary_density=1.0)
    # Every lattice point inside the half disk; M = ceil(22.6) + 2 = 25.
    assert interior.sum() == 89 and (~interior).sum() == 25 + 49
    assert len(np.unique(nodes, axis=0)) == len(nodes)
    # Both pieces of the boundary keep the grid points away: x >= 3h/2 too.
    nodes, interior, h = point_cloud(HalfDisk(), 8, clearance=1.5)
    grid = nodes[interior]
    assert np.all(grid[:, 0] >= 1.5 * h) and np.all(
        np.linalg.norm(grid, axis=-1) <= 1 - 1.5 * h + 1e-12
    )
    nodes, interior, _ = point_cloud(Box((0, 0), (1, 1)), 8, clearance=1.5)
    assert interior.sum() == 25  # the nodes 2h to 6h along each axis


def test_the_box_cloud_has_the_inner_grid_and_its_sides():
    nodes, interior, h = point_cloud(Box((0, 0), (1, 1)), 8)
    assert h == 0.125 and interior.sum() == 49
    # M = ceil(4 * 8^1.5) + 2 = 93, so 46 intervals of 1/46 on each side.
    boundary = nodes[~interior]
    assert len(boundary) == 4 * 46 and len(np.unique(boundary, axis=0)) == 184
    on_side = np.isclose(boundary, 0.0) | np.isclose(boundary, 1.0)
    assert np.all(on_side.any(axis=1))
    for corner in ([0, 0], [1, 0], [1, 1], [0, 1]):
        assert np.any(np.all(np.isclose(boundary, corner), axis=1))
    bottom = np.sort(boundary[boundary[:, 1] == 0.0][:, 0])
    np.testing.assert_allclose(bottom, np.arange(47) / 46, atol=1e-15)


def test_the_disk_cloud_has_four_m_points_on_the_circle():
    nodes, interior, h = point_cloud(Disk((1.0, -1.0), 2.0), 16)
    assert h == 0.25
    count = 4 * (math.ceil(4 * 0.25**-1.5) + 2)
    boundary = nodes[~interior] - [1.0, -1.0]
    assert len(boundary) == count
    np.testing.assert_allclose(np.linalg.norm(boundary, axis=-1), 2.0)
    distance = 2.0 - np.linalg.norm(nodes[interior] - [1.0, -1.0], axis=-1)
    assert np.all(distance >= h / 2)


@pytest.mark.parametrize(
    "domain", [Box((0, 0, 0), (1, 1, 1)), DiskUnionSquare()], ids=repr
)
def test_the_cloud_refuses_other_domains(domain):
    with pytest.raises(TypeError, match="2D Box, a Disk or a HalfDisk"):
        point_cloud(domain, 8)


def _stencil(points, angle, radius=3.0):
    """The stencil of the origin among ``points`` in the direction at ``angle``."""
    nodes = np.vstack([[0.0, 0.0], points])
    index, c, s, found = quadrant_neighbours(
        nodes, np.array([0]), np.array([angle]), radius
    )
    return index[0, 0], c[0, 0], s[0, 0], found[0, 0]


def test_each_quadrant_takes_the_least_angle_then_the_nearest():
    points = [
        [2.0, 0.0],  # 1: on the line, quadrant 1, farther
        [1.0, 0.0],  # 2: on the line, quadrant 1, nearer
        [1.0, 0.5],  # 3: quadrant 1
        [-1.0, 0.3],  # 4: quadrant 2
        [-2.0, 0.3],  # 5: quadrant 2, closer in angle
        [0.0, 1.0],  # 6: on the normal, quadrant 2
        [-1.0, -0.1],  # 7: quadrant 3
        [0.5, -1.0],  # 8: quadrant 4
        [0.0, -1.0],  # 9: on the normal, quadrant 4
        [3.5, 0.0],  # 10: outside the radius
    ]
    index, c, s, found = _stencil(points, 0.0)
    np.testing.assert_array_equal(index, [2, 5, 7, 8])
    np.testing.assert_allclose(c, [1.0, -2.0, -1.0, 0.5])
    np.testing.assert_allclose(s, [0.0, 0.3, -0.1, -1.0])
    assert np.all(found)


def test_the_axes_of_a_direction_turn_with_it():
    # At pi/2, C = y and S = -x: (0, 1) is on the line ahead, (-1, -0.2) in
    # quadrant 2, (0, -1) on the line behind, (1, 0) on the normal in
    # quadrant 4; the rounding of cos(pi/2) is snapped to the axes.
    points = [[0.0, 1.0], [-1.0, -0.2], [0.0, -1.0], [1.0, 0.0]]
    index, c, s, found = _stencil(points, np.pi / 2)
    np.testing.assert_array_equal(index, [1, 2, 3, 4])
    np.testing.assert_allclose(c, [1.0, -0.2, -1.0, 0.0], atol=1e-15)
    np.testing.assert_array_equal(s, [0.0, 1.0, 0.0, -1.0])
    assert c[3] == 0.0
    assert np.all(found)


def test_a_point_on_the_line_fills_the_empty_quadrant_beside_it():
    # Quadrant 1 on the line and quadrant 4 empty: the origin fills it.
    index, c, s, found = _stencil([[1.0, 0.0], [-1.0, 0.5], [-1.0, -0.5]], 0.0)
    assert np.all(found) and index[3] == 0 and (c[3], s[3]) == (0.0, -1.0)
    assert second_difference_weights(c, s)[3] == 0.0
    assert gradient_weights(c, s)[3] == 0.0
    # Quadrant 3 on the line and quadrant 2 empty.
    index, c, s, found = _stencil([[1.0, 0.5], [-1.0, 0.0], [1.0, -0.5]], 0.0)
    assert np.all(found) and index[1] == 0 and (c[1], s[1]) == (0.0, 1.0)
    assert second_difference_weights(c, s)[1] == 0.0
    assert gradient_weights(c, s)[1] == 0.0
    # Quadrant 1 off the line and quadrant 4 empty: no stencil.
    _, _, _, found = _stencil([[1.0, 0.2], [-1.0, 0.5], [-1.0, -0.5]], 0.0)
    np.testing.assert_array_equal(found, [True, True, True, False])


def test_the_neighbours_do_not_depend_on_the_chunks(monkeypatch):
    nodes, interior, h = point_cloud(HalfDisk(), 8)
    rows = np.flatnonzero(interior)
    angles = np.append(stencil_directions(2), 0.0)
    radius = search_radius(h, np.pi / 4)
    whole = quadrant_neighbours(nodes, rows, angles, radius)
    monkeypatch.setattr(meshfree, "_CHUNK", 7)
    chunked = quadrant_neighbours(nodes, rows, angles, radius)
    for a, b in zip(whole, chunked, strict=True):
        np.testing.assert_array_equal(a, b)


def _random_stencils(rng, count=2000):
    """Random ``C, S`` with one point in each quadrant, some on the line."""
    r = rng.uniform(0.1, 2.0, (count, 4))
    phi = rng.uniform(0.0, np.pi / 2, (count, 4)) + np.arange(4) * np.pi / 2
    c, s = r * np.cos(phi), r * np.sin(phi)
    c[:, 1] = np.minimum(c[:, 1], 0.0)  # quadrant 2 is C <= 0 < S
    s[:, 1] = np.maximum(s[:, 1], 1e-2)
    c[:, 3] = np.maximum(c[:, 3], 0.0)  # quadrant 4 is C >= 0 > S
    s[:, 3] = np.minimum(s[:, 3], -1e-2)
    s[:100, 0] = 0.0  # on the line ahead
    s[100:200, 2] = 0.0  # on the line behind
    return c, s


def test_the_second_difference_weights_are_monotone_and_consistent():
    c, s = _random_stencils(np.random.default_rng(0))
    a = second_difference_weights(c, s)
    assert np.all(a >= 0.0)
    np.testing.assert_allclose(np.sum(a * c, axis=-1), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.sum(a * s, axis=-1), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.sum(a * c**2, axis=-1) / 2, 1.0, rtol=1e-9)
    assert np.all(a[:100, 3] == 0.0) and np.all(a[100:200, 1] == 0.0)


def test_the_gradient_weights_are_monotone_and_exact_on_linear_functions():
    c, s = _random_stencils(np.random.default_rng(1))
    b = gradient_weights(c, s)
    assert np.all(b <= 0.0)
    # Ahead: -du/dnu from quadrants 1 and 4; behind: du/dnu from 2 and 3.
    np.testing.assert_allclose(b[:, 0] * c[:, 0] + b[:, 3] * c[:, 3], -1.0)
    np.testing.assert_allclose(b[:, 0] * s[:, 0] + b[:, 3] * s[:, 3], 0.0, atol=1e-12)
    np.testing.assert_allclose(b[:, 1] * c[:, 1] + b[:, 2] * c[:, 2], 1.0)
    np.testing.assert_allclose(b[:, 1] * s[:, 1] + b[:, 2] * s[:, 2], 0.0, atol=1e-12)


def test_the_upwind_gradient_takes_the_sign_of_its_branch():
    ahead = np.array([[0.5, 0.1, 0.3, -0.2, 0.0]])
    behind = np.array([[0.2, 0.4, 0.3, -0.1, 0.0]])
    p, branch = upwind_gradient(ahead, behind)
    np.testing.assert_array_equal(branch, [[1, 2, 1, 0, 0]])
    np.testing.assert_array_equal(p[:, 0], [-0.5, 0.4, -0.3, 0.0, 0.0])
    assert p.shape == (5, 1)


# The scheme


def test_the_gradient_is_exact_on_a_linear_function():
    def linear(x):
        return 0.3 * x[..., 0] - 0.7 * x[..., 1] + 0.2

    scheme = Meshfree(n=8)
    grid = scheme.discretize(_on_half_disk(linear))
    v = linear(grid.nodes[grid.interior])
    p, branch = scheme.gradient(grid, v)
    np.testing.assert_allclose(p, np.broadcast_to([0.3, -0.7], p.shape), atol=1e-12)
    assert np.all(branch[0] == 2) and np.all(branch[1] == 1)
    np.testing.assert_allclose(scheme.second_differences(grid, v), 0.0, atol=1e-9)


@pytest.mark.parametrize("direction", range(4))
def test_each_second_difference_is_exact_on_the_square_of_its_direction(direction):
    angle = stencil_directions(2)[direction]
    nu = np.array([np.cos(angle), np.sin(angle)])

    def square(x):
        return 0.5 * (x @ nu) ** 2 + 0.1 * x[..., 0]

    scheme = Meshfree(n=8)
    grid = scheme.discretize(_on_half_disk(square))
    d = scheme.second_differences(grid, square(grid.nodes[grid.interior]))
    # Direction a is frame a mod K, axis a // K.
    np.testing.assert_allclose(d[direction % 2, direction // 2], 1.0, rtol=1e-9)


def test_solve_laplace_inverts_the_axis_frame():
    scheme = Meshfree(n=8)
    grid = scheme.discretize(T59)
    rhs = np.linspace(1.0, 3.0, grid.interior.sum())
    w = scheme.solve_laplace(grid, rhs)
    d = scheme.second_differences(grid, w)
    # The last frame is the axes, pi/2 and pi.
    np.testing.assert_allclose(d[-1].sum(axis=0), rhs, rtol=1e-10)


def _quadratic(matrix):
    a = np.asarray(matrix, dtype=float)

    def u(x):
        return 0.5 * np.einsum("...i,ij,...j->...", x, a, x)

    return u


STEEP = _quadratic([[100.0, 30.0], [30.0, 60.0]])
"""Second differences 50 to 110 apart from the boundary: the determinant
branch is far above the smallest, so the residual is lambda_1."""


def test_the_residual_is_lambda_1_where_the_determinant_is_far_above():
    scheme = Meshfree(n=8)
    grid = scheme.discretize(_on_half_disk(STEEP))
    v = STEEP(grid.nodes[grid.interior])
    d = scheme.second_differences(grid, v)
    r = scheme.residual(grid, v)
    np.testing.assert_array_equal(r, d.min(axis=(0, 1)))
    assert np.all(d.prod(axis=1).min(axis=0) - 1.0 > r)


def test_the_residual_continues_below_zero_with_slope_kappa():
    """On a concave function the residual is kappa (a + b) - f of the least frame."""
    concave = _quadratic([[-2.0, 0.0], [0.0, -2.0]])
    scheme = Meshfree(n=8)
    grid = scheme.discretize(_on_half_disk(concave, f=4.0))
    v = concave(grid.nodes[grid.interior])
    d = scheme.second_differences(grid, v)
    assert np.all(d < 0.0)
    kappa = 2.0  # sqrt(max(f, mean f, 1)) with f = 4
    np.testing.assert_allclose(grid.kappa, kappa)
    expected = (kappa * d.sum(axis=1)).min(axis=0) - 4.0
    np.testing.assert_allclose(scheme.residual(grid, v), expected, rtol=1e-12)


def test_the_reference_rhs_is_f_at_the_discrete_harmonic_function():
    scheme = Meshfree(n=8)
    grid = scheme.discretize(T60)
    harmonic = scheme.solve_laplace(grid, np.zeros(grid.interior.sum()))
    p, _ = scheme.gradient(grid, harmonic)
    points = grid.nodes[grid.interior]
    expected = present(grid.rhs).values(points, harmonic, p)
    np.testing.assert_array_equal(scheme.rhs(grid), expected)
    assert not np.allclose(expected, 1.0)  # not F at a zero gradient


def test_the_solution_holds_the_values_and_their_residual():
    scheme = Meshfree(n=8)
    grid = scheme.discretize(T60)
    m = int(np.count_nonzero(grid.interior))
    v = scheme.solve_laplace(grid, np.zeros(m))  # not a root of the scheme
    solution = scheme.solution(grid, v)
    assert solution.unknowns == m == 81
    np.testing.assert_array_equal(present(solution.values)[grid.interior], v)
    np.testing.assert_array_equal(
        present(solution.values)[~grid.interior], grid.boundary_values
    )
    info = solution.info
    assert info["h"] == (0.125, 0.125) and info["frames"] == 2
    assert info["boundary_points"] == len(grid.nodes) - m == 278
    residual = float(np.max(np.abs(scheme.residual(grid, v))))
    assert residual > 1e-6 and info["residual_max"] == residual


@pytest.mark.parametrize(
    ("problem", "state"),
    [(T60, present(T60.exact)), (_on_half_disk(STEEP), STEEP)],
    ids=["determinant-and-gradient", "lambda-1"],
)
def test_the_jacobian_is_the_derivative_of_the_residual(problem, state):
    scheme = Meshfree(n=8)
    grid = scheme.discretize(problem)
    v = state(grid.nodes[grid.interior])
    w = np.random.default_rng(2).standard_normal(v.size)
    step = 1e-6
    difference = (
        scheme.residual(grid, v + step * w) - scheme.residual(grid, v - step * w)
    ) / (2 * step)
    jacobian = scheme.jacobian(grid, v)
    product = jacobian @ w
    np.testing.assert_allclose(
        product, difference, rtol=1e-5, atol=1e-6 * np.max(np.abs(product))
    )
    # Monotone: minus the Jacobian is an M-matrix pattern.
    diagonal = jacobian.diagonal()
    assert np.all(diagonal < 0.0)
    off = jacobian.tocoo()
    assert np.all(off.data[off.row != off.col] >= -1e-12 * np.max(np.abs(diagonal)))


def test_the_jacobian_floor_scales_with_h():
    grid = Meshfree(n=8, jacobian_floor=0.5).discretize(T59)
    assert grid.floor == pytest.approx(0.5 / (2 * 0.125**2))


def test_a_point_without_a_stencil_leaves_the_cloud():
    grid = Meshfree(n=8, clearance=0.0, boundary_density=0.5).discretize(T60)
    assert grid.dropped == 4 and grid.interior.sum() == 85
    with pytest.raises(ValueError, match="keeps no grid point"):
        Meshfree(n=8, clearance=0.0, boundary_density=0.05).discretize(T60)


def test_discretize_refuses_a_negative_f():
    with pytest.raises(ValueError, match="f >= 0"):
        Meshfree(n=8).discretize(_on_half_disk(STEEP, f=-1.0))


@pytest.mark.parametrize("problem", [T9, T12], ids=lambda p: p.name)
def test_discretize_refuses_an_unsupported_problem(problem):
    with pytest.raises(UnsupportedProblemError, match="Meshfree does not support"):
        Meshfree(n=8).discretize(problem)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"n": 1}, ValueError, "n must be at least 2"),
        ({"n": 2.5}, TypeError, "n must be an integer"),
        ({"frames": 0}, ValueError, "frames must be at least 1"),
        ({"clearance": -0.1}, ValueError, "clearance"),
        ({"boundary_density": 0.0}, ValueError, "boundary_density"),
        ({"jacobian_floor": 0.0}, ValueError, "jacobian_floor"),
    ],
)
def test_the_scheme_checks_its_parameters(kwargs, error, match):
    with pytest.raises(error, match=match):
        Meshfree(**kwargs)
    with pytest.raises(error, match=match):
        FDMeshfree(**kwargs)


# The preset


def test_the_preset_is_newton_on_the_scheme():
    ours = FDMeshfree(n=8, frames=3)
    composed = Newton(scheme=Meshfree(n=8, frames=3), max_iter=200)
    assert ours.scheme == composed.scheme and isinstance(ours, Newton)
    a, b = ours.solve(T60), composed.solve(T60)
    np.testing.assert_array_equal(a.values, b.values)
    assert a.info["frames"] == 3


def test_the_preset_has_flat_hparams_and_is_registered():
    assert FDMeshfree().hparams == {
        "class_path": "maesolvers.FDMeshfree",
        "init_args": {
            "n": 64,
            "frames": None,
            "clearance": 0.5,
            "boundary_density": 4.0,
            "jacobian_floor": 1e-12,
            "max_iter": 200,
            "tol": 1e-10,
        },
    }
    assert SOLVERS["FDMeshfree"] is FDMeshfree


def test_the_preset_declares_the_gradient_form_alone():
    solver = FDMeshfree(n=8)
    assert FDMeshfree.forms == Meshfree.forms == {"rhs_gradient"}
    assert solver.handled_forms() == {"rhs_gradient"}
    assert solver.supports(T60) and solver.supports(CURVATURE)
    for problem in (CAP, MIXED_SQUARE):
        assert isinstance(problem.f, RHS) and "rhs_u" in problem.f.forms
        assert not solver.supports(problem)
        with pytest.raises(UnsupportedProblemError, match="form rhs_u"):
            solver.solve(problem)


@pytest.mark.parametrize(
    ("problem", "supported"),
    [(T1, True), (T8, True), (T59, True), (T60, True), (T9, False), (T12, False)],
    ids=lambda v: getattr(v, "name", str(v)),
)
def test_the_preset_supports_2d_boxes_disks_and_the_half_disk(problem, supported):
    assert FDMeshfree(n=8).supports(problem) is supported


# Table 1 of Froese 2017 at h = 2^-3, and the shared problems


@pytest.mark.parametrize(
    ("problem", "error", "l1"),
    [
        (T59, 9.4487e-2, None),
        (T60, 1.9342e-1, None),
        (NONCONTINUOUS, 3.5519e-1, 2.1186e-1),
    ],
    ids=lambda v: getattr(v, "name", str(v)),
)
def test_table_1_at_h_one_eighth(problem, error, l1):
    """Our errors at h = 2^-3, within the printed digits of the paper's
    9.45e-2, 1.94e-1, 3.55e-1 and 2.12e-1 (benchmarks/froese_meshfree.md)."""
    result = FDMeshfree(n=8).solve(problem)
    info = result.info
    assert info["converged"] and info["frames"] == 2
    assert info["dtheta"] == np.pi / 4 and info["radius"] == search_radius(
        0.125, np.pi / 4
    )
    assert info["boundary_points"] == 278 and info["dropped"] == 0
    assert info["residual_max"] < 1e-8
    nodes, values = present(result.nodes), present(result.values)
    interior = present(result.interior)
    errors = np.abs(values - present(problem.exact)(nodes))
    assert np.max(errors) == pytest.approx(error, rel=1e-4)
    if l1 is not None:
        assert 0.125**2 * errors[interior].sum() == pytest.approx(l1, rel=1e-4)
    np.testing.assert_allclose(result.u(nodes), values, atol=1e-12)


@pytest.mark.parametrize("problem", [T1, T8], ids=lambda p: p.name)
def test_the_preset_solves_the_shared_problems_on_a_box_and_a_disk(problem):
    result = FDMeshfree(n=16).solve(problem)
    assert result.info["converged"]
    metrics = evaluate(result)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["max"] < 0.1
