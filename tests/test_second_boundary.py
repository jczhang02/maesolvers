"""The second boundary value problem on a square grid and its preset FDTransport."""

from __future__ import annotations

import dataclasses
import warnings
from typing import ClassVar

import numpy as np
import pytest
import scipy.sparse as sp
from density import DENSITY, DENSITY_WITH_GRADIENT, exact_gradient
from narrow import present, transport_of

from maesolvers import (
    SOLVERS,
    T1,
    T12,
    T14,
    T16,
    Box,
    CutQuarterDisk,
    Disk,
    Ellipse,
    FDTransport,
    Newton,
    Problem,
    SecondBoundary,
    T15a,
    T15b,
    Transport,
    UnsupportedProblemError,
)
from maesolvers.classical.filtered import filtered_value
from maesolvers.classical.grid import BoxGrid
from maesolvers.classical.monotone import stencil_frames
from maesolvers.classical.second_boundary import (
    admissible,
    directional_first_differences,
    directional_second_differences,
    face_normals,
    frame_gradients,
    uniform_directions,
    upwind_gradient,
)
from maesolvers.core import f_of_x
from maesolvers.core.transport import support_function
from maesolvers.metrics import evaluate, gradient_fd, gradient_map_error

SQUARE = Box((-0.5, -0.5), (0.5, 0.5))


def _constant(value):
    return lambda x: np.full(np.shape(x)[:-1], value)


def _stretch(x):
    """``u = x1^2 + x2^2 / 2``: its gradient maps SQUARE onto ``[-1, 1] x [-0.5, 0.5]``."""
    x = np.asarray(x, dtype=float)
    return x[..., 0] ** 2 + 0.5 * x[..., 1] ** 2


STRETCH = Problem(
    "stretch",
    SQUARE,
    _constant(2.0),
    Transport(Box((-1.0, -0.5), (1.0, 0.5))),
    exact=_stretch,
)


@dataclasses.dataclass(frozen=True)
class _Rotated:
    """A target of one's own, ``M B_1``, known by its support function ``|M n|``."""

    matrix: tuple = ((0.6, 0.2), (0.2, 0.8))
    dim: ClassVar[int] = 2

    @property
    def bbox(self):
        r = np.linalg.norm(np.asarray(self.matrix), axis=1)
        return Box(tuple(-r), tuple(r))

    def _level(self, x):
        z = np.asarray(x) @ np.linalg.inv(np.asarray(self.matrix)).T
        return np.sum(z**2, axis=-1)

    def contains(self, x):
        return self._level(x) <= 1.0

    def interior(self, x):
        return self._level(x) < 1.0

    def support_function(self, n):
        return np.linalg.norm(np.asarray(n) @ np.asarray(self.matrix).T, axis=-1)


def _gradient_error(result, exact_gradient):
    """The paper's measure: centred differences at the interior nodes of the domain."""
    points = result.nodes[result.interior]
    h = result.info["h"][0]
    return gradient_map_error(
        gradient_fd(result.u, points, step=h), exact_gradient(points)
    )


# The kernels


def test_uniform_directions_are_unit_and_exact_on_the_axes():
    n = uniform_directions(8)
    assert n.shape == (8, 2)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    for axis in ([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]):
        assert any(np.array_equal(row, axis) for row in n)
    with pytest.raises(ValueError, match="at least 4"):
        uniform_directions(3)


def test_admissible_directions_on_the_sides_and_at_the_corners():
    grid = BoxGrid(SQUARE, 4)
    ring = np.argwhere(~grid.interior.reshape(grid.shape))
    allowed = admissible(grid, face_normals())
    for (i, j), row in zip(ring, allowed, strict=True):
        expected = {
            k
            for k, hit in enumerate((i == 0, i == 4, j == 0, j == 4))
            if hit  # the faces the node lies on: lo x, hi x, lo y, hi y
        }
        assert set(np.flatnonzero(row)) == expected
    # Uniform directions: the open half-plane on a side, the closed quadrant
    # at a corner, so three of eight at both.
    counts = admissible(grid, uniform_directions(8)).sum(axis=1)
    assert np.all(counts == 3)


def test_upwind_gradient_is_exact_on_affine_functions_and_monotone():
    grid = BoxGrid(SQUARE, 6)
    directions = uniform_directions(16)
    owner, which = np.nonzero(admissible(grid, directions))
    nodes = np.flatnonzero(~grid.interior)[owner]
    operator = upwind_gradient(grid, nodes, directions[which])
    slope = np.array([0.3, -1.7])
    u = grid.nodes @ slope + 0.25
    assert np.allclose(operator @ u, directions[which] @ slope, atol=1e-12)
    dense = operator.toarray()
    rows = np.arange(len(nodes))
    assert np.all(dense[rows, nodes] >= 0.0)
    dense[rows, nodes] = 0.0
    assert np.all(dense <= 0.0)


def test_upwind_gradient_refuses_to_leave_the_grid_and_unequal_cells():
    grid = BoxGrid(SQUARE, 4)
    with pytest.raises(ValueError, match="leaves the grid"):
        upwind_gradient(grid, np.array([0]), np.array([[1.0, 0.0]]))
    flat = BoxGrid(Box((0.0, 0.0), (2.0, 1.0)), 4)
    with pytest.raises(ValueError, match="square cells"):
        upwind_gradient(flat, np.array([0]), np.array([[-1.0, 0.0]]))


def test_directional_second_differences_are_exact_on_quadratics():
    grid = BoxGrid(SQUARE, 6)
    u = _stretch(grid.nodes) + 0.4 * grid.nodes[:, 0] * grid.nodes[:, 1]
    hessian = np.array([[2.0, 0.4], [0.4, 1.0]])
    for direction in ((1, 0), (1, 1), (-1, 1), (2, 1), (-1, 3)):
        operator, full = directional_second_differences(grid, direction)
        nu = np.array(direction, dtype=float)
        expected = nu @ hessian @ nu / (nu @ nu)
        assert np.allclose((operator @ u)[full], expected)
        assert np.all((operator @ u)[~full] == 0.0)
        width = max(abs(k) for k in direction)
        assert np.all(full) == (width == 1)


# The scheme


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"n": 1}, ValueError, "n must be at least 2"),
        ({"interior": "standard"}, ValueError, "interior"),
        ({"stencil": 13}, ValueError, "9, 17 or 33"),
        ({"stencil": 19}, ValueError, "9, 17 or 33"),  # the 3D stencil
        ({"epsilon": 0.0}, ValueError, "epsilon"),
        ({"directions": 3}, ValueError, "directions must be at least 4"),
        ({"box": Box((0.0, 0.0), (2.0, 1.0))}, ValueError, "square"),
        ({"box": Disk((0.0, 0.0), 1.0)}, TypeError, "2D Box"),
        ({"jacobian_floor": -1.0}, ValueError, "jacobian_floor"),
        ({"spline_degree": 6}, ValueError, "spline_degree"),
    ],
)
def test_the_scheme_checks_its_parameters(change, error, match):
    with pytest.raises(error, match=match):
        SecondBoundary(**change)


def test_the_scheme_supports_transport_problems_in_a_square():
    scheme = SecondBoundary(n=8)
    assert scheme.supports(T16) and scheme.supports(T12)
    assert not scheme.supports(T1)  # Dirichlet
    ellipse = Problem(
        "ellipse",
        Ellipse((0.0, 0.0), (0.8, 0.4)),
        _constant(1.375),
        Transport(_Rotated()),
    )
    assert not scheme.supports(ellipse)  # its bounding box is not a square
    assert SecondBoundary(n=8, box=Box((-1.0, -1.0), (1.0, 1.0))).supports(ellipse)
    small = SecondBoundary(n=8, box=Box((-0.5, -0.5), (0.5, 0.5)))
    assert not small.supports(ellipse)  # the square does not hold the domain
    unknown = Problem("t", SQUARE, _constant(1.0), Transport(Ellipse((0, 0), (1, 1))))
    assert scheme.supports(unknown)
    nowhere = Problem("t", SQUARE, _constant(1.0), Transport(CutQuarterDisk()))
    assert not scheme.supports(nowhere)  # no support function for this target
    with pytest.raises(UnsupportedProblemError, match="SecondBoundary"):
        scheme.discretize(T1)


def test_the_directions_default_to_the_face_normals_of_a_box_target():
    disk = Problem("disk", SQUARE, _constant(np.pi / 4), Transport(Disk((0, 0), 0.5)))
    for problem, directions, count in (
        (T16, None, 4),  # a Box target: its face normals
        (T16, 8, 8),
        (disk, None, 512),
        (disk, 8, 8),
    ):
        grid = SecondBoundary(n=4, directions=directions).discretize(problem)
        target = transport_of(problem).target
        expected = face_normals() if count == 4 else uniform_directions(count)
        allowed = admissible(grid.box_grid, expected)
        assert len(grid.support) == np.sum(allowed)
        _, which = np.nonzero(allowed)
        assert np.allclose(grid.support, support_function(target, expected[which]))


def test_the_scheme_needs_a_nonnegative_f():
    negative = dataclasses.replace(STRETCH, f=_constant(-1.0))
    with pytest.raises(ValueError, match="f >= 0"):
        SecondBoundary(n=4).discretize(negative)


@pytest.mark.parametrize("interior", ["filtered", "monotone"])
@pytest.mark.parametrize("stencil", [9, 17])
def test_the_jacobian_is_the_derivative_of_the_residual(interior, stencil):
    scheme = SecondBoundary(n=8, interior=interior, stencil=stencil)
    grid = scheme.discretize(T16)
    rng = np.random.default_rng(0)
    u = present(T16.exact)(grid.box_grid.nodes) + 1e-3 * rng.standard_normal(81)
    step = rng.standard_normal(81)
    eps = 1e-7
    difference = (
        scheme.residual(grid, u + eps * step) - scheme.residual(grid, u - eps * step)
    ) / (2.0 * eps)
    assert np.allclose(scheme.jacobian(grid, u) @ step, difference, atol=1e-4)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Laplace(SecondBoundary):
    """A subclass with its own interior: ``MA[u] = (u_xx + u_yy)^2 / 4``."""

    def interior_operator(self, grid, v):
        return 0.25 * ((grid.dxx + grid.dyy) @ v) ** 2

    def interior_jacobian(self, grid, v):
        laplace = (grid.dxx + grid.dyy).tocsr()
        return sp.csr_matrix(sp.diags(0.5 * (laplace @ v)) @ laplace)


def test_a_subclass_puts_its_own_scheme_inside_the_square():
    scheme = _Laplace(n=8)
    grid = scheme.discretize(STRETCH)
    u = _stretch(grid.box_grid.nodes)
    residual = scheme.residual(grid, u)
    # (2 + 1)^2 / 4 - f - u(x_0) inside, the unchanged boundary rows outside
    assert np.allclose(residual[grid.interior], 9 / 4 - 2.0 - u[grid.anchor])
    reference = SecondBoundary(n=8)
    assert np.array_equal(
        residual[~grid.interior], reference.residual(grid, u)[~grid.interior]
    )
    rng = np.random.default_rng(3)
    step, eps = rng.standard_normal(u.size), 1e-7
    difference = (
        scheme.residual(grid, u + eps * step) - scheme.residual(grid, u - eps * step)
    ) / (2 * eps)
    interior = grid.interior
    assert np.allclose(
        (scheme.jacobian(grid, u) @ step)[interior], difference[interior], atol=1e-5
    )


def test_the_start_solves_its_neumann_problem():
    scheme = SecondBoundary(n=8)
    grid = scheme.discretize(STRETCH)
    rhs = 2.0 * np.sqrt(scheme.rhs(grid))
    u = scheme.solve_laplace(grid, rhs)
    laplace = (grid.dxx + grid.dyy) @ u
    k = laplace / rhs[grid.interior]
    assert np.allclose(k, k[0])  # one constant for the compatibility
    assert np.allclose(grid.neumann_operator @ u, grid.neumann_data)
    assert u[grid.anchor] == pytest.approx(0.0, abs=1e-14)
    # The start map of a box onto a box is the exact map; the one-sided
    # Neumann rows put the start within O(h) of the exact solution.
    assert np.ptp(u - _stretch(grid.box_grid.nodes)) < grid.box_grid.h[0]


def test_newton_solves_a_quadratic_to_first_order_in_the_gradient():
    errors = []
    for n in (8, 16, 32):
        result = Newton(scheme=SecondBoundary(n=n)).solve(STRETCH)
        assert result.info["converged"]
        assert result.info["residual_max"] < 1e-10
        errors.append(
            _gradient_error(result, lambda x: x * np.array([2.0, 1.0]))["gradient_max"]
        )
    assert errors[0] / errors[1] == pytest.approx(2.0, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(2.0, rel=0.1)


def test_the_solution_is_reported_on_the_nodes_of_the_domain():
    scheme = SecondBoundary(n=8)
    result = Newton(scheme=scheme).solve(dataclasses.replace(T12))
    box_grid = BoxGrid(T12.domain.bbox, 8)
    inside = T12.domain.contains(box_grid.nodes)
    assert np.array_equal(present(result.nodes), box_grid.nodes[inside])
    assert np.array_equal(present(result.interior), box_grid.interior[inside])
    assert np.all(np.isnan(present(result.node_hessian)[~present(result.interior)]))
    assert result.info["unknowns"] == 81
    assert {
        "h",
        "residual_max",
        "u_anchor",
        "filter_width",
        "monotone_fraction",
    } <= set(result.info)
    assert result.info["filter_width"] == pytest.approx(np.sqrt(0.25) + np.pi / 4)
    monotone = Newton(scheme=SecondBoundary(n=8, interior="monotone")).solve(T16)
    assert "filter_width" not in monotone.info


def test_a_target_of_ones_own_by_its_support_function():
    # BFO 2014, Section 6.2: the ellipse M_X B_1 onto M_Y B_1.
    mx, my = np.diag([0.8, 0.4]), np.array([[0.6, 0.2], [0.2, 0.8]])
    inverse = np.linalg.inv(mx) @ np.linalg.inv(my)
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    theta = np.arctan2(np.trace(inverse @ turn), np.trace(inverse))
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    linear = my @ rotation @ np.linalg.inv(mx)
    assert np.allclose(linear, linear.T)
    problem = Problem(
        "ellipse",
        Ellipse((0.0, 0.0), (0.8, 0.4)),
        _constant(np.linalg.det(my) / np.linalg.det(mx)),
        Transport(_Rotated()),
    )
    preset = FDTransport(n=32, directions=64, box=Box((-1.0, -1.0), (1.0, 1.0)))
    with pytest.warns(UserWarning, match="does not check the mass balance"):
        result = preset.solve(problem)  # volume does not know the target
    assert result.info["converged"]
    error = _gradient_error(result, lambda x: x @ linear.T)
    assert error["gradient_max"] < 0.1  # 0.0549 (BFO 2014, Table 2: 0.0667)


# The preset


def test_the_preset_is_newton_on_the_filtered_scheme_from_the_monotone_root():
    preset = FDTransport(n=16, directions=8, box=Box((-1.0, -1.0), (1.0, 1.0)))
    assert preset.scheme == SecondBoundary(
        n=16, directions=8, box=Box((-1.0, -1.0), (1.0, 1.0))
    )
    assert preset.start == Newton(
        scheme=SecondBoundary(
            n=16, interior="monotone", directions=8, box=Box((-1.0, -1.0), (1.0, 1.0))
        ),
        max_iter=200,
    )
    assert SOLVERS["FDTransport"] is FDTransport
    assert set(preset.hparams["init_args"]) == {
        "n",
        "stencil",
        "epsilon",
        "directions",
        "box",
        "jacobian_floor",
        "spline_degree",
        "max_iter",
        "tol",
    }
    result = FDTransport(n=16).solve(T16)
    composed = Newton(scheme=SecondBoundary(n=16), start=FDTransport(n=16).start)
    assert np.array_equal(present(result.values), present(composed.solve(T16).values))
    assert result.info["start_converged"] and result.info["converged"]


def test_the_preset_checks_the_mass_balance():
    unbalanced = dataclasses.replace(T16, f=lambda x: 2.0 * f_of_x(T16)(x))
    with pytest.raises(ValueError, match="out of mass balance"):
        FDTransport(n=8).solve(unbalanced)
    with pytest.raises(UnsupportedProblemError):
        FDTransport(n=8).solve(T1)


def _half_disk(x):
    x = np.asarray(x, dtype=float)
    return (x[..., 0] > 0.0) & (np.sum(x**2, axis=-1) < 0.25)


@dataclasses.dataclass(frozen=True)
class _HalfDisk:
    """A source domain that ``integrate`` does not know."""

    dim: ClassVar[int] = 2
    bbox: ClassVar[Box] = Box((-0.5, -0.5), (0.5, 0.5))

    def contains(self, x):
        x = np.asarray(x, dtype=float)
        return (x[..., 0] >= 0.0) & (np.sum(x**2, axis=-1) <= 0.25)

    def interior(self, x):
        return _half_disk(x)


@pytest.mark.parametrize(
    ("problem", "box", "checked"),
    [
        (T16, None, True),
        (T12, None, True),
        (
            Problem(
                "own target",
                Ellipse((0.0, 0.0), (0.8, 0.4)),
                _constant(0.44 / 0.32),
                Transport(_Rotated()),
            ),
            Box((-1.0, -1.0), (1.0, 1.0)),
            False,
        ),
        (
            Problem(
                "own domain",
                _HalfDisk(),
                _constant(1.0),
                Transport(Disk((0.0, 0.0), np.sqrt(0.5) / 2)),
            ),
            None,
            False,
        ),
        (
            Problem(
                "no support function",
                SQUARE,
                _constant(1.0),
                Transport(CutQuarterDisk()),
            ),
            None,
            None,
        ),
    ],
    ids=lambda p: getattr(p, "name", None),
)
def test_the_preset_solves_exactly_the_problems_it_supports(problem, box, checked):
    preset = FDTransport(n=8, directions=16, box=box)
    if checked is None:
        assert not preset.supports(problem)
        with pytest.raises(UnsupportedProblemError):
            preset.solve(problem)
        return
    assert preset.supports(problem)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preset.solve(problem)
    unchecked = [w for w in caught if "check the mass balance" in str(w.message)]
    assert len(unchecked) == (0 if checked else 1)


def test_the_preset_reaches_t12_and_t16():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for problem in (T16, T12):
            result = FDTransport(n=32).solve(problem)
            assert result.info["converged"], problem.name
    t16 = _gradient_error(
        FDTransport(n=32).solve(T16), lambda x: gradient_fd(present(T16.exact), x)
    )
    # Within 3 % of BFO 2014, Table 1 (0.0220, 0.0127) at N = 32.
    assert t16["gradient_max"] == pytest.approx(0.02137, abs=5e-5)
    assert t16["gradient_rms"] == pytest.approx(0.01264, abs=5e-5)


@pytest.mark.parametrize("problem", [T14, T15a, T15b], ids=lambda p: p.name)
def test_the_preset_solves_the_gaussian_transports_to_first_order(problem):
    """#166: the Gaussian transports, T15a onto its target density, against their
    separable exact solutions (#182). The mass balance is checked and holds, the
    solves converge and the max error about halves from n = 8 to 16, to at most
    3.2e-2 (T15a)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = [FDTransport(n=n).solve(problem) for n in (8, 16)]
    assert all(result.info["converged"] for result in results)
    coarse, fine = (evaluate(result)["max"] for result in results)
    assert fine < 0.6 * coarse
    assert fine < 0.04


# A target density (ADR 0009, #99)


def test_directional_first_differences_are_centred_and_exact_on_quadratics():
    grid = BoxGrid(Box((0.0, 0.0), (1.0, 1.0)), 8)
    x = grid.nodes
    u = 1.5 * x[:, 0] ** 2 - x[:, 0] * x[:, 1] + 0.25 * x[:, 1] ** 2 + x[:, 0]
    gradient = np.stack(
        [3.0 * x[:, 0] - x[:, 1] + 1.0, -x[:, 0] + 0.5 * x[:, 1]], axis=-1
    )[grid.interior]
    for direction in [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 1), (-1, 3)]:
        operator, full = directional_first_differences(grid, direction)
        unit = np.asarray(direction) / np.linalg.norm(direction)
        assert np.allclose((operator @ u)[full], gradient[full] @ unit)
        assert np.all((operator @ u)[~full] == 0.0)
        _, second_full = directional_second_differences(grid, direction)
        assert np.array_equal(full, second_full)


@pytest.mark.parametrize("stencil", [9, 17, 33])
def test_every_frame_gradient_is_exact_on_affine_functions(stencil):
    grid = BoxGrid(Box((-1.0, -1.0), (1.0, 1.0)), 10)
    frames = stencil_frames(stencil)
    u = grid.nodes @ np.array([0.7, -1.3]) + 0.4
    m = int(np.sum(grid.interior))
    values = (frame_gradients(grid, frames) @ u).reshape(len(frames), 2, m)
    for p, frame in enumerate(frames):
        full = np.ones(m, dtype=bool)
        for direction in frame:
            full &= directional_first_differences(grid, tuple(direction))[1]
        assert np.any(full)
        assert np.allclose(values[p, 0, full], 0.7)
        assert np.allclose(values[p, 1, full], -1.3)


def test_the_frame_gradients_of_the_compact_stencil_are_the_papers():
    # BFO 2014, Section 3.2: (D_x1, D_x2) in MA_1 and
    # ((D_v + D_vp) / sqrt 2, (D_v - D_vp) / sqrt 2) in MA_2, with
    # v = (1, 1) / sqrt 2 and vp = (1, -1) / sqrt 2.
    n = 6
    grid = BoxGrid(Box((0.0, 0.0), (1.5, 1.5)), n)
    h = grid.h[0]
    u = np.random.default_rng(5).standard_normal((n + 1) ** 2)
    U = u.reshape(n + 1, n + 1)
    east, west = U[2:, 1:-1], U[:-2, 1:-1]
    north, south = U[1:-1, 2:], U[1:-1, :-2]
    dv = (U[2:, 2:] - U[:-2, :-2]) / (2.0 * np.sqrt(2.0) * h)
    dvp = (U[2:, :-2] - U[:-2, 2:]) / (2.0 * np.sqrt(2.0) * h)
    m = (n - 1) ** 2
    values = (frame_gradients(grid, stencil_frames(9)) @ u).reshape(2, 2, m)
    assert np.allclose(values[0, 0], ((east - west) / (2.0 * h)).ravel())
    assert np.allclose(values[0, 1], ((north - south) / (2.0 * h)).ravel())
    assert np.allclose(values[1, 0], ((dv + dvp) / np.sqrt(2.0)).ravel())
    assert np.allclose(values[1, 1], ((dv - dvp) / np.sqrt(2.0)).ravel())


def transport_problem_with(problem, g, gradient=None):
    """The problem with the target density ``g`` (None: uniform)."""
    target = transport_of(problem).target
    boundary = Transport(target, density=g, density_gradient=gradient)
    return dataclasses.replace(problem, boundary=boundary)


def _tilt(y):
    """``g(y) = exp(y1 / 2 + y2 / 4)``, which tells ``g(p1, p2)`` from ``g(p2, p1)``."""
    y = np.asarray(y, dtype=float)
    return np.exp(0.5 * y[..., 0] + 0.25 * y[..., 1])


def _tilt_gradient(y):
    """``grad g(y) = (1/2, 1/4) g(y)``."""
    return np.array([0.5, 0.25]) * _tilt(y)[..., None]


# DENSITY's g(y) = exp(|y|^2 / 2) takes the same value at (p2, p1) as at
# (p1, p2), so it cannot tell the order of the arguments of g; TILTED's can.
# Its f is DENSITY's, out of mass balance, which discretize does not check.
TILTED = transport_problem_with(DENSITY, _tilt)
TILTED_WITH_GRADIENT = transport_problem_with(DENSITY, _tilt, _tilt_gradient)


def _paper_equation(problem, scheme, u):
    """MA_A - f / g and MA_M of BFO 2014, Section 3.2, written out on the compact stencil.

    The monotone terms take maesolvers' ``a^+ b^+ + kappa (a^- + b^-)``
    (Monotone17) in place of the paper's ``delta`` form, each less ``f / g``
    at its own frame's centred gradient; the accurate operator takes ``f / g``
    at ``(D_x1 u, D_x2 u)``.
    """
    grid = scheme.discretize(problem)
    n, h = scheme.n, grid.box_grid.h[0]
    U = u.reshape(n + 1, n + 1)
    c = U[1:-1, 1:-1]
    east, west, north, south = U[2:, 1:-1], U[:-2, 1:-1], U[1:-1, 2:], U[1:-1, :-2]
    ne, sw, se, nw = U[2:, 2:], U[:-2, :-2], U[2:, :-2], U[:-2, 2:]
    dxx, dyy = (east + west - 2 * c) / h**2, (north + south - 2 * c) / h**2
    dxy = (ne + sw - nw - se) / (4 * h**2)
    dvv, dpp = (ne + sw - 2 * c) / (2 * h**2), (se + nw - 2 * c) / (2 * h**2)
    dx, dy = (east - west) / (2 * h), (north - south) / (2 * h)
    dv, dp = (ne - sw) / (2 * np.sqrt(2) * h), (se - nw) / (2 * np.sqrt(2) * h)
    g = present(transport_of(problem).density)
    f = f_of_x(problem)(grid.box_grid.nodes[grid.interior]).reshape(c.shape)
    kappa = grid.kappa.reshape(c.shape)

    def term(a, b):
        low = np.minimum(a, 0) + np.minimum(b, 0)
        return np.maximum(a, 0) * np.maximum(b, 0) + kappa * low

    axis = np.stack([dx, dy], axis=-1)
    diagonal = np.stack([(dv + dp) / np.sqrt(2), (dv - dp) / np.sqrt(2)], axis=-1)
    ma1 = term(dxx, dyy) - f / g(axis)
    ma2 = term(dvv, dpp) - f / g(diagonal)
    accurate = dxx * dyy - dxy**2 - f / g(axis)
    return accurate.ravel(), np.minimum(ma1, ma2).ravel(), (ma2 < ma1).ravel()


def _uniform_filter_argument(problem, scheme, u):
    """``MA_A - MA_M`` without the right-hand sides, the uniform density's."""
    grid = scheme.discretize(problem)
    uniform = dataclasses.replace(grid, density=None)
    return scheme._accurate(uniform, u) - scheme._monotone(uniform, u)[0]


def _noisy_exact(scheme, problem, scale=1e-3, seed=0):
    grid = scheme.discretize(problem)
    rng = np.random.default_rng(seed)
    nodes = grid.box_grid.nodes
    return present(problem.exact)(nodes) + scale * rng.standard_normal(len(nodes))


@pytest.mark.parametrize("problem", [DENSITY, TILTED], ids=["symmetric", "tilted"])
@pytest.mark.parametrize(
    ("interior", "epsilon"),
    [("monotone", None), ("filtered", None), ("filtered", 1e-3)],
)
def test_the_residual_with_a_density_is_the_papers(problem, interior, epsilon):
    scheme = SecondBoundary(n=8, interior=interior, epsilon=epsilon)
    grid = scheme.discretize(problem)
    u = _noisy_exact(scheme, problem)
    accurate, monotone, diagonal = _paper_equation(problem, scheme, u)
    assert np.any(diagonal) and not np.all(diagonal)  # both frames attain it
    expected = (
        monotone
        if grid.width is None
        else filtered_value(accurate, monotone, grid.width)
    )
    residual = scheme.residual(grid, u)
    assert np.allclose(residual[grid.interior], expected - u[grid.anchor])
    reference = SecondBoundary(n=8, interior=interior, epsilon=epsilon)
    uniform = reference.discretize(transport_problem_with(problem, None))
    assert np.array_equal(  # the boundary rows do not see the density
        residual[~grid.interior], reference.residual(uniform, u)[~grid.interior]
    )
    if grid.width is not None:
        x = (accurate - monotone) / grid.width
        info = scheme.solution(grid, u).info
        assert info["monotone_fraction"] == pytest.approx(np.mean(np.abs(x) > 1.0))
        if epsilon is not None:  # the filter takes both branches
            assert 0.0 < info["monotone_fraction"] < 1.0


def test_the_monotone_fraction_with_a_density_reads_the_equations_filter():
    probe = SecondBoundary(n=8)
    u = _noisy_exact(probe, DENSITY)
    accurate, monotone, _ = _paper_equation(DENSITY, probe, u)
    gap = np.abs(accurate - monotone)
    middle = np.sort(gap)[len(gap) // 2 : len(gap) // 2 + 2]
    width = float(np.mean(middle))  # about half the nodes on each side of the kink
    expected = np.mean(gap > width)
    uniform = np.abs(_uniform_filter_argument(DENSITY, probe, u))
    assert np.mean(uniform > width) != pytest.approx(expected)  # the test can tell
    scheme = SecondBoundary(n=8, epsilon=width)
    info = scheme.solution(scheme.discretize(DENSITY), u).info
    assert info["monotone_fraction"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "problem",
    [DENSITY, DENSITY_WITH_GRADIENT, TILTED, TILTED_WITH_GRADIENT],
    ids=["central", "exact", "tilted-central", "tilted-exact"],
)
@pytest.mark.parametrize(
    ("interior", "stencil", "epsilon"),
    [
        ("filtered", 9, None),
        ("filtered", 9, 1e-3),
        ("monotone", 9, None),
        ("filtered", 17, 1e-3),
        ("monotone", 17, None),
    ],
)
def test_the_jacobian_with_a_density_is_the_derivative_of_the_residual(
    problem, interior, stencil, epsilon
):
    scheme = SecondBoundary(n=8, interior=interior, stencil=stencil, epsilon=epsilon)
    grid = scheme.discretize(problem)
    u = _noisy_exact(scheme, problem, seed=1)
    parts = scheme._weighted(grid, u)
    assert np.any(parts.active > 0) and np.any(parts.active == 0)
    rng = np.random.default_rng(2)
    step = rng.standard_normal(u.size)
    eps = 1e-7
    rows = np.ones(u.size, dtype=bool)
    if grid.width is not None:
        # Froese and Oberman's Jacobian is the derivative off the band 1 < |x| < 2,
        # checked where the difference below stays on one side of the band's edges.
        def side(v):
            weighted = scheme._weighted(grid, v)
            x = np.abs(weighted.accurate - weighted.monotone) / grid.width
            return np.digitize(x, [1.0, 2.0])  # 0, 1 (the band) or 2

        sides = side(u)
        steady = (side(u - eps * step) == sides) & (side(u + eps * step) == sides)
        rows[grid.interior] = steady & (sides != 1)
        if epsilon is not None:  # both sides of the filter
            checked = rows[grid.interior]
            assert np.any(checked & (sides == 0)) and np.any(checked & (sides == 2))
    difference = (
        scheme.residual(grid, u + eps * step) - scheme.residual(grid, u - eps * step)
    ) / (2.0 * eps)
    jacobian = scheme.jacobian(grid, u) @ step
    assert np.allclose(jacobian[rows], difference[rows], atol=1e-4)


def test_a_density_of_one_is_the_uniform_density():
    ones = transport_problem_with(T16, lambda y: np.ones(np.shape(y)[:-1]))
    weighted = FDTransport(n=16).solve(ones)
    uniform = FDTransport(n=16).solve(T16)
    assert weighted.info["converged"] and uniform.info["converged"]
    assert np.allclose(present(weighted.values), present(uniform.values), atol=1e-10)


def test_the_start_takes_f_over_g_at_the_start_map():
    # The start map of SQUARE onto [-1, 1] x [-0.5, 0.5] is y_0(x) = (2 x1, x2).
    problem = transport_problem_with(STRETCH, _tilt)
    scheme = SecondBoundary(n=8)
    grid = scheme.discretize(problem)
    x = grid.box_grid.nodes[grid.interior]
    expected = 2.0 / _tilt(np.stack([2.0 * x[:, 0], x[:, 1]], axis=-1))
    rhs = scheme.rhs(grid)
    assert np.allclose(rhs[grid.interior], expected)
    assert np.all(rhs[~grid.interior] == 0.0)
    # The slope of the monotone terms below zero scales with f / g, not f.
    scale = np.maximum(np.maximum(expected, np.mean(expected)), 1.0)
    assert np.allclose(grid.kappa, np.sqrt(scale))
    u = Newton(scheme=scheme).initial_guess(problem, grid)
    k = ((grid.dxx + grid.dyy) @ u) / (2.0 * np.sqrt(expected))
    assert np.allclose(k, k[0])  # laplace u = k sqrt(f / g(y_0)), the paper's
    assert np.allclose(grid.neumann_operator @ u, grid.neumann_data)


@pytest.mark.parametrize("value", [0.0, np.nan, np.inf], ids=["zero", "nan", "inf"])
def test_the_scheme_refuses_a_density_that_is_not_positive_at_the_start(value):
    problem = transport_problem_with(
        DENSITY, lambda y: np.full(np.shape(y)[:-1], value)
    )
    with pytest.raises(ValueError, match="target density positive and finite"):
        SecondBoundary(n=4).discretize(problem)


def test_the_forms_of_the_scheme_newton_and_the_preset():
    assert SecondBoundary(n=8).handled_forms() == {"target_density"}
    assert FDTransport(n=8).handled_forms() == {"target_density"}
    assert Newton(scheme=SecondBoundary(n=8)).supports(DENSITY)
    # A subclass that puts its own scheme inside declares no form, so refuses.
    assert not _Laplace(n=8).supports(DENSITY) and _Laplace(n=8).supports(T16)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        Newton(scheme=_Laplace(n=8)).solve(DENSITY)


@pytest.mark.parametrize(
    "problem", [DENSITY, DENSITY_WITH_GRADIENT], ids=["central", "exact"]
)
def test_the_preset_converges_at_first_order_with_a_density(problem):
    gradients, values = [], []
    for n in (8, 16, 32):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = FDTransport(n=n).solve(problem)
        assert result.info["converged"] and result.info["start_converged"]
        # u(x_0) absorbs the discrete imbalance, first order as on T16
        assert abs(result.info["u_anchor"]) < 4.0 / n
        gradients.append(_gradient_error(result, exact_gradient)["gradient_max"])
        values.append(evaluate(result)["max"])
    for errors in (gradients, values):
        assert 1.6 < errors[0] / errors[1] < 2.6
        assert 1.6 < errors[1] / errors[2] < 2.6


def test_the_17_point_stencil_solves_with_a_density():
    # Pairs whose arms leave the square must stay out of the minimum: without
    # the mask (available), neither the start nor Newton takes a step (#149).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FDTransport(n=16, stencil=17).solve(DENSITY)
    assert result.info["converged"] and result.info["start_converged"]
    assert result.info["iterations"] > 0 and result.info["start_iterations"] > 0


def test_central_differences_of_g_reach_the_root_of_the_exact_gradient():
    central = FDTransport(n=16).solve(DENSITY)
    exact = FDTransport(n=16).solve(DENSITY_WITH_GRADIENT)
    assert np.allclose(present(central.values), present(exact.values), atol=1e-8)
