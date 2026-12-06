"""The meshfree monotone scheme of Froese (2017) on a 2D point cloud.

B. D. Froese, "Convergent approximation of non-continuous surfaces of
prescribed Gaussian curvature", arXiv 1601.06315 (2017), Section 6, with the
stencils of B. D. Froese, "Meshfree finite difference approximations for
functions of the eigenvalues of the Hessian", arXiv 1512.06287v1 (2015),
Section 3, the paper's reference [17]. The points are the nodes of a uniform grid of
spacing ``h`` inside the domain and points on its boundary, much closer
together there. At an interior point and a direction ``nu``, the stencil is
one neighbour in each quadrant of the axes ``nu``, ``nu^perp``, the one that
lies closest in angle to the line ``x0 + t nu`` within the search radius
``delta``; from it come a monotone second difference along ``nu`` and,
along the axes, monotone one-sided first differences. The discrete equation
at an interior point is eq. (24) of the paper, written as a residual,

    min(det^h - F(x, p^h), lambda_1^h) = 0,

with ``det^h`` the smallest product of the second differences along the two
directions of a frame (:func:`~maesolvers.classical.monotone.frame_values`),
``lambda_1^h`` the smallest second difference over the directions, and
``p^h`` the upwind gradient of the eikonal equation; the boundary points
carry the Dirichlet data, eq. (25).

The numerical kernels are module-level pure functions:
:func:`frame_count`, :func:`search_radius`, :func:`stencil_directions`,
:func:`point_cloud`, :func:`quadrant_neighbours`,
:func:`second_difference_weights`, :func:`gradient_weights` and
:func:`upwind_gradient`. :class:`Meshfree` composes them into a
:class:`~maesolvers.classical.schemes.Scheme` that
:class:`~maesolvers.classical.iterations.Newton` solves.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.spatial import KDTree

from maesolvers.classical.monotone import (
    frame_jacobian,
    monotone_jacobian,
    monotone_kappa,
    monotone_operator,
)
from maesolvers.classical.schemes import Scheme, _scattered
from maesolvers.core._params import integer, nonnegative, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.domains import Box, Disk, Domain, HalfDisk
from maesolvers.core.problem import RHS, Problem
from maesolvers.core.solver import Solution, UnsupportedProblemError

_SNAP = 1e-12
"""A neighbour closer to an axis than this many times its distance lies on it."""

_TIE = 1e12
"""``sin^2`` of the angle to the line is compared on a grid of ``1 / _TIE``, so
that two points on the same ray tie and the nearer one wins."""

_CHUNK = 20_000
"""Interior points whose neighbourhoods :func:`quadrant_neighbours` holds at once."""


def frame_count(h: float) -> int:
    """Return the number of frames, ``K = ceil(h^(-1/4))``.

    The paper (arXiv 1601.06315v4, Section 6.1) takes the frames
    ``j = 1, ..., pi / (2 dtheta)`` with ``dtheta ~ 2 pi h^(1/4)``; read
    literally, that ``dtheta`` exceeds ``pi/2`` for every ``h`` of its
    Table 1, which leaves no frame at all. Here the number of frames is
    ``h^(-1/4)`` rounded up, and ``dtheta = pi / (2 K)``
    (``benchmarks/froese_meshfree.md``, Finding 1).

    Parameters
    ----------
    h
        The grid spacing, positive.

    Returns
    -------
    int
        At least 1: 2 at ``h = 2^-3`` and ``2^-4``, 3 at ``2^-5`` and
        ``2^-6``, 4 at ``2^-7``.
    """
    h = positive("h", h)
    # The guard keeps an exact power such as h = 1/16 from rounding up.
    return max(1, math.ceil(h**-0.25 * (1.0 - 1e-12)))


def search_radius(h: float, dtheta: float) -> float:
    """Return the search radius ``delta = h (1 + cos(dtheta/2) cot(dtheta/2) + sin(dtheta/2))``.

    Within ``delta`` of a point at least ``delta`` from the boundary, a grid
    of spacing ``h`` has a point in every wedge of angle ``dtheta`` (Froese
    2015, Lemma 10).

    Parameters
    ----------
    h
        The grid spacing, positive.
    dtheta
        The angular resolution, in ``(0, pi)``.

    Returns
    -------
    float
    """
    half = dtheta / 2.0
    return h * (1.0 + math.cos(half) / math.tan(half) + math.sin(half))


def stencil_directions(frames: int) -> np.ndarray:
    """Return the angles of the directions of ``frames`` frames.

    Frame ``j`` (``j = 1, ..., K``) holds the directions at ``j dtheta`` and
    ``j dtheta + pi/2``, ``dtheta = pi / (2 K)``: the set ``V^h`` of the
    paper, whose second directions are its first ones turned by a right
    angle.

    Parameters
    ----------
    frames
        ``K``, at least 1.

    Returns
    -------
    numpy.ndarray
        Shape ``(2 K,)``: the angles ``m dtheta``, ``m = 1, ..., 2 K``, in
        ``(0, pi]``. Direction ``m`` and ``m + K`` make frame ``m``; the last
        frame, ``pi/2`` and ``pi``, is the axes.
    """
    k = integer("frames", frames, 1)
    return np.arange(1, 2 * k + 1) * (np.pi / (2 * k))


def _boundary_distance(domain: Domain, x: np.ndarray) -> np.ndarray:
    """Distance from points of the closed domain to its boundary."""
    if isinstance(domain, Box):
        return np.min(np.minimum(x - domain.lo, np.asarray(domain.hi) - x), axis=-1)
    if isinstance(domain, Disk):
        return domain.radius - np.linalg.norm(x - np.asarray(domain.center), axis=-1)
    assert isinstance(domain, HalfDisk)
    return np.minimum(x[..., 0], 1.0 - np.linalg.norm(x, axis=-1))


def _segment(start: np.ndarray, end: np.ndarray, spacing: float) -> np.ndarray:
    """Equally spaced points from ``start`` to ``end``, at most ``spacing`` apart, ends included."""
    count = max(1, math.ceil(float(np.linalg.norm(end - start)) / spacing - 1e-9))
    t = np.linspace(0.0, 1.0, count + 1)[:, None]
    return (1.0 - t) * start + t * end


def _arc(
    center: np.ndarray, radius: float, start: float, stop: float, steps: int
) -> np.ndarray:
    """Return ``steps + 1`` points equally spaced in angle from ``start`` to ``stop``."""
    t = np.linspace(start, stop, steps + 1)
    return center + radius * np.stack([np.cos(t), np.sin(t)], axis=-1)


def _boundary_points(domain: Domain, h: float, density: float) -> np.ndarray:
    """Return the boundary points of :func:`point_cloud`, each once."""
    count = math.ceil(density * h**-1.5 - 1e-9) + 2
    spacing = 2.0 / (count - 1)
    if isinstance(domain, Box):
        (x0, y0), (x1, y1) = domain.lo, domain.hi
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
        sides = [_segment(a, b, spacing)[:-1] for a, b in itertools.pairwise(corners)]
        return np.concatenate(sides)
    if isinstance(domain, Disk):
        circle = _arc(
            np.asarray(domain.center), domain.radius, 0.0, 2 * np.pi, 4 * count
        )
        return circle[:-1]
    assert isinstance(domain, HalfDisk)
    side = _segment(np.array([0.0, -1.0]), np.array([0.0, 1.0]), spacing)
    arc = _arc(np.zeros(2), 1.0, -np.pi / 2, np.pi / 2, 2 * count)
    return np.concatenate([side, arc[1:-1]])


def point_cloud(
    domain: Domain, n: int, clearance: float = 0.5, boundary_density: float = 4.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the point cloud of :class:`Meshfree` on a domain.

    The grid points are ``lo + h k`` over the bounding box, with ``n`` cells
    across its shortest side (``h = 1/n`` on the unit square and on the
    half disk, ADR 0001), that lie in the open domain at least
    ``clearance h`` from its boundary. The boundary points follow the
    paper's Fig. 3: with ``M = ceil(boundary_density h^(-3/2)) + 2``, a
    straight side has points ``2 / (M - 1)`` apart, ends included, and a
    circle ``4 M`` points equally spaced in angle, whatever its radius. On
    the half disk at ``h = 2^-3`` that is the ``93`` points on the side and
    ``187`` on the arc of Fig. 3, and the clearance ``h/2`` leaves its 81
    grid points (``benchmarks/froese_meshfree.md``, Finding 2).

    Parameters
    ----------
    domain
        A 2D :class:`~maesolvers.core.domains.Box`, a
        :class:`~maesolvers.core.domains.Disk` or a
        :class:`~maesolvers.core.domains.HalfDisk`.
    n
        Cells across the shortest side of the bounding box, at least 2.
    clearance
        Nonnegative: the least distance from a grid point to the boundary,
        in units of ``h``.
    boundary_density
        Positive: the ``c`` of ``M = ceil(c h^(-3/2)) + 2``.

    Returns
    -------
    tuple
        ``(nodes, interior, h)``: the points, shape ``(N, 2)``, the grid
        points first, then the boundary points; which of them are grid
        points, shape ``(N,)``; and the spacing ``h``.

    Raises
    ------
    TypeError
        If the domain is none of the three.
    """
    if not (
        (isinstance(domain, Box) and domain.dim == 2)
        or isinstance(domain, (Disk, HalfDisk))
    ):
        raise TypeError(
            "point_cloud takes a 2D Box, a Disk or a HalfDisk, got "
            f"{type(domain).__name__}"
        )
    n = integer("n", n, 2)
    box = domain.bbox
    sides = np.subtract(box.hi, box.lo)
    h = float(np.min(sides)) / n
    axes = [
        lo + h * np.arange(math.floor(side / h + 1e-9) + 1)
        for lo, side in zip(box.lo, sides, strict=False)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    inside = domain.interior(grid)
    far = _boundary_distance(domain, grid) >= clearance * h * (1.0 - 1e-12)
    grid = grid[inside & far]
    boundary = _boundary_points(domain, h, boundary_density)
    nodes = np.concatenate([grid, boundary])
    interior = np.zeros(len(nodes), dtype=bool)
    interior[: len(grid)] = True
    return nodes, interior, h


def quadrant_neighbours(
    nodes: np.ndarray, rows: np.ndarray, angles: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the stencil of each point and direction: one neighbour per quadrant.

    For the point ``x0 = nodes[r]`` and the direction ``nu`` at angle
    ``theta``, a neighbour ``x`` within ``radius`` has the coordinates
    ``C = (x - x0) . nu`` and ``S = (x - x0) . nu^perp``; the quadrants are
    the angles ``[0, pi/2)``, ``[pi/2, pi)``, ``[pi, 3 pi/2)`` and
    ``[3 pi/2, 2 pi)`` from ``nu`` (Froese 2015, eq. (7)), so a neighbour on
    the line lies in the first or the third. In each quadrant the neighbour
    with the least ``sin^2`` of its angle to the line is chosen, the nearest
    on a tie (the paper's rule). Where the neighbour of the first quadrant
    lies on the line, that of the fourth has no weight
    (:func:`second_difference_weights`, :func:`gradient_weights`); if the
    fourth is empty it is then filled with ``x0`` itself at ``C = 0,
    S = -1``, and the second with ``C = 0, S = 1`` where the third lies on
    the line.

    Parameters
    ----------
    nodes
        Shape ``(N, 2)``: every point of the cloud.
    rows
        Shape ``(R,)``: the indices of the points that need a stencil.
    angles
        Shape ``(A,)``: the directions' angles.
    radius
        The search radius.

    Returns
    -------
    tuple of numpy.ndarray
        ``(index, C, S, found)``, each of shape ``(A, R, 4)``: the
        neighbour's index in ``nodes``, its coordinates, and whether the
        quadrant has one (a filled quadrant counts as found).
    """
    tree = KDTree(nodes)
    shape = (len(angles), len(rows), 4)
    index = np.zeros(shape, dtype=np.intp)
    along = np.zeros(shape)
    across = np.zeros(shape)
    found = np.zeros(shape, dtype=bool)
    for lo in range(0, len(rows), _CHUNK):
        part = rows[lo : lo + _CHUNK]
        pairs = KDTree(nodes[part]).sparse_distance_matrix(
            tree, radius, output_type="ndarray"
        )
        i, j, r = pairs["i"], pairs["j"], pairs["v"]
        keep = (j != part[i]) & (r > 0.0)
        i, j, r = i[keep], j[keep], r[keep]
        d = nodes[j] - nodes[part[i]]
        for a, theta in enumerate(angles):
            c, s = math.cos(theta), math.sin(theta)
            cc = d[:, 0] * c + d[:, 1] * s
            ss = d[:, 1] * c - d[:, 0] * s
            cc[np.abs(cc) <= _SNAP * r] = 0.0
            ss[np.abs(ss) <= _SNAP * r] = 0.0
            quadrant = np.select(
                [(cc > 0) & (ss >= 0), (cc <= 0) & (ss > 0), (cc < 0) & (ss <= 0)],
                [0, 1, 2],
                3,
            )
            key = np.rint((ss / r) ** 2 * _TIE)
            order = np.lexsort((r, key, quadrant, i))
            group = i[order] * 4 + quadrant[order]
            first = np.ones(len(order), dtype=bool)
            first[1:] = group[1:] != group[:-1]
            chosen = order[first]
            row, q = i[chosen] + lo, quadrant[chosen]
            index[a, row, q] = j[chosen]
            along[a, row, q] = cc[chosen]
            across[a, row, q] = ss[chosen]
            found[a, row, q] = True
    own = np.broadcast_to(rows[None, :], shape[:2])
    for line, empty, sign in ((0, 3, -1.0), (2, 1, 1.0)):
        fill = found[..., line] & (across[..., line] == 0.0) & ~found[..., empty]
        index[..., empty][fill] = own[fill]
        along[..., empty][fill] = 0.0
        across[..., empty][fill] = sign
        found[..., empty][fill] = True
    return index, along, across, found


def second_difference_weights(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Return the weights ``a_j`` of the monotone second difference along ``nu``.

    ``D_nu nu u(x0) = sum_j a_j (u(x_j) - u(x0))`` for the stencil of
    :func:`quadrant_neighbours`, with the coefficients of Froese 2015,
    eq. (10) (Froese 2017, p. 24): the solution of
    ``sum a_j C_j = sum a_j S_j = 0`` and ``sum a_j C_j^2 / 2 = 1``, so the
    difference is exact on ``(x . nu)^2 / 2`` and on linear functions. Every
    ``a_j`` is nonnegative, so the difference is monotone.

    Parameters
    ----------
    c, s
        Shape ``(..., 4)``: the coordinates ``C_j``, ``S_j`` of the
        neighbours in the quadrants 1 to 4.

    Returns
    -------
    numpy.ndarray
        Shape ``(..., 4)``.
    """
    c1, c2, c3, c4 = np.moveaxis(c, -1, 0)
    s1, s2, s3, s4 = np.moveaxis(s, -1, 0)
    back = c3 * s2 - c2 * s3
    front = c1 * s4 - c4 * s1
    det = back * (c1**2 * s4 - c4**2 * s1) - front * (c3**2 * s2 - c2**2 * s3)
    weights = np.stack(
        [2.0 * s4 * back, 2.0 * s3 * front, -2.0 * s2 * front, -2.0 * s1 * back],
        axis=-1,
    )
    return weights / det[..., None]


def gradient_weights(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Return the weights ``b_j`` of the two one-sided first differences along ``nu``.

    ``b_1 (u(x_1) - u(x0)) + b_4 (u(x_4) - u(x0))``, from the neighbours
    ahead, is exact on linear functions for ``-du/dnu``, and
    ``b_2 (u(x_2) - u(x0)) + b_3 (u(x_3) - u(x0))``, from those behind, for
    ``du/dnu`` (Froese 2017, p. 24). Every ``b_j`` is at most zero, so both
    are nondecreasing in the differences ``u(x0) - u(x_j)``.

    Parameters
    ----------
    c, s
        Shape ``(..., 4)``, as in :func:`second_difference_weights`.

    Returns
    -------
    numpy.ndarray
        Shape ``(..., 4)``: ``b_1`` to ``b_4``.
    """
    c1, c2, c3, c4 = np.moveaxis(c, -1, 0)
    s1, s2, s3, s4 = np.moveaxis(s, -1, 0)
    ahead = s1 * c4 - c1 * s4
    behind = s2 * c3 - c2 * s3
    return np.stack([s4 / ahead, -s3 / behind, s2 / behind, -s1 / ahead], axis=-1)


def upwind_gradient(
    ahead: np.ndarray, behind: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the upwind gradient from the one-sided differences along the axes.

    Along each axis ``max(ahead, behind, 0)`` is the monotone approximation
    of ``|du/dx_i|`` of the eikonal equation (Froese 2017, p. 24), where
    ``ahead`` approximates ``-du/dx_i`` and ``behind`` ``du/dx_i``. The sign
    goes with the branch that attains it: ``-ahead`` where ``ahead`` does
    (``ahead`` first on a tie), ``behind`` where ``behind`` does, and 0
    where neither is positive. So ``|p|^2`` is the paper's
    ``|D^h u|^2``, and ``p`` is exact on linear functions.

    Parameters
    ----------
    ahead, behind
        Shape ``(d, m)``: the two differences along each axis.

    Returns
    -------
    tuple of numpy.ndarray
        ``(p, branch)``: ``p`` of shape ``(m, d)``, and ``branch`` of shape
        ``(d, m)``, 1 where ``ahead`` attains the maximum, 2 where
        ``behind`` does, 0 where neither is positive.
    """
    first = (ahead >= behind) & (ahead > 0.0)
    second = ~first & (behind > 0.0)
    branch = np.where(first, 1, np.where(second, 2, 0))
    p = np.where(first, -ahead, np.where(second, behind, 0.0))
    return p.T, branch


def _difference_matrix(
    size: int, rows: np.ndarray, index: np.ndarray, weights: np.ndarray
) -> sp.csr_matrix:
    """``sum_j w_j (u_j - u_row)`` as a sparse ``(len(rows), size)`` matrix."""
    count = len(rows)
    r = np.concatenate([np.repeat(np.arange(count), 4), np.arange(count)])
    c = np.concatenate([index.ravel(), rows])
    v = np.concatenate([weights.ravel(), -weights.sum(axis=1)])
    return sp.csr_matrix((v, (r, c)), shape=(count, size))


@dataclass(frozen=True, eq=False)
class MeshfreeGrid:
    """One problem discretised by :class:`Meshfree`, its working context.

    Only :class:`Meshfree` reads the fields; they are not a stable
    interface. The unknowns are the values at the grid points; the boundary
    points carry the Dirichlet data.

    Attributes
    ----------
    h
        The grid spacing.
    frames
        ``K``.
    radius
        The search radius.
    nodes
        Shape ``(N, 2)``: the grid points, then the boundary points.
    interior
        Shape ``(N,)``: the grid points, which carry the unknowns.
    dropped
        Grid points left out because a stencil found no neighbour in a
        quadrant (Froese 2015, Section 4.1).
    f
        The right-hand side at the unknowns: ``f`` for a
        :data:`~maesolvers.core.domains.Field`; for an
        :class:`~maesolvers.core.problem.RHS`, ``F`` at the discrete
        harmonic function with the Dirichlet data.
    rhs
        The problem's RHS, or None for a Field.
    boundary_values
        The Dirichlet data at the boundary points.
    operators
        The second differences on the unknowns, stacked frame by frame,
        shape ``(2 K m, m)``, in the order of ``data``.
    data
        Their Dirichlet contributions, shape ``(K, 2, m)``.
    ahead, behind
        The one-sided first differences along ``x`` and ``y`` on the
        unknowns, two matrices of shape ``(m, m)`` each.
    ahead_data, behind_data
        Their Dirichlet contributions, shape ``(2, m)``.
    kappa
        The slope of :func:`~maesolvers.classical.monotone.frame_values`
        below zero, ``sqrt(max(f, mean f, 1))``.
    floor
        The Jacobian floor, ``jacobian_floor / (2 h^2)``.
    laplace
        Solves ``(D_xx + D_yy) v = rhs`` by a sparse LU factorisation.
    """

    h: float
    frames: int
    radius: float
    nodes: np.ndarray
    interior: np.ndarray
    dropped: int
    f: np.ndarray
    rhs: RHS | None
    boundary_values: np.ndarray
    operators: sp.csr_matrix
    data: np.ndarray
    ahead: tuple[sp.csr_matrix, sp.csr_matrix]
    behind: tuple[sp.csr_matrix, sp.csr_matrix]
    ahead_data: np.ndarray
    behind_data: np.ndarray
    kappa: np.ndarray
    floor: float
    laplace: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, kw_only=True)
class Meshfree(Scheme):
    """The meshfree monotone scheme of Froese (2017) on a 2D point cloud.

    At every grid point ``x`` the discrete equation is

        min(det^h - F(x, p^h), lambda_1^h) = 0,

    eq. (24) of the paper with its sign turned, on the points of
    :func:`point_cloud`. With ``K`` frames of directions
    (:func:`stencil_directions`), ``det^h`` is the least over the frames of
    the product of the two second differences
    (:func:`second_difference_weights`) on the meshfree stencils of
    :func:`quadrant_neighbours` within :func:`search_radius`; below zero each
    product continues with the slope ``kappa = sqrt(max(f, mean f, 1))``, as
    in :class:`~maesolvers.classical.monotone.Monotone17`
    (:func:`~maesolvers.classical.monotone.frame_values`). ``lambda_1^h``
    is the least second difference over the ``2 K`` directions, and ``p^h``
    the :func:`upwind_gradient` along the axes. A grid function is a root
    of this residual exactly when it is a root of the paper's
    ``max(-det^+ + F, -lambda_1)``: both need ``lambda_1^h >= 0``, and then
    no second difference is negative and the continuation is not used. The
    continuation keeps the residual strictly increasing in a negative
    second difference, where the paper's product is flat, so that its
    Jacobian there is not zero and Newton's steps have a direction.

    The scheme is monotone when ``F`` does not decrease as any ``|p_i|``
    grows, as for prescribed Gaussian curvature,
    ``F = kappa(x) (1 + |p|^2)^2``; for another ``F`` of ``grad u`` it is
    consistent but need not be monotone. It declares the form
    ``rhs_gradient`` (ADR 0009) and not ``rhs_u``.

    Parameters
    ----------
    n
        Cells across the shortest side of the bounding box: ``h = 1/n`` on
        the unit square and on the half disk (ADR 0001); at least 2.
    frames
        The number ``K`` of frames, at least 1, so ``2 K`` directions
        ``dtheta = pi / (2 K)`` apart; None (the default) takes
        :func:`frame_count` of ``h``, ``ceil(h^(-1/4))``.
    clearance
        Nonnegative: the grid points closer than ``clearance h`` to the
        boundary are left out (:func:`point_cloud`).
    boundary_density
        Positive: the ``c`` of the ``M = ceil(c h^(-3/2)) + 2`` of
        :func:`point_cloud`.
    jacobian_floor
        Positive; :meth:`jacobian` keeps every factor of a product at least
        ``jacobian_floor / (2 h^2)``, as
        :class:`~maesolvers.classical.monotone.Monotone17` does.

    Attributes
    ----------
    domains : tuple of type
        ``(Box, Disk, HalfDisk)``; a box must be 2D.
    boundaries : tuple of type
        ``(Dirichlet,)``.
    dims : tuple of int
        ``(2,)``.
    forms : frozenset of str
        ``{"rhs_gradient"}``.
    """

    forms = frozenset({"rhs_gradient"})

    domains: ClassVar[tuple[type, ...]] = (Box, Disk, HalfDisk)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    n: int = 64
    frames: int | None = None
    clearance: float = 0.5
    boundary_density: float = 4.0
    jacobian_floor: float = 1e-12

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 2))
        if self.frames is not None:
            object.__setattr__(self, "frames", integer("frames", self.frames, 1))
        object.__setattr__(self, "clearance", nonnegative("clearance", self.clearance))
        object.__setattr__(
            self,
            "boundary_density",
            positive("boundary_density", self.boundary_density),
        )
        object.__setattr__(
            self, "jacobian_floor", positive("jacobian_floor", self.jacobian_floor)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a 2D box, a disk or the half disk with Dirichlet data.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return (
            isinstance(problem.domain, self.domains)
            and isinstance(problem.boundary, self.boundaries)
            and problem.dim in self.dims
        )

    def discretize(self, problem: Problem) -> MeshfreeGrid:
        """Build the point cloud, the stencils and their difference operators.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        MeshfreeGrid

        Raises
        ------
        UnsupportedProblemError
            If :meth:`supports` is False.
        ValueError
            If ``f`` is negative or not finite at a grid point, or no grid
            point keeps a stencil.
        """
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"Meshfree does not support {problem.name}: it needs a 2D Box, a "
                "Disk or a HalfDisk with a Dirichlet boundary, and no equation "
                "form but rhs_gradient"
            )
        assert isinstance(problem.boundary, Dirichlet)  # supports guarantees it
        nodes, interior, h = point_cloud(
            problem.domain, self.n, self.clearance, self.boundary_density
        )
        frames = frame_count(h) if self.frames is None else self.frames
        radius = search_radius(h, np.pi / (2 * frames))
        # The 2 K directions, then the x axis for the gradient; the y axis is
        # direction K - 1, at pi/2.
        angles = np.append(stencil_directions(frames), 0.0)
        dropped = 0
        while True:
            rows = np.flatnonzero(interior)
            if rows.size == 0:
                raise ValueError(
                    f"Meshfree(n={self.n}) keeps no grid point of {problem.name}"
                )
            index, c, s, found = quadrant_neighbours(nodes, rows, angles, radius)
            lacking = ~np.all(found, axis=(0, 2))
            if not lacking.any():
                break
            # A grid point without a stencil leaves the cloud, which changes
            # the neighbourhoods of the others: search again.
            dropped += int(lacking.sum())
            keep = np.ones(len(nodes), dtype=bool)
            keep[rows[lacking]] = False
            nodes, interior = nodes[keep], interior[keep]
        boundary_values = problem.boundary.g(nodes[~interior])
        size, m = len(nodes), len(rows)

        def split(matrix: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
            return (
                sp.csr_matrix(matrix[:, interior]),
                matrix[:, ~interior] @ boundary_values,
            )

        second = second_difference_weights(c, s)
        parts = [
            split(_difference_matrix(size, rows, index[a], second[a]))
            for a in range(2 * frames)
        ]
        # Stacked frame by frame: direction a is frame a mod K, axis a // K.
        order = [axis * frames + j for j in range(frames) for axis in (0, 1)]
        operators = sp.csr_matrix(sp.vstack([parts[a][0] for a in order]))
        data = np.array([parts[a][1] for a in order]).reshape(frames, 2, m)
        first = gradient_weights(c, s)
        ahead, behind, ahead_data, behind_data = [], [], [], []
        for a in (2 * frames, frames - 1):  # the x and the y axis
            for columns, matrices, values in (
                ([0, 3], ahead, ahead_data),
                ([1, 2], behind, behind_data),
            ):
                weights = np.zeros_like(first[a])
                weights[:, columns] = first[a][:, columns]
                matrix, contribution = split(
                    _difference_matrix(size, rows, index[a], weights)
                )
                matrices.append(matrix)
                values.append(contribution)
        laplacian = parts[frames - 1][0] + parts[2 * frames - 1][0]
        laplace_data = parts[frames - 1][1] + parts[2 * frames - 1][1]
        solve = factorized(sp.csc_matrix(laplacian))

        def laplace(rhs: np.ndarray) -> np.ndarray:
            return solve(rhs - laplace_data)

        source = problem.f
        rhs = source if isinstance(source, RHS) else None
        points = nodes[interior]
        if rhs is None:
            assert not isinstance(source, RHS)
            f = np.asarray(source(points), dtype=float)
        else:
            # The reference right-hand side: F at the discrete harmonic
            # function with the boundary data, as Standard9 takes it.
            harmonic = laplace(np.zeros(m))
            p, _ = upwind_gradient(
                np.array([a @ harmonic for a in ahead]) + np.array(ahead_data),
                np.array([b @ harmonic for b in behind]) + np.array(behind_data),
            )
            f = rhs.values(points, harmonic, p)
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise ValueError(
                f"Meshfree needs a finite f >= 0 at the grid points, and "
                f"{problem.name} has f from {np.min(f)} to {np.max(f)} there"
            )
        return MeshfreeGrid(
            h=h,
            frames=frames,
            radius=radius,
            nodes=nodes,
            interior=interior,
            dropped=dropped,
            f=f,
            rhs=rhs,
            boundary_values=boundary_values,
            operators=operators,
            data=data,
            ahead=(ahead[0], ahead[1]),
            behind=(behind[0], behind[1]),
            ahead_data=np.array(ahead_data),
            behind_data=np.array(behind_data),
            kappa=monotone_kappa(f, 2),
            floor=self.jacobian_floor / (2.0 * h * h),
            laplace=laplace,
        )

    def rhs(self, grid: MeshfreeGrid) -> np.ndarray:
        """Return the right-hand side at the unknowns.

        For an :class:`~maesolvers.core.problem.RHS`, ``F`` at the discrete
        harmonic function with the Dirichlet data, the reference from which
        :class:`~maesolvers.classical.iterations.Newton` starts and against
        which it scales its tolerance; :meth:`residual` evaluates ``F`` at
        the unknowns it is given.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.f

    def second_differences(self, grid: MeshfreeGrid, v: np.ndarray) -> np.ndarray:
        """Return the second differences of every frame at the grid points.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Shape ``(K, 2, m)``: frame ``j`` holds the directions at
            ``(j + 1) dtheta`` and ``(j + 1) dtheta + pi/2``.
        """
        return (grid.operators @ v).reshape(grid.data.shape) + grid.data

    def gradient(
        self, grid: MeshfreeGrid, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the upwind gradient at the grid points and its branches.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        tuple of numpy.ndarray
            ``(p, branch)`` of :func:`upwind_gradient`: shape ``(m, 2)`` and
            ``(2, m)``.
        """
        ahead = np.array([a @ v for a in grid.ahead]) + grid.ahead_data
        behind = np.array([b @ v for b in grid.behind]) + grid.behind_data
        return upwind_gradient(ahead, behind)

    def _right_side(self, grid: MeshfreeGrid, v: np.ndarray) -> np.ndarray:
        """``F(x, p^h)`` at the unknowns, or ``f`` for a Field."""
        if grid.rhs is None:
            return grid.f
        p, _ = self.gradient(grid, v)
        return grid.rhs.values(grid.nodes[grid.interior], v, p)

    def residual(self, grid: MeshfreeGrid, v: np.ndarray) -> np.ndarray:
        """``min(det^h - F(x, p^h), lambda_1^h)`` at the grid points.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
        """
        d = self.second_differences(grid, v)
        det, _ = monotone_operator(d, np.ones(d.shape[::2], dtype=bool), grid.kappa)
        smallest = d.min(axis=(0, 1))
        return np.minimum(det - self._right_side(grid, v), smallest)

    def jacobian(self, grid: MeshfreeGrid, v: np.ndarray) -> sp.csc_matrix:
        """Return a generalised Jacobian of :meth:`residual`; ``-J`` is an M-matrix.

        Where the determinant branch attains the minimum (the first on a
        tie), the row is that of
        :func:`~maesolvers.classical.monotone.monotone_jacobian`, less
        ``F_p`` times the derivative of the active branch of
        :func:`upwind_gradient`; elsewhere it is the second difference that
        attains ``lambda_1^h``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        scipy.sparse.csc_matrix
        """
        d = self.second_differences(grid, v)
        det, active = monotone_operator(
            d, np.ones(d.shape[::2], dtype=bool), grid.kappa
        )
        flat = d.reshape(-1, d.shape[-1])
        least = flat.argmin(axis=0)
        on_det = det - self._right_side(grid, v) <= flat[least, np.arange(len(v))]
        jacobian = monotone_jacobian(d, active, grid.kappa, grid.floor, grid.operators)
        if grid.rhs is not None:
            p, branch = self.gradient(grid, v)
            _, dp = grid.rhs.derivatives(grid.nodes[grid.interior], v, p)
            for axis in range(2):
                ahead = np.where(branch[axis] == 1, dp[:, axis], 0.0)
                behind = np.where(branch[axis] == 2, dp[:, axis], 0.0)
                jacobian = (
                    jacobian
                    + sp.diags(ahead) @ grid.ahead[axis]
                    - sp.diags(behind) @ grid.behind[axis]
                )
        chosen = (np.arange(len(flat))[:, None] == least).reshape(d.shape)
        smallest = frame_jacobian(grid.operators, chosen.astype(float))
        return sp.csc_matrix(
            sp.diags(on_det.astype(float)) @ jacobian
            + sp.diags((~on_det).astype(float)) @ smallest
        )

    def solve_laplace(self, grid: MeshfreeGrid, rhs: np.ndarray) -> np.ndarray:
        """Solve ``D_xx u + D_yy u = rhs`` with the Dirichlet data for the unknowns.

        ``D_xx`` and ``D_yy`` are the second differences of the axis frame,
        the 5-point Laplacian away from the boundary.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        rhs
            The right-hand side at the grid points.

        Returns
        -------
        numpy.ndarray
        """
        return grid.laplace(rhs)

    def solution(self, grid: MeshfreeGrid, v: np.ndarray) -> Solution:
        """Point values, the interpolant and the final residual.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        Solution
            ``u`` is the Clough-Tocher interpolant through the values at
            the points; the scheme has no Hessian. ``info`` holds the
            spacing ``h``, ``frames``, ``dtheta``, the search ``radius``,
            ``boundary_points``, ``dropped`` (:class:`MeshfreeGrid`),
            ``residual_max``, the max absolute residual, and
            ``interpolant``, ``"clough_tocher"``.
        """
        values = np.empty(len(grid.nodes))
        values[grid.interior] = v
        values[~grid.interior] = grid.boundary_values
        return Solution(
            u=_scattered(grid.nodes, values),
            nodes=grid.nodes,
            values=values,
            interior=grid.interior,
            unknowns=int(v.size),
            info={
                "h": (grid.h, grid.h),
                "frames": grid.frames,
                "dtheta": float(np.pi / (2 * grid.frames)),
                "radius": grid.radius,
                "boundary_points": int(np.count_nonzero(~grid.interior)),
                "dropped": grid.dropped,
                "residual_max": float(np.max(np.abs(self.residual(grid, v)))),
                "interpolant": "clough_tocher",
            },
        )
