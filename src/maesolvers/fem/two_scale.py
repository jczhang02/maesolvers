"""The two-scale method of Nochetto, Ntogkas and Zhang (2019).

Two-scale method for the Monge-Ampere equation: convergence to the viscosity
solution (Math. Comp. 88 (2019), 637-664). The solution is a continuous
piecewise linear function ``u`` on a triangulation of mesh size ``h``, the
fine scale; its second differences are taken at a coarser scale ``delta``,
along the directions of a finite set ``S_theta`` of the unit circle:

    nabla_delta^2 u(x_i; v) = (u(x_i + rho delta v) - 2 u(x_i) + u(x_i - rho delta v))
                              / (rho delta)^2,                         eq. (2.1),

where the ends ``x_i +/- rho delta v`` are in general not nodes and take the
value of the piecewise linear function there, and ``0 < rho <= 1`` is the
largest number with both ends in the triangulated domain for every
direction, so ``rho delta = min(delta, dist(x_i, boundary))``. At every
interior node the discrete equation is

    min over frames (v_1, v_2) of  a^+ b^+ - a^- - b^- = f(x_i),       eq. (2.4),

with ``a``, ``b`` the second differences along the frame's two orthogonal
directions, ``a^+ = max(a, 0)`` and ``a^- = -min(a, 0)``. The weights of the
piecewise linear interpolation are nonnegative, so the scheme is monotone,
and a solution is discretely convex: its second difference along every
direction of ``S_theta`` is nonnegative (Lemma 2.2).

The numerical kernels are module-level pure functions:
:func:`two_scale_directions`, :func:`two_scale_values`,
:func:`two_scale_slopes`, :func:`barycentric_weights` and
:func:`two_scale_operators`. :class:`TwoScale` composes them into a
:class:`~maesolvers.classical.schemes.Scheme` on the meshes of
:func:`~maesolvers.fem.domain_mesh`, which
:class:`~maesolvers.classical.iterations.Newton` solves with the paper's
generalised Jacobian (Section 6.1); :class:`FETwoScale` is the preset.

Importing this module needs numpy and scipy only; scikit-fem, in the ``fem``
extra, is imported when a problem is discretised.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike
from scipy.sparse.linalg import spsolve

from maesolvers.classical._linear import solve_m_matrix
from maesolvers.classical.iterations import Newton, SchemeIteration
from maesolvers.classical.schemes import Scheme
from maesolvers.classical.semilagrangian import _hull_distance, fit_hessian
from maesolvers.core._params import integer, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.domains import Box, Disk
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, UnsupportedProblemError

_ANGLE_ROUNDING = 1e-9
"""A frame angle within this fraction of a step of ``pi / 2`` counts as ``pi / 2``,
the perpendicular of the first frame, and is left out."""

KRYLOV_BUDGET = 2000
"""The most BiCGSTAB steps of :meth:`TwoScale.solve_linear`, and GMRES steps
after them, before the LU factorisation."""

_ROUNDING = 1e-12
"""An unknown closer than this share of the mesh's extent to its boundary has no
room for a stencil."""


def default_delta(h: float) -> float:
    """Return the coarse scale ``delta = h^(1/2)`` of the paper's smooth examples.

    The rate the paper chooses on the basis of its rates of convergence for
    classical solutions (Section 6.2: ``delta, theta ~ h^(1/2)`` for the
    smooth Hessian, and likewise for the unbounded ``f``), with the
    constant 1 of its general statement ``delta = h^alpha``, which no
    printed number contradicts for this example.

    Parameters
    ----------
    h
        The mesh spacing, positive.

    Returns
    -------
    float
    """
    return math.sqrt(positive("h", h))


def default_theta(h: float) -> float:
    """Return the angle step ``(pi / 2) (sqrt(2) h)^(1/2)`` of the paper's smooth examples.

    The rate ``h^(1/2)`` of Section 6.2, with the constant that reproduces
    the number of points ``P`` of the paper's Tables 1 (top) and 2 at
    ``h = 2^-5`` to ``2^-8``: ``P = 4 floor(pi / (2 theta)) = 16, 24, 36,
    52``. ``sqrt(2) h`` is the diameter of the triangles of the box mesh.
    The paper's general statement ``theta = h^beta`` reads as the constant
    1, but ``theta = h^(1/2)`` gives ``P = 32, 48, 68, 100``, so the
    constant is read off the printed ``P`` instead
    (``benchmarks/two_scale.md``, Finding 5).

    Parameters
    ----------
    h
        The mesh spacing, positive.

    Returns
    -------
    float
    """
    return 0.5 * math.pi * math.sqrt(math.sqrt(2.0) * positive("h", h))


def two_scale_directions(theta: float) -> np.ndarray:
    """Return the directions of ``S_theta``: frames ``theta`` apart and their perpendiculars.

    The frames start at the angles ``k theta`` below ``pi / 2``,
    ``k = 0, 1, ..., D - 1`` with ``D = ceil(pi / (2 theta))``; an angle
    that is ``pi / 2`` itself is left out, since it is the perpendicular of
    the first. Frame ``k`` is the direction at ``k theta`` and the one at
    ``k theta + pi / 2``, so the ``2 D`` directions cover the half circle,
    every direction ``v`` within the angle ``theta / 2`` of one of them, and
    ``|v - v_theta| <= theta / 2``. When ``pi / 2`` is a multiple of
    ``theta`` the directions are evenly spaced; otherwise the last frame is
    closer to ``pi / 2`` than ``theta``, as in the paper's Figure 2.

    Parameters
    ----------
    theta
        The angle between consecutive frames, in radians; positive and
        below ``pi / 2``, so that there are at least two frames.

    Returns
    -------
    numpy.ndarray
        Shape ``(2 D, 2)``: the ``D`` first directions of the frames, then
        their perpendiculars, frame ``k`` being directions ``k`` and
        ``k + D``.

    Raises
    ------
    ValueError
        If ``theta`` is not positive, or not below ``pi / 2``.
    """
    theta = positive("theta", theta)
    count = math.ceil(0.5 * math.pi / theta - _ANGLE_ROUNDING)
    if count < 2:
        raise ValueError(f"theta must be below pi / 2, got {theta}")
    angles = theta * np.arange(count)
    first = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    second = np.stack([-np.sin(angles), np.cos(angles)], axis=-1)
    return np.concatenate([first, second])


def two_scale_values(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Return the operator of one frame, ``a^+ b^+ - a^- - b^-`` (eq. (2.4)).

    ``a^+ = max(a, 0)`` and ``a^- = -min(a, 0)``. Nondecreasing in ``a``
    and ``b``; it is ``a b`` where both are nonnegative and negative as soon
    as one is negative.

    Parameters
    ----------
    a, b
        The second differences along the frame's two directions, of one
        shape.

    Returns
    -------
    numpy.ndarray
        Their shape.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return (
        np.maximum(a, 0.0) * np.maximum(b, 0.0)
        + np.minimum(a, 0.0)
        + np.minimum(b, 0.0)
    )


def two_scale_slopes(a: ArrayLike, b: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return the slant derivatives of :func:`two_scale_values` in ``a`` and ``b``.

    The paper's (Section 6.1): the derivative of ``a^+`` is 1 where ``a > 0``
    and 0 elsewhere, that of ``-a^-`` is 1 where ``a <= 0`` and 0 elsewhere,
    so the derivative in ``a`` is ``b^+`` where ``a > 0`` and 1 where
    ``a <= 0``; at ``a = 0`` it takes the branch of the negative part, which
    keeps the Jacobian nonsingular. Both are nonnegative.

    Parameters
    ----------
    a, b
        As in :func:`two_scale_values`.

    Returns
    -------
    tuple of numpy.ndarray
        The derivatives in ``a`` and in ``b``, each of the shape of ``a``.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    da = np.where(a > 0.0, np.maximum(b, 0.0), 1.0)
    db = np.where(b > 0.0, np.maximum(a, 0.0), 1.0)
    return da, db


def barycentric_weights(mesh: Any, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the piecewise linear interpolation weights of points in a triangle mesh.

    Each point gets a triangle that holds it (any one of those that share
    it, on an edge or at a vertex) and its barycentric coordinates there,
    clipped at 0 and scaled to add up to 1, so that a point on the mesh's
    boundary that rounding puts just outside takes the weights of the
    nearest boundary triangle and every weight stays nonnegative.

    Parameters
    ----------
    mesh
        A scikit-fem ``MeshTri`` of straight-edged triangles, such as
        :func:`~maesolvers.fem.domain_mesh` returns.
    points
        Shape ``(q, 2)``: points in the mesh, up to rounding.

    Returns
    -------
    tuple of numpy.ndarray
        The vertex indices and the barycentric weights of each point's
        triangle, each of shape ``(q, 3)``.
    """
    from maesolvers.fem.functions import _Locator

    return _weights(_Locator(mesh), np.asarray(mesh.t).T, points)


def _weights(
    locator: Any, cells: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`barycentric_weights` with the mesh's locator and cells, shape ``(c, 3)``."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    found = locator.find(points)
    xi = np.einsum("qi,qij->qj", points - locator.origin[found], locator.inverse[found])
    weights = np.concatenate([1.0 - xi.sum(axis=1, keepdims=True), xi], axis=1)
    weights = np.clip(weights, 0.0, None)
    weights /= weights.sum(axis=1, keepdims=True)
    return cells[found], weights


def two_scale_operators(
    mesh: Any, unknown: np.ndarray, directions: np.ndarray, reach: np.ndarray
) -> sp.csr_matrix:
    """Return the second differences of eq. (2.1) at the unknowns, as a matrix.

    At the vertex ``x`` of index ``unknown[i]`` and the direction ``v``, the
    difference is ``(u(x + r v) - 2 u(x) + u(x - r v)) / r^2`` with
    ``r = reach[i]``, the paper's ``rho delta``, and ``u`` the piecewise
    linear function of the vertex values, read at the two ends by
    :func:`barycentric_weights`.

    Parameters
    ----------
    mesh
        A scikit-fem ``MeshTri`` of straight-edged triangles.
    unknown
        Shape ``(m,)``: the indices of the vertices that carry unknowns.
    directions
        Shape ``(k, 2)``, unit vectors.
    reach
        Shape ``(m,)``, positive: the stencil size at each unknown, with
        both ends in the mesh.

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape ``(k m, N)``, ``N`` the number of vertices: row ``j m + i``
        maps the values at all vertices to the difference along direction
        ``j`` at unknown ``i``. Its entries off the centre are nonnegative,
        and every row adds up to 0.
    """
    from maesolvers.fem.functions import _Locator

    locator, cells = _Locator(mesh), np.asarray(mesh.t).T
    vertices = np.asarray(mesh.p, dtype=float).T
    m, total = unknown.size, len(vertices)
    centre = vertices[unknown]
    scale = 1.0 / reach**2
    rows = np.arange(m)
    blocks = []
    for v in np.asarray(directions, dtype=float):
        cols = [unknown]
        vals = [-2.0 * scale]
        for sign in (1.0, -1.0):
            ends, weights = _weights(locator, cells, centre + sign * reach[:, None] * v)
            cols.append(ends.ravel())
            vals.append((weights * scale[:, None]).ravel())
        blocks.append(
            sp.csr_matrix(
                (
                    np.concatenate(vals),
                    (
                        np.concatenate([rows, np.tile(np.repeat(rows, 3), 2)]),
                        np.concatenate(cols),
                    ),
                ),
                shape=(m, total),
            )
        )
    return sp.csr_matrix(sp.vstack(blocks))


def lumped_mass(mesh: Any) -> np.ndarray:
    """Return the lumped P1 mass of each vertex: a third of the area of its triangles.

    Parameters
    ----------
    mesh
        A scikit-fem ``MeshTri`` of straight-edged triangles.

    Returns
    -------
    numpy.ndarray
        Shape ``(N,)``.
    """
    vertices = np.asarray(mesh.p, dtype=float).T
    cells = np.asarray(mesh.t)
    edges = vertices[cells[1:]] - vertices[cells[0]]
    area = 0.5 * np.abs(
        edges[0, :, 0] * edges[1, :, 1] - edges[0, :, 1] * edges[1, :, 0]
    )
    mass = np.zeros(len(vertices))
    for corner in cells:
        np.add.at(mass, corner, area / 3.0)
    return mass


@dataclass(frozen=True, eq=False)
class TwoScaleGrid:
    """One problem discretised by :class:`TwoScale`, its working context.

    Only :class:`TwoScale` reads the fields; they are not a stable interface
    and may change with the scheme. The unknowns are the values at the ``m``
    vertices off the mesh's boundary; the boundary vertices carry the
    Dirichlet data.

    Attributes
    ----------
    basis
        The scikit-fem basis of P1 elements on the mesh.
    h
        The spacing ``(hx, hy)`` of ``n`` cells per side of the domain's
        bounding box.
    delta
        The coarse scale.
    theta
        The angle between consecutive frames.
    nodes
        Shape ``(N, 2)``: the mesh vertices.
    interior
        Shape ``(N,)``, boolean: True at the ``m`` vertices with unknowns.
    f
        The right-hand side at the unknowns.
    boundary_values
        The Dirichlet data at the boundary vertices.
    directions
        Shape ``(2 D, 2)``, from :func:`two_scale_directions`.
    reach
        Shape ``(m,)``: the stencil size ``rho delta`` at each unknown.
    operators
        Shape ``(2 D m, m)``: the columns of :func:`two_scale_operators`
        that act on the unknowns.
    data
        Shape ``(2 D, m)``: the contribution of the Dirichlet data.
    stiffness
        Shape ``(m, m)``: the P1 stiffness matrix on the unknowns.
    lifting
        Shape ``(m,)``: the stiffness matrix's columns of the boundary
        vertices applied to the Dirichlet data.
    mass
        Shape ``(m,)``: the lumped mass of the unknowns.
    """

    basis: Any
    h: tuple[float, float]
    delta: float
    theta: float
    nodes: np.ndarray
    interior: np.ndarray
    f: np.ndarray
    boundary_values: np.ndarray
    directions: np.ndarray
    reach: np.ndarray
    operators: sp.csr_matrix
    data: np.ndarray
    stiffness: sp.csc_matrix
    lifting: np.ndarray
    mass: np.ndarray


@dataclass(frozen=True, kw_only=True)
class TwoScale(Scheme):
    """The two-scale scheme of Nochetto, Ntogkas and Zhang (2019) on P1 elements.

    The unknowns are the values of a continuous piecewise linear function
    at the vertices of :func:`~maesolvers.fem.domain_mesh` with ``n`` cells
    per side of the domain's bounding box, ``h = 1/n`` on the unit square
    (ADR 0001); on a box each cell is split along its diagonal from the
    lowest to the highest corner, the mesh of the paper's Figure 2. At every
    interior vertex the discrete equation is

        min over frames (v_1, v_2) of  a^+ b^+ - a^- - b^- = f,

    eq. (2.4) (:func:`two_scale_values`), with ``a``, ``b`` the second
    differences of eq. (2.1) along the frame's two directions at the
    distance ``rho delta = min(delta, dist(x, boundary))`` from the vertex,
    one ``rho`` for every direction, as the paper defines it; the ends take
    the value of the piecewise linear function. The scheme is monotone,
    and a root is convex along every direction of ``S_theta``.

    Parameters
    ----------
    n
        Cells per side of the mesh over the domain's bounding box, at least
        2: on the unit square ``h = 1/n``, ``(n + 1)^2`` vertices and
        ``(n - 1)^2`` unknowns.
    delta
        The coarse scale, positive; None for :func:`default_delta` of the
        larger spacing ``h``, ``h^(1/2)``. The paper converges as
        ``delta -> 0`` and ``h / delta -> 0``.
    theta
        The angle between consecutive frames of ``S_theta``, positive and
        below ``pi / 2`` (:func:`two_scale_directions`); None for
        :func:`default_theta` of ``h``, ``(pi / 2) (sqrt(2) h)^(1/2)``.

    Attributes
    ----------
    domains : tuple of type
        ``(Box, Disk)``, the domains :func:`~maesolvers.fem.domain_mesh`
        meshes.
    boundaries : tuple of type
        ``(Dirichlet,)``.
    dims : tuple of int
        ``(2,)``.
    """

    domains: ClassVar[tuple[type, ...]] = (Box, Disk)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    n: int = 64
    delta: float | None = None
    theta: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 2))
        if self.delta is not None:
            object.__setattr__(self, "delta", positive("delta", self.delta))
        if self.theta is not None:
            object.__setattr__(self, "theta", positive("theta", self.theta))
            two_scale_directions(self.theta)  # raises if not below pi / 2

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a 2D box or a disk with a Dirichlet boundary.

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

    def scales(self, problem: Problem) -> tuple[float, float, float]:
        """Return ``h``, ``delta`` and ``theta`` on the problem's domain.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        tuple of float
            The larger spacing ``h`` of ``n`` cells per side of the bounding
            box, and the scales, the defaults of ``h`` where None.
        """
        box = problem.domain.bbox
        h = float(np.max(np.subtract(box.hi, box.lo))) / self.n
        delta = default_delta(h) if self.delta is None else self.delta
        theta = default_theta(h) if self.theta is None else self.theta
        return h, delta, theta

    def discretize(self, problem: Problem) -> TwoScaleGrid:
        """Mesh the domain and build the second differences and the P1 Poisson matrices.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        TwoScaleGrid

        Raises
        ------
        UnsupportedProblemError
            If :meth:`supports` is False.
        ImportError
            Without the ``fem`` extra; the message names it.
        ValueError
            If ``f`` is negative or not finite at an unknown, or if the
            default ``theta`` of a coarse mesh is not below ``pi / 2``.
        """
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"TwoScale does not support {problem.name}: it needs a 2D Box or "
                "a Disk with a Dirichlet boundary"
            )
        assert isinstance(problem.boundary, Dirichlet)  # supports guarantees it
        from maesolvers import fem

        mesh = fem.domain_mesh(problem.domain, self.n)
        basis = fem.lagrange_basis(mesh, 1)
        from skfem.models import laplace

        _, delta, theta = self.scales(problem)
        nodes = np.asarray(mesh.p, dtype=float).T
        interior = np.ones(len(nodes), dtype=bool)
        interior[np.asarray(mesh.boundary_nodes())] = False
        unknown = np.flatnonzero(interior)
        f = f_of_x(problem)(nodes[unknown])
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise ValueError(
                f"TwoScale needs a finite f >= 0 at the unknowns, and "
                f"{problem.name} has f from {np.min(f)} to {np.max(f)} there"
            )
        boundary_edges = np.asarray(mesh.facets)[:, np.asarray(mesh.boundary_facets())]
        distance = _hull_distance(nodes, boundary_edges.T, nodes[unknown])
        if np.any(distance <= _ROUNDING * np.max(np.ptp(nodes, axis=0))):
            raise ValueError(f"an unknown of the mesh of {problem.name} has no room")
        reach = np.minimum(delta, distance)
        directions = two_scale_directions(theta)
        full = two_scale_operators(mesh, unknown, directions, reach)
        boundary_values = problem.boundary.g(nodes[~interior])
        stiffness = sp.csr_matrix(laplace.assemble(basis))
        box = problem.domain.bbox
        hx, hy = (float(s) / self.n for s in np.subtract(box.hi, box.lo))
        return TwoScaleGrid(
            basis=basis,
            h=(hx, hy),
            delta=float(delta),
            theta=float(theta),
            nodes=nodes,
            interior=interior,
            f=f,
            boundary_values=boundary_values,
            directions=directions,
            reach=reach,
            operators=full[:, interior].tocsr(),
            data=(full[:, ~interior] @ boundary_values).reshape(len(directions), -1),
            stiffness=sp.csc_matrix(stiffness[interior][:, interior]),
            lifting=stiffness[interior][:, ~interior] @ boundary_values,
            mass=lumped_mass(mesh)[interior],
        )

    def rhs(self, grid: TwoScaleGrid) -> np.ndarray:
        """Return the right-hand side ``f`` at the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.f

    def second_differences(self, grid: TwoScaleGrid, v: np.ndarray) -> np.ndarray:
        """Return the second differences along every direction at the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Shape ``(2 D, m)``, in the order of :func:`two_scale_directions`.
        """
        return (grid.operators @ v).reshape(grid.data.shape) + grid.data

    def operator(self, grid: TwoScaleGrid, v: np.ndarray) -> np.ndarray:
        """Return the two-scale operator ``T_epsilon`` at the unknowns (eq. (2.4)).

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Shape ``(m,)``: the smallest :func:`two_scale_values` over the
            frames.
        """
        a, b = _frames(self.second_differences(grid, v))
        return two_scale_values(a, b).min(axis=0)

    def residual(self, grid: TwoScaleGrid, v: np.ndarray) -> np.ndarray:
        """``operator - f`` at the unknowns.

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
        return self.operator(grid, v) - grid.f

    def jacobian(self, grid: TwoScaleGrid, v: np.ndarray) -> sp.csc_matrix:
        """Return the paper's generalised Jacobian of :meth:`residual` (Section 6.1).

        At each unknown the frame that attains the minimum is differentiated
        (Danskin's theorem), with the slant derivatives of
        :func:`two_scale_slopes`: the row is ``da`` times the second
        difference along the frame's first direction plus ``db`` times that
        along its second. Both are nonnegative and one of them positive, so
        ``-J`` is an M-matrix.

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
        a, b = _frames(self.second_differences(grid, v))
        frames, m = a.shape
        best = two_scale_values(a, b).argmin(axis=0)
        cells = np.arange(m)
        da, db = two_scale_slopes(a[best, cells], b[best, cells])
        collapse = sp.csr_matrix(
            (
                np.concatenate([da, db]),
                (
                    np.concatenate([cells, cells]),
                    np.concatenate([best * m + cells, (best + frames) * m + cells]),
                ),
            ),
            shape=(m, 2 * frames * m),
        )
        return sp.csc_matrix(collapse @ grid.operators)

    def solve_linear(
        self, grid: TwoScaleGrid, matrix: sp.spmatrix, rhs: np.ndarray
    ) -> np.ndarray:
        """Solve a Newton step's linear system ``matrix x = rhs``.

        ``-J`` is an M-matrix whose rows reach ``delta / h`` cells away, so a
        sparse LU factorisation fills in (a thousand times slower at
        ``n = 128`` with the default ``delta``, ``benchmarks/two_scale.md``),
        where BiCGSTAB with diagonal scaling takes some 50 steps:
        :func:`~maesolvers.classical._linear.solve_m_matrix`
        with at most :data:`KRYLOV_BUDGET` BiCGSTAB steps, then as many
        restarted GMRES steps, then the LU factorisation.
        :class:`~maesolvers.classical.iterations.Newton` calls it.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        matrix
            The Jacobian of :meth:`jacobian`, or another matrix of its kind.
        rhs
            The right-hand side at the unknowns.

        Returns
        -------
        numpy.ndarray
        """
        return solve_m_matrix(matrix, rhs, budget=KRYLOV_BUDGET)

    def solve_laplace(self, grid: TwoScaleGrid, rhs: np.ndarray) -> np.ndarray:
        """Solve the P1 Galerkin ``laplace u = rhs`` with the Dirichlet data.

        The paper starts Newton from the Galerkin solution of a Poisson
        problem (Section 6.1); the load is integrated by the vertex rule (the
        lumped mass), since ``rhs`` is given at the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        rhs
            The right-hand side at the unknowns.

        Returns
        -------
        numpy.ndarray
        """
        return np.asarray(spsolve(grid.stiffness, -grid.mass * rhs - grid.lifting))

    def solution(self, grid: TwoScaleGrid, v: np.ndarray) -> Solution:
        """Return the finite-element function, the fitted Hessian and the residual.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        Solution
            :func:`~maesolvers.fem.solution` of the P1 function: the mesh
            vertices as nodes and the piecewise linear function as ``u``.
            P1 has no Hessian of its own, so ``node_hessian`` at an unknown
            is the least-squares fit to its second differences along every
            direction (:func:`~maesolvers.classical.semilagrangian.fit_hessian`),
            NaN at the boundary vertices; a fit to nonnegative second
            differences can be indefinite where they are nearly all 0, so
            ``evaluate``'s ``nonconvex_fraction`` and ``eigmin`` measure the
            fit. ``info`` holds the spacing ``h``, ``delta``, ``theta``,
            ``frames`` (the number ``D`` of frames), ``points`` (the stencil
            ends at a vertex, ``4 D``), ``residual_max``, the max absolute
            residual, and ``min_reach``, the smallest ``rho delta`` over
            ``h``.
        """
        from maesolvers import fem

        values = np.empty(len(grid.nodes))
        values[grid.interior] = v
        values[~grid.interior] = grid.boundary_values
        hess = np.full((len(grid.nodes), 2, 2), np.nan)
        hess[grid.interior] = fit_hessian(
            grid.directions, self.second_differences(grid, v)
        )
        frames = len(grid.directions) // 2
        result = fem.solution(
            grid.basis,
            values,
            unknowns=int(v.size),
            info={
                "h": grid.h,
                "delta": grid.delta,
                "theta": grid.theta,
                "frames": frames,
                "points": 4 * frames,
                "residual_max": float(np.max(np.abs(self.residual(grid, v)))),
                "min_reach": float(np.min(grid.reach) / max(grid.h)),
            },
        )
        return dataclasses.replace(result, node_hessian=hess)


def _frames(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``(2 D, m)`` second differences into the frames' two directions."""
    half = d.shape[0] // 2
    return d[:half], d[half:]


# A preset lists its mixin before the iteration, as in
# maesolvers.classical.presets: at run time the mixin's base is an empty class.
if TYPE_CHECKING:
    _IterationBase = SchemeIteration
else:

    class _IterationBase:
        """Empty at run time; a type checker sees SchemeIteration."""


@dataclass(frozen=True, kw_only=True)
class _TwoScalePreset(_IterationBase):
    """The fields and support of a preset on :class:`TwoScale`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = TwoScale.domains
    boundaries: ClassVar[tuple[type, ...]] = TwoScale.boundaries
    dims: ClassVar[tuple[int, ...] | None] = TwoScale.dims

    scheme: TwoScale = field(init=False, repr=False)
    n: int = TwoScale.n
    delta: float | None = None
    theta: float | None = None

    def __post_init__(self) -> None:
        scheme = TwoScale(n=self.n, delta=self.delta, theta=self.theta)
        object.__setattr__(self, "scheme", scheme)
        for name in ("n", "delta", "theta"):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FETwoScale(_TwoScalePreset, Newton):
    """The two-scale method of Nochetto, Ntogkas and Zhang (2019), solved by Newton.

    ``FETwoScale(n=n, delta=d, theta=t, ...)`` is
    ``Newton(scheme=TwoScale(n=n, delta=d, theta=t), max_iter=200, ...)``:
    P1 elements on the mesh of ``n`` cells per side, second differences at
    the coarse scale ``delta`` along frames ``theta`` apart, and the
    paper's semi-smooth Newton method with its generalised Jacobian, from
    the P1 solution of ``laplace u = 2 sqrt(f)``. By default
    ``delta = h^(1/2)`` and ``theta = (pi / 2) (sqrt(2) h)^(1/2)``, the
    paper's rates for its smooth example, with the constant of ``theta``
    that gives its printed number of points (``docs/methods/two_scale.md``).
    Needs the ``fem`` extra to solve.

    Parameters
    ----------
    n
        Cells per side of the mesh over the domain's bounding box
        (``h = 1/n`` on the unit square, ADR 0001), at least 2.
    delta
        The coarse scale, as in :class:`TwoScale`; None for ``h^(1/2)``.
    theta
        The angle between consecutive frames, as in :class:`TwoScale`;
        None for ``(pi / 2) (sqrt(2) h)^(1/2)``.
    max_iter
        Most Newton steps.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``.
    """

    max_iter: int = 200
    start: None = field(default=None, init=False, repr=False)
