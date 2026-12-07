"""The accurate operator and the filtered two-scale scheme of Nochetto and Ntogkas (2019).

Convergent two-scale filtered scheme for the Monge-Ampere equation (SIAM J.
Sci. Comput. 41 (2019), B295-B319). The unknowns are the values ``U`` at the
vertices of the P1 mesh of size ``h`` of :class:`~maesolvers.fem.TwoScale`.
They define two functions: ``u^1``, piecewise linear on that mesh, and
``u^2``, continuous and piecewise quadratic on the mesh of size ``2 h`` whose
red refinement is the P1 mesh, so that the vertices and edge midpoints of
the coarse mesh are the vertices of the fine one (the paper's Figure 1).

The monotone operator ``T_m`` is the two-scale operator of
:class:`~maesolvers.fem.TwoScale` on ``u^1``, eq. (1.4). The accurate
operator ``T_a`` of eq. (1.6) takes the same minimum over frames,

    min over frames (v_1, v_2) of  a^+ b^+ - a^- - b^-,

but of the five-point second differences of ``u^2`` at its own scale
``delta_a`` and angle step ``theta_a``, eq. (1.5):

    (-u(x + r v) + 16 u(x + r v / 2) - 30 u(x) + 16 u(x - r v / 2) - u(x - r v))
    / (3 r^2),

with ``r = rho delta_a = min(delta_a, dist(x, boundary))``. It is not
monotone. The filtered scheme, eq. (1.7), is

    T_f[U] = T_m[u^1] + tau F((T_a[u^2] - T_m[u^1]) / tau) = f,

with the symmetric filter ``F_sigma`` of eq. (2.2) where ``f > 0`` and the
nonsymmetric ``F~_sigma`` of eq. (2.5), which keeps ``T_m`` wherever
``T_a > T_m``, where ``f`` touches zero.

The numerical kernels are module-level pure functions: :func:`p2_weights`,
:func:`five_point_operators`, :func:`two_scale_filter` and
:func:`two_scale_filter_slope`. :class:`TwoScaleAccurate` is the accurate
operator as a :class:`~maesolvers.classical.schemes.Scheme`;
:class:`TwoScaleFiltered` composes it with :class:`~maesolvers.fem.TwoScale`;
both are solved by :class:`~maesolvers.classical.iterations.Newton`, with
semi-smooth Jacobians; :class:`FETwoScaleFiltered` is the preset.

Only a 2D box is supported: the coarse mesh must be nested in the P1 mesh,
which :func:`~maesolvers.fem.box_mesh` gives for an even ``n``, and on a
box the paper's isoparametric quadratic elements are affine (its Section
3.1). Importing this module needs numpy and scipy only; scikit-fem, in the
``fem`` extra, is imported when a problem is discretised.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike
from scipy.sparse.linalg import spsolve

from maesolvers.classical._linear import solve_m_matrix
from maesolvers.classical.filtered import filter_function, filter_slope
from maesolvers.classical.iterations import Newton
from maesolvers.classical.schemes import Scheme
from maesolvers.classical.semilagrangian import _hull_distance
from maesolvers.core._params import integer, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.domains import Box
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, UnsupportedProblemError, check_part
from maesolvers.fem.two_scale import (
    _ROUNDING,
    KRYLOV_BUDGET,
    TwoScale,
    TwoScaleGrid,
    _frames,
    _IterationBase,
    lumped_mass,
    two_scale_directions,
    two_scale_slopes,
    two_scale_values,
)

SIGMA = 1e-4
"""The width ``sigma`` of the filter's band, the paper's choice (Section 4.1)."""

FIVE_POINT = ((1.0, -1.0), (0.5, 16.0), (-0.5, 16.0), (-1.0, -1.0))
"""The ends of the five-point second difference, eq. (1.5): the offset in units
of the reach ``r`` and the weight in units of ``1 / (3 r^2)``; the centre has
``-30``."""

_PAIRS = ((0, 1), (1, 2), (0, 2))
"""The edges of a triangle, by its corners, in the order of the midpoint weights."""


def default_accurate_delta(h: float) -> float:
    """Return the accurate operator's coarse scale ``delta_a = h^(1/2)``.

    The paper's optimal choice for a smooth solution, Remark 5.9: with it the
    consistency error of Lemma 5.8, ``delta_a^4 + h^3 / delta_a^2 +
    theta_a^2``, is of order ``h^2`` up to the angle term. The paper prints
    no ``delta_a`` for its tables (``benchmarks/sources.md``, section 12).

    Parameters
    ----------
    h
        The mesh spacing, positive.

    Returns
    -------
    float
    """
    return math.sqrt(positive("h", h))


def default_accurate_theta(h: float) -> float:
    """Return the accurate operator's angle step ``theta_a = 3.5 h^(2/3)``.

    The rate and the constant that reproduce the number of points of the
    paper's Table 1 (top), ``P = 8 (D - 1) = 56, 88, 144, 224`` at
    ``h = 2^-6`` to ``2^-9`` with ``D = ceil(pi / (2 theta_a))`` frames:
    with the rate ``2/3`` every constant from ``3.467`` to ``3.518`` gives
    them, and ``D = 5`` at ``h = 2^-5``. The ``theta_a = h`` that Remark 5.9
    implies gives ``P = 800`` at ``h = 2^-6`` (``benchmarks/two_scale.md``).

    Parameters
    ----------
    h
        The mesh spacing, positive.

    Returns
    -------
    float
    """
    return 3.5 * positive("h", h) ** (2.0 / 3.0)


def default_tau(h: float) -> float:
    """Return the filter scale ``tau = 6 e^2 h`` of the paper's smooth example.

    Table 2, on T1, with ``delta_m = h^(1/2)``: ``tau`` of the order of the
    consistency error of the monotone operator, ``h`` (Section 4.2). The
    paper's other examples take ``0.62 h^(2/5)`` (T20) and ``13 e^2 h^(2/5)``
    (T2).

    Parameters
    ----------
    h
        The mesh spacing, positive.

    Returns
    -------
    float
    """
    return 6.0 * math.e**2 * positive("h", h)


def two_scale_filter(
    s: ArrayLike, sigma: float = SIGMA, symmetric: bool = True
) -> np.ndarray:
    """Return the filter ``F_sigma`` of eq. (2.2), or the nonsymmetric ``F~_sigma`` of (2.5).

    ``F_sigma(s) = s`` for ``|s| <= 1``, ``sign(s) (1 + sigma - |s|) /
    sigma`` for ``1 <= |s| <= 1 + sigma`` and 0 beyond: Froese and
    Oberman's filter at ``sigma = 1``, so this is
    :func:`~maesolvers.classical.filtered.filter_function`. ``F~_sigma`` is
    ``F_sigma`` for ``s <= 0`` and 0 for ``s > 0``, so the filtered scheme
    keeps the monotone operator wherever the accurate one exceeds it.

    Parameters
    ----------
    s
        Any shape.
    sigma
        The width of the band, positive.
    symmetric
        True for ``F_sigma``, False for ``F~_sigma``.

    Returns
    -------
    numpy.ndarray
        Same shape.
    """
    s = np.asarray(s, dtype=float)
    value = filter_function(s, sigma)
    return value if symmetric else np.where(s <= 0.0, value, 0.0)


def two_scale_filter_slope(
    s: ArrayLike, sigma: float = SIGMA, symmetric: bool = True
) -> np.ndarray:
    """Return the slant derivative of :func:`two_scale_filter`.

    The derivative of the piece that holds ``s``: 1 on ``[-1, 1]`` (on
    ``[-1, 0]`` for ``F~_sigma``), ``-1 / sigma`` in the band, 0 beyond, so
    a corner takes the piece nearer the identity: 1 at ``|s| = 1`` and at
    ``s = 0`` for ``F~_sigma``, 0 at ``|s| = 1 + sigma``
    (:func:`~maesolvers.classical.filtered.filter_slope`). The paper treats
    the corners as those of the min and max in the operator (Section 4.1).

    Parameters
    ----------
    s, sigma, symmetric
        As in :func:`two_scale_filter`.

    Returns
    -------
    numpy.ndarray
        Same shape, values in ``{-1 / sigma, 0, 1}``.
    """
    s = np.asarray(s, dtype=float)
    slope = filter_slope(s, sigma)
    return slope if symmetric else np.where(s <= 0.0, slope, 0.0)


def _even(n: int) -> int:
    """``n`` as an even integer of at least 2; the coarse mesh has ``n / 2`` cells."""
    n = integer("n", n, 2)
    if n % 2:
        raise ValueError(
            f"n must be even, got {n}: the quadratic elements live on the mesh "
            "of n / 2 cells per side, whose red refinement is the mesh of n"
        )
    return n


def _lookup(box: Box, n: int, nodes: np.ndarray) -> np.ndarray:
    """Return the index of the vertex of ``box_mesh(box, n)`` at grid position ``(i, j)``."""
    lo = np.asarray(box.lo, dtype=float)
    step = (np.asarray(box.hi, dtype=float) - lo) / n
    ij = np.rint((np.asarray(nodes, dtype=float) - lo) / step).astype(np.intp)
    table = np.full((n + 1, n + 1), -1, dtype=np.intp)
    if ij.shape != ((n + 1) ** 2, 2) or ij.min() < 0 or ij.max() > n:
        raise ValueError(f"nodes are not the vertices of a box mesh of {n} cells")
    table[ij[:, 0], ij[:, 1]] = np.arange(len(ij))
    if np.any(table < 0):
        raise ValueError(f"nodes are not the vertices of a box mesh of {n} cells")
    return table


def _p2(
    box: Box, n: int, table: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`p2_weights` with the vertex table of :func:`_lookup`."""
    half = n // 2
    lo = np.asarray(box.lo, dtype=float)
    step = (np.asarray(box.hi, dtype=float) - lo) / half
    relative = (np.asarray(points, dtype=float).reshape(-1, 2) - lo) / step
    cell = np.clip(np.floor(relative), 0, half - 1).astype(np.intp)
    xi, eta = np.clip(relative - cell, 0.0, 1.0).T
    # The cell's diagonal runs from its lowest to its highest corner: below it
    # the triangle (0, 0), (1, 0), (1, 1), above it (0, 0), (0, 1), (1, 1).
    lam = np.stack(
        [1.0 - np.maximum(xi, eta), np.abs(xi - eta), np.minimum(xi, eta)], axis=1
    )
    side = np.where((xi >= eta)[:, None], (1, 0), (0, 1))
    corners = np.stack([cell, cell + side, cell + 1], axis=1)
    fine = np.concatenate(
        [2 * corners] + [corners[:, [a]] + corners[:, [b]] for a, b in _PAIRS], axis=1
    )
    weights = np.concatenate(
        [lam * (2.0 * lam - 1.0)]
        + [4.0 * lam[:, [a]] * lam[:, [b]] for a, b in _PAIRS],
        axis=1,
    )
    return table[fine[..., 0], fine[..., 1]], weights


def p2_weights(
    box: Box, n: int, nodes: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the weights of the quadratic function on the mesh of size ``2 h`` at points.

    The coarse mesh is :func:`~maesolvers.fem.box_mesh` of ``n / 2`` cells
    per side, each cell split along its diagonal from the lowest to the
    highest corner; its red refinement is ``box_mesh(box, n)``, so the six
    nodes of a coarse triangle, its corners and edge midpoints, are vertices
    of the fine mesh. A point takes the six quadratic Lagrange basis
    functions of a triangle that holds it, ``lambda (2 lambda - 1)`` at a
    corner and ``4 lambda_i lambda_j`` at a midpoint; they add up to 1 and
    can be negative. A point outside the box by rounding takes the nearest
    point of the box.

    Parameters
    ----------
    box
        A 2D box.
    n
        Cells per side of the fine mesh, even.
    nodes
        Shape ``((n + 1)^2, 2)``: the vertices of ``box_mesh(box, n)``, in
        any order.
    points
        Shape ``(q, 2)``.

    Returns
    -------
    tuple of numpy.ndarray
        The indices into ``nodes`` and the weights, each of shape
        ``(q, 6)``: the three corners, then the midpoints of their edges
        ``(0, 1)``, ``(1, 2)`` and ``(0, 2)``.

    Raises
    ------
    ValueError
        If ``n`` is odd, or ``nodes`` are not the vertices of the box mesh.
    """
    n = _even(n)
    return _p2(box, n, _lookup(box, n, nodes), points)


def five_point_operators(
    box: Box,
    n: int,
    nodes: np.ndarray,
    unknown: np.ndarray,
    directions: np.ndarray,
    reach: np.ndarray,
) -> sp.csr_matrix:
    """Return the five-point second differences of eq. (1.5) at the unknowns, as a matrix.

    At the vertex ``x`` of index ``unknown[i]`` and the direction ``v``, with
    ``r = reach[i]``, the difference is ``(-u(x + r v) + 16 u(x + r v / 2) -
    30 u(x) + 16 u(x - r v / 2) - u(x - r v)) / (3 r^2)``, where ``u`` is the
    quadratic function on the mesh of size ``2 h`` with the vertex values
    (:func:`p2_weights`). It is exact on quadratics, and its error on a
    smooth function is of order ``r^4`` plus the interpolation error over
    ``r^2``.

    Parameters
    ----------
    box
        A 2D box.
    n
        Cells per side of the fine mesh, even.
    nodes
        Shape ``(N, 2)``, ``N = (n + 1)^2``: the vertices of ``box_mesh(box, n)``.
    unknown
        Shape ``(m,)``: the indices of the vertices that carry unknowns.
    directions
        Shape ``(k, 2)``, unit vectors.
    reach
        Shape ``(m,)``, positive: the stencil size at each unknown, with both
        ends in the box.

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape ``(k m, N)``: row ``j m + i`` maps the values at all vertices
        to the difference along direction ``j`` at unknown ``i``. Every row
        adds up to 0; entries off the centre can have either sign.
    """
    n = _even(n)
    table = _lookup(box, n, nodes)
    nodes = np.asarray(nodes, dtype=float)
    m, total = unknown.size, len(nodes)
    centre = nodes[unknown]
    scale = 1.0 / (3.0 * reach**2)
    rows = np.concatenate(
        [np.arange(m)] + [np.repeat(np.arange(m), 6)] * len(FIVE_POINT)
    )
    blocks = []
    for v in np.asarray(directions, dtype=float):
        cols = [unknown]
        vals = [-30.0 * scale]
        for offset, weight in FIVE_POINT:
            ends, w = _p2(box, n, table, centre + offset * reach[:, None] * v)
            cols.append(ends.ravel())
            vals.append((w * (weight * scale)[:, None]).ravel())
        blocks.append(
            sp.csr_matrix(
                (np.concatenate(vals), (rows, np.concatenate(cols))), shape=(m, total)
            )
        )
    return sp.csr_matrix(sp.vstack(blocks))


def _min_frame_jacobian(operators: sp.csr_matrix, d: np.ndarray) -> sp.csc_matrix:
    """Return the generalised Jacobian of the min over frames, as :meth:`TwoScale.jacobian`.

    ``d`` holds the second differences, shape ``(2 D, m)``, and ``operators``
    their matrix on the unknowns, shape ``(2 D m, m)``.
    """
    a, b = _frames(d)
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
    return sp.csc_matrix(collapse @ operators)


@dataclass(frozen=True, eq=False)
class TwoScaleAccurateGrid:
    """One problem discretised by :class:`TwoScaleAccurate`, its working context.

    Only :class:`TwoScaleAccurate` reads the fields; they are not a stable
    interface. The unknowns are the values at the ``m`` vertices of the fine
    mesh off its boundary, in the order of :class:`~maesolvers.fem.TwoScale`.

    Attributes
    ----------
    basis
        The scikit-fem basis of P2 elements on the coarse mesh.
    dofs
        Shape ``(basis.N,)``: the fine-mesh vertex of each of its degrees of
        freedom.
    h
        The spacing ``(hx, hy)`` of the fine mesh.
    delta
        The coarse scale ``delta_a``.
    theta
        The angle step ``theta_a``.
    nodes
        Shape ``(N, 2)``: the fine mesh's vertices.
    interior
        Shape ``(N,)``, boolean: True at the ``m`` vertices with unknowns.
    f
        The right-hand side at the unknowns.
    boundary_values
        The Dirichlet data at the boundary vertices.
    directions
        Shape ``(2 D, 2)``, from :func:`~maesolvers.fem.two_scale.two_scale_directions`.
    reach
        Shape ``(m,)``: ``rho delta_a`` at each unknown.
    operators
        Shape ``(2 D m, m)``: the columns of :func:`five_point_operators` on
        the unknowns.
    data
        Shape ``(2 D, m)``: the contribution of the Dirichlet data.
    stiffness
        Shape ``(m, m)``: the P1 stiffness matrix of the fine mesh on the
        unknowns.
    lifting
        Shape ``(m,)``: its boundary columns applied to the Dirichlet data.
    mass
        Shape ``(m,)``: the lumped P1 mass of the unknowns.
    """

    basis: Any
    dofs: np.ndarray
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
class TwoScaleAccurate(Scheme):
    """The accurate two-scale operator ``T_a`` of Nochetto and Ntogkas (2019), eq. (1.6).

    The unknowns are the values at the interior vertices of
    :func:`~maesolvers.fem.box_mesh` of ``n`` cells per side, those of
    :class:`~maesolvers.fem.TwoScale`; they are the nodal values of a
    continuous piecewise quadratic function on the mesh of ``n / 2`` cells
    per side. At every unknown the discrete equation is

        min over frames (v_1, v_2) of  a^+ b^+ - a^- - b^- = f,

    with ``a``, ``b`` the five-point second differences of eq. (1.5)
    (:func:`five_point_operators`) along the frame's two directions at the
    distance ``rho delta = min(delta, dist(x, boundary))``. The weights of
    the quadratic function and of the five-point formula have both signs,
    so the operator is not monotone; it is consistent to higher order than
    :class:`~maesolvers.fem.TwoScale` (Lemma 5.8).

    Parameters
    ----------
    n
        Cells per side of the fine mesh over the box, even and at least 2.
    delta
        The coarse scale ``delta_a``, positive; None for
        :func:`default_accurate_delta` of ``h``, ``h^(1/2)``.
    theta
        The angle between consecutive frames ``theta_a``, positive and below
        ``pi / 2``; None for :func:`default_accurate_theta` of ``h``,
        ``3.5 h^(2/3)``.

    Attributes
    ----------
    domains : tuple of type
        ``(Box,)``: the coarse mesh must be nested in the fine one, which
        the box meshes are for an even ``n``.
    boundaries : tuple of type
        ``(Dirichlet,)``.
    dims : tuple of int
        ``(2,)``.
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    n: int = 64
    delta: float | None = None
    theta: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", _even(self.n))
        if self.delta is not None:
            object.__setattr__(self, "delta", positive("delta", self.delta))
        if self.theta is not None:
            object.__setattr__(self, "theta", positive("theta", self.theta))
            two_scale_directions(self.theta)  # raises if not below pi / 2

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a 2D box with a Dirichlet boundary.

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
        """Return ``h``, ``delta_a`` and ``theta_a`` on the problem's domain.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        tuple of float
            The larger spacing ``h`` of ``n`` cells per side, and the scales,
            the defaults of ``h`` where None.
        """
        box = problem.domain.bbox
        h = float(np.max(np.subtract(box.hi, box.lo))) / self.n
        delta = default_accurate_delta(h) if self.delta is None else self.delta
        theta = default_accurate_theta(h) if self.theta is None else self.theta
        return h, delta, theta

    def discretize(self, problem: Problem) -> TwoScaleAccurateGrid:
        """Mesh the box at ``h`` and ``2 h`` and build the five-point second differences.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        TwoScaleAccurateGrid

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
                f"TwoScaleAccurate does not support {problem.name}: it needs a 2D "
                "Box with a Dirichlet boundary"
            )
        assert isinstance(problem.boundary, Dirichlet)  # supports guarantees it
        box = problem.domain
        assert isinstance(box, Box)
        from maesolvers import fem

        mesh = fem.box_mesh(box, self.n)
        coarse = fem.lagrange_basis(fem.box_mesh(box, self.n // 2), 2)
        from skfem.models import laplace

        _, delta, theta = self.scales(problem)
        nodes = np.asarray(mesh.p, dtype=float).T
        interior = np.ones(len(nodes), dtype=bool)
        interior[np.asarray(mesh.boundary_nodes())] = False
        unknown = np.flatnonzero(interior)
        f = f_of_x(problem)(nodes[unknown])
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise ValueError(
                f"TwoScaleAccurate needs a finite f >= 0 at the unknowns, and "
                f"{problem.name} has f from {np.min(f)} to {np.max(f)} there"
            )
        boundary_edges = np.asarray(mesh.facets)[:, np.asarray(mesh.boundary_facets())]
        distance = _hull_distance(nodes, boundary_edges.T, nodes[unknown])
        if np.any(distance <= _ROUNDING * np.max(np.ptp(nodes, axis=0))):
            raise ValueError(f"an unknown of the mesh of {problem.name} has no room")
        reach = np.minimum(delta, distance)
        directions = two_scale_directions(theta)
        full = five_point_operators(box, self.n, nodes, unknown, directions, reach)
        boundary_values = problem.boundary.g(nodes[~interior])
        stiffness = sp.csr_matrix(laplace.assemble(fem.lagrange_basis(mesh, 1)))
        table = _lookup(box, self.n, nodes)
        lo = np.asarray(box.lo, dtype=float)
        step = (np.asarray(box.hi, dtype=float) - lo) / self.n
        where = np.rint((np.asarray(coarse.doflocs, dtype=float).T - lo) / step)
        where = where.astype(np.intp)
        hx, hy = (float(s) for s in step)
        return TwoScaleAccurateGrid(
            basis=coarse,
            dofs=table[where[:, 0], where[:, 1]],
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

    def rhs(self, grid: TwoScaleAccurateGrid) -> np.ndarray:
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

    def second_differences(
        self, grid: TwoScaleAccurateGrid, v: np.ndarray
    ) -> np.ndarray:
        """Return the five-point second differences along every direction at the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Shape ``(2 D, m)``, in the order of
            :func:`~maesolvers.fem.two_scale.two_scale_directions`.
        """
        return (grid.operators @ v).reshape(grid.data.shape) + grid.data

    def operator(self, grid: TwoScaleAccurateGrid, v: np.ndarray) -> np.ndarray:
        """Return the accurate operator ``T_a`` at the unknowns (eq. (1.6)).

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Shape ``(m,)``: the smallest
            :func:`~maesolvers.fem.two_scale.two_scale_values` over the frames.
        """
        a, b = _frames(self.second_differences(grid, v))
        return two_scale_values(a, b).min(axis=0)

    def residual(self, grid: TwoScaleAccurateGrid, v: np.ndarray) -> np.ndarray:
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

    def jacobian(self, grid: TwoScaleAccurateGrid, v: np.ndarray) -> sp.csc_matrix:
        """Return the generalised Jacobian of :meth:`residual`, as the paper's Section 6.1.

        At each unknown the frame that attains the minimum is differentiated,
        with the slant derivatives of
        :func:`~maesolvers.fem.two_scale.two_scale_slopes`, as in
        :meth:`TwoScale.jacobian <maesolvers.fem.TwoScale.jacobian>`; the
        five-point rows make it a matrix of both signs off the diagonal.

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
        return _min_frame_jacobian(grid.operators, self.second_differences(grid, v))

    def solve_linear(
        self, grid: TwoScaleAccurateGrid, matrix: sp.spmatrix, rhs: np.ndarray
    ) -> np.ndarray:
        """Solve a Newton step's linear system ``matrix x = rhs`` by Krylov methods.

        As :meth:`TwoScale.solve_linear <maesolvers.fem.TwoScale.solve_linear>`:
        BiCGSTAB with diagonal scaling, at most
        :data:`~maesolvers.fem.two_scale.KRYLOV_BUDGET` steps, then as many
        restarted GMRES steps, then a sparse LU factorisation
        (:func:`~maesolvers.classical._linear.solve_m_matrix`); the paper
        suggests conjugate gradients for these systems (Section 3.2).

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        matrix
            The Jacobian of :meth:`jacobian`.
        rhs
            The right-hand side at the unknowns.

        Returns
        -------
        numpy.ndarray
        """
        return solve_m_matrix(matrix, rhs, budget=KRYLOV_BUDGET)

    def solve_laplace(self, grid: TwoScaleAccurateGrid, rhs: np.ndarray) -> np.ndarray:
        """Solve the P1 Galerkin ``laplace u = rhs`` on the fine mesh with the Dirichlet data.

        As :meth:`TwoScale.solve_laplace <maesolvers.fem.TwoScale.solve_laplace>`,
        the load integrated by the vertex rule.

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

    def solution(self, grid: TwoScaleAccurateGrid, v: np.ndarray) -> Solution:
        """Return the quadratic function, its Hessian and the residual.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        Solution
            The nodes are all vertices of the fine mesh, the nodal values of
            the quadratic function, whose error the paper measures there
            (Section 4.2); ``u`` is the quadratic function and ``hessian`` its
            Hessian, constant on each coarse triangle
            (:func:`~maesolvers.fem.solution`), and ``node_hessian`` the
            average of that Hessian over the coarse triangles around each
            vertex. ``info`` holds the spacing ``h``, ``delta``, ``theta``,
            ``frames`` (``D``), ``points`` (the stencil ends at a vertex,
            ``8 D``), ``residual_max`` and ``min_reach``, the smallest
            ``rho delta`` over ``h``.
        """
        from maesolvers import fem
        from maesolvers.fem.functions import _cell_hessians, _Locator

        values = np.empty(len(grid.nodes))
        values[grid.interior] = v
        values[~grid.interior] = grid.boundary_values
        dofs = values[grid.dofs]
        frames = len(grid.directions) // 2
        result = fem.solution(
            grid.basis,
            dofs,
            unknowns=int(v.size),
            info={
                "h": grid.h,
                "delta": grid.delta,
                "theta": grid.theta,
                "frames": frames,
                "points": 8 * frames,
                "residual_max": float(np.max(np.abs(self.residual(grid, v)))),
                "min_reach": float(np.min(grid.reach) / max(grid.h)),
            },
        )
        locator = _Locator(grid.basis.mesh)
        cell = _cell_hessians(grid.basis, dofs, locator)
        area = np.abs(np.linalg.det(locator.edges))
        total = np.zeros((len(grid.nodes), 2, 2))
        weight = np.zeros(len(grid.nodes))
        for local in np.asarray(grid.basis.element_dofs):
            vertex = grid.dofs[local]
            np.add.at(total, vertex, area[:, None, None] * cell)
            np.add.at(weight, vertex, area)
        return dataclasses.replace(
            result,
            nodes=grid.nodes,
            values=values,
            interior=grid.interior,
            node_hessian=total / weight[:, None, None],
        )


@dataclass(frozen=True, eq=False)
class TwoScaleFilteredGrid:
    """One problem discretised by :class:`TwoScaleFiltered`, its working context.

    Only :class:`TwoScaleFiltered` reads the fields; they are not a stable
    interface.

    Attributes
    ----------
    monotone
        The grid of the monotone part, :class:`~maesolvers.fem.TwoScale`.
    accurate
        The grid of the accurate part, :class:`TwoScaleAccurate`.
    tau
        The filter scale.
    symmetric
        Whether the filter is ``F_sigma`` (True) or ``F~_sigma`` (False).
    """

    monotone: TwoScaleGrid
    accurate: TwoScaleAccurateGrid
    tau: float
    symmetric: bool


@dataclass(frozen=True, kw_only=True)
class TwoScaleFiltered(Scheme):
    """The filtered two-scale scheme of Nochetto and Ntogkas (2019), eq. (1.7).

    At every unknown the discrete equation is

        T_m[u^1] + tau F((T_a[u^2] - T_m[u^1]) / tau) = f,

    with ``T_m`` the operator of ``monotone``, ``T_a`` that of ``accurate``
    on the same vertex values, and ``F`` :func:`two_scale_filter`: the
    accurate operator where the two differ by at most ``tau`` (for the
    nonsymmetric filter, where ``T_a`` is below ``T_m`` by at most ``tau``),
    the monotone one where they differ by more than ``(1 + sigma) tau``.
    ``|T_f - T_m| <= tau``, so the scheme is almost monotone, and its
    solutions converge to the viscosity solution on a uniformly convex domain
    (Theorem 6.7); they need not be unique (Remark 6.3).

    Parameters
    ----------
    monotone
        The monotone part, a :class:`~maesolvers.fem.TwoScale`.
    accurate
        The accurate part, a :class:`TwoScaleAccurate` with the same ``n``.
    tau
        The filter scale, positive; None for :func:`default_tau` of ``h``,
        ``6 e^2 h``, the paper's choice on its smooth example.
    sigma
        The width of the filter's band, positive; the paper takes ``1e-4``.
    symmetric
        True for the symmetric filter ``F_sigma`` (2.2), False for the
        nonsymmetric ``F~_sigma`` (2.5); None (the default) takes the
        paper's convention: ``F_sigma`` if ``f > 0`` at every unknown, else
        ``F~_sigma``, which keeps ``u^1`` discretely convex where ``f``
        vanishes.

    Raises
    ------
    TypeError
        On construction, if ``monotone`` is not a
        :class:`~maesolvers.fem.TwoScale` or ``accurate`` not a
        :class:`TwoScaleAccurate`.
    ValueError
        On construction, if the parts have different ``n``, or ``tau`` or
        ``sigma`` is not positive.
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    monotone: TwoScale
    accurate: TwoScaleAccurate
    tau: float | None = None
    sigma: float = SIGMA
    symmetric: bool | None = None

    def __post_init__(self) -> None:
        check_part("TwoScaleFiltered.monotone", self.monotone, TwoScale)
        check_part("TwoScaleFiltered.accurate", self.accurate, TwoScaleAccurate)
        if self.monotone.n != self.accurate.n:
            raise ValueError(
                f"TwoScaleFiltered needs its parts on one mesh, got n = "
                f"{self.monotone.n} (monotone) and n = {self.accurate.n} (accurate)"
            )
        if self.tau is not None:
            object.__setattr__(self, "tau", positive("tau", self.tau))
        object.__setattr__(self, "sigma", positive("sigma", self.sigma))

    def supports(self, problem: Problem) -> bool:
        """Whether both parts support the problem: a 2D box with a Dirichlet boundary.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return self.monotone.supports(problem) and self.accurate.supports(problem)

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms that the class and both parts declare: none.

        Returns
        -------
        frozenset of str
        """
        return (
            super().handled_forms()
            & self.monotone.handled_forms()
            & self.accurate.handled_forms()
        )

    def discretize(self, problem: Problem) -> TwoScaleFilteredGrid:
        """Discretise the problem with both parts and fix ``tau`` and the filter.

        Parameters
        ----------
        problem
            A problem both parts support.

        Returns
        -------
        TwoScaleFilteredGrid

        Raises
        ------
        UnsupportedProblemError
            If a part does not support the problem.
        ValueError
            As the parts' ``discretize``.
        """
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"TwoScaleFiltered does not support {problem.name}: it needs a 2D "
                "Box with a Dirichlet boundary"
            )
        accurate = self.accurate.discretize(problem)
        monotone = self.monotone.discretize(problem)
        # Both parts mesh the box with n cells per side, so their unknowns are
        # the same vertices in the same order; the assertion guards a change.
        assert np.array_equal(accurate.nodes, monotone.nodes)
        assert np.array_equal(accurate.interior, monotone.interior)
        h = max(accurate.h)
        tau = default_tau(h) if self.tau is None else self.tau
        symmetric = (
            bool(np.all(monotone.f > 0.0))
            if self.symmetric is None
            else (self.symmetric)
        )
        return TwoScaleFilteredGrid(
            monotone=monotone, accurate=accurate, tau=tau, symmetric=symmetric
        )

    def rhs(self, grid: TwoScaleFilteredGrid) -> np.ndarray:
        """Return the right-hand side ``f`` at the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.monotone.f

    def arguments(
        self, grid: TwoScaleFilteredGrid, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``T_m``, ``T_a`` and the filter's argument ``(T_a - T_m) / tau``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        tuple of numpy.ndarray
            Each of shape ``(m,)``.
        """
        tm = self.monotone.operator(grid.monotone, v)
        ta = self.accurate.operator(grid.accurate, v)
        return tm, ta, (ta - tm) / grid.tau

    def operator(self, grid: TwoScaleFilteredGrid, v: np.ndarray) -> np.ndarray:
        """Return the filtered operator ``T_f`` at the unknowns (eq. (1.7)).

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
        tm, _, s = self.arguments(grid, v)
        return tm + grid.tau * two_scale_filter(s, self.sigma, grid.symmetric)

    def residual(self, grid: TwoScaleFilteredGrid, v: np.ndarray) -> np.ndarray:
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
        return self.operator(grid, v) - grid.monotone.f

    def jacobian(self, grid: TwoScaleFilteredGrid, v: np.ndarray) -> sp.csc_matrix:
        """Return the semi-smooth Jacobian ``diag(1 - F') J_m + diag(F') J_a``.

        ``F'`` is :func:`two_scale_filter_slope` of the filter's argument:
        the accurate operator's Jacobian where the filter is the identity,
        the monotone one's where it vanishes, and ``(1 + 1 / sigma) J_m -
        J_a / sigma`` in the band, the derivative there (the paper's Section
        4.1; Froese and Oberman's
        :func:`~maesolvers.classical.filtered.filtered_jacobian` takes
        ``2 J_m`` in theirs instead).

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
        slope = two_scale_filter_slope(
            self.arguments(grid, v)[2], self.sigma, grid.symmetric
        )
        jm = self.monotone.jacobian(grid.monotone, v)
        ja = self.accurate.jacobian(grid.accurate, v)
        return sp.csc_matrix(sp.diags(1.0 - slope) @ jm + sp.diags(slope) @ ja)

    def solve_linear(
        self, grid: TwoScaleFilteredGrid, matrix: sp.spmatrix, rhs: np.ndarray
    ) -> np.ndarray:
        """Solve a Newton step's linear system by Krylov methods, as :class:`TwoScaleAccurate`.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        matrix
            The Jacobian of :meth:`jacobian`.
        rhs
            The right-hand side at the unknowns.

        Returns
        -------
        numpy.ndarray
        """
        return solve_m_matrix(matrix, rhs, budget=KRYLOV_BUDGET)

    def solve_laplace(self, grid: TwoScaleFilteredGrid, rhs: np.ndarray) -> np.ndarray:
        """Solve ``laplace u = rhs`` with the Dirichlet data, by the monotone part.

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
        return self.monotone.solve_laplace(grid.monotone, rhs)

    def solution(self, grid: TwoScaleFilteredGrid, v: np.ndarray) -> Solution:
        """Return the accurate part's quadratic function, with the filter's record.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        Solution
            :meth:`TwoScaleAccurate.solution`, the quadratic function ``u^2``
            of the vertex values (whose error at the vertices is that of
            ``u^1`` too); ``info`` holds ``h``; the scales of both parts,
            ``delta_m``, ``theta_m``, ``frames_m``, ``delta_a``, ``theta_a``,
            ``frames_a``; ``tau``, ``sigma`` and ``symmetric``; ``active``,
            the number of unknowns where the filter is not the identity, so
            that the monotone operator dominates (the paper's active set),
            and ``band``, those in the band between; ``residual_max`` and
            ``min_reach`` of the monotone part.
        """
        accurate = self.accurate.solution(grid.accurate, v)
        _, _, s = self.arguments(grid, v)
        identity = (np.abs(s) <= 1.0) if grid.symmetric else ((s >= -1.0) & (s <= 0.0))
        band = (np.abs(s) > 1.0) & (np.abs(s) < 1.0 + self.sigma)
        if not grid.symmetric:
            band &= s < 0.0
        frames_m = len(grid.monotone.directions) // 2
        frames_a = len(grid.accurate.directions) // 2
        info = {
            "h": grid.accurate.h,
            "delta_m": grid.monotone.delta,
            "theta_m": grid.monotone.theta,
            "frames_m": frames_m,
            "delta_a": grid.accurate.delta,
            "theta_a": grid.accurate.theta,
            "frames_a": frames_a,
            "tau": grid.tau,
            "sigma": self.sigma,
            "symmetric": grid.symmetric,
            "active": int(np.count_nonzero(~identity)),
            "band": int(np.count_nonzero(band)),
            "residual_max": float(np.max(np.abs(self.residual(grid, v)))),
            "min_reach": float(np.min(grid.monotone.reach) / max(grid.monotone.h)),
        }
        return dataclasses.replace(accurate, info=info)


@dataclass(frozen=True, kw_only=True)
class _TwoScaleFilteredPreset(_IterationBase):
    """The fields and support of a preset on :class:`TwoScaleFiltered`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = TwoScaleFiltered.domains
    boundaries: ClassVar[tuple[type, ...]] = TwoScaleFiltered.boundaries
    dims: ClassVar[tuple[int, ...] | None] = TwoScaleFiltered.dims

    scheme: TwoScaleFiltered = field(init=False, repr=False)
    n: int = TwoScaleAccurate.n
    delta: float | None = None
    theta: float | None = None
    delta_a: float | None = None
    theta_a: float | None = None
    tau: float | None = None
    sigma: float = SIGMA
    symmetric: bool | None = None

    def __post_init__(self) -> None:
        scheme = TwoScaleFiltered(
            monotone=TwoScale(n=self.n, delta=self.delta, theta=self.theta),
            accurate=TwoScaleAccurate(n=self.n, delta=self.delta_a, theta=self.theta_a),
            tau=self.tau,
            sigma=self.sigma,
            symmetric=self.symmetric,
        )
        object.__setattr__(self, "scheme", scheme)
        for name, value in (
            ("n", scheme.accurate.n),
            ("delta", scheme.monotone.delta),
            ("theta", scheme.monotone.theta),
            ("delta_a", scheme.accurate.delta),
            ("theta_a", scheme.accurate.theta),
            ("tau", scheme.tau),
            ("sigma", scheme.sigma),
        ):
            object.__setattr__(self, name, value)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FETwoScaleFiltered(_TwoScaleFilteredPreset, Newton):
    """The filtered two-scale scheme of Nochetto and Ntogkas (2019), solved by Newton.

    ``FETwoScaleFiltered(n=n, delta=d, theta=t, delta_a=da, theta_a=ta,
    tau=e, ...)`` is ``Newton(scheme=TwoScaleFiltered(monotone=TwoScale(n=n,
    delta=d, theta=t), accurate=TwoScaleAccurate(n=n, delta=da,
    theta=ta), tau=e, ...), max_iter=200, ...)``: the monotone two-scale
    operator on P1 elements filtered with the accurate one on quadratic
    elements of the mesh of size ``2 h``, solved by the semi-smooth Newton
    method from the P1 solution of ``laplace u = 2 sqrt(f)``. The defaults
    are those of the paper's smooth example: ``delta = h^(1/2)``,
    ``theta = (pi / 2) (sqrt(2) h)^(1/2)``, ``delta_a = h^(1/2)``,
    ``theta_a = 3.5 h^(2/3)``, ``tau = 6 e^2 h`` and ``sigma = 1e-4``
    (``docs/methods/two_scale.md``). Only a 2D box with an even ``n``;
    needs the ``fem`` extra to solve.

    Parameters
    ----------
    n
        Cells per side of the mesh over the box (``h = 1/n`` on the unit
        square, ADR 0001), even and at least 2.
    delta, theta
        The monotone operator's coarse scale and angle step, as in
        :class:`~maesolvers.fem.TwoScale`.
    delta_a, theta_a
        The accurate operator's, as in :class:`TwoScaleAccurate`.
    tau, sigma, symmetric
        The filter, as in :class:`TwoScaleFiltered`.
    max_iter
        Most Newton steps.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``.
    """

    max_iter: int = 200
    start: None = field(default=None, init=False, repr=False)
