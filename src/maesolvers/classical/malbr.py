"""The MA-LBR scheme of Benamou, Collino and Mirebeau (2016).

Monge-Ampere using lattice basis reduction (Math. Comp. 85 (2016),
2743-2775). At an interior node ``x`` the discrete operator is the smallest,
over the superbases ``(e, -f, -g)`` of the lattice ``Z^2`` with ``e = f + g``
in a stencil, of

    h(Delta_e^+ u(x), Delta_f^+ u(x), Delta_g^+ u(x)),        eq. (1.7),

with ``Delta_e u(x) = u(x + e) - 2 u(x) + u(x - e)`` the second difference
along the lattice vector ``e``, divided by ``h^2`` here, and ``h`` of eq.
(1.8), :func:`superbase_value`. ``h`` is nondecreasing in each argument, so
the scheme is degenerate elliptic (monotone), and it is exact on a quadratic
``<x, M x> / 2`` whenever its stencil holds an ``M``-obtuse superbase
(Theorem 1.9). The stencil is not fixed in advance: Algorithm 2 of the paper
walks the Stern-Brocot tree from a small stencil and adds the superbase of
``e = f + g`` only while ``Delta_e u < Delta_f u + Delta_g u`` (the
refinement test), which on a quadratic follows Selling's lattice basis
reduction to the obtuse superbase.

The numerical kernels are module-level pure functions:
:func:`superbase_value`, :func:`superbase_derivatives`,
:func:`superbase_operator`, :func:`superbase_weights` and
:func:`stern_brocot_stencil`. :class:`MALBR` composes them into a
:class:`~maesolvers.classical.schemes.Scheme` that
:class:`~maesolvers.classical.iterations.Newton` solves.
:func:`convex_extension` is the paper's start (Remark 4.1), a strictly
convex function built from the boundary data alone, which
:class:`~maesolvers.classical.iterations.ConvexExtension` hands to an
iteration as its start.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike
from scipy.sparse.linalg import factorized

from maesolvers.classical.grid import BoxGrid, centred_hessian
from maesolvers.classical.monotone import (
    directional_difference,
    frame_jacobian,
    monotone_kappa,
)
from maesolvers.classical.oliker_prussner import convex_envelope
from maesolvers.classical.schemes import Scheme
from maesolvers.core._params import integer, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.domains import Box, Field
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, UnsupportedProblemError

_ROOTS: tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], ...] = (
    ((1, 1), (1, 0), (0, 1)),
    ((-1, 1), (0, 1), (-1, 0)),
)
"""The two superbases of the 8-point stencil ``V_8``, as ``(e, f, g)`` with
``e = f + g``: the roots of the two Stern-Brocot trees of the upper
half-plane, where Algorithm 2 of the paper starts."""


def superbase_value(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> np.ndarray:
    """Return ``h(a, b, c)`` of eq. (1.8) for nonnegative ``a``, ``b``, ``c``.

    ``h = b c`` where ``a >= b + c``, and likewise with ``a``, ``b``, ``c``
    permuted; otherwise, where the three satisfy the triangle inequalities,
    ``h = (a b + b c + c a) / 2 - (a^2 + b^2 + c^2) / 4``. ``h`` is
    continuously differentiable and nondecreasing in each argument on the
    nonnegative orthant (Lemma 3.6). For the second differences
    ``<e_i, M e_i>`` of a quadratic along a superbase ``(e_0, e_1, e_2)``,
    ``h >= det M``, with equality exactly when the superbase is
    ``M``-obtuse (Proposition 2.2).

    Parameters
    ----------
    a, b, c
        Arrays of one shape, nonnegative.

    Returns
    -------
    numpy.ndarray
        The same shape.
    """
    a, b, c = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (a, b, c)))
    inside = 0.5 * (a * b + b * c + c * a) - 0.25 * (a * a + b * b + c * c)
    return np.where(
        a >= b + c,
        b * c,
        np.where(b >= c + a, c * a, np.where(c >= a + b, a * b, inside)),
    )


def superbase_derivatives(
    a: ArrayLike, b: ArrayLike, c: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the partial derivatives of :func:`superbase_value` in ``a``, ``b``, ``c``.

    Inside the triangle inequalities ``dh/da = (b + c - a) / 2`` and
    likewise; where ``a >= b + c``, ``h = b c`` gives ``(0, c, b)``. The two
    agree on ``a = b + c``, so ``h`` is continuously differentiable, and
    every derivative is nonnegative on the nonnegative orthant.

    Parameters
    ----------
    a, b, c
        Arrays of one shape, nonnegative.

    Returns
    -------
    tuple of numpy.ndarray
        ``(dh/da, dh/db, dh/dc)``, each of the shape of ``a``.
    """
    a, b, c = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (a, b, c)))
    zero = np.zeros_like(a)
    da, db, dc = 0.5 * (b + c - a), 0.5 * (c + a - b), 0.5 * (a + b - c)
    for big, (pa, pb, pc) in (
        (a >= b + c, (zero, c, b)),
        (b >= c + a, (c, zero, a)),
        (c >= a + b, (b, a, zero)),
    ):
        da, db, dc = (np.where(big, p, d) for p, d in ((pa, da), (pb, db), (pc, dc)))
    return da, db, dc


def superbase_operator(
    a: ArrayLike, b: ArrayLike, c: ArrayLike, kappa: ArrayLike
) -> np.ndarray:
    """Return the scheme's value on one superbase: ``h(a^+, b^+, c^+)`` continued below zero.

    ``h(a^+, b^+, c^+) + kappa (min(a, 0) + min(b, 0) + min(c, 0))``. Where
    the three second differences are nonnegative it is the paper's
    ``h(Delta_e^+ u, Delta_f^+ u, Delta_g^+ u)``. ``h`` vanishes as soon as
    one argument is 0, so the paper's value is flat below zero; this one
    continues with slope ``kappa``, as :func:`~maesolvers.classical.monotone.frame_values`
    does for the monotone wide-stencil scheme, so it is negative exactly
    when a second difference is, and stays nondecreasing in each.

    Parameters
    ----------
    a, b, c
        Arrays of one shape: the second differences along ``e``, ``f`` and
        ``g``.
    kappa
        Positive, broadcast against ``a``: the slope below zero.

    Returns
    -------
    numpy.ndarray
        The shape of ``a``.
    """
    args = [np.asarray(t, dtype=float) for t in (a, b, c)]
    plus = [np.maximum(t, 0.0) for t in args]
    below = (
        np.minimum(args[0], 0.0) + np.minimum(args[1], 0.0) + np.minimum(args[2], 0.0)
    )
    return superbase_value(*plus) + np.asarray(kappa, dtype=float) * below


def superbase_weights(
    a: ArrayLike, b: ArrayLike, c: ArrayLike, kappa: ArrayLike, floor: float
) -> np.ndarray:
    """Return the derivatives of :func:`superbase_operator` in ``a``, ``b``, ``c``.

    ``kappa`` for a negative second difference; for a nonnegative one the
    derivative of :func:`superbase_value` at the positive parts, kept at
    least ``floor``, as the factors of the monotone wide-stencil scheme's
    Jacobian are (:func:`~maesolvers.classical.monotone.frame_jacobian_coefficients`),
    so that minus the Newton matrix stays an M-matrix where the derivative
    vanishes (where ``f = 0``, say).

    Parameters
    ----------
    a, b, c
        Arrays of one shape, as in :func:`superbase_operator`.
    kappa
        Positive, broadcast against ``a``.
    floor
        Positive.

    Returns
    -------
    numpy.ndarray
        Shape ``(3,) + a.shape``: the derivatives in ``a``, ``b`` and ``c``.
    """
    args = [np.asarray(t, dtype=float) for t in (a, b, c)]
    slopes = superbase_derivatives(*(np.maximum(t, 0.0) for t in args))
    return np.stack(
        [
            np.where(t < 0.0, kappa, np.maximum(s, floor))
            for t, s in zip(args, slopes, strict=True)
        ]
    )


def _children(
    e: np.ndarray, f: np.ndarray, g: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the children ``f + e = f (+) e`` and ``e + g = e (+) g`` of each ``e = f (+) g``.

    Rows of shape ``(k, 2)`` in, ``(2 k, 2)`` out: the children in the
    order (first of each, second of each), as ``(e, f, g)`` again
    (Proposition 1.15).
    """
    return (
        np.concatenate([f + e, e + g]),
        np.concatenate([f, e]),
        np.concatenate([e, g]),
    )


def stern_brocot_stencil(width: int) -> np.ndarray:
    """Return the superbases of the wide stencil of a width, as Stern-Brocot tree vertices.

    Every ``e = f (+) g`` of the two trees of the upper half-plane (rooted at
    ``(1, 1) = (1, 0) + (0, 1)`` and ``(-1, 1) = (0, 1) + (-1, 0)``) with
    ``max(|e_1|, |e_2|) <= width``: every lattice direction of that width
    with coprime components and no zero component, up to sign. With the two
    axes they are the stencil of width ``width``: width 1 is the 8-point
    stencil ``V_8``, width 4 the 48-point stencil of the paper's Figure 1,
    which its Section 4 takes on the boundary layer. A child's components
    are at least its parent's, so the set is a subtree of each tree
    (property Hierarchy of Definition 1.18).

    Parameters
    ----------
    width
        At least 1.

    Returns
    -------
    numpy.ndarray
        Shape ``(k, 3, 2)`` of int: row ``p`` is ``(e, f, g)`` with
        ``e = f + g``, ``det(f, g) = 1`` and ``<f, g> >= 0``, parents before
        children; the two roots first. ``k = 2`` for width 1 and 22 for
        width 4.

    Raises
    ------
    ValueError
        If ``width`` is not an integer of at least 1.
    """
    width = integer("width", width, 1)
    e, f, g = (np.array([root[k] for root in _ROOTS]) for k in range(3))
    rows = []
    while len(e):
        rows.append(np.stack([e, f, g], axis=1))
        e, f, g = _children(e, f, g)
        keep = np.abs(e).max(axis=1) <= width
        e, f, g = e[keep], f[keep], g[keep]
    return np.concatenate(rows)


def convex_extension(
    grid: BoxGrid,
    g: Field,
    epsilon_fraction: float = 0.5,
    subdivisions: int = 12,
) -> tuple[np.ndarray, float]:
    """Return the paper's strictly convex start at the interior nodes, and its ``epsilon``.

    Remark 4.1 of Benamou, Collino and Mirebeau builds the start of their
    damped Newton iteration from the boundary data ``g`` alone: (i) an
    ``epsilon > 0`` such that ``g - epsilon |x|^2`` is convex on every
    side of the square; (ii) ``Sigma``, the maximal convex extension of
    ``g - epsilon |x|^2`` into the square, the lower convex envelope of its
    graph over the boundary, a 3D convex hull
    (:func:`~maesolvers.classical.oliker_prussner.convex_envelope`);
    (iii) the strictly convex ``V = Sigma + epsilon |x|^2``, equal to ``g``
    on the boundary.

    The data are sampled at ``subdivisions`` points per cell along each
    side of the box, corners included. ``epsilon`` is ``epsilon_fraction``
    times the largest value at which ``g - epsilon |x|^2`` is convex at the
    samples of every side, ``min(second difference of g) / (2 s^2)`` for a
    side sampled at spacing ``s``. The default 12, the least common
    multiple of 1 to 4, puts a sample at every point where an arm of the
    48-point stencil leaves the square, where :class:`MALBR` reads ``g``, so
    that every second difference of the scheme at the start, with its arms
    shortened to the boundary or not, is one of the convex ``V``, at least
    ``2 epsilon |e|^2`` along ``e``, and the operator is positive at every
    node. ``|x|^2`` is taken about the centre of the box; another centre
    changes ``g - epsilon |x|^2`` by an affine function, and ``V`` not.

    Parameters
    ----------
    grid
        A 2D grid; the start is computed at its interior nodes.
    g
        The Dirichlet data, a function of points of shape ``(..., 2)``.
    epsilon_fraction
        In ``(0, 1]``; at 1 ``g - epsilon |x|^2`` is affine on some cell of
        a side.
    subdivisions
        Samples of ``g`` per cell along each side, at least 1.

    Returns
    -------
    tuple
        ``(values, epsilon)``: ``V`` at the interior nodes in flat order,
        shape ``((n - 1)^2,)``, and ``epsilon``.

    Raises
    ------
    ValueError
        If the grid is not 2D, ``epsilon_fraction`` is not in ``(0, 1]``,
        ``subdivisions`` is not an integer of at least 1, or ``g`` is not
        finite or not strictly convex at the samples of some side, so that
        no ``epsilon > 0`` exists.
    """
    if grid.dim != 2:
        raise ValueError(f"convex_extension needs a 2D grid, got {grid.dim}D")
    epsilon_fraction = positive("epsilon_fraction", epsilon_fraction)
    if epsilon_fraction > 1.0:
        raise ValueError(f"epsilon_fraction must be at most 1, got {epsilon_fraction}")
    subdivisions = integer("subdivisions", subdivisions, 1)
    lo, hi = np.asarray(grid.box.lo, dtype=float), np.asarray(grid.box.hi, dtype=float)
    centre = 0.5 * (lo + hi)
    cells = grid.n * subdivisions
    t = np.linspace(0.0, 1.0, cells + 1)[:, None]
    corners = [lo, np.array([hi[0], lo[1]]), hi, np.array([lo[0], hi[1]])]
    samples, data = [], []
    largest = np.inf
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        side = a + t * (b - a)  # the constant coordinate stays exact
        values = np.asarray(g(side), dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("convex_extension needs finite boundary data")
        spacing = float(np.linalg.norm(b - a)) / cells
        second = values[2:] - 2.0 * values[1:-1] + values[:-2]  # n >= 2: not empty
        largest = min(largest, float(np.min(second)) / (2.0 * spacing**2))
        samples.append(side[:-1])  # the next side starts at its last corner
        data.append(values[:-1])
    if not largest > 0.0:
        raise ValueError(
            "convex_extension needs boundary data strictly convex along every "
            f"side, so that some epsilon > 0 exists (Remark 4.1); the largest "
            f"admissible epsilon is {largest:.3g}"
        )
    epsilon = epsilon_fraction * largest
    edge = np.concatenate(samples)
    lowered = np.concatenate(data) - epsilon * np.sum((edge - centre) ** 2, axis=1)
    inner = grid.nodes[grid.interior]
    # Above every convex combination of the lowered data, so the envelope of
    # all the points is the envelope of the boundary samples alone.
    top = float(np.max(lowered)) + 1.0 + float(np.ptp(lowered))
    envelope = convex_envelope(
        np.concatenate([edge, inner]),
        np.concatenate([lowered, np.full(len(inner), top)]),
        np.arange(len(edge) + len(inner)) < len(edge),
    )
    sigma = envelope[len(edge) :]
    return sigma + epsilon * np.sum((inner - centre) ** 2, axis=1), epsilon


class _Front(NamedTuple):
    """The superbases ``e = f + g`` the refinement tests next, one row per node and superbase.

    ``df`` and ``dg`` are the second differences along ``f`` and ``g``,
    known from the parent.
    """

    node: np.ndarray
    e: np.ndarray
    f: np.ndarray
    g: np.ndarray
    df: np.ndarray
    dg: np.ndarray

    def take(self, mask: np.ndarray) -> _Front:
        """Return the rows where ``mask`` is True."""
        return _Front(
            self.node[mask],
            self.e[mask],
            self.f[mask],
            self.g[mask],
            self.df[mask],
            self.dg[mask],
        )

    def children(self, de: np.ndarray) -> _Front:
        """Return the two children of every row, given its ``Delta_e``.

        ``f + e = f (+) e`` with the differences ``(df, de)``, and
        ``e + g = e (+) g`` with ``(de, dg)``.
        """
        e, f, g = _children(self.e, self.f, self.g)
        return _Front(
            np.concatenate([self.node, self.node]),
            e,
            f,
            g,
            np.concatenate([self.df, de]),
            np.concatenate([de, self.dg]),
        )


@dataclass(frozen=True)
class _Superbases:
    """Where each node's minimum is attained: the arrays of one evaluation.

    ``value`` is the operator at each unknown; ``fixed`` the index of the
    stencil superbase that attains it, or -1 where a refined one does;
    ``vectors`` the three lattice vectors ``(e, f, g)`` of the minimiser,
    shape ``(m, 3, 2)``; ``differences`` their second differences, shape
    ``(3, m)``.
    """

    value: np.ndarray
    fixed: np.ndarray
    vectors: np.ndarray
    differences: np.ndarray


@dataclass(frozen=True, eq=False)
class LBRGrid:
    """One problem discretised by :class:`MALBR`, its working context.

    Only :class:`MALBR` reads the fields; they are not a stable interface
    and may change with the scheme. The unknowns are the values at the
    ``m = (n - 1)^2`` interior nodes; the boundary nodes carry the Dirichlet
    data.

    Attributes
    ----------
    box_grid
        The grid of ``n`` cells per side over the square.
    f
        The right-hand side at the unknowns.
    boundary_values
        The Dirichlet data at the boundary nodes, in flat order.
    directions
        Shape ``(k, 2)`` of int: the axes, then the ``e`` of every
        superbase of :func:`stern_brocot_stencil` of the boundary width.
    operators
        The second differences ``Delta_e / h^2`` along the directions at
        the unknowns, stacked direction by direction, shape ``(k m, m)``;
        an arm that leaves the square ends on its boundary, with the
        Dirichlet data there (eq. (1.3)).
    data
        Their Dirichlet contributions, shape ``(k, m)``.
    superbases
        Shape ``(s, 3)``: the indices in :attr:`directions` of ``(e, f, g)``
        of every superbase of the stencil.
    available
        Shape ``(s, m)``: where a superbase is in the node's stencil
        ``V(x)``: every one on the boundary layer, the two of ``V_8``
        elsewhere.
    seeds
        ``(node, e, f, g, f_index, g_index)``: where the refinement starts,
        the children of the stencil's superbases that are not themselves in
        it, with the indices of ``f`` and ``g`` in :attr:`directions`.
    kappa
        The slope of :func:`superbase_operator` below zero, shape ``(m,)``.
    floor
        The Jacobian floor, ``jacobian_floor / (2 h^2)``.
    laplace
        Solves ``(Delta_(1,0) + Delta_(0,1)) v / h^2 = rhs`` by a sparse LU
        factorisation.
    """

    box_grid: BoxGrid
    f: np.ndarray
    boundary_values: np.ndarray
    directions: np.ndarray
    operators: sp.csr_matrix
    data: np.ndarray
    superbases: np.ndarray
    available: np.ndarray
    seeds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    kappa: np.ndarray
    floor: float
    laplace: Callable[[np.ndarray], np.ndarray]

    @property
    def nodes(self) -> np.ndarray:
        """Shape ``((n + 1)^2, 2)``: the nodes in the flat order of :class:`BoxGrid`."""
        return self.box_grid.nodes

    @property
    def interior(self) -> np.ndarray:
        """Shape ``((n + 1)^2,)``, boolean: the nodes that carry unknowns."""
        return self.box_grid.interior


@dataclass(frozen=True, kw_only=True)
class MALBR(Scheme):
    """The MA-LBR scheme of Benamou, Collino and Mirebeau (2016) on a square.

    At every interior node the discrete equation is

        min over superbases (e, f, g) of h(Delta_e^+ u, Delta_f^+ u, Delta_g^+ u) = f,

    eq. (1.7), with ``h`` of eq. (1.8) (:func:`superbase_value`) and the
    superbases of the node's stencil refined by Algorithm 2 of the paper:
    from each superbase ``e = f + g`` in the minimum, its children
    ``f + e`` and ``e + g`` enter while their arms and those of their
    ``f`` and ``g`` end at interior nodes and their second difference is
    below the sum of their parents', ``Delta_(f + e) u < Delta_f u +
    Delta_e u``. The stencil before refinement is the paper's (Section 4):
    the 8-point stencil, and the 48-point one (width 4) on the layer of
    nodes within 4 steps of the boundary, where the arms that leave the
    square end on it with the Dirichlet data (eq. (1.3)). The scheme is
    monotone and consistent wherever the refined stencil holds an obtuse
    superbase of the Hessian (Theorems 1.9 and 1.21), so on a quadratic it
    is exact. Below zero each superbase's value continues with the slope
    ``kappa = sqrt(max(f, mean f, 1))`` (:func:`superbase_operator`), as the
    monotone wide-stencil scheme's frames do (:class:`Monotone17
    <maesolvers.classical.monotone.Monotone17>`): that leaves the value of
    every grid function with positive second differences unchanged, and a
    root has no negative second difference in a superbase of the minimum.

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit square, ADR 0001), so
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns; at least 2.
    boundary_layer
        The interior nodes within this many steps of the boundary take the
        wide stencil; the paper's 4 by default, 0 for none.
    boundary_width
        The wide stencil: every lattice direction with coprime components
        and ``max(|a|, |b|) <= boundary_width``; the paper's 4, the
        48-point stencil, by default, and 1 the 8-point stencil.
    jacobian_floor
        Positive; :meth:`jacobian` keeps every derivative of ``h`` at least
        ``jacobian_floor / (2 h^2)``, as :class:`Monotone17
        <maesolvers.classical.monotone.Monotone17>` does. The floor changes
        the Newton steps, not the solution.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.

    Attributes
    ----------
    domains : tuple of type
        ``(Box,)``; :meth:`supports` also asks for equal sides.
    boundaries : tuple of type
        ``(Dirichlet,)``.
    dims : tuple of int
        ``(2,)``.
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    n: int = 64
    boundary_layer: int = 4
    boundary_width: int = 4
    jacobian_floor: float = 1e-12
    spline_degree: int = 3

    def __post_init__(self) -> None:
        spline_degree = integer("spline_degree", self.spline_degree, 1)
        if spline_degree > 5:
            raise ValueError(
                f"spline_degree must be between 1 and 5, got {spline_degree}"
            )
        object.__setattr__(self, "n", integer("n", self.n, 2))
        object.__setattr__(
            self, "boundary_layer", integer("boundary_layer", self.boundary_layer, 0)
        )
        object.__setattr__(
            self, "boundary_width", integer("boundary_width", self.boundary_width, 1)
        )
        object.__setattr__(
            self, "jacobian_floor", positive("jacobian_floor", self.jacobian_floor)
        )
        object.__setattr__(self, "spline_degree", spline_degree)

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a 2D Dirichlet box with equal sides.

        The lattice of the grid is ``Z^2`` scaled by ``h`` only on square
        cells, hence the equal sides.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        if not (
            isinstance(problem.domain, self.domains)
            and isinstance(problem.boundary, self.boundaries)
            and problem.dim in self.dims
        ):
            return False
        box = problem.domain.bbox
        sides = np.subtract(box.hi, box.lo)
        return bool(np.isclose(sides[1], sides[0], rtol=1e-12, atol=0.0))

    def discretize(self, problem: Problem) -> LBRGrid:
        """Build the grid, the second differences of the stencil and the seeds of the refinement.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        LBRGrid

        Raises
        ------
        UnsupportedProblemError
            If :meth:`supports` is False.
        ValueError
            If ``f`` is negative or not finite at an interior node.
        """
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"MALBR does not support {problem.name}: it needs a 2D Box with "
                "equal sides and a Dirichlet boundary"
            )
        assert isinstance(problem.boundary, Dirichlet)  # supports guarantees it
        n, g = self.n, problem.boundary.g
        box_grid = BoxGrid(problem.domain.bbox, n)
        nodes, interior = box_grid.nodes, box_grid.interior
        f = f_of_x(problem)(nodes[interior])
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise ValueError(
                f"MALBR needs a finite f >= 0 at the interior nodes, and "
                f"{problem.name} has f from {np.min(f)} to {np.max(f)} there"
            )
        stencil = stern_brocot_stencil(self.boundary_width)
        directions = np.concatenate([[(1, 0), (0, 1)], stencil[:, 0]])
        lookup = {_up_to_sign(v): k for k, v in enumerate(directions.tolist())}
        superbases = np.array(
            [[lookup[_up_to_sign(v)] for v in row] for row in stencil.tolist()],
            dtype=int,
        )
        operators, data = [], []
        for direction in directions.tolist():
            matrix, contribution, _ = directional_difference(box_grid, direction, g)
            # Delta_e itself, not Delta_e / |e|^2 as for the monotone scheme
            scale = float(direction[0] ** 2 + direction[1] ** 2)
            operators.append(scale * matrix)
            data.append(scale * contribution)
        index = box_grid.interior_index
        depth = np.minimum(index, n - index).min(axis=1)  # steps to the boundary
        layer = depth <= self.boundary_layer
        roots = np.arange(len(superbases)) < len(_ROOTS)
        available = roots[:, None] | layer[None, :]
        h = box_grid.h[0]
        return LBRGrid(
            box_grid=box_grid,
            f=f,
            boundary_values=g(nodes[~interior]),
            directions=directions,
            operators=sp.csr_matrix(sp.vstack(operators)),
            data=np.array(data),
            superbases=superbases,
            available=available,
            seeds=_seeds(stencil, available, lookup),
            kappa=monotone_kappa(f, 2),
            floor=self.jacobian_floor / (2.0 * h * h),
            laplace=factorized((operators[0] + operators[1]).tocsc()),
        )

    def rhs(self, grid: LBRGrid) -> np.ndarray:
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

    def operator(self, grid: LBRGrid, v: np.ndarray) -> np.ndarray:
        """Return the MA-LBR operator at the unknowns, refined by Algorithm 2.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Shape ``(m,)``: the smallest :func:`superbase_operator` over the
            stencil and its refinement at each node; on a grid function
            with positive second differences, the paper's operator.
        """
        return _minimise(grid, v).value

    def residual(self, grid: LBRGrid, v: np.ndarray) -> np.ndarray:
        """``operator - f`` at the interior nodes.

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

    def jacobian(self, grid: LBRGrid, v: np.ndarray) -> sp.csc_matrix:
        """Return a generalised Jacobian ``J`` of :meth:`residual`; ``-J`` is an M-matrix.

        At each node the superbase that attains the minimum is
        differentiated (Danskin's theorem) with the derivatives of
        :func:`superbase_weights`; the refinement test is held fixed.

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
        best = _minimise(grid, v)
        a, b, c = best.differences
        weights = superbase_weights(a, b, c, grid.kappa, grid.floor)
        m = len(grid.f)
        fixed = np.flatnonzero(best.fixed >= 0)
        on_directions = np.zeros((len(grid.directions), m))
        for slot in range(3):
            chosen = grid.superbases[best.fixed[fixed], slot]
            on_directions[chosen, fixed] = weights[slot, fixed]
        stencil = frame_jacobian(grid.operators, on_directions[:, None, :])
        refined = np.flatnonzero(best.fixed < 0)
        return sp.csc_matrix(stencil + _refined_jacobian(grid, best, weights, refined))

    def solve_laplace(self, grid: LBRGrid, rhs: np.ndarray) -> np.ndarray:
        """Solve the 5-point ``laplace u = rhs`` with the Dirichlet data for the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        rhs
            The right-hand side at the interior nodes.

        Returns
        -------
        numpy.ndarray
        """
        return grid.laplace(rhs - grid.data[0] - grid.data[1])

    def solution(self, grid: LBRGrid, v: np.ndarray) -> Solution:
        """Node values, the centred Hessian, the spline and the final residual.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        Solution
            ``node_hessian`` holds the centred second differences
            (:func:`~maesolvers.classical.grid.centred_hessian`) at the
            interior nodes and NaN at the boundary nodes; the scheme has no
            Hessian of its own. ``info`` holds the spacing ``h`` along each
            axis, ``residual_max``, the max absolute residual, and
            ``superbase_width``, the largest ``max(|e_1|, |e_2|)`` of a
            superbase that attains the minimum at a node.
        """
        values = np.empty(len(grid.nodes))
        values[grid.interior] = v
        values[~grid.interior] = grid.boundary_values
        box_grid = grid.box_grid
        n, h = box_grid.n, box_grid.h[0]
        best = _minimise(grid, v)
        return Solution(
            # a spline needs degree + 1 knots, so a coarse grid lowers the degree
            u=box_grid.interpolant(values, min(self.spline_degree, n)),
            nodes=grid.nodes,
            values=values,
            node_hessian=centred_hessian(box_grid, values),
            interior=grid.interior,
            unknowns=int(v.size),
            info={
                "h": (h, h),
                "residual_max": float(np.max(np.abs(best.value - grid.f))),
                "superbase_width": int(np.abs(best.vectors).max()),
            },
        )


def _up_to_sign(v: list[int]) -> tuple[int, int]:
    """Return ``v`` or ``-v``, whichever is in the upper half-plane (with ``(1, 0)``).

    ``Delta_v = Delta_(-v)``, so the stencil stores each direction once.
    """
    a, b = v
    return (a, b) if b > 0 or (b == 0 and a > 0) else (-a, -b)


def _seeds(
    stencil: np.ndarray, available: np.ndarray, lookup: dict[tuple[int, int], int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where the refinement starts at each node: the children of its stencil outside it.

    Returns ``(node, e, f, g, f_index, g_index)``, one row per node and
    child, with ``f`` and ``g`` stencil directions.
    """
    e, f, g = _children(stencil[:, 0], stencil[:, 1], stencil[:, 2])
    parent = np.tile(np.arange(len(stencil)), 2)
    # A child in the stencil is the superbase of its direction index minus the
    # two axes; it is a seed only where that superbase is not available.
    child = np.array([lookup.get(_up_to_sign(v), -1) - 2 for v in e.tolist()])
    in_stencil = child >= 0
    seed = available[parent] & ~np.where(
        in_stencil[:, None], available[np.maximum(child, 0)], False
    )
    rows, node = np.nonzero(seed)
    f_index = np.array([lookup[_up_to_sign(v)] for v in f.tolist()], dtype=int)
    g_index = np.array([lookup[_up_to_sign(v)] for v in g.tolist()], dtype=int)
    return node, e[rows], f[rows], g[rows], f_index[rows], g_index[rows]


def _minimise(grid: LBRGrid, v: np.ndarray) -> _Superbases:
    """Evaluate the operator: the stencil's superbases, then Algorithm 2's refinement.

    The refinement runs breadth first over all nodes at once; the set of
    superbases it reaches at a node is the subtree of Algorithm 2's
    depth-first walk, so the minimum is the same.
    """
    m = len(grid.f)
    d = (grid.operators @ v).reshape(grid.data.shape) + grid.data
    sb = grid.superbases
    a, b, c = d[sb[:, 0]], d[sb[:, 1]], d[sb[:, 2]]
    values = np.where(grid.available, superbase_operator(a, b, c, grid.kappa), np.inf)
    fixed = values.argmin(axis=0)
    columns = np.arange(m)
    best = values[fixed, columns]
    vectors = grid.directions[sb[fixed]]
    differences = np.stack([a[fixed, columns], b[fixed, columns], c[fixed, columns]])

    box_grid = grid.box_grid
    n, h2 = box_grid.n, box_grid.h[0] ** 2
    u = np.empty(len(grid.nodes))
    u[grid.interior] = v
    u[~grid.interior] = grid.boundary_values
    u = u.reshape(n + 1, n + 1)
    index = box_grid.interior_index
    node, e, f, g, f_index, g_index = grid.seeds
    front = _Front(node, e, f, g, d[f_index, node], d[g_index, node])
    while front.node.size:
        i, j = index[front.node, 0], index[front.node, 1]
        inside = np.ones(front.node.size, dtype=bool)
        for w in (front.e, front.f, front.g):  # x +- w an interior node
            for s in (1, -1):
                inside &= (i + s * w[:, 0] >= 1) & (i + s * w[:, 0] <= n - 1)
                inside &= (j + s * w[:, 1] >= 1) & (j + s * w[:, 1] <= n - 1)
        front, i, j = front.take(inside), i[inside], j[inside]
        e = front.e
        de = u[i + e[:, 0], j + e[:, 1]] - 2.0 * u[i, j] + u[i - e[:, 0], j - e[:, 1]]
        de = de / h2
        refine = de < front.df + front.dg  # the refinement test of Algorithm 2
        front, de = front.take(refine), de[refine]
        node = front.node
        value = superbase_operator(de, front.df, front.dg, grid.kappa[node])
        lowest = np.full(m, np.inf)
        np.minimum.at(lowest, node, value)
        wins = (value == lowest[node]) & (value < best[node])
        winner = node[wins]
        best = np.minimum(best, lowest)
        fixed[winner] = -1
        vectors[winner] = np.stack([front.e[wins], front.f[wins], front.g[wins]], 1)
        differences[:, winner] = np.stack([de[wins], front.df[wins], front.dg[wins]])
        front = front.children(de)
    return _Superbases(
        value=best, fixed=fixed, vectors=vectors, differences=differences
    )


def _refined_jacobian(
    grid: LBRGrid, best: _Superbases, weights: np.ndarray, rows: np.ndarray
) -> sp.csr_matrix:
    """Return the Jacobian rows of the nodes whose minimum a refined superbase attains.

    Every arm of a refined superbase ends at an interior node, so each of
    its three second differences is ``(v[x + w] - 2 v[x] + v[x - w]) / h^2``.
    """
    n = grid.box_grid.n
    m = len(grid.f)
    h2 = grid.box_grid.h[0] ** 2
    index = grid.box_grid.interior_index[rows]
    r, c, data = [], [], []
    for slot in range(3):
        w = best.vectors[rows, slot]
        weight = weights[slot, rows] / h2
        for s in (1, -1):
            end = index + s * w
            r.append(rows)
            c.append((end[:, 0] - 1) * (n - 1) + end[:, 1] - 1)
            data.append(weight)
        r.append(rows)
        c.append(rows)
        data.append(-2.0 * weight)
    return sp.csr_matrix(
        (np.concatenate(data), (np.concatenate(r), np.concatenate(c))), shape=(m, m)
    )
