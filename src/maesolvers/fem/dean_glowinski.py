"""The mixed finite-element methods of Dean and Glowinski (2006) for ``det D^2 u = f``.

E. J. Dean and R. Glowinski, "Numerical methods for fully nonlinear elliptic
equations of the Monge-Ampere type", Comput. Methods Appl. Mech. Engrg. 195
(2006) 1344-1386: the augmented Lagrangian method of Sections 3 to 6 and the
least-squares splitting of Section 7, in 2D, on the mixed finite-element
approximation of Section 5.

:class:`MixedP1` is the part both share (ADR 0004): continuous P1 elements on
a triangulation, and at each interior vertex ``P_k`` the discrete Hessian of
eqs. (55)-(56), Green's formula with the trapezoidal rule on its left side,

    D^2_{h,ij} u (P_k) = -(3 / A_k) int (d_i u d_j w_k + d_j u d_i w_k) / 2,

with ``w_k`` the hat function of ``P_k`` and ``A_k`` the area of the triangles
around it; on the uniform triangulation of the paper's Fig. 2 these are the
finite differences (59)-(61). The inner products are the lumped ones of
(68)-(69), ``(v, w)_h = sum_k (A_k / 3) v(P_k) w(P_k)`` over the interior
vertices, with the Frobenius product ``s : t`` for matrix fields. The two
iterations solve the discrete equation (E-MAD)_h, ``det D^2_h u = f`` at the
interior vertices, from the Poisson start (76):

- :class:`AugmentedLagrangian`, the algorithm ALG2 (72)-(75): the positive
  semidefinite matrix field closest to ``D^2_h u + lambda / r`` with
  determinant ``f``, point by point; the ``u`` that minimises the augmented
  Lagrangian (65) for it; and the multiplier update
  ``lambda += r (D^2_h u - p)``.
- :class:`LeastSquaresSplitting`, the Marchuk-Yanenko scheme (129)-(131) of
  the flow of the least-squares functional (117): an implicit step of
  ``dp/dt = -(det p - f) cof p`` point by point (132), then the ``u`` whose
  discrete Hessian is closest to that field (134).

Each linear step is a discrete biharmonic problem whose matrix does not
change during a solve, factorised once; the paper solves it by a conjugate
gradient method preconditioned by fast Poisson solvers, to the same
solution. :class:`FEAugmentedLagrangian` and :class:`FELeastSquares` are the
presets.

The paper's start (76) and (128) is ``-laplace u = sqrt f`` for every test,
``start="concave"`` here. Its sphere test (``+sqrt(R^2 - |x|^2)``) and
``det D^2 u = 1``, ``u = 0`` on the square have concave solutions, which
``u -> -u`` maps onto the convex ones of the catalogue, and the paper's
iterates onto those from ``laplace u = +sqrt f``, ``start="convex"``. The
default is ``"convex"``: from the paper's start on a convex problem the
augmented Lagrangian reaches the same solution, but the least-squares
splitting, which no constraint keeps convex, settles at a stationary point
that is not (benchmarks/dean_glowinski.md).

The kernels :func:`hessian_operators` and :func:`least_squares_step` need
numpy and scipy only, and so does importing this module; a solve needs the
``fem`` extra, for the mesh and the result.
"""

# No `from __future__ import annotations` here: jsonargparse reads the field
# types of the solvers and the part (ADR 0005); see maesolvers.classical.iterations.

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from maesolvers.core._params import integer, nonnegative, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.domains import Box, Disk
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import (
    DeclaresForms,
    IterativeSolver,
    Solution,
    UnsupportedProblemError,
    check_part,
)
from maesolvers.neural.projections import monge_ampere_projection

__all__ = [
    "AugmentedLagrangian",
    "AugmentedLagrangianState",
    "FEAugmentedLagrangian",
    "FELeastSquares",
    "HessianOperators",
    "LeastSquaresSplitting",
    "LeastSquaresState",
    "MixedGrid",
    "MixedP1",
    "hessian_operators",
    "least_squares_step",
]

Start = Literal["convex", "concave"]
"""The sign of the Poisson start: ``laplace u = +sqrt f`` or ``-sqrt f``."""

_NEWTON_STEPS = 100
"""Most Newton steps of the local least-squares problem at one vertex."""

_HALVINGS = 40
"""Halvings of a Newton step before the local least-squares step gives up on it."""

_LOCAL_TOL = 1e-13
"""Relative size of the Newton step at which the local least-squares step stops."""

_NEAR = 1e-6
"""Relative size of a Newton step taken without a line search."""


# Kernels


class HessianOperators(NamedTuple):
    """What :func:`hessian_operators` returns; it unpacks as a tuple.

    Attributes
    ----------
    weights : numpy.ndarray
        Shape ``(N0,)``: ``A_k / 3`` at each interior vertex, the lumped mass
        of its hat function, the weights of (68)-(69).
    dxx, dyy, dxy : scipy.sparse.csr_array
        Shape ``(N0, N)``: from the values at all ``N`` vertices to
        ``D^2_{h,11}``, ``D^2_{h,22}`` and ``D^2_{h,12}`` at the ``N0``
        interior vertices, eqs. (55)-(56).
    """

    weights: np.ndarray
    dxx: sp.csr_array
    dyy: sp.csr_array
    dxy: sp.csr_array


def hessian_operators(
    vertices: np.ndarray, triangles: np.ndarray, interior: np.ndarray
) -> HessianOperators:
    """Return the discrete Hessian of eqs. (55)-(56) on a triangulation.

    For P1 functions the derivatives are constant on each triangle, so
    ``int d_i u d_j w_k`` is exact; the trapezoidal rule on the left of
    Green's formula (51)-(52) puts the weight ``A_k / 3`` (one third of the
    area of the triangles around ``P_k``) at ``P_k`` alone. The operators are
    exact on quadratics at every interior vertex whose triangles' vertices
    are symmetric about it, such as those of a uniform triangulation.

    Parameters
    ----------
    vertices
        Shape ``(N, 2)``.
    triangles
        Shape ``(T, 3)``: vertex indices of each triangle, either orientation.
    interior
        Indices of the interior vertices, the rows of the operators, in this
        order.

    Returns
    -------
    HessianOperators

    Raises
    ------
    ValueError
        If ``vertices`` or ``triangles`` has the wrong shape, a triangle is
        degenerate, or an interior vertex belongs to no triangle.
    """
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.intp)
    interior = np.asarray(interior, dtype=np.intp)
    if vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError(f"vertices must have shape (N, 2), got {vertices.shape}")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"triangles must have shape (T, 3), got {triangles.shape}")
    corners = vertices[triangles]
    edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]])
    det = edges[0, :, 0] * edges[1, :, 1] - edges[0, :, 1] * edges[1, :, 0]
    if np.any(det == 0.0):
        raise ValueError("triangles must not be degenerate")
    area = 0.5 * np.abs(det)
    # The gradients of the barycentric coordinates of corners 1 and 2 are the
    # rows of the inverse of the matrix whose columns are the two edges.
    g1 = np.stack([edges[1, :, 1], -edges[1, :, 0]], axis=-1) / det[:, None]
    g2 = np.stack([-edges[0, :, 1], edges[0, :, 0]], axis=-1) / det[:, None]
    grad = np.stack([-(g1 + g2), g1, g2], axis=1)  # (T, 3, 2)
    lumped = np.zeros(len(vertices))
    np.add.at(lumped, triangles, np.repeat(area[:, None] / 3.0, 3, axis=1))
    weights = lumped[interior]
    if np.any(weights == 0.0):
        raise ValueError("every interior vertex must belong to a triangle")
    rows = np.broadcast_to(triangles[:, :, None], (len(triangles), 3, 3)).ravel()
    cols = np.broadcast_to(triangles[:, None, :], (len(triangles), 3, 3)).ravel()
    position = np.full(len(vertices), -1, dtype=np.intp)
    position[interior] = np.arange(len(interior))
    keep = position[rows] >= 0
    shape = (len(interior), len(vertices))

    def operator(i: int, j: int) -> sp.csr_array:
        # Row k (test function w_k), column l (trial w_l), symmetrised in i, j.
        local = 0.5 * (
            grad[:, :, None, i] * grad[:, None, :, j]
            + grad[:, :, None, j] * grad[:, None, :, i]
        )
        values = -(area[:, None, None] * local).ravel()
        stiffness = sp.coo_array(
            (values[keep], (position[rows[keep]], cols[keep])), shape=shape
        ).tocsr()
        stiffness.sum_duplicates()
        return sp.csr_array(sp.diags_array(1.0 / weights) @ stiffness)

    return HessianOperators(weights, operator(0, 0), operator(1, 1), operator(0, 1))


def least_squares_step(matrices: np.ndarray, f: np.ndarray, tau: float) -> np.ndarray:
    """Return the implicit step (132) of the least-squares flow at each point.

    The ``q`` with ``q + tau (det q - f) cof q = p``, where ``cof q`` is the
    cofactor matrix (``q22, -q12; -q12, q11`` in 2D): one backward Euler step
    of ``dq/dt = -(det q - f) cof q``, the gradient flow of
    ``(det q - f)^2 / 2``, from ``p``. Since ``cof q = (tr q) I - q``, the
    equation gives ``p`` as a combination of ``q`` and ``I``, so ``q`` shares
    the eigenvectors of ``p``, and its eigenvalues ``m`` solve the two
    equations ``m_1 + tau (m_1 m_2 - f) m_2 = b_1`` and
    ``m_2 + tau (m_1 m_2 - f) m_1 = b_2`` for the eigenvalues ``b`` of ``p``.
    They are a stationary point of
    ``|m - b|^2 / 2 + tau (m_1 m_2 - f)^2 / 2``, found by Newton's method
    from ``m = b`` as the paper does from ``p``, with a shift that keeps each
    step a descent direction and halvings of a step that does not descend.

    Parameters
    ----------
    matrices
        The ``p`` at each point, symmetric, shape ``(M, 2, 2)``.
    f
        Shape ``(M,)``, finite.
    tau
        The time step, positive.

    Returns
    -------
    numpy.ndarray
        Shape ``(M, 2, 2)``.

    Raises
    ------
    ValueError
        For bad shapes, a non-finite ``f`` or a ``tau`` that is not positive.
    """
    tau = positive("tau", tau)
    p = np.asarray(matrices, dtype=float)
    f = np.asarray(f, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (2, 2):
        raise ValueError(f"matrices must have shape (M, 2, 2), got {p.shape}")
    if f.shape != p.shape[:1]:
        raise ValueError(f"f must have shape ({p.shape[0]},), got {f.shape}")
    if not np.all(np.isfinite(f)):
        raise ValueError("f must be finite")
    b, vectors = np.linalg.eigh(0.5 * (p + np.swapaxes(p, -1, -2)))
    m = b.copy()
    active = np.arange(len(m))  # the points still iterating
    for _ in range(_NEWTON_STEPS):
        if active.size == 0:
            break
        m_a, b_a, f_a = m[active], b[active], f[active]
        s = m_a[:, 0] * m_a[:, 1] - f_a
        gradient = m_a - b_a + tau * s[:, None] * m_a[:, ::-1]
        a = 1.0 + tau * m_a[:, 1] ** 2
        c = 1.0 + tau * m_a[:, 0] ** 2
        o = tau * (2.0 * m_a[:, 0] * m_a[:, 1] - f_a)
        # Shift the Hessian [[a, o], [o, c]] to positive definite, so that the
        # step is a descent direction of the objective.
        smallest = 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + o**2)
        shift = np.maximum(0.0, 1e-8 * (a + c) - smallest)
        a, c = a + shift, c + shift
        det = a * c - o**2
        step = (
            np.stack(
                [
                    o * gradient[:, 1] - c * gradient[:, 0],
                    o * gradient[:, 0] - a * gradient[:, 1],
                ],
                axis=-1,
            )
            / det[:, None]
        )
        size = 1.0 + np.abs(m_a).max(axis=-1)
        length = np.abs(step).max(axis=-1)
        done = length <= _LOCAL_TOL * size
        # Close to the root Newton's full step is taken as it is, where the
        # objective's decrease is below its rounding; farther away a step is
        # halved until it descends.
        near = ~done & (length <= _NEAR * size)
        m_a[near] += step[near]
        accepted = done | near
        pending = np.flatnonzero(~accepted)
        current = _local_objective(m_a[pending], b_a[pending], f_a[pending], tau)
        slope = np.sum(gradient[pending] * step[pending], axis=-1)
        t = 1.0
        for _ in range(_HALVINGS):
            if pending.size == 0:
                break
            trial = m_a[pending] + t * step[pending]
            ok = (
                _local_objective(trial, b_a[pending], f_a[pending], tau)
                <= current + 1e-4 * t * slope
            )
            m_a[pending[ok]] = trial[ok]
            accepted[pending[ok]] = True
            pending, current, slope = pending[~ok], current[~ok], slope[~ok]
            t *= 0.5
        m[active] = m_a
        # A point stops when its step is negligible or no halving descends.
        active = active[accepted & ~done]
    return np.einsum("mij,mj,mkj->mik", vectors, m, vectors)


def _local_objective(
    m: np.ndarray, b: np.ndarray, f: np.ndarray, tau: float
) -> np.ndarray:
    """``|m - b|^2 / 2 + tau (m_1 m_2 - f)^2 / 2``, of which (132) is the stationarity."""
    s = m[:, 0] * m[:, 1] - f
    return 0.5 * np.sum((m - b) ** 2, axis=-1) + 0.5 * tau * s**2


# The shared part


@dataclass(frozen=True, eq=False)
class MixedGrid:
    """The discretisation of one problem by :class:`MixedP1`.

    Attributes
    ----------
    basis : skfem.CellBasis
        The P1 elements on the mesh.
    vertices : numpy.ndarray
        Shape ``(N, 2)``: the mesh vertices, the P1 degrees of freedom.
    interior, boundary : numpy.ndarray
        Indices of the interior vertices (the rows of the operators and the
        unknowns) and of the vertices on the mesh's boundary.
    operators : HessianOperators
        The discrete Hessian and the lumped weights.
    f : numpy.ndarray
        Shape ``(N0,)``: the right-hand side at the interior vertices.
    g : numpy.ndarray
        The Dirichlet data at the boundary vertices.
    """

    basis: Any
    vertices: np.ndarray
    interior: np.ndarray
    boundary: np.ndarray
    operators: HessianOperators
    f: np.ndarray
    g: np.ndarray

    @property
    def weights(self) -> np.ndarray:
        """``A_k / 3`` at the interior vertices, shape ``(N0,)``."""
        return self.operators.weights

    def full(self, inner: np.ndarray) -> np.ndarray:
        """Return the values at all vertices: ``inner`` inside, the data on the boundary."""
        u = np.empty(len(self.vertices))
        u[self.interior] = inner
        u[self.boundary] = self.g
        return u

    def hessian(self, u: np.ndarray) -> np.ndarray:
        """Return ``D^2_h u`` at the interior vertices, shape ``(N0, 2, 2)``.

        Parameters
        ----------
        u
            Shape ``(N,)``: the values at all vertices.
        """
        ops = self.operators
        xx, yy, xy = ops.dxx @ u, ops.dyy @ u, ops.dxy @ u
        return np.stack([np.stack([xx, xy], -1), np.stack([xy, yy], -1)], -2)

    def norm(self, values: np.ndarray) -> float:
        """Return the lumped norm (70) of values at the interior vertices.

        Parameters
        ----------
        values
            Shape ``(N0,)`` for a function, ``(N0, 2, 2)`` for a matrix field
            (the Frobenius norm at each vertex).
        """
        squares = values**2
        if squares.ndim == 3:
            squares = squares.sum(axis=(1, 2))
        return float(np.sqrt(np.sum(self.weights * squares)))


def _stack(matrices: np.ndarray) -> np.ndarray:
    """Return ``(q11, q22, sqrt 2 q12)`` of each matrix, stacked: shape ``(3 N0,)``.

    The Euclidean product of two stacks is the Frobenius product ``q : s``
    summed over the vertices.
    """
    return np.concatenate(
        [matrices[:, 0, 0], matrices[:, 1, 1], np.sqrt(2.0) * matrices[:, 0, 1]]
    )


def _stacked_operator(grid: MixedGrid) -> sp.csr_array:
    """Return the operator from values at all vertices to :func:`_stack` of ``D^2_h``."""
    ops = grid.operators
    return sp.csr_array(sp.vstack([ops.dxx, ops.dyy, np.sqrt(2.0) * ops.dxy]))


def _factorise(matrix: sp.sparray) -> Callable[[np.ndarray], np.ndarray]:
    """Factorise a sparse symmetric positive definite matrix once; return its solve."""
    lu = splu(
        sp.csc_matrix(matrix),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    return lu.solve


@dataclass(frozen=True, kw_only=True)
class MixedP1(DeclaresForms):
    """The mixed P1 approximation of Dean-Glowinski 2006, Section 5.2 (ADR 0004).

    The part that turns a problem into the discrete equation (E-MAD)_h:
    continuous P1 elements on :func:`~maesolvers.fem.domain_mesh` of the
    domain, the discrete Hessian of eqs. (55)-(56) at the interior vertices,
    the lumped inner products (68)-(69) and the Poisson start (76). On a box
    the mesh is the paper's Fig. 2: the uniform grid of ``n`` cells per side,
    each cell cut along the diagonal from its lowest to its highest corner,
    where the operators are the finite differences (59)-(61).

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box, at least 2: ``h = 1/n``
        on the unit square (ADR 0001), the paper's ``h``, the length of the
        edges at the right angles.

    Attributes
    ----------
    domains : tuple of type
        ``Box`` and ``Disk``, the domains :func:`~maesolvers.fem.domain_mesh`
        meshes; 2D only.
    boundaries : tuple of type
        ``Dirichlet``.
    dims : tuple of int
        ``(2,)``.
    """

    domains: ClassVar[tuple[type, ...]] = (Box, Disk)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    n: int = 64

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 2))

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a 2D ``Box`` or ``Disk`` with Dirichlet data.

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

    def discretize(self, problem: Problem) -> MixedGrid:
        """Mesh the domain and build the operators and the data of one problem.

        Parameters
        ----------
        problem
            A problem the part supports.

        Returns
        -------
        MixedGrid

        Raises
        ------
        UnsupportedProblemError
            If the part does not support the problem.
        ValueError
            If ``f`` is negative, infinite or NaN at an interior vertex.
        ImportError
            Without the ``fem`` extra.
        """
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"MixedP1 does not support {problem.name}: it needs a 2D Box or "
                "Disk with Dirichlet data"
            )
        from maesolvers import fem

        mesh = fem.domain_mesh(problem.domain, self.n)
        basis = fem.lagrange_basis(mesh, 1)
        vertices = np.asarray(mesh.p, dtype=float).T
        boundary = np.asarray(mesh.boundary_nodes(), dtype=np.intp)
        interior = np.setdiff1d(np.arange(len(vertices)), boundary)
        operators = hessian_operators(vertices, np.asarray(mesh.t).T, interior)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.asarray(f_of_x(problem)(vertices[interior]), dtype=float)
        if not np.all(np.isfinite(f) & (f >= 0.0)):
            raise ValueError(
                f"f of {problem.name} must be finite and non-negative at the "
                "interior vertices"
            )
        boundary_condition = problem.boundary
        assert isinstance(boundary_condition, Dirichlet)  # supports checked it
        g = np.asarray(boundary_condition.g(vertices[boundary]), dtype=float)
        return MixedGrid(basis, vertices, interior, boundary, operators, f, g)

    def start(self, grid: MixedGrid, start: Start = "convex") -> np.ndarray:
        """Return the Poisson start (76): ``laplace_h u = +-sqrt f``, ``u = g`` on the boundary.

        The lumped load of (76): at each interior vertex
        ``-int grad u . grad w_k = (A_k / 3) s sqrt(f(P_k))``, that is
        ``D^2_{h,11} u + D^2_{h,22} u = s sqrt f`` there, with ``s = +1`` for
        ``"convex"`` and ``s = -1`` for ``"concave"``, the paper's sign.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        start
            ``"convex"`` or ``"concave"``.

        Returns
        -------
        numpy.ndarray
            Shape ``(N,)``: the values at all vertices.

        Raises
        ------
        ValueError
            For another ``start``.
        """
        sign = _start_sign(start)
        ops = grid.operators
        laplace = sp.csr_array(ops.dxx + ops.dyy)
        # -W laplace_h is the P1 stiffness matrix's interior rows: symmetric
        # on the interior columns.
        stiffness = sp.csr_array(sp.diags_array(-grid.weights) @ laplace)
        inner = sp.csr_array(stiffness[:, grid.interior])
        rhs = (
            -grid.weights * sign * np.sqrt(grid.f)
            - stiffness[:, grid.boundary] @ grid.g
        )
        u = _factorise(inner)(rhs)
        return grid.full(u)

    def solution(
        self, grid: MixedGrid, u: np.ndarray, info: dict[str, Any] | None = None
    ) -> Solution:
        """Return the solution fields of the result for the values ``u``.

        The P1 function through :func:`~maesolvers.fem.solution`, with the
        method's own discrete Hessian ``D^2_h u`` as ``node_hessian`` at the
        interior vertices (NaN on the boundary), so that ``evaluate``
        measures the convexity of what the method solves.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        u
            Shape ``(N,)``: the values at all vertices.
        info
            Method-specific entries for ``Result.info``.

        Returns
        -------
        Solution
        """
        from maesolvers import fem

        dofs = np.zeros(grid.basis.N)
        dofs[np.asarray(grid.basis.nodal_dofs)[0]] = u
        solution = fem.solution(
            grid.basis, dofs, unknowns=len(grid.interior), info=info or {}
        )
        hessian = np.full((len(grid.vertices), 2, 2), np.nan)
        hessian[grid.interior] = grid.hessian(u)
        return dataclasses.replace(solution, node_hessian=hessian)


def _start_sign(start: str) -> float:
    if start not in ("convex", "concave"):
        raise ValueError(f"start must be 'convex' or 'concave', got {start!r}")
    return 1.0 if start == "convex" else -1.0


# The iterations


class AugmentedLagrangianState(NamedTuple):
    """An iterate of :class:`AugmentedLagrangian`.

    Attributes
    ----------
    u : numpy.ndarray
        Shape ``(N,)``: ``psi^n`` at all vertices.
    p : numpy.ndarray
        Shape ``(N0, 2, 2)``: ``p^n``, with determinant ``f``.
    multiplier : numpy.ndarray
        Shape ``(N0, 2, 2)``: ``lambda^{n+1}``.
    """

    u: np.ndarray
    p: np.ndarray
    multiplier: np.ndarray


@dataclass(frozen=True, eq=False)
class _Context:
    """A discretised problem and the factorised matrix of the linear step."""

    grid: MixedGrid
    solve: Callable[[np.ndarray], np.ndarray]
    operator: sp.csr_array  # _stack of D^2_h, interior columns
    fixed: np.ndarray  # the boundary data's part of the right-hand side
    weights: np.ndarray  # the lumped weights, tiled to the stack


def _linear_step(
    grid: MixedGrid, laplace_weight: float, hessian_weight: float
) -> _Context:
    """Factorise the linear step, a quadratic minimisation over the interior values.

    The quadratic part is
    ``laplace_weight / 2 ||laplace_h u||_h^2 + hessian_weight / 2 ||D^2_h u||_h^2``,
    minus a linear term: (78) with weights ``1`` and ``r``, (134) with ``0``
    and ``1``. The returned context's ``fixed`` is the right-hand side that
    the boundary data give.
    """
    stacked = _stacked_operator(grid)
    weights = np.tile(grid.weights, 3)
    inner = stacked[:, grid.interior]
    outer = stacked[:, grid.boundary]
    matrix = hessian_weight * (inner.T @ sp.diags_array(weights) @ inner)
    fixed = -hessian_weight * (inner.T @ (weights * (outer @ grid.g)))
    if laplace_weight:
        ops = grid.operators
        laplace = sp.csr_array(ops.dxx + ops.dyy)
        li, lb = laplace[:, grid.interior], laplace[:, grid.boundary]
        matrix = matrix + laplace_weight * (li.T @ sp.diags_array(grid.weights) @ li)
        fixed = fixed - laplace_weight * (li.T @ (grid.weights * (lb @ grid.g)))
    return _Context(grid, _factorise(matrix), sp.csr_array(inner), fixed, weights)


@dataclass(frozen=True, kw_only=True)
class AugmentedLagrangian(IterativeSolver[_Context, AugmentedLagrangianState]):
    """The augmented Lagrangian algorithm ALG2 of Dean-Glowinski 2006, (72)-(75).

    On the discrete equation of a :class:`MixedP1` part, from ``lambda^0 = 0``
    and the Poisson start ``psi^{-1}`` (76), each step

    1. projects: ``p^n`` is the positive semidefinite matrix field with
       determinant ``f`` closest to ``D^2_h psi^{n-1} + lambda^n / r`` in the
       Frobenius norm at each interior vertex (73), eqs. (34)-(37)
       (:func:`~maesolvers.neural.projections.monge_ampere_projection`). The
       set ``det q = f > 0`` of (73) has a second component, the negative
       definite matrices, which holds the Hessians of concave solutions;
       the projection onto the first keeps the iterates on the branch of the
       convex solution, which the paper's local Newton solves do from a
       start on that branch;
    2. solves the linear problem (74), (78): ``psi^n`` minimises
       ``||laplace_h psi||_h^2 / 2 + r ||D^2_h psi - p^n||_h^2 / 2
       + ((lambda^n, D^2_h psi))_h`` with the Dirichlet data, by a direct
       factorisation of its fixed matrix;
    3. updates ``lambda^{n+1} = lambda^n + r (D^2_h psi^n - p^n)`` (75).

    The measure is the paper's ``||D^2_h psi^n - p^n||_h`` (93), the
    distance of the iterate from (E-MAD)_h. On a problem without a classical
    solution (``det D^2 u = 1`` on a square, T7) it falls slowly while
    ``psi`` settles and ``lambda`` keeps growing; the paper reads its
    numbers there as a solution in the least-squares sense of its
    Section 4.2.

    Parameters
    ----------
    mixed
        The discretisation.
    max_iter
        Most steps.
    r
        The augmentation parameter, positive; the paper takes ``r = 1``.
    tol
        Stop when the measure is at most ``tol``, the paper's ``10^-6`` (93);
        ``0`` runs ``max_iter`` steps.
    start
        The sign of the Poisson start (:meth:`MixedP1.start`); the paper's
        is ``"concave"``.

    Attributes
    ----------
    measure : str
        ``"gap"``, ``||D^2_h psi^n - p^n||_h``.
    """

    measure: ClassVar[str] = "gap"

    mixed: MixedP1 = field(default_factory=MixedP1)
    max_iter: int = 1000
    r: float = 1.0
    tol: float = 1e-6
    start: Start = "convex"

    def __post_init__(self) -> None:
        super().__post_init__()
        check_part(f"{type(self).__name__}.mixed", self.mixed, MixedP1)
        object.__setattr__(self, "r", positive("r", self.r))
        object.__setattr__(self, "tol", nonnegative("tol", self.tol))
        _start_sign(self.start)

    def supports(self, problem: Problem) -> bool:
        """Whether the discretisation supports the problem.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return self.mixed.supports(problem)

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms that the solver's class and its part both declare.

        Returns
        -------
        frozenset of str
        """
        return super().handled_forms() & self.mixed.handled_forms()

    def setup(self, problem: Problem) -> _Context:
        """Discretise the problem and factorise the matrix of (78).

        Parameters
        ----------
        problem
            A problem that passed :meth:`check`.

        Returns
        -------
        _Context
        """
        return _linear_step(self.mixed.discretize(problem), 1.0, self.r)

    def initial_guess(
        self, problem: Problem, context: _Context
    ) -> AugmentedLagrangianState:
        """Return ``psi^{-1}``, the Poisson start (76), and ``lambda^0 = 0``.

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.

        Returns
        -------
        AugmentedLagrangianState
            ``p`` is ``D^2_h psi^{-1}`` until the first step.
        """
        grid = context.grid
        u = self.mixed.start(grid, self.start)
        hessian = grid.hessian(u)
        return AugmentedLagrangianState(u, hessian, np.zeros_like(hessian))

    def step(
        self, problem: Problem, context: _Context, iterate: AugmentedLagrangianState
    ) -> tuple[AugmentedLagrangianState, float]:
        """One step of (73)-(75).

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.
        iterate
            ``psi^{n-1}``, ``p^{n-1}`` and ``lambda^n``.

        Returns
        -------
        tuple
            ``psi^n``, ``p^n`` and ``lambda^{n+1}``, and
            ``||D^2_h psi^n - p^n||_h``.
        """
        grid = context.grid
        multiplier = iterate.multiplier
        target = grid.hessian(iterate.u) + multiplier / self.r
        p = monge_ampere_projection(target, grid.f)
        rhs = context.fixed + context.operator.T @ (
            context.weights * _stack(self.r * p - multiplier)
        )
        u = grid.full(context.solve(rhs))
        gap = grid.hessian(u) - p
        state = AugmentedLagrangianState(u, p, multiplier + self.r * gap)
        return state, grid.norm(gap)

    def converged(self, problem: Problem, context: _Context, measure: float) -> bool:
        """Whether ``||D^2_h psi^n - p^n||_h <= tol``; never for ``tol = 0``.

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.
        measure
            The step's measure.

        Returns
        -------
        bool
        """
        return measure <= self.tol and self.tol > 0.0

    def finalize(
        self, problem: Problem, context: _Context, state: AugmentedLagrangianState
    ) -> Solution:
        """Return the result's fields for ``psi^n``.

        ``info`` holds ``residual``, ``||det D^2_h psi - f||_h``, ``gap``,
        ``||D^2_h psi^n - p^n||_h``, the paper's second column, and
        ``multiplier``, ``||lambda^{n+1}||_h``.

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.
        state
            The final iterate.

        Returns
        -------
        Solution
        """
        grid = context.grid
        hessian = grid.hessian(state.u)
        return self.mixed.solution(
            grid,
            state.u,
            {
                "residual": grid.norm(np.linalg.det(hessian) - grid.f),
                "gap": grid.norm(hessian - state.p),
                "multiplier": grid.norm(state.multiplier),
            },
        )


class LeastSquaresState(NamedTuple):
    """An iterate of :class:`LeastSquaresSplitting`.

    Attributes
    ----------
    u : numpy.ndarray
        Shape ``(N,)``: ``psi^n`` at all vertices.
    half : numpy.ndarray
        Shape ``(N0, 2, 2)``: ``p^{n-1/2}``, the last local step (at the
        start, ``D^2_h psi^0``).
    """

    u: np.ndarray
    half: np.ndarray


@dataclass(frozen=True, kw_only=True)
class LeastSquaresSplitting(IterativeSolver[_Context, LeastSquaresState]):
    """The least-squares splitting of Dean-Glowinski 2006, Section 7, (129)-(131).

    On the discrete equation of a :class:`MixedP1` part: the flow
    ``dp/dt + j_0'(p) + d I(p) = 0`` of the least-squares functional
    ``j_0(p) = ||det p - f||_h^2 / 2`` on the discrete Hessians ``D^2_h V``
    (125), time-discretised by the Marchuk-Yanenko scheme with step
    ``tau``. From ``p^0 = D^2_h psi^0`` (127), ``psi^0`` the Poisson start,
    each step

    1. solves (132) at each interior vertex: ``p^{n+1/2}`` is one backward
       Euler step of ``dp/dt = -(det p - f) cof p`` from ``p^n``
       (:func:`least_squares_step`);
    2. solves (134): ``psi^{n+1}`` minimises ``||D^2_h psi - p^{n+1/2}||_h``
       with the Dirichlet data, by a direct factorisation of its fixed
       matrix, and ``p^{n+1} = D^2_h psi^{n+1}``.

    The paper states no stopping rule for this method (it prints the number
    of steps). The measure is ``||psi^{n+1} - psi^n||_h / tau``, the speed
    of the flow in pseudo-time, which vanishes at its fixed points whatever
    ``tau``. The paper's second column, ``||D^2_h psi^{n+1} - p^{n+1/2}||_h``,
    is ``info["gap"]``; it is no measure of convergence, as it can be small
    far from a fixed point (stopped on it at ``10^-6``, the splitting ends on
    T8 at ``n = 361`` with a hundred times the error it reaches on the
    speed, benchmarks/dean_glowinski.md, Finding 7), though the paper's
    Table 7 stops where it falls below ``10^-3``. A root of (E-MAD)_h is a
    fixed point for every ``tau``.

    Parameters
    ----------
    mixed
        The discretisation.
    max_iter
        Most steps.
    tau
        The time step, positive.
    tol
        Stop when the measure is at most ``tol``; ``0`` runs ``max_iter``
        steps.
    start
        The sign of the Poisson start (:meth:`MixedP1.start`); the paper's
        is ``"concave"``.

    Attributes
    ----------
    measure : str
        ``"rate"``, ``||psi^{n+1} - psi^n||_h / tau``.
    """

    measure: ClassVar[str] = "rate"

    mixed: MixedP1 = field(default_factory=MixedP1)
    max_iter: int = 2000
    tau: float = 0.01
    tol: float = 1e-6
    start: Start = "convex"

    def __post_init__(self) -> None:
        super().__post_init__()
        check_part(f"{type(self).__name__}.mixed", self.mixed, MixedP1)
        object.__setattr__(self, "tau", positive("tau", self.tau))
        object.__setattr__(self, "tol", nonnegative("tol", self.tol))
        _start_sign(self.start)

    def supports(self, problem: Problem) -> bool:
        """Whether the discretisation supports the problem.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return self.mixed.supports(problem)

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms that the solver's class and its part both declare.

        Returns
        -------
        frozenset of str
        """
        return super().handled_forms() & self.mixed.handled_forms()

    def setup(self, problem: Problem) -> _Context:
        """Discretise the problem and factorise the matrix of (134).

        Parameters
        ----------
        problem
            A problem that passed :meth:`check`.

        Returns
        -------
        _Context
        """
        return _linear_step(self.mixed.discretize(problem), 0.0, 1.0)

    def initial_guess(self, problem: Problem, context: _Context) -> LeastSquaresState:
        """Return ``psi^0``, the Poisson start (128), with ``p^0 = D^2_h psi^0`` (127).

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.

        Returns
        -------
        LeastSquaresState
        """
        u = self.mixed.start(context.grid, self.start)
        return LeastSquaresState(u, context.grid.hessian(u))

    def step(
        self, problem: Problem, context: _Context, iterate: LeastSquaresState
    ) -> tuple[LeastSquaresState, float]:
        """One step of (130)-(131).

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.
        iterate
            ``psi^n``.

        Returns
        -------
        tuple
            ``psi^{n+1}`` with ``p^{n+1/2}``, and
            ``||psi^{n+1} - psi^n||_h / tau``.
        """
        grid = context.grid
        half = least_squares_step(grid.hessian(iterate.u), grid.f, self.tau)
        rhs = context.fixed + context.operator.T @ (context.weights * _stack(half))
        u = grid.full(context.solve(rhs))
        rate = grid.norm((u - iterate.u)[grid.interior]) / self.tau
        return LeastSquaresState(u, half), rate

    def converged(self, problem: Problem, context: _Context, measure: float) -> bool:
        """Whether ``||psi^{n+1} - psi^n||_h / tau <= tol``; never for ``tol = 0``.

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.
        measure
            The step's measure.

        Returns
        -------
        bool
        """
        return measure <= self.tol and self.tol > 0.0

    def finalize(
        self, problem: Problem, context: _Context, state: LeastSquaresState
    ) -> Solution:
        """Return the result's fields for ``psi^n``.

        ``info`` holds ``residual``, ``||det D^2_h psi - f||_h``, and ``gap``,
        ``||D^2_h psi^n - p^{n-1/2}||_h``, the paper's second column (at the
        start, ``0``).

        Parameters
        ----------
        problem
            The problem.
        context
            From :meth:`setup`.
        state
            The final iterate.

        Returns
        -------
        Solution
        """
        grid = context.grid
        hessian = grid.hessian(state.u)
        return self.mixed.solution(
            grid,
            state.u,
            {
                "residual": grid.norm(np.linalg.det(hessian) - grid.f),
                "gap": grid.norm(hessian - state.half),
            },
        )


# The presets


@dataclass(frozen=True, kw_only=True)
class FEAugmentedLagrangian(AugmentedLagrangian):
    """The augmented Lagrangian method of Dean-Glowinski 2006 on ``MixedP1(n)``.

    ``FEAugmentedLagrangian(n=n, ...)`` is
    ``AugmentedLagrangian(mixed=MixedP1(n=n), ...)``: the paper's
    ``r = 1`` and stopping rule ``||D^2_h psi - p||_h <= 10^-6`` (93), from
    the convex Poisson start, projecting onto the convex branch.

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box, at least 2
        (``h = 1/n`` on the unit square, ADR 0001).
    max_iter
        Most steps.
    r
        The augmentation parameter.
    tol
        The tolerance of the measure; ``0`` runs ``max_iter`` steps.
    start
        The sign of the Poisson start.
    branch
        Where the local step projects.
    """

    domains: ClassVar[tuple[type, ...]] = MixedP1.domains
    boundaries: ClassVar[tuple[type, ...]] = MixedP1.boundaries
    dims: ClassVar[tuple[int, ...] | None] = MixedP1.dims

    mixed: MixedP1 = field(init=False, repr=False)
    n: int = MixedP1.n

    def __post_init__(self) -> None:
        mixed = MixedP1(n=self.n)
        object.__setattr__(self, "mixed", mixed)
        object.__setattr__(self, "n", mixed.n)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FELeastSquares(LeastSquaresSplitting):
    """The least-squares splitting of Dean-Glowinski 2006 on ``MixedP1(n)``.

    ``FELeastSquares(n=n, ...)`` is
    ``LeastSquaresSplitting(mixed=MixedP1(n=n), ...)``, from the convex
    Poisson start.

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box, at least 2
        (``h = 1/n`` on the unit square, ADR 0001).
    max_iter
        Most steps.
    tau
        The time step.
    tol
        The tolerance of the measure; ``0`` runs ``max_iter`` steps.
    start
        The sign of the Poisson start.
    """

    domains: ClassVar[tuple[type, ...]] = MixedP1.domains
    boundaries: ClassVar[tuple[type, ...]] = MixedP1.boundaries
    dims: ClassVar[tuple[int, ...] | None] = MixedP1.dims

    mixed: MixedP1 = field(init=False, repr=False)
    n: int = MixedP1.n

    def __post_init__(self) -> None:
        mixed = MixedP1(n=self.n)
        object.__setattr__(self, "mixed", mixed)
        object.__setattr__(self, "n", mixed.n)
        super().__post_init__()
