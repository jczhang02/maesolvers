"""The spline element method of Awanou (2015): Bernstein-Bezier splines with constraints.

The method (G. Awanou, Spline element method for Monge-Ampere equations,
BIT Numer. Math. 55 (2015) 625-646, Section 4) writes a piecewise
polynomial of degree ``d`` on a simplicial mesh by its Bernstein-Bezier
coefficients, one vector of coefficients per cell, and expresses
continuity, smoothness and the boundary condition as linear constraints on
them. A linear problem in the spline space is then a saddle point problem,
solved by the augmented Lagrangian iteration of the paper; a nonlinear one
is a sequence of such problems.

Three parts and a preset (ADR 0004):

- :class:`SplineSpace`, the scheme: ``C^0`` or ``C^1`` splines of degree
  ``d`` on the paper's meshes of a 2D or 3D box (``n`` cells per side, ADR
  0001), with the quadrature, the constraints and the linear solves;
- :class:`SubharmonicIteration`, the subharmonicity preserving iterations of
  the paper's Section 4.2, ``laplace u^{k+1} = ((laplace u^k)^n + a (f -
  det D^2 u^k))^(1/n)``: the natural iteration (22) for ``a = n^n``, the
  BFO iteration (24) for ``a = 2`` in 2D;
- :class:`VanishingMomentNewton`, the paper's iteration (3): Newton's method
  for the vanishing moment problem ``-eps laplace^2 u + det D^2 u = f``, and
  for ``epsilon = 0`` Newton's method for ``det D^2 u = f``;
- :class:`SplineElement`, the preset: the natural iteration on ``C^0``
  quintic splines.

The classes import with numpy and scipy alone, so they can be configured
and listed without the ``fem`` extra; a solve meshes the domain with
scikit-fem, in the ``fem`` extra, and raises an ImportError naming the extra
without it.
"""

# No `from __future__ import annotations` here: jsonargparse reads the field
# types of the iterations and the preset (ADR 0005), as in
# maesolvers.classical.iterations.

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from maesolvers.classical.iterations import SchemeIteration
from maesolvers.classical.schemes import Scheme
from maesolvers.core._params import integer, nonnegative, points, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.callbacks import Callback
from maesolvers.core.domains import Box, Field
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, Trace
from maesolvers.fem import bernstein

_AL_TOL = 1e-13
"""The augmented Lagrangian iteration stops when its update and the constraint
residual are below this, relative to the largest coefficient (at least 1)."""

_AL_STEPS = 50
"""Most steps of the augmented Lagrangian iteration in one linear solve."""

_AL_ACCEPT = 1e-9
"""A correction that stalls is accepted if its update and residual are below this."""

_TIKHONOV = 1e-8
"""The regularisation of the least-squares problem of the boundary interpolant."""

_BLOWUP = 1e12
"""An iterate whose largest coefficient exceeds this times the largest boundary
coefficient (at least 1) counts as diverged."""

_BLOCK = 4096
"""Points evaluated together by a :class:`SplineFunction`."""


def _skfem() -> Any:
    """Import scikit-fem, or raise an ImportError that names the ``fem`` extra."""
    try:
        import skfem
    except ImportError as error:
        from maesolvers.fem import HINT

        raise ImportError(HINT) from error
    return skfem


# The mesh


def _mesh(box: Box, n: int, diagonal: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mesh a box: vertices, cells and the integer lattice coordinates of the vertices.

    ``diagonal="positive"`` is :func:`~maesolvers.fem.box_mesh`: each of the
    ``n^D`` cells split around its diagonal from the lowest to the highest
    corner, into two triangles in 2D and six tetrahedra in 3D (Kuhn's
    subdivision, the paper's Domain 1 at ``n = 1``). ``"negative"`` splits
    each square by its other diagonal, of negative slope, as the paper's
    Section 4.4 prints; 2D only.
    """
    skfem = _skfem()
    lo, hi = np.array(box.lo), np.array(box.hi)
    if box.dim == 2 and diagonal == "negative":
        index = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
        a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
        c, d = index[:-1, 1:].ravel(), index[1:, 1:].ravel()
        # (i, j) -> i * (n + 1) + j, i along x; the diagonal joins b = (i + 1, j)
        # and c = (i, j + 1). Both triangles are counter-clockwise.
        cells = np.concatenate([np.stack([a, b, c], 1), np.stack([d, c, b], 1)])
        lattice = np.stack(np.unravel_index(np.arange((n + 1) ** 2), (n + 1,) * 2), 1)
        vertices = lo + lattice * (hi - lo) / n
        mesh = skfem.MeshTri(
            np.ascontiguousarray(vertices.T), np.ascontiguousarray(cells.T)
        )
    else:
        from maesolvers.fem.meshes import box_mesh

        mesh = box_mesh(box, n)
    vertices = np.asarray(mesh.p, dtype=float).T
    cells = np.asarray(mesh.t, dtype=np.int64).T
    lattice = np.rint((vertices - lo) / (hi - lo) * n).astype(np.int64)
    if not np.allclose(lo + lattice * (hi - lo) / n, vertices, rtol=0, atol=1e-12):
        raise AssertionError("the mesh vertices are not on the grid of the box")
    return vertices, cells, lattice


class _Class(SimpleNamespace):
    """The cells of one shape (equal barycentric gradients) and their basis tables.

    Attributes: ``cells`` (indices), ``grad`` ``(q, m, D)``, ``hess``
    ``(q, m, D, D)`` and ``lap`` ``(q, m)``, the derivatives of the basis
    polynomials at the quadrature points on any cell of the class.
    """


def _classes(gradients: np.ndarray, table: bernstein.Tables) -> list[_Class]:
    """Group the cells by their barycentric gradients and tabulate each group.

    On the box meshes there are 2 (2D) or 6 (3D) groups, so the derivatives
    of the basis are tabulated once per group, not once per cell.
    """
    flat = gradients.reshape(len(gradients), -1)
    keys = np.round(flat / np.max(np.abs(flat)), 9)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    out = []
    for k in range(int(np.max(inverse)) + 1):
        cells = np.flatnonzero(inverse == k)
        grad, hess = bernstein.physical(table, gradients[cells[0]])
        lap = np.trace(hess, axis1=-2, axis2=-1)
        out.append(_Class(cells=cells, grad=grad, hess=hess, lap=lap))
    return out


def _facets(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the facets of a conforming simplicial mesh, each from both sides.

    Returns the sorted vertex ids of the facet opposite each local vertex of
    each cell, shape ``(E, D + 1, D)``, the id of that facet, shape
    ``(E, D + 1)``, and the number of cells around each facet.
    """
    count, corners = cells.shape
    local = np.array([[j for j in range(corners) if j != k] for k in range(corners)])
    facets = np.sort(cells[:, local], axis=-1)
    _, ids, counts = np.unique(
        facets.reshape(-1, corners - 1), axis=0, return_inverse=True, return_counts=True
    )
    return facets, np.asarray(ids).reshape(count, corners), counts


# The constrained linear solve


def _rows(matrix: sp.csr_matrix) -> int:
    """Return the number of rows of a sparse matrix."""
    return int(cast(tuple[int, int], matrix.shape)[0])


def _factor(matrix: Any, pivot: bool = False) -> Any:
    """Factorise a sparse matrix that is symmetric in pattern.

    Minimum degree on ``A + A^T`` without pivoting keeps the fill of the
    symmetric systems here far below that of partial pivoting;
    ``pivot=True``, or a zero pivot, uses partial pivoting.
    """
    matrix = sp.csc_matrix(matrix)
    if not pivot:
        try:
            return splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
        except RuntimeError:
            pass
    return splu(matrix, permc_spec="MMD_AT_PLUS_A")


class _ConstrainedSolve:
    """Solve ``K c = b`` subject to ``C c = r`` by the augmented Lagrangian iteration.

    The paper's iteration (Section 4.1, after Awanou-Lai 2005) with ``M`` the
    identity, written as iterative refinement of the saddle point system
    ``[K C^T; C 0] [c; lambda] = [b; r]``: each step solves the regularised
    system ``[K C^T; C -mu I]`` for the correction, through the factorised
    ``K + C^T C / mu``, from the residuals of the exact system, so the limit
    satisfies the constraints to rounding whatever ``mu`` is, and redundant
    constraints (the smoothness conditions around a vertex) do no harm.
    ``mu`` is ``penalty`` times the largest diagonal entry of ``K``.
    """

    def __init__(self, matrix: sp.csr_matrix, constraints: Any, penalty: float):
        self.matrix = matrix
        self.constraints = constraints
        if constraints is None:
            self.mu = 0.0
            system = matrix
        else:
            self.mu = penalty * float(np.max(np.abs(matrix.diagonal())))
            system = matrix + (constraints.T @ constraints) / self.mu
        self.system = sp.csc_matrix(system)
        self.lu = _factor(self.system, pivot=False)
        self.pivot = False

    def __call__(
        self, b: np.ndarray, r: np.ndarray | None
    ) -> tuple[np.ndarray, float, bool]:
        """Return the solution, the largest constraint residual, and convergence.

        Without pivoting first; if the refinement then fails to converge
        (an indefinite matrix, from a Newton step at a nonconvex iterate),
        once more after a factorisation with partial pivoting.
        """
        c, residual, converged = self._refine(b, r)
        if not converged and not self.pivot:
            self.lu, self.pivot = _factor(self.system, pivot=True), True
            c, residual, converged = self._refine(b, r)
        return c, residual, converged

    def _refine(
        self, b: np.ndarray, r: np.ndarray | None
    ) -> tuple[np.ndarray, float, bool]:
        if self.constraints is None:
            c = self.lu.solve(b)
            error = np.max(np.abs(self.matrix @ c - b), initial=0.0)
            scale = max(1.0, float(np.max(np.abs(b), initial=0.0)))
            return c, 0.0, bool(error <= _AL_ACCEPT * scale)
        assert r is not None
        C, mu = self.constraints, self.mu
        c = np.zeros_like(b)
        lam = np.zeros(C.shape[0])
        residual = update = previous = np.inf
        for _ in range(_AL_STEPS):
            r1 = b - self.matrix @ c - C.T @ lam
            r2 = r - C @ c
            dc = self.lu.solve(r1 + C.T @ r2 / mu)
            lam += (C @ dc - r2) / mu
            c += dc
            scale = max(1.0, float(np.max(np.abs(c))))
            residual = float(np.max(np.abs(C @ c - r), initial=0.0)) / scale
            update = float(np.max(np.abs(dc))) / scale
            if not np.isfinite(update):
                return c, residual, False
            if update <= _AL_TOL and residual <= _AL_TOL:
                return c, residual, True
            if update > 0.5 * previous:
                break  # stalled at the rounding level of the factorisation
            previous = update
        return c, residual, bool(update <= _AL_ACCEPT and residual <= _AL_ACCEPT)


# The spline space


@dataclass(eq=False)
class SplineGrid:
    """The discretisation of one problem by a :class:`SplineSpace`.

    What :meth:`SplineSpace.discretize` returns and the iterations pass
    back; it caches the factorisation of the Poisson problem.

    Attributes
    ----------
    dim, degree, smoothness
        The space dimension, the degree ``d`` and the smoothness ``r``.
    vertices, cells
        The mesh, shapes ``(V, D)`` and ``(E, D + 1)``.
    gradients, volumes
        The barycentric gradients ``(E, D + 1, D)`` and volumes ``(E,)``.
    dofs
        Shape ``(E, m)``: the global coefficient of each cell coefficient;
        the cells that share a domain point share its coefficient, which
        makes the space ``C^0``.
    size
        The number of global coefficients.
    vertex_dofs
        Shape ``(V,)``: the coefficient at each vertex, the value there.
    interior
        Shape ``(V,)``: the vertices off the boundary.
    free, fixed
        The global coefficients off and on the boundary.
    boundary_values
        The coefficients of ``g_h`` at ``fixed``.
    constraints
        The ``C^1`` conditions across the interior facets as a sparse
        matrix ``C`` over the global coefficients, None for ``C^0``.
    constraint_values
        The right-hand side ``r`` of the conditions ``C c = r`` every
        solution meets: zero with ``boundary="fit"``, the residual of the
        least-squares compromise with ``boundary="interpolant"``; None for
        ``C^0``.
    classes
        The cells grouped by shape, with the derivatives of the basis at
        the quadrature points.
    value, weights
        The basis at the quadrature points ``(q, m)`` and the weights
        ``(q,)``, summing to 1 on each cell.
    points, f
        The quadrature points ``(E, q, D)`` and ``f`` there ``(E, q)``.
    boundary_normal
        ``int dv/dn`` over the boundary for each global coefficient ``v``.
    penalty
        The augmented Lagrangian parameter, relative to ``K``'s diagonal.
    """

    dim: int
    degree: int
    smoothness: int
    vertices: np.ndarray
    cells: np.ndarray
    gradients: np.ndarray
    volumes: np.ndarray
    dofs: np.ndarray
    size: int
    vertex_dofs: np.ndarray
    interior: np.ndarray
    free: np.ndarray
    fixed: np.ndarray
    boundary_values: np.ndarray
    constraints: sp.csr_matrix | None
    constraint_values: np.ndarray | None
    classes: list[_Class]
    value: np.ndarray
    weights: np.ndarray
    points: np.ndarray
    f: np.ndarray
    boundary_normal: np.ndarray
    penalty: float
    cache: dict[Any, Any] = field(default_factory=dict)

    def element_values(self, v: np.ndarray) -> np.ndarray:
        """Return the cell coefficients ``(E, m)`` of the global coefficients ``v``."""
        return v[self.dofs]


@dataclass(frozen=True, kw_only=True)
class SplineSpace(Scheme):
    """Splines of degree ``d`` and smoothness ``r`` on the paper's mesh of a box.

    The space of Awanou 2015: piecewise polynomials of degree ``d`` in
    Bernstein-Bezier form on a mesh of the box with ``n`` cells per side
    (``h = 1/n`` on the unit box, ADR 0001), each square split into two
    triangles by a diagonal, each cube into six tetrahedra around its main
    diagonal (the paper's Domain 1 at ``n = 1``). Coefficients at the same
    domain point are one coefficient, which makes the space ``C^0``
    (``smoothness=0``, the Lagrange elements of the paper's Tables 1 and 2);
    ``smoothness=1`` adds the ``C^1`` conditions across every interior
    facet as linear constraints (Lai-Schumaker 2007, Theorem 2.28), solved
    with the boundary condition by the augmented Lagrangian iteration of the
    paper's Section 4.1.

    The boundary condition is ``u_h = g_h`` on the boundary. With
    ``boundary="fit"``, ``g_h`` is the spline of the space nearest to ``g``
    at the domain points of every cell in the least-squares sense, ``g``
    evaluated inside the box as its own smooth extension; for ``r = 0`` that
    is the Lagrange interpolant of ``g``. With ``boundary="interpolant"``
    the boundary coefficients of the Lagrange interpolant are imposed with
    the ``C^1`` conditions as one inconsistent system, met in the
    least-squares sense as the paper's augmented Lagrangian iteration meets
    it; the solutions are then ``C^1`` only up to that residual.

    Parameters
    ----------
    n
        Cells per side of the box, at least 1.
    degree
        Polynomial degree ``d``, at least 2 (at least 3 for ``r = 1``).
    smoothness
        ``0`` (``C^0``) or ``1`` (``C^1``).
    diagonal
        ``"positive"`` splits each square from its lowest to its highest
        corner, as :func:`~maesolvers.fem.box_mesh` does and as the paper's
        Tables 1 and 2 fit; ``"negative"`` by the other diagonal, as its
        Section 4.4 prints (2D only; 3D meshes are always Kuhn's).
    boundary
        ``"fit"`` or ``"interpolant"``, the boundary data ``g_h`` above.
    penalty
        The augmented Lagrangian parameter ``mu`` relative to the largest
        diagonal entry of the matrix, positive. The solution does not depend
        on it, only the number of correction steps: each step shrinks the
        constraint residual by about ``mu / (mu + s)``, ``s`` the smallest
        eigenvalue of ``C K^-1 C^T`` relative to the same entry, while the
        factorisation's rounding grows like ``1 / mu`` and the corrections
        remove it. The paper takes ``mu`` "in the order of ``1e-5``" in its own
        scaling; relative ``1e-5`` needs 60 steps at ``n = 32``, ``d = 5``
        (and the vanishing moment matrix), ``1e-9`` three.
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = (2, 3)

    n: int = 16
    degree: int = 5
    smoothness: int = 1
    diagonal: Literal["positive", "negative"] = "positive"
    boundary: Literal["fit", "interpolant"] = "fit"
    penalty: float = 1e-9

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 1))
        if self.diagonal not in ("positive", "negative"):
            raise ValueError(
                f"diagonal must be 'positive' or 'negative', got {self.diagonal!r}"
            )
        if self.boundary not in ("interpolant", "fit"):
            raise ValueError(
                f"boundary must be 'interpolant' or 'fit', got {self.boundary!r}"
            )
        smoothness = integer("smoothness", self.smoothness, 0)
        if smoothness > 1:
            raise ValueError(f"smoothness must be 0 or 1, got {smoothness}")
        object.__setattr__(self, "smoothness", smoothness)
        object.__setattr__(
            self, "degree", integer("degree", self.degree, 2 + smoothness)
        )
        object.__setattr__(self, "penalty", positive("penalty", self.penalty))

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a Dirichlet problem on a 2D or 3D box.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return (
            isinstance(problem.domain, Box)
            and isinstance(problem.boundary, Dirichlet)
            and problem.dim in (2, 3)
        )

    def discretize(self, problem: Problem) -> SplineGrid:
        """Mesh the box and build the coefficients, the constraints and ``g_h``.

        Parameters
        ----------
        problem
            A Dirichlet problem on a 2D or 3D box.

        Returns
        -------
        SplineGrid

        Raises
        ------
        ImportError
            Without scikit-fem (the ``fem`` extra).
        """
        box = cast(Box, problem.domain)
        dim, d = box.dim, self.degree
        vertices, cells, lattice = _mesh(box, self.n, self.diagonal)
        gradients, volumes = bernstein.geometry(vertices[cells])
        alpha = bernstein.multi_indices(dim, d)

        # One global coefficient per domain point: d times its lattice position.
        position = np.einsum("ak,ekd->ead", alpha, lattice[cells])
        shape = tuple(d * self.n + 1 for _ in range(dim))
        flat = np.ravel_multi_index(tuple(np.moveaxis(position, -1, 0)), shape)
        used, dofs = np.unique(flat, return_inverse=True)
        dofs = np.asarray(dofs).reshape(position.shape[:2])
        lookup = np.full(math.prod(shape), -1, dtype=np.int64)
        lookup[used] = np.arange(len(used))
        coordinates = np.stack(np.unravel_index(used, shape), axis=1)
        on_boundary = np.any((coordinates == 0) | (coordinates == d * self.n), axis=1)
        fixed, free = np.flatnonzero(on_boundary), np.flatnonzero(~on_boundary)
        vertex_dofs = lookup[np.ravel_multi_index(tuple((d * lattice).T), shape)]
        interior = ~np.any((lattice == 0) | (lattice == self.n), axis=1)

        facets, facet_ids, counts = _facets(cells)
        constraints = None
        if self.smoothness == 1:
            constraints = _smoothness(
                vertices,
                cells,
                lattice,
                gradients,
                (facets, facet_ids, counts),
                d,
                lambda p: lookup[
                    np.ravel_multi_index(tuple(np.moveaxis(p, -1, 0)), shape)
                ],
                len(used),
            )

        order = max(3 * d - 4, 2 * d) + 2
        lam, weights = bernstein.simplex_quadrature(dim, order)
        table = bernstein.tables(lam, d)
        x = np.einsum("qk,ekd->eqd", lam, vertices[cells])
        f = np.asarray(f_of_x(problem)(x), dtype=float)
        grid = SplineGrid(
            dim=dim,
            degree=d,
            smoothness=self.smoothness,
            vertices=vertices,
            cells=cells,
            gradients=gradients,
            volumes=volumes,
            dofs=dofs,
            size=len(used),
            vertex_dofs=vertex_dofs,
            interior=interior,
            free=free,
            fixed=fixed,
            boundary_values=np.zeros(len(fixed)),
            constraints=constraints,
            constraint_values=None,
            classes=_classes(gradients, table),
            value=table.value,
            weights=weights,
            points=x,
            f=f,
            boundary_normal=_normal_load(
                cells, gradients, volumes, facet_ids, counts, d, len(used), dofs
            ),
            penalty=self.penalty,
        )
        g = cast(Dirichlet, problem.boundary).g
        if self.boundary == "interpolant":
            values, rhs = _interpolant(grid, g)
        else:
            values = _fit(grid, g)
            rhs = None if constraints is None else np.zeros(_rows(constraints))
            values = values[fixed]
        grid.boundary_values, grid.constraint_values = values, rhs
        return grid

    def rhs(self, grid: SplineGrid) -> np.ndarray:
        """Return ``f`` at the quadrature points, shape ``(E, q)``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.f

    def gradients(self, grid: SplineGrid, v: np.ndarray) -> np.ndarray:
        """Return the gradient of the spline at the quadrature points, ``(E, q, D)``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The global coefficients.

        Returns
        -------
        numpy.ndarray
        """
        c = grid.element_values(v)
        out = np.empty(grid.points.shape)
        for group in grid.classes:
            out[group.cells] = np.einsum("ea,qai->eqi", c[group.cells], group.grad)
        return out

    def hessians(self, grid: SplineGrid, v: np.ndarray) -> np.ndarray:
        """Return the Hessian of the spline at the quadrature points, ``(E, q, D, D)``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The global coefficients.

        Returns
        -------
        numpy.ndarray
        """
        c = grid.element_values(v)
        out = np.empty((*grid.points.shape, grid.dim))
        for group in grid.classes:
            out[group.cells] = np.einsum("ea,qaij->eqij", c[group.cells], group.hess)
        return out

    def solve_linear(
        self,
        grid: SplineGrid,
        source: np.ndarray,
        *,
        coefficient: np.ndarray | None = None,
        flux: np.ndarray | None = None,
        biharmonic: float = 0.0,
        normal_flux: float = 0.0,
    ) -> np.ndarray:
        """Solve a linear problem in the space with ``u = g_h`` on the boundary.

        Find ``u`` in the space, equal to ``g_h`` on the boundary, with

            biharmonic int lap u lap v + int (A grad u) . grad v
              = -int source v + int flux . grad v + normal_flux int_bdry dv/dn

        for every ``v`` of the space that vanishes on the boundary; ``A`` is
        ``coefficient``, the identity if None. With the defaults it is the
        Poisson problem ``laplace u = source``. The integrals over the cells
        use the space's quadrature, exact for polynomials of degree
        ``max(3 d - 4, 2 d) + 2``. The factorisation of the Poisson problem
        is cached in the grid.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        source
            Shape ``(E, q)``: the source at the quadrature points.
        coefficient
            Shape ``(E, q, D, D)``, or None for the identity.
        flux
            Shape ``(E, q, D)``, or None.
        biharmonic
            The factor of the biharmonic term, at least 0; it needs ``C^1``.
        normal_flux
            The factor of the boundary term.

        Returns
        -------
        numpy.ndarray
            The global coefficients of the solution.

        Raises
        ------
        ValueError
            If ``biharmonic`` is positive on ``C^0`` splines.
        """
        if biharmonic and grid.smoothness < 1:
            raise ValueError("the biharmonic term needs C^1 splines (smoothness=1)")
        key = ("poisson", float(biharmonic)) if coefficient is None else None
        solve = grid.cache.get(key) if key is not None else None
        if solve is None:
            matrix = _stiffness(grid, coefficient, biharmonic)
            solve = _Solver(grid, matrix)
            if key is not None:
                grid.cache[key] = solve
        load = _load(grid, source, flux)
        if normal_flux:
            load = load + normal_flux * grid.boundary_normal
        u, converged = solve(load)
        if not converged:
            grid.cache["unconverged"] = grid.cache.get("unconverged", 0) + 1
        return u

    def solution(self, grid: SplineGrid, v: np.ndarray) -> Solution:
        """Return the spline as the result's solution fields.

        The nodes are the mesh vertices and the values the spline there (its
        coefficients at the vertices); ``node_hessian`` is the Hessian of the
        cells around each vertex at the vertex, averaged with the cells'
        volumes as weights (it jumps across facets, even for ``C^1``); ``u``
        and ``hessian`` are a :class:`SplineFunction`, so the benchmark can
        take its error norms.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The global coefficients.

        Returns
        -------
        Solution
            ``info`` holds ``coefficients``, the cell coefficients of the
            discontinuous space (the paper's ``N``), ``dofs``, the shared
            ones, ``constraints``, the number of ``C^1`` conditions, and
            ``smoothness_residual``, the largest residual of those
            conditions at ``v``, relative to its largest coefficient (at
            least 1), 0 for ``C^0``.
        """
        coefficients = grid.element_values(v)
        function = SplineFunction(grid.vertices, grid.cells, coefficients, grid.degree)
        corners = bernstein.tables(np.eye(grid.dim + 1), grid.degree)
        hess = np.empty((len(grid.cells), grid.dim + 1, grid.dim, grid.dim))
        for group in grid.classes:
            _, table = bernstein.physical(corners, grid.gradients[group.cells[0]])
            hess[group.cells] = np.einsum(
                "ea,kaij->ekij", coefficients[group.cells], table
            )
        total = np.zeros((len(grid.vertices), grid.dim, grid.dim))
        weight = np.zeros(len(grid.vertices))
        for k in range(grid.dim + 1):
            np.add.at(total, grid.cells[:, k], grid.volumes[:, None, None] * hess[:, k])
            np.add.at(weight, grid.cells[:, k], grid.volumes)
        rows = 0 if grid.constraints is None else _rows(grid.constraints)
        residual = 0.0
        if grid.constraints is not None:
            scale = max(1.0, float(np.max(np.abs(v))))
            residual = float(np.max(np.abs(grid.constraints @ v))) / scale
        return Solution(
            u=function,
            hessian=function.hessian,
            nodes=grid.vertices,
            values=v[grid.vertex_dofs],
            node_hessian=total / weight[:, None, None],
            interior=grid.interior,
            unknowns=len(grid.free),
            info={
                "coefficients": int(coefficients.size),
                "dofs": int(grid.size),
                "constraints": int(rows),
                "smoothness_residual": residual,
                "unconverged_solves": int(grid.cache.get("unconverged", 0)),
            },
        )


def _smoothness(
    vertices: np.ndarray,
    cells: np.ndarray,
    lattice: np.ndarray,
    gradients: np.ndarray,
    topology: tuple[np.ndarray, np.ndarray, np.ndarray],
    degree: int,
    dof_at: Callable[[np.ndarray], np.ndarray],
    size: int,
) -> sp.csr_matrix:
    """Build the ``C^1`` conditions across the interior facets, one row each.

    For cells ``T1 = [u, F]`` and ``T2 = [w, F]`` that share the facet ``F``
    and every ``beta`` on ``F`` with ``|beta| = d - 1``: the coefficient of
    ``T2`` at ``w + beta`` equals ``sum_j b_j`` times the coefficient of
    ``T1`` at ``beta + e_j``, ``b`` the barycentric coordinates of ``w`` with
    respect to ``T1`` (Lai-Schumaker 2007, Theorem 2.28). Each row is scaled
    to a largest entry of 1.
    """
    dim = vertices.shape[1]
    facets, facet_ids, counts = topology
    side = np.argsort(facet_ids.ravel(), kind="stable")
    ids = facet_ids.ravel()[side]
    pair = np.flatnonzero(counts[ids] == 2)[::2]
    first, second = side[pair], side[pair + 1]
    e1, k1 = np.divmod(first, dim + 1)
    e2, k2 = np.divmod(second, dim + 1)
    shared = facets[e1, k1]  # (F, D) vertex ids, the same from both sides
    u, w = cells[e1, k1], cells[e2, k2]
    b = bernstein.barycentric(
        vertices[w], vertices[cells[e1, 0]], gradients[e1]
    )  # (F, D + 1), in the local order of T1
    local = np.argmax(cells[e1][:, :, None] == shared[:, None, :], axis=1)  # (F, D)
    beta = bernstein.multi_indices(dim - 1, degree - 1)  # (B, D)
    base = np.einsum("bj,fjd->fbd", beta, lattice[shared])  # (F, B, dim)
    columns = [
        dof_at(base + lattice[w][:, None, :]),
        dof_at(base + lattice[u][:, None, :]),
    ]
    values = [np.ones(base.shape[:2]), -np.take_along_axis(b, k1[:, None], 1)]
    values[1] = np.broadcast_to(values[1], base.shape[:2])
    for j in range(dim):
        columns.append(dof_at(base + lattice[shared[:, j]][:, None, :]))
        bj = np.take_along_axis(b, local[:, j : j + 1], 1)
        values.append(np.broadcast_to(-bj, base.shape[:2]))
    col = np.stack(columns, axis=-1).reshape(-1, dim + 2)
    val = np.stack(values, axis=-1).reshape(-1, dim + 2)
    val = val / np.max(np.abs(val), axis=1, keepdims=True)
    rows = np.repeat(np.arange(len(col)), dim + 2)
    matrix = sp.csr_matrix((val.ravel(), (rows, col.ravel())), shape=(len(col), size))
    matrix.eliminate_zeros()
    return matrix


def _normal_load(
    cells: np.ndarray,
    gradients: np.ndarray,
    volumes: np.ndarray,
    facet_ids: np.ndarray,
    counts: np.ndarray,
    degree: int,
    size: int,
    dofs: np.ndarray,
) -> np.ndarray:
    """``int_bdry dv/dn`` for each global coefficient ``v``, on the boundary facets."""
    dim = gradients.shape[-1]
    lam_f, w_f = (
        bernstein.simplex_quadrature(dim - 1, 2 * degree)
        if dim > 1
        else (
            np.ones((1, 1)),
            np.ones(1),
        )
    )
    out = np.zeros(size)
    for k in range(dim + 1):
        cell = np.flatnonzero(counts[facet_ids[:, k]] == 1)
        if cell.size == 0:
            continue
        lam = np.zeros((len(lam_f), dim + 1))
        lam[:, [j for j in range(dim + 1) if j != k]] = lam_f
        first = bernstein.tables(lam, degree).first  # (q, m, D + 1)
        norm = np.linalg.norm(gradients[cell, k], axis=-1)
        normal = -gradients[cell, k] / norm[:, None]
        area = dim * volumes[cell] * norm  # facet measure
        rate = np.einsum("ekd,ed->ek", gradients[cell], normal)  # d lambda_k / dn
        load = area[:, None] * np.einsum("q,qak,ek->ea", w_f, first, rate)
        np.add.at(out, dofs[cell].ravel(), load.ravel())
    return out


def _assemble(grid: SplineGrid, blocks: np.ndarray) -> sp.csr_matrix:
    """Sum cell matrices ``(E, m, m)`` into the global sparse matrix."""
    rows = np.broadcast_to(grid.dofs[:, :, None], blocks.shape)
    cols = np.broadcast_to(grid.dofs[:, None, :], blocks.shape)
    return sp.csr_matrix(
        (blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(grid.size, grid.size)
    )


def _stiffness(
    grid: SplineGrid, coefficient: np.ndarray | None, biharmonic: float
) -> sp.csr_matrix:
    """``biharmonic int lap u lap v + int (A grad u) . grad v`` as a matrix."""
    m = grid.value.shape[1]
    blocks = np.zeros((len(grid.cells), m, m))
    w = grid.weights
    for group in grid.classes:
        cells, grad = group.cells, group.grad
        if coefficient is None:
            block = np.einsum("q,qai,qbi->ab", w, grad, grad)
            blocks[cells] = block
        else:
            weighted = np.einsum(
                "qai,eqij->eaqj", grad, coefficient[cells] * w[None, :, None, None]
            )
            q, _, dim = grad.shape
            blocks[cells] = weighted.reshape(len(cells), m, q * dim) @ (
                grad.transpose(0, 2, 1).reshape(q * dim, m)
            )
        if biharmonic:
            blocks[cells] += biharmonic * np.einsum(
                "q,qa,qb->ab", w, group.lap, group.lap
            )
    blocks *= grid.volumes[:, None, None]
    return _assemble(grid, blocks)


def _load(grid: SplineGrid, source: np.ndarray, flux: np.ndarray | None) -> np.ndarray:
    """``-int source v + int flux . grad v`` for each global coefficient ``v``."""
    weighted = source * grid.weights
    cell = -weighted @ grid.value  # (E, m)
    if flux is not None:
        for group in grid.classes:
            cell[group.cells] += np.einsum(
                "eqi,qai->ea",
                flux[group.cells] * grid.weights[None, :, None],
                group.grad,
            )
    cell *= grid.volumes[:, None]
    out = np.zeros(grid.size)
    np.add.at(out, grid.dofs.ravel(), cell.ravel())
    return out


class _Solver:
    """A factorised linear problem of the space, with ``u = g_h`` on the boundary."""

    def __init__(self, grid: SplineGrid, matrix: sp.csr_matrix):
        self.grid = grid
        free, fixed = grid.free, grid.fixed
        self.inner = matrix[free][:, free]
        self.coupling = matrix[free][:, fixed]
        constraints = None
        self.shift = None
        if grid.constraints is not None:
            constraints = grid.constraints[:, free]
            self.shift = cast(np.ndarray, grid.constraint_values) - (
                grid.constraints[:, fixed] @ grid.boundary_values
            )
        self.solve = _ConstrainedSolve(self.inner, constraints, grid.penalty)

    def __call__(self, load: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return the solution and whether the linear solve converged."""
        grid = self.grid
        u = np.empty(grid.size)
        u[grid.fixed] = grid.boundary_values
        rhs = load[grid.free] - self.coupling @ grid.boundary_values
        u[grid.free], _, converged = self.solve(rhs, self.shift)
        return u, converged


def _interpolant(grid: SplineGrid, g: Field) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the boundary values and the condition values of the paper's ``g_h``.

    The boundary coefficients of the Lagrange interpolant of ``g`` at the
    domain points, imposed together with the ``C^1`` conditions ``C c = 0``:
    the stacked system ``R c = G`` is inconsistent in general (the
    interpolant of ``g`` is only ``C^0`` along the boundary), and the
    augmented Lagrangian iteration of Section 4.1 with ``M = I`` converges to
    the solution with ``G`` replaced by its orthogonal projection on the
    range of ``R``, which this computes once, by iterated Tikhonov
    regularisation of the least-squares problem. Returns the boundary
    coefficients and ``C c`` of the projection (None for ``C^0``).
    """
    lam = bernstein.domain_points(grid.dim, grid.degree)
    basis = bernstein.bernstein(lam, grid.degree)  # (points, m)
    x = np.einsum("pk,ekd->epd", lam, grid.vertices[grid.cells])
    values = np.asarray(g(x), dtype=float)  # (E, points)
    target = np.zeros(grid.size)
    target[grid.dofs.ravel()] = np.linalg.solve(basis, values.T).T.ravel()
    if grid.constraints is None:
        return target[grid.fixed], None
    fixed = grid.fixed
    pick = sp.csr_matrix(
        (np.ones(len(fixed)), (np.arange(len(fixed)), fixed)),
        shape=(len(fixed), grid.size),
    )
    stacked = sp.vstack([grid.constraints, pick]).tocsr()
    rhs = np.concatenate([np.zeros(_rows(grid.constraints)), target[fixed]])
    normal = (stacked.T @ stacked + _TIKHONOV * sp.identity(grid.size)).tocsc()
    lu = _factor(normal)
    c = np.zeros(grid.size)
    scale = max(1.0, float(np.max(np.abs(rhs))))
    for _ in range(_AL_STEPS):
        step = lu.solve(stacked.T @ (rhs - stacked @ c))
        c += step
        if np.max(np.abs(stacked @ step)) <= _AL_TOL * scale:
            break
    return c[fixed], grid.constraints @ c


def _fit(grid: SplineGrid, g: Field) -> np.ndarray:
    """Fit the spline nearest to ``g`` at the domain points of every cell.

    The least-squares fit over the domain points of all cells subject to the
    ``C^1`` conditions; for ``C^0`` the residual is zero and the fit is the
    Lagrange interpolant.
    """
    lam = bernstein.domain_points(grid.dim, grid.degree)
    basis = bernstein.bernstein(lam, grid.degree)  # (points, m)
    x = np.einsum("pk,ekd->epd", lam, grid.vertices[grid.cells])
    values = np.asarray(g(x), dtype=float)  # (E, points)
    blocks = np.broadcast_to(
        basis.T @ basis, (len(grid.cells),) + (basis.shape[1],) * 2
    )
    matrix = _assemble(grid, np.ascontiguousarray(blocks))
    load = np.zeros(grid.size)
    np.add.at(load, grid.dofs.ravel(), (values @ basis).ravel())
    zero = None if grid.constraints is None else np.zeros(_rows(grid.constraints))
    c, _, _ = _ConstrainedSolve(matrix, grid.constraints, grid.penalty)(load, zero)
    return c


# The spline as a function


class SplineFunction:
    """A piecewise polynomial in Bernstein-Bezier form on a simplicial mesh.

    The ``u`` of a spline element result: called on points of shape
    ``(..., D)`` it returns the values there; :meth:`gradient` and
    :meth:`hessian` return the derivatives, and :meth:`errors` the error
    norms against an exact solution, integrated cell by cell. A point is
    evaluated with the polynomial of the cell it lies in (on a shared facet,
    of either cell); a point outside the mesh with the polynomial of the
    nearest boundary cell, continued.

    Parameters
    ----------
    vertices
        Shape ``(V, D)``.
    cells
        Shape ``(E, D + 1)``: vertex indices of the simplices.
    coefficients
        Shape ``(E, m)``: the Bernstein-Bezier coefficients of each cell, in
        the order of :func:`~maesolvers.fem.bernstein.multi_indices`.
    degree
        The polynomial degree ``d``.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        cells: np.ndarray,
        coefficients: np.ndarray,
        degree: int,
    ) -> None:
        self.vertices = np.asarray(vertices, dtype=float)
        self.cells = np.asarray(cells)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.degree = int(degree)
        self.dim = self.vertices.shape[1]
        self.gradients, self.volumes = bernstein.geometry(self.vertices[self.cells])
        self._locator: Any = None

    def _locate(self, x: np.ndarray) -> np.ndarray:
        if self._locator is None:
            _skfem()  # maesolvers.fem.functions imports it: name the extra
            from maesolvers.fem.functions import _Locator

            mesh = SimpleNamespace(p=self.vertices.T, t=self.cells.T)
            self._locator = _Locator(cast(Any, mesh))
        return self._locator.find(x)

    def _evaluate(self, x: Any, order: int) -> np.ndarray:
        p = points(x, self.dim)
        flat = p.reshape(-1, self.dim)
        shape = (self.dim,) * order
        out = np.empty((len(flat), *shape))
        for lo in range(0, len(flat), _BLOCK):
            block = flat[lo : lo + _BLOCK]
            cell = self._locate(block)
            lam = bernstein.barycentric(
                block, self.vertices[self.cells[cell, 0]], self.gradients[cell]
            )
            c = self.coefficients[cell]
            if order == 0:
                out[lo : lo + _BLOCK] = np.sum(
                    c * bernstein.bernstein(lam, self.degree), 1
                )
                continue
            table = bernstein.tables(lam, self.degree)
            g = self.gradients[cell]
            if order == 1:
                out[lo : lo + _BLOCK] = np.einsum("ma,mak,mki->mi", c, table.first, g)
            else:
                out[lo : lo + _BLOCK] = np.einsum(
                    "ma,makl,mki,mlj->mij", c, table.second, g, g
                )
        return out.reshape(p.shape[:-1] + shape)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Return the values at points of shape ``(..., D)``, shape ``(...)``."""
        return self._evaluate(x, 0)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Return the gradients at points of shape ``(..., D)``, shape ``(..., D)``."""
        return self._evaluate(x, 1)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Return the Hessians at points of shape ``(..., D)``, shape ``(..., D, D)``."""
        return self._evaluate(x, 2)

    def errors(
        self,
        exact: Field,
        gradient: Callable[[np.ndarray], np.ndarray] | None = None,
        hessian: Callable[[np.ndarray], np.ndarray] | None = None,
        order: int | None = None,
    ) -> dict[str, float]:
        """Return the error norms against an exact solution, integrated cell by cell.

        Parameters
        ----------
        exact
            The exact solution, values of shape ``(...)`` at points
            ``(..., D)``.
        gradient
            Its gradient, ``(..., D)``, or None.
        hessian
            Its Hessian, ``(..., D, D)``, or None.
        order
            The degree the quadrature on each cell integrates exactly; by
            default ``2 d + 6``.

        Returns
        -------
        dict
            ``l2``; with ``gradient``, ``h1_semi`` and ``h1``, the full
            norm; with ``hessian`` too, ``h2_semi`` and ``h2``.
        """
        lam, weights = bernstein.simplex_quadrature(
            self.dim, 2 * self.degree + 6 if order is None else order
        )
        table = bernstein.tables(lam, self.degree)
        x = np.einsum("qk,ekd->eqd", lam, self.vertices[self.cells])
        sums = {"l2": 0.0, "h1_semi": 0.0, "h2_semi": 0.0}
        squares = {}
        c = self.coefficients
        squares["l2"] = (np.einsum("ea,qa->eq", c, table.value) - exact(x)) ** 2
        if gradient is not None:
            grad = np.empty(x.shape)
            for group in _classes(self.gradients, table):
                grad[group.cells] = np.einsum("ea,qai->eqi", c[group.cells], group.grad)
            squares["h1_semi"] = np.sum((grad - gradient(x)) ** 2, axis=-1)
            if hessian is not None:
                hess = np.empty((*x.shape, self.dim))
                for group in _classes(self.gradients, table):
                    hess[group.cells] = np.einsum(
                        "ea,qaij->eqij", c[group.cells], group.hess
                    )
                squares["h2_semi"] = np.sum((hess - hessian(x)) ** 2, axis=(-2, -1))
        for key, square in squares.items():
            sums[key] = float(np.sum(self.volumes * (square @ weights)))
        out = {"l2": math.sqrt(sums["l2"])}
        if gradient is not None:
            out["h1_semi"] = math.sqrt(sums["h1_semi"])
            out["h1"] = math.sqrt(sums["l2"] + sums["h1_semi"])
            if hessian is not None:
                out["h2_semi"] = math.sqrt(sums["h2_semi"])
                out["h2"] = math.sqrt(sums["l2"] + sums["h1_semi"] + sums["h2_semi"])
        return out


# The iterations


class _SplineIteration(SchemeIteration):
    """What the two iterations share: the stop record and the divergence test."""

    def run(
        self, problem: Problem, context: Any, callbacks: Sequence[Callback]
    ) -> Trace[np.ndarray]:
        """Iterate as :meth:`IterativeSolver.run` does, and record why it stopped.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            Each gets ``on_step_end`` with ``{"update": value}`` after every
            step.

        Returns
        -------
        Trace
            Its ``info["stop"]`` is ``"converged"``, ``"max_iter"`` or
            ``"diverged"``: an iterate that is not finite or whose largest
            coefficient exceeds ``1e12`` times the largest boundary
            coefficient (at least 1); the state is then the last iterate
            before it.
        """
        trace = super().run(problem, context, callbacks)
        if trace.converged:
            stop = "converged"
        elif trace.iterations >= self.max_iter:
            stop = "max_iter"
        else:
            stop = "diverged"
        return dataclasses.replace(trace, info={**trace.info, "stop": stop})

    def _next(self, context: Any, iterate: np.ndarray, new: np.ndarray):
        """Return ``(new, update)``, or None if ``new`` diverged."""
        bound = _BLOWUP * max(
            1.0, float(np.max(np.abs(context.boundary_values), initial=0))
        )
        if not np.all(np.isfinite(new)) or np.max(np.abs(new)) > bound:
            return None
        return new, float(np.max(np.abs(new - iterate)))

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether successive coefficients differ by at most ``tol``.

        The Bernstein basis is a partition of unity, so the iterates then
        differ by at most ``tol`` everywhere.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The largest change of a coefficient in the step.

        Returns
        -------
        bool
        """
        return measure <= self.tol


def _root(x: np.ndarray, n: int) -> np.ndarray:
    """Take the real ``n``-th root: of ``max(x, 0)`` for even ``n``, signed for odd."""
    if n % 2 == 0:
        return np.maximum(x, 0.0) ** (1.0 / n)
    return np.sign(x) * np.abs(x) ** (1.0 / n)


if TYPE_CHECKING:

    class _SplineScheme:
        """The scheme methods the iterations call."""

        smoothness: int

        def rhs(self, grid: Any) -> np.ndarray: ...
        def gradients(self, grid: Any, v: np.ndarray) -> np.ndarray: ...
        def hessians(self, grid: Any, v: np.ndarray) -> np.ndarray: ...
        def solve_linear(
            self,
            grid: Any,
            source: np.ndarray,
            *,
            coefficient: np.ndarray | None = None,
            flux: np.ndarray | None = None,
            biharmonic: float = 0.0,
            normal_flux: float = 0.0,
        ) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class SubharmonicIteration(_SplineIteration):
    """The subharmonicity preserving iterations of Awanou 2015, Section 4.2.

    Iterates the Galerkin form of (21) in the scheme's space,

        int grad u^{k+1} . grad v = -int ((laplace u^k)^n + a (f - det D^2 u^k))^(1/n) v,

    with ``u^{k+1} = g_h`` on the boundary, ``n`` the dimension and the
    Laplacian and the Hessian of ``u^k`` taken cell by cell. ``a = n^n``
    is the paper's natural iteration (22); ``a = 2`` in 2D its BFO
    iteration (24), after Benamou-Froese-Oberman 2010; ``a = 9`` in 3D its
    iteration (26). Since ``a det D^2 v <= (laplace v)^n`` for ``a <= n^n``,
    the right-hand side keeps ``laplace u^{k+1} >= 0``. In even dimension
    the root is taken of the positive part. The first iterate solves
    ``laplace u = w f^(1/n)``, ``w = n^n`` as the paper's Section 4.3 prints
    it.

    Parameters
    ----------
    scheme
        A scheme with ``rhs``, ``hessians`` and ``solve_linear``, such as
        :class:`SplineSpace`.
    a
        The weight ``a`` of ``f - det D^2 u``, positive; None for ``n^n``,
        the natural iteration.
    start_weight
        The weight ``w`` of the start ``laplace u = w f^(1/n)``, positive;
        None for ``n^n``, the paper's.
    max_iter
        Most iterations.
    tol
        Stop when no coefficient changes by more than ``tol``.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = ("hessians", "solve_linear")

    a: float | None = None
    start_weight: float | None = None
    max_iter: int = 1000
    tol: float = 1e-10

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("a", "start_weight"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, positive(name, value))

    @property
    def _scheme(self) -> "_SplineScheme":
        return cast("_SplineScheme", self.scheme)

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Solve ``laplace u = w f^(1/n)`` with ``u = g_h`` on the boundary.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The global coefficients.
        """
        n = problem.dim
        weight = float(n**n) if self.start_weight is None else self.start_weight
        source = weight * self._scheme.rhs(context) ** (1.0 / n)
        return self._scheme.solve_linear(context, source)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One iteration (21).

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        iterate
            The current coefficients.

        Returns
        -------
        tuple or None
            The next coefficients and the largest change of a coefficient;
            None if the next iterate diverged.
        """
        n = problem.dim
        a = float(n**n) if self.a is None else self.a
        hess = self._scheme.hessians(context, iterate)
        laplacian = np.trace(hess, axis1=-2, axis2=-1)
        f = self._scheme.rhs(context)
        source = _root(laplacian**n + a * (f - bernstein.determinant(hess)), n)
        return self._next(context, iterate, self._scheme.solve_linear(context, source))


@dataclass(frozen=True, kw_only=True)
class VanishingMomentNewton(_SplineIteration):
    """Newton's method for the vanishing moment problem, Awanou 2015, iteration (3).

    The vanishing moment problem ``-eps laplace^2 u + det D^2 u = f`` with
    ``u = g`` and ``laplace u = eps^2`` on the boundary, in its weak form (6)
    on ``C^1`` splines, solved by Newton's method from the paper's start:
    find ``u^{k+1} = g_h`` on the boundary with

        eps int lap u^{k+1} lap v + int (cof D^2 u^k grad u^{k+1}) . grad v
          = -int f v + eps^3 int_bdry dv/dn + (n - 1)/n int (cof D^2 u^k grad u^k) . grad v

    for every ``v`` that vanishes on the boundary, ``cof`` the cofactor
    matrix, from the solution of ``-eps laplace^2 u + laplace u = n f^(1/n)``
    with the same boundary conditions (Section 4.3). ``epsilon = 0`` is
    Newton's method for ``det D^2 u = f`` (2) from the Poisson start
    ``laplace u = n f^(1/n)``, undamped, as in the paper's Tables 4 to 6.

    Parameters
    ----------
    scheme
        A scheme with ``rhs``, ``gradients``, ``hessians``, ``solve_linear``
        and ``smoothness`` at least 1, such as :class:`SplineSpace`.
    epsilon
        The vanishing moment parameter, at least 0.
    max_iter
        Most Newton steps.
    tol
        Stop when no coefficient changes by more than ``tol``.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = ("gradients", "hessians", "solve_linear")

    epsilon: float = 0.0
    max_iter: int = 100
    tol: float = 1e-10

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "epsilon", nonnegative("epsilon", self.epsilon))

    @property
    def _scheme(self) -> "_SplineScheme":
        return cast("_SplineScheme", self.scheme)

    def check(self, problem: Problem) -> None:
        """Raise if the scheme lacks a method, the problem, or ``C^1`` splines.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        TypeError
            If the scheme lacks a method named in ``requires``.
        UnsupportedProblemError
            If the scheme does not support the problem.
        ValueError
            If the scheme's ``smoothness`` is below 1: the iteration is
            Newton's method only for ``C^1`` splines.
        """
        super().check(problem)
        if getattr(self.scheme, "smoothness", 1) < 1:
            raise ValueError(
                f"{type(self).__name__} needs C^1 splines, a scheme with smoothness=1"
            )

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Solve ``-eps laplace^2 u + laplace u = n f^(1/n)`` with the boundary conditions.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The global coefficients.
        """
        n, eps = problem.dim, self.epsilon
        source = n * self._scheme.rhs(context) ** (1.0 / n)
        return self._scheme.solve_linear(
            context, source, biharmonic=eps, normal_flux=eps**3
        )

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One Newton step (3).

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        iterate
            The current coefficients.

        Returns
        -------
        tuple or None
            The next coefficients and the largest change of a coefficient;
            None if the next iterate diverged.
        """
        n, eps = problem.dim, self.epsilon
        cof = bernstein.adjugate(self._scheme.hessians(context, iterate))
        grad = self._scheme.gradients(context, iterate)
        flux = (n - 1) / n * np.einsum("eqij,eqj->eqi", cof, grad)
        new = self._scheme.solve_linear(
            context,
            self._scheme.rhs(context),
            coefficient=cof,
            flux=flux,
            biharmonic=eps,
            normal_flux=eps**3,
        )
        return self._next(context, iterate, new)


# The preset

# As in maesolvers.classical.presets: a type checker sees the iteration as the
# base of the mixin; at run time the base is empty, so that the mixin does not
# copy the iteration's fields and their defaults.
if TYPE_CHECKING:
    _IterationBase = SchemeIteration
else:

    class _IterationBase:
        """Empty at run time; a type checker sees SchemeIteration."""


@dataclass(frozen=True, kw_only=True)
class _SplinePreset(_IterationBase):
    """The fields and support of a preset on :class:`SplineSpace`."""

    domains: ClassVar[tuple[type, ...]] = SplineSpace.domains
    boundaries: ClassVar[tuple[type, ...]] = SplineSpace.boundaries
    dims: ClassVar[tuple[int, ...] | None] = SplineSpace.dims

    scheme: SplineSpace = field(init=False, repr=False)
    n: int = SplineSpace.n
    degree: int = SplineSpace.degree
    smoothness: int = 0

    def __post_init__(self) -> None:
        scheme = SplineSpace(n=self.n, degree=self.degree, smoothness=self.smoothness)
        object.__setattr__(self, "scheme", scheme)
        for name in ("n", "degree", "smoothness"):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class SplineElement(_SplinePreset, SubharmonicIteration):
    """The spline element method of Awanou 2015 with the natural iteration.

    ``SplineElement(n=n, degree=d, smoothness=r, ...)`` is
    ``SubharmonicIteration(scheme=SplineSpace(n=n, degree=d, smoothness=r),
    ...)``: by default the natural iteration (22) on ``C^0`` quintic
    splines, the configuration of the paper's Table 2, where it needs about
    half the iterations of the BFO iteration (its Table 1) and no parameter.
    Newton's method in the vanishing moment methodology, the paper's main
    method, needs ``C^1`` splines and fails on T2 on fine grids for small
    ``epsilon`` (its Tables 3 and 4); it is :class:`VanishingMomentNewton`.
    Requires the ``fem`` extra to solve.

    Parameters
    ----------
    n
        Cells per side of the box, at least 1 (``h = 1/n`` on the unit box).
    degree
        Polynomial degree, at least 2 (3 for ``C^1``).
    smoothness
        ``0`` (``C^0``, the paper's Lagrange elements) or ``1`` (``C^1``
        splines, degree at least 3).
    a
        The weight of ``f - det D^2 u``; None for ``n^n``, the natural
        iteration, ``2`` for the BFO iteration in 2D.
    start_weight
        The weight ``w`` of the start ``laplace u = w f^(1/n)``; None for
        ``n^n``, as the paper prints it.
    max_iter
        Most iterations.
    tol
        Stop when no coefficient changes by more than ``tol``.
    """
