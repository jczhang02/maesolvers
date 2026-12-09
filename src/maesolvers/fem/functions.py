"""Finite-element functions as results: the interpolant, the node Hessian, the Solution.

A finite-element function is a basis (a mesh with its elements) and the
vector of its degrees of freedom. :func:`interpolant` evaluates it at any
points, and :func:`solution` turns it into the
:class:`~maesolvers.core.solver.Solution` a solver's ``finalize`` returns:
the mesh vertices are the result's nodes (unstructured, shape ``(M, d)``),
so :func:`~maesolvers.metrics.evaluate` measures the primary error there and
reads the interpolant only on the shared grid (ADR 0007).

Both take Lagrange elements on straight-edged triangles or tetrahedra (an
affine mesh, scikit-fem's ``mesh.affine``), whose first degree of freedom at
each vertex is the value there, such as those of
:func:`~maesolvers.fem.lagrange_basis`, and Lagrange triangles of degree 2 to
4 on quadratic triangles (scikit-fem's ``MeshTri2`` with ``ElementTriP2``,
``ElementTriP3`` or ``ElementTriP4``, or a subclass such as those of
:mod:`maesolvers.fem.penalty`): isoparametric P2, such as
``lagrange_basis(domain_mesh(disk, n, curved=True))``, and P3 and P4 on the
same quadratic cells, such as ``C0IP(curved=True)`` uses. There a function is
``u(x) = U(xi(x))``, ``U`` the polynomial of the cell's degrees of freedom
on the reference triangle and ``xi`` the inverse of the cell's quadratic map
``F``: the cell is found on the straight triangles of the vertices and
``xi`` by Newton's method from the straight triangle's coordinates, and for
P2 the derivatives follow by the chain rule. They refuse curved tetrahedra
(``MeshTet2``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import skfem
from scipy.spatial import KDTree

from maesolvers.core._params import points
from maesolvers.core.domains import Field, HessianField
from maesolvers.core.solver import Solution

_CANDIDATES = {2: 16, 3: 48}
"""Cells whose centroids are nearest a point, searched first, by dimension."""

_PAIRS_PER_BLOCK = 2**18
"""Point-cell pairs per block of the search over every cell."""

_INSIDE = 1e-10
"""Barycentric coordinates above ``-_INSIDE`` count as inside a cell."""

_NEWTON_STEPS = 30
"""The most Newton steps that invert a quadratic cell's map at a point."""

_NEWTON_TOL = 1e-12
"""Newton's method stops once no step in the reference coordinates is larger."""

_P2_HESSIANS = np.array(
    [
        [[4.0, 4.0], [4.0, 4.0]],
        [[4.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 4.0]],
        [[-8.0, -4.0], [-4.0, 0.0]],
        [[0.0, 4.0], [4.0, 0.0]],
        [[0.0, -4.0], [-4.0, -8.0]],
    ]
)
"""The constant Hessians of :func:`_p2`'s six functions in the reference coordinates."""

_CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
"""The vertices of the reference triangle, in the order of a cell's vertices."""

_EDGE_MIDPOINTS = np.array([[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
"""The midpoints of the reference triangle's edges: a rule exact for quadratics."""

_CURVED_ELEMENTS = (skfem.ElementTriP2, skfem.ElementTriP3, skfem.ElementTriP4)
"""The elements a ``MeshTri2`` takes here, subclasses included: Lagrange
triangles of degree 2 (isoparametric) to 4, on its quadratic cells."""


class _Locator:
    """Finds, for each point, the cell of an affine simplicial mesh it lies in.

    A point inside the mesh gets a cell that contains it (on a shared face,
    any of the cells there). A point outside gets the cell whose smallest
    barycentric coordinate at it is largest, the cell it lies just beyond:
    across a boundary face, the cell of that face. So a finite-element
    function is extended past the mesh by the polynomial of the nearest
    boundary cell.

    The cells of the nearest centroids are searched first; a point found in
    none of them is compared with every cell, in blocks, which takes time
    proportional to the number of cells for each such point. On the meshes of
    :func:`~maesolvers.fem.domain_mesh` only the points outside the mesh,
    such as those of the shared grid between a disk's polygon and its circle,
    take that path.
    """

    def __init__(self, mesh: skfem.Mesh) -> None:
        vertices = np.asarray(mesh.p, dtype=float).T
        cells = np.asarray(mesh.t).T
        self.dim = vertices.shape[1]
        self.origin = vertices[cells[:, 0]]
        # Row j of edges[c] is v_{j+1} - v_0 of cell c, so a point x is
        # x = v_0 + xi @ edges[c] with xi its reference coordinates.
        self.edges = vertices[cells[:, 1:]] - self.origin[:, None, :]
        self.inverse = np.linalg.inv(self.edges)
        self.tree = KDTree(vertices[cells].mean(axis=1))
        self.candidates = min(len(cells), _CANDIDATES.get(self.dim, 64))

    def _score(self, x: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Smallest barycentric coordinate of ``x[i]`` in each of ``cells[i]``.

        ``x`` has shape ``(m, d)`` and ``cells`` shape ``(m, k)``; returns
        shape ``(m, k)``, at least 0 where the cell contains the point.
        """
        relative = x[:, None, :] - self.origin[cells]
        xi = np.einsum("mki,mkij->mkj", relative, self.inverse[cells])
        return np.minimum(1.0 - np.sum(xi, axis=-1), np.min(xi, axis=-1))

    def find(self, x: np.ndarray) -> np.ndarray:
        """Find the cell of each point: shape ``(m,)`` for points of shape ``(m, d)``.

        The points go through in blocks, so memory stays bounded however
        many there are.
        """
        cells = np.empty(len(x), dtype=np.intp)
        size = max(1, _PAIRS_PER_BLOCK // self.candidates)
        for lo in range(0, len(x), size):
            cells[lo : lo + size] = self._find(x[lo : lo + size])
        return cells

    def _find(self, x: np.ndarray) -> np.ndarray:
        """:meth:`find` for one block of points."""
        _, nearest = self.tree.query(x, k=self.candidates)
        nearest = np.asarray(nearest).reshape(len(x), -1)
        score = self._score(x, nearest)
        best = np.argmax(score, axis=1)
        rows = np.arange(len(x))
        cells = nearest[rows, best]
        missing = np.flatnonzero(score[rows, best] < -_INSIDE)
        if missing.size:
            every = np.arange(len(self.origin))
            size = max(1, _PAIRS_PER_BLOCK // len(every))
            for lo in range(0, missing.size, size):
                block = missing[lo : lo + size]
                all_cells = np.broadcast_to(every, (block.size, every.size))
                cells[block] = np.argmax(self._score(x[block], all_cells), axis=1)
        return cells


def _p2(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P2 on the reference triangle at points ``xi`` of shape ``(m, 2)``.

    In scikit-fem's local order (``ElementTriP2``): the vertices ``(0, 0)``,
    ``(1, 0)`` and ``(0, 1)``, then the midpoints of the edges 0-1, 1-2 and
    0-2. Returns the values, shape ``(m, 6)``, and the gradients, shape
    ``(m, 6, 2)``; their Hessians are :data:`_P2_HESSIANS`.
    """
    x, y = xi[:, 0], xi[:, 1]
    rest = 1.0 - x - y
    values = np.stack(
        [
            rest * (2.0 * rest - 1.0),
            x * (2.0 * x - 1.0),
            y * (2.0 * y - 1.0),
            4.0 * x * rest,
            4.0 * x * y,
            4.0 * y * rest,
        ],
        axis=1,
    )
    corner = 4.0 * x + 4.0 * y - 3.0
    zero = np.zeros_like(x)
    gradients = np.stack(
        [
            np.stack([corner, corner], axis=1),
            np.stack([4.0 * x - 1.0, zero], axis=1),
            np.stack([zero, 4.0 * y - 1.0], axis=1),
            np.stack([4.0 - 8.0 * x - 4.0 * y, -4.0 * x], axis=1),
            np.stack([4.0 * y, 4.0 * x], axis=1),
            np.stack([-4.0 * y, 4.0 - 4.0 * x - 8.0 * y], axis=1),
        ],
        axis=1,
    )
    return values, gradients


class _CurvedLocator:
    """Finds the cell and the reference coordinates of points in a ``MeshTri2``.

    Cell ``c`` is the image of the reference triangle under its quadratic map
    ``F_c(xi) = sum_i N_i(xi) P_i``, the P2 functions ``N_i`` of :func:`_p2`
    and the six nodes ``P_i`` of the cell. A cell whose three edge nodes are
    the midpoints of its edges is the straight triangle of its vertices; the
    others are curved.

    A point is first given the cell of :class:`_Locator` on the straight
    triangles of the vertices. If that cell is curved, Newton's method,
    started from the point's coordinates in its straight triangle, inverts
    the cell's map; if the point then lies outside the cell (in the bulge of
    a curved edge into the next cell, or outside the mesh), the cells of the
    nearest centroids are tried as well, and the point takes the one its
    reference coordinates lie deepest in. A point outside the mesh, as in
    the slivers between a curved edge and a disk's circle, gets the cell it
    lies just beyond, whose polynomial in the reference coordinates continues
    the function there.
    """

    def __init__(self, mesh: skfem.Mesh) -> None:
        self.straight = _Locator(mesh)
        self.dim = self.straight.dim
        # nodes[c] holds the six nodes of cell c, in the order of _p2.
        points = np.asarray(mesh.p, dtype=float).T
        self.nodes = points[np.asarray(mesh.dofs.element_dofs).T]
        corners = self.nodes[:, :3]
        chords = 0.5 * (corners[:, [0, 1, 0]] + corners[:, [1, 2, 2]])
        self.curved = np.any(self.nodes[:, 3:] != chords, axis=(1, 2))
        # second[c, a] is the Hessian of the a-th coordinate of F_c, constant.
        self.second = np.einsum("cia,ijk->cajk", self.nodes, _P2_HESSIANS)

    def reference(self, x: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Return the reference coordinates of ``x[i]`` in ``cells[i]``, ``(m, 2)``.

        Exact on a straight cell; on a curved one, Newton's method from the
        straight triangle's coordinates, and NaN where it does not converge.
        """
        straight = self.straight
        relative = x - straight.origin[cells]
        xi = np.einsum("mi,mij->mj", relative, straight.inverse[cells])
        bent = np.flatnonzero(self.curved[cells])
        if bent.size:
            xi[bent] = self._newton(x[bent], cells[bent], xi[bent])
        return xi

    def _newton(self, x: np.ndarray, cells: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """Solve ``F_c(xi) = x`` from ``xi``; NaN where it has not converged."""
        nodes = self.nodes[cells]
        active = np.arange(len(x))
        out = np.full_like(xi, np.nan)
        for _ in range(_NEWTON_STEPS):
            values, gradients = _p2(xi[active])
            r = np.einsum("mi,mia->ma", values, nodes[active]) - x[active]
            j = np.einsum("mia,mib->mab", nodes[active], gradients)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
                step = (
                    np.stack(
                        [
                            j[:, 1, 1] * r[:, 0] - j[:, 0, 1] * r[:, 1],
                            j[:, 0, 0] * r[:, 1] - j[:, 1, 0] * r[:, 0],
                        ],
                        axis=1,
                    )
                    / det[:, None]
                )
                xi[active] -= step
                size = np.max(np.abs(step), axis=1)
            done = size <= _NEWTON_TOL
            out[active[done]] = xi[active[done]]
            active = active[~done & np.isfinite(size)]
            if not active.size:
                break
        return out

    def _score(self, x: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Smallest barycentric coordinate of ``x[i]`` in each of ``cells[i]``.

        ``x`` has shape ``(m, 2)`` and ``cells`` shape ``(m, k)``; returns
        shape ``(m, k)``, ``-inf`` where Newton's method did not converge.
        """
        k = cells.shape[1]
        xi = self.reference(np.repeat(x, k, axis=0), cells.ravel())
        score = np.minimum(1.0 - np.sum(xi, axis=-1), np.min(xi, axis=-1))
        return np.where(np.isnan(score), -np.inf, score).reshape(cells.shape)

    def find(self, x: np.ndarray) -> np.ndarray:
        """Find the cell of each point: shape ``(m,)`` for points of shape ``(m, 2)``.

        Raises
        ------
        RuntimeError
            If Newton's method converges in none of the cells tried for a
            point.
        """
        cells = self.straight.find(x)
        score = self._score(x, cells[:, None])[:, 0]
        missing = np.flatnonzero(score < -_INSIDE)
        if missing.size:
            straight = self.straight
            _, nearest = straight.tree.query(x[missing], k=straight.candidates)
            tried = np.concatenate(
                [cells[missing, None], np.asarray(nearest).reshape(missing.size, -1)],
                axis=1,
            )
            scores = self._score(x[missing], tried)
            best = np.argmax(scores, axis=1)
            rows = np.arange(missing.size)
            if not np.all(np.isfinite(scores[rows, best])):
                raise RuntimeError(
                    "Newton's method did not invert the map of any cell near a point"
                )
            cells[missing] = tried[rows, best]
        return cells

    def derivatives(
        self,
        basis: skfem.CellBasis,
        dofs: np.ndarray,
        xi: np.ndarray,
        cells: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Value, gradient and Hessian at ``xi[i]`` in cell ``cells[i]``.

        ``u = U(xi(x))``: the gradient is ``J^{-T} grad U``, ``J`` the
        Jacobian of ``F_c``, and the Hessian
        ``J^{-T} (D^2 U - sum_a (du/dx_a) D^2 F_a) J^{-1}``, whose second
        term is the curvature of the map. Returns shapes ``(m,)``,
        ``(m, 2)`` and ``(m, 2, 2)``.
        """
        values, gradients = _p2(xi)
        weights = dofs[np.asarray(basis.element_dofs)[:, cells].T]
        jacobian = np.einsum("mia,mib->mab", self.nodes[cells], gradients)
        inverse = np.linalg.inv(jacobian)  # inverse[m, b, a] = d xi_b / d x_a
        value = np.einsum("mi,mi->m", weights, values)
        reference = np.einsum("mi,mib->mb", weights, gradients)
        gradient = np.einsum("mb,mba->ma", reference, inverse)
        curvature = np.einsum("mi,ijk->mjk", weights, _P2_HESSIANS) - np.einsum(
            "ma,majk->mjk", gradient, self.second[cells]
        )
        hessian = np.einsum("mja,mjk,mkb->mab", inverse, curvature, inverse)
        return value, gradient, hessian

    def values(
        self,
        basis: skfem.CellBasis,
        dofs: np.ndarray,
        xi: np.ndarray,
        cells: np.ndarray,
    ) -> np.ndarray:
        """Value at ``xi[i]`` in cell ``cells[i]``, through the element's own basis.

        ``u = U(xi(x))``, ``U`` the sum of the cell's degrees of freedom times
        the element's reference basis functions (scikit-fem's ``lbasis``), so
        any Lagrange element of the basis, P3 and P4 among them. Returns
        shape ``(m,)``.
        """
        weights = dofs[np.asarray(basis.element_dofs)[:, cells]]  # (Nbfun, m)
        element: Any = basis.elem  # an ElementH1, which has lbasis
        reference = np.ascontiguousarray(xi.T)
        value = np.zeros(len(cells))
        for i in range(weights.shape[0]):
            phi, _ = element.lbasis(reference, i)
            value += weights[i] * np.asarray(phi)
        return value

    def areas(self) -> np.ndarray:
        """Return each cell's area, the integral of ``|det J|`` on the reference cell.

        ``det J`` is a quadratic in the reference coordinates, which the rule
        of the edges' midpoints integrates exactly.
        """
        _, gradients = _p2(_EDGE_MIDPOINTS)
        jacobian = np.einsum("cia,qib->cqab", self.nodes, gradients)
        return np.abs(np.linalg.det(jacobian)).sum(axis=1) / 6.0


def _check(basis: skfem.CellBasis, dofs: np.ndarray) -> np.ndarray:
    """Return ``dofs`` as a read-only float copy; raise if the pair is not supported.

    The mesh must be affine, or a ``MeshTri2`` with ``ElementTriP2``,
    ``ElementTriP3`` or ``ElementTriP4`` (or a subclass):
    scikit-fem's curved ``MeshTri2`` and ``MeshTet2`` are subclasses of
    ``MeshTri1`` and ``MeshTet1`` whose points include the edge nodes and
    whose cells are not mapped affinely.
    """
    mesh = basis.mesh
    if not isinstance(mesh, (skfem.MeshTri1, skfem.MeshTet1)):
        raise TypeError(
            "a finite-element result needs a mesh of triangles or tetrahedra, "
            f"got {type(mesh).__name__}"
        )
    if not mesh.affine and not (
        isinstance(mesh, skfem.MeshTri2) and isinstance(basis.elem, _CURVED_ELEMENTS)
    ):
        raise TypeError(
            "a finite-element result needs a mesh of affine (straight-edged) "
            "cells, or Lagrange triangles of degree 2 to 4 (ElementTriP2, P3 or "
            f"P4) on a MeshTri2, got {type(basis.elem).__name__} on "
            f"{type(mesh).__name__}"
        )
    elem = basis.elem
    if not (
        isinstance(elem, skfem.ElementH1)
        and elem.nodal_dofs >= 1
        and elem.dofnames[0] == "u"
    ):
        raise TypeError(
            "a finite-element result needs Lagrange elements, whose first "
            f"degree of freedom at a vertex is the value, got {type(elem).__name__}"
        )
    out = np.array(dofs, dtype=float)
    if out.shape != (basis.N,):
        raise ValueError(
            f"dofs must have shape ({basis.N},), the basis's size, got {out.shape}"
        )
    out.setflags(write=False)
    return out


def _evaluate(
    basis: skfem.CellBasis, dofs: np.ndarray, x: np.ndarray, cells: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Value and gradient at ``x[i]`` of the polynomial of the function on ``cells[i]``.

    The polynomial is evaluated wherever ``x[i]`` is, inside the cell or not,
    as scikit-fem's ``probes`` does inside. Returns shapes ``(m,)`` and
    ``(m, d)``.
    """
    reference = basis.mapping.invF(x.T[:, :, None], tind=cells)
    value = np.zeros(len(x))
    gradient = np.zeros((len(x), x.shape[1]))
    for i in range(basis.Nbfun):
        phi = basis.elem.gbasis(basis.mapping, reference, i, tind=cells)[0]
        weight = dofs[basis.element_dofs[i, cells]]
        value += weight * np.asarray(phi)[:, 0]
        gradient += weight[:, None] * np.asarray(phi.grad)[:, :, 0].T
    return value, gradient


def _field(
    locator: _Locator | _CurvedLocator,
    evaluate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    shape: tuple[int, ...],
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap ``evaluate(points, cells)`` as a field on points of shape ``(..., d)``.

    ``evaluate`` takes points of shape ``(m, d)`` and their cells and returns
    shape ``(m, *shape)``; the field returns ``(..., *shape)``.
    """

    def field(p: np.ndarray) -> np.ndarray:
        p = points(p, locator.dim)
        flat = p.reshape(-1, locator.dim)
        if len(flat) == 0:
            return np.zeros(p.shape[:-1] + shape)
        return evaluate(flat, locator.find(flat)).reshape(p.shape[:-1] + shape)

    return field


def interpolant(basis: skfem.CellBasis, dofs: np.ndarray) -> Field:
    """Return the finite-element function as a field, its value at any points.

    Inside the mesh it is the function itself. Past the mesh, as in the
    slivers between a disk's inscribed polygon and its circle, it is the
    polynomial of the nearest boundary cell continued, which keeps the
    order of the element there; a field of degree up to the element's is
    reproduced exactly everywhere. On a ``MeshTri2`` the function is the
    polynomial of each cell's degrees of freedom in its reference
    coordinates (a quadratic for isoparametric P2), and continued past a
    curved boundary edge in those coordinates; P2 and P3 reproduce exactly
    the affine fields only, since a quadratic field of ``x`` is a quartic of
    the reference coordinates on a curved cell, which P4 reproduces.

    Parameters
    ----------
    basis
        Lagrange elements on an affine mesh of triangles or tetrahedra, or
        ``ElementTriP2``, ``ElementTriP3`` or ``ElementTriP4`` on a
        ``MeshTri2``.
    dofs
        Shape ``(basis.N,)``: the degrees of freedom; copied.

    Returns
    -------
    Field
        Maps points of shape ``(..., d)`` to values of shape ``(...)``.

    Raises
    ------
    TypeError
        For a mesh of other cells or one that is not affine other than a
        ``MeshTri2`` (such as the curved ``MeshTet2``), or for another
        element.
    ValueError
        If ``dofs`` does not match the basis.
    """
    dofs = _check(basis, dofs)
    if not basis.mesh.affine:
        curved = _CurvedLocator(basis.mesh)
        if basis.elem.maxdeg != 2:

            def other(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
                xi = curved.reference(x, cells)
                return curved.values(basis, dofs, xi, cells)

            return _field(curved, other, ())

        def value(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
            xi = curved.reference(x, cells)
            return curved.derivatives(basis, dofs, xi, cells)[0]

        return _field(curved, value, ())
    locator = _Locator(basis.mesh)
    return _field(locator, lambda x, cells: _evaluate(basis, dofs, x, cells)[0], ())


def _cell_hessians(
    basis: skfem.CellBasis, dofs: np.ndarray, locator: _Locator
) -> np.ndarray:
    """Compute the Hessian on each cell of a function of degree 2, ``(cells, d, d)``.

    The gradient of a quadratic is affine, ``grad u(x) = grad u(v_0) + H (x - v_0)``,
    so the gradients at the vertices give ``H`` exactly:
    ``edges @ H = [grad u(v_j) - grad u(v_0)]``, rows ``j = 1, ..., d``.
    """
    t = np.asarray(basis.mesh.t)
    cells, corners = t.shape[1], t.shape[0]
    vertices = np.asarray(basis.mesh.p, dtype=float).T[t.T].reshape(-1, locator.dim)
    owner = np.repeat(np.arange(cells), corners)
    _, gradient = _evaluate(basis, dofs, vertices, owner)
    gradient = gradient.reshape(cells, corners, locator.dim)
    hess = locator.inverse @ (gradient[:, 1:] - gradient[:, :1])
    return 0.5 * (hess + np.swapaxes(hess, -1, -2))


def _vertex_hessians(
    mesh: skfem.Mesh, locator: _Locator, cell: np.ndarray
) -> np.ndarray:
    """Average the cell Hessians around each vertex, weighted by the cells' volumes."""
    t = np.asarray(mesh.t)
    volume = np.abs(np.linalg.det(locator.edges))
    total = np.zeros((mesh.p.shape[1], locator.dim, locator.dim))
    weight = np.zeros(mesh.p.shape[1])
    for corner in t:
        np.add.at(total, corner, volume[:, None, None] * cell)
        np.add.at(weight, corner, volume)
    return total / weight[:, None, None]


def _curved_vertex_hessians(
    basis: skfem.CellBasis, dofs: np.ndarray, curved: _CurvedLocator
) -> np.ndarray:
    """Average at each vertex the Hessians there of the cells around it, by area.

    On a curved cell the Hessian is not constant: each cell gives its own at
    each of its corners, through the isoparametric map
    (:meth:`_CurvedLocator.derivatives`), weighted by the cell's area
    (:meth:`_CurvedLocator.areas`). On a straight cell it is the cell's
    constant Hessian, as on an affine mesh.
    """
    t = np.asarray(basis.mesh.t)
    cells = np.arange(t.shape[1])
    area = curved.areas()
    total = np.zeros((int(basis.mesh.nvertices), 2, 2))
    weight = np.zeros(int(basis.mesh.nvertices))
    for corner, vertex in enumerate(t):
        xi = np.broadcast_to(_CORNERS[corner], (len(cells), 2))
        hessian = curved.derivatives(basis, dofs, xi, cells)[2]
        np.add.at(total, vertex, area[:, None, None] * hessian)
        np.add.at(weight, vertex, area)
    return total / weight[:, None, None]


def _curved_solution(
    basis: skfem.CellBasis,
    dofs: np.ndarray,
    unknowns: int,
    info: Mapping[str, Any] | None,
) -> Solution:
    """:func:`solution` for Lagrange triangles of degree 2 to 4 on a ``MeshTri2``."""
    mesh = basis.mesh
    curved = _CurvedLocator(mesh)
    vertices = int(mesh.nvertices)
    interior = np.ones(vertices, dtype=bool)
    interior[mesh.boundary_nodes()] = False
    if basis.elem.maxdeg != 2:

        def value(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
            return curved.values(basis, dofs, curved.reference(x, cells), cells)

        return Solution(
            u=_field(curved, value, ()),
            nodes=np.asarray(mesh.p, dtype=float)[:, :vertices].T,
            values=dofs[np.asarray(basis.nodal_dofs)[0]],
            interior=interior,
            unknowns=unknowns,
            info=dict(info or {}),
        )

    def at(x: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, ...]:
        return curved.derivatives(basis, dofs, curved.reference(x, cells), cells)

    return Solution(
        u=_field(curved, lambda x, cells: at(x, cells)[0], ()),
        hessian=_field(curved, lambda x, cells: at(x, cells)[2], (2, 2)),
        nodes=np.asarray(mesh.p, dtype=float)[:, :vertices].T,
        values=dofs[np.asarray(basis.nodal_dofs)[0]],
        node_hessian=_curved_vertex_hessians(basis, dofs, curved),
        interior=interior,
        unknowns=unknowns,
        info=dict(info or {}),
    )


def solution(
    basis: skfem.CellBasis,
    dofs: np.ndarray,
    *,
    unknowns: int | None = None,
    info: Mapping[str, Any] | None = None,
) -> Solution:
    """Return the finite-element function as the Solution of a solver's ``finalize``.

    The fields, which :class:`~maesolvers.core.result.Result` takes over:

    - ``nodes``: the mesh vertices, shape ``(M, d)``, in the mesh's order
      (on a ``MeshTri2``, the first ``M`` of its points, without the edge
      nodes);
    - ``values``: the function there, its vertex degrees of freedom;
    - ``interior``: the vertices off the mesh's boundary, from the mesh
      itself (vertices on a curved boundary are on the boundary, whatever
      the domain's floating-point test says);
    - ``u``: :func:`interpolant`, for the shared grid;
    - ``node_hessian`` and ``hessian``, for elements of degree 2: the
      Hessian of the function, constant on each cell (exact for a quadratic
      field), averaged at each vertex over the cells around it, weighted by
      their volumes; the callable is the Hessian of the cell a point lies
      in. On a ``MeshTri2`` the Hessian of a curved cell varies over it, by
      the chain rule through the isoparametric map: each cell contributes
      its Hessian at the vertex, weighted by its area, and the callable is
      the Hessian at the point. None for degree 1, whose second derivatives
      vanish inside every cell, and for higher degrees.

    Parameters
    ----------
    basis
        Lagrange elements on an affine mesh of triangles or tetrahedra, or
        ``ElementTriP2``, ``ElementTriP3`` or ``ElementTriP4`` on a
        ``MeshTri2``.
    dofs
        Shape ``(basis.N,)``: the degrees of freedom; copied.
    unknowns
        The number of unknowns of the method; by default the degrees of
        freedom off the boundary, those of a Dirichlet problem.
    info
        Method-specific entries for ``Result.info``.

    Returns
    -------
    Solution

    Raises
    ------
    TypeError
        For a mesh of other cells or one that is not affine other than a
        ``MeshTri2`` (such as the curved ``MeshTet2``), or for another
        element.
    ValueError
        If ``dofs`` does not match the basis.
    """
    dofs = _check(basis, dofs)
    if unknowns is None:
        unknowns = int(basis.N) - int(basis.get_dofs().flatten().size)
    mesh = basis.mesh
    if not mesh.affine:
        return _curved_solution(basis, dofs, unknowns, info)
    locator = _Locator(mesh)
    interior = np.ones(mesh.p.shape[1], dtype=bool)
    interior[mesh.boundary_nodes()] = False
    hessian: HessianField | None = None
    node_hessian = None
    if basis.elem.maxdeg == 2:
        cell = _cell_hessians(basis, dofs, locator)
        node_hessian = _vertex_hessians(mesh, locator, cell)
        hessian = _field(locator, lambda x, cells: cell[cells], (locator.dim,) * 2)
    return Solution(
        u=_field(locator, lambda x, cells: _evaluate(basis, dofs, x, cells)[0], ()),
        hessian=hessian,
        nodes=np.asarray(mesh.p, dtype=float).T,
        values=dofs[np.asarray(basis.nodal_dofs)[0]],
        node_hessian=node_hessian,
        interior=interior,
        unknowns=unknowns,
        info=dict(info or {}),
    )
