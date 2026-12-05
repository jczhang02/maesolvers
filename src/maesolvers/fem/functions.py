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
:func:`~maesolvers.fem.lagrange_basis`. They refuse a mesh that is not
affine, such as scikit-fem's curved ``MeshTri2`` and ``MeshTet2``: the cell
search, the result's nodes and the cell Hessians all assume straight-edged
cells whose vertices are the mesh's points.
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


def _check(basis: skfem.CellBasis, dofs: np.ndarray) -> np.ndarray:
    """Return ``dofs`` as a read-only float copy; raise if the pair is not supported.

    The mesh must be affine: scikit-fem's curved ``MeshTri2`` and ``MeshTet2``
    are subclasses of ``MeshTri1`` and ``MeshTet1`` whose points include the
    edge nodes and whose cells are not mapped affinely.
    """
    if not isinstance(basis.mesh, (skfem.MeshTri1, skfem.MeshTet1)):
        raise TypeError(
            "a finite-element result needs a mesh of triangles or tetrahedra, "
            f"got {type(basis.mesh).__name__}"
        )
    if not basis.mesh.affine:
        raise TypeError(
            "a finite-element result needs a mesh of affine (straight-edged) "
            f"cells, got {type(basis.mesh).__name__}"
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
    locator: _Locator,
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
    reproduced exactly everywhere.

    Parameters
    ----------
    basis
        Lagrange elements on an affine mesh of triangles or tetrahedra.
    dofs
        Shape ``(basis.N,)``: the degrees of freedom; copied.

    Returns
    -------
    Field
        Maps points of shape ``(..., d)`` to values of shape ``(...)``.

    Raises
    ------
    TypeError
        For a mesh of other cells or one that is not affine (such as the
        curved ``MeshTri2``), or for another element.
    ValueError
        If ``dofs`` does not match the basis.
    """
    dofs = _check(basis, dofs)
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


def solution(
    basis: skfem.CellBasis,
    dofs: np.ndarray,
    *,
    unknowns: int | None = None,
    info: Mapping[str, Any] | None = None,
) -> Solution:
    """Return the finite-element function as the Solution of a solver's ``finalize``.

    The fields, which :class:`~maesolvers.core.result.Result` takes over:

    - ``nodes``: the mesh vertices, shape ``(M, d)``, in the mesh's order;
    - ``values``: the function there, its vertex degrees of freedom;
    - ``interior``: the vertices off the mesh's boundary, from the mesh
      itself (vertices on a curved boundary are on the boundary, whatever
      the domain's floating-point test says);
    - ``u``: :func:`interpolant`, for the shared grid;
    - ``node_hessian`` and ``hessian``, for elements of degree 2: the
      Hessian of the function, constant on each cell (exact for a quadratic
      field), averaged at each vertex over the cells around it, weighted by
      their volumes; the callable is the Hessian of the cell a point lies
      in. None for degree 1, whose second derivatives vanish inside every
      cell, and for higher degrees.

    Parameters
    ----------
    basis
        Lagrange elements on an affine mesh of triangles or tetrahedra.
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
        For a mesh of other cells or one that is not affine (such as the
        curved ``MeshTri2``), or for another element.
    ValueError
        If ``dofs`` does not match the basis.
    """
    dofs = _check(basis, dofs)
    mesh = basis.mesh
    locator = _Locator(mesh)
    interior = np.ones(mesh.p.shape[1], dtype=bool)
    interior[mesh.boundary_nodes()] = False
    hessian: HessianField | None = None
    node_hessian = None
    if basis.elem.maxdeg == 2:
        cell = _cell_hessians(basis, dofs, locator)
        node_hessian = _vertex_hessians(mesh, locator, cell)
        hessian = _field(locator, lambda x, cells: cell[cells], (locator.dim,) * 2)
    if unknowns is None:
        unknowns = int(basis.N) - int(basis.get_dofs().flatten().size)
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
