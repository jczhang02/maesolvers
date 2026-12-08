"""Meshes of the catalogue domains, and the Lagrange spaces on them.

A mesh takes ``n``, the cells per side of the domain's bounding box, as the
finite-difference grids do (ADR 0001): on a box its vertices are the nodes
of :class:`~maesolvers.classical.BoxGrid` with ``n`` cells per side, so a
table that labels a grid by its ``N`` labels the mesh by the same ``N``; on a
disk the rings of vertices are ``2 R / n`` apart for even ``n``, the spacing
of that grid on the bounding box. A disk's mesh has straight-edged cells, or,
with ``curved=True``, boundary cells whose outer edge is a parabola through
the circle (isoparametric P2, scikit-fem's ``MeshTri2``).
"""

from __future__ import annotations

import numpy as np
import skfem
from scipy.spatial import Delaunay

from maesolvers.core._params import integer
from maesolvers.core.domains import Box, Disk, Domain

_ELEMENTS = {
    (skfem.MeshTri1, 1): skfem.ElementTriP1,
    (skfem.MeshTri1, 2): skfem.ElementTriP2,
    (skfem.MeshTet1, 1): skfem.ElementTetP1,
    (skfem.MeshTet1, 2): skfem.ElementTetP2,
}
"""The Lagrange element of each mesh type and degree."""


def box_mesh(box: Box, n: int) -> skfem.Mesh:
    """Mesh a 2D or 3D box with ``n`` cells per side.

    The uniform grid of ``n`` cells per side, ``h = (hi - lo) / n`` along
    each axis (``h = 1/n`` on the unit box, ADR 0001), with each cell split
    along its diagonal from the lowest to the highest corner: into two
    triangles in 2D, into the six tetrahedra around that diagonal in 3D
    (Kuhn's subdivision, scikit-fem's ``init_tensor``). The vertices are the
    ``(n + 1)^d`` nodes of ``BoxGrid(box, n)``, in its order in 2D and in
    another order in 3D; the mesh covers the box exactly.

    Parameters
    ----------
    box
        A 2D or 3D box.
    n
        Cells per side, at least 1.

    Returns
    -------
    skfem.Mesh
        A ``MeshTri`` with ``2 n^2`` triangles, or a ``MeshTet`` with
        ``6 n^3`` tetrahedra.

    Raises
    ------
    ValueError
        For a box of another dimension, or ``n`` below 1.
    """
    n = integer("n", n, 1)
    axes = [np.linspace(a, b, n + 1) for a, b in zip(box.lo, box.hi, strict=True)]
    if box.dim == 2:
        return skfem.MeshTri.init_tensor(*axes)
    if box.dim == 3:
        return skfem.MeshTet.init_tensor(*axes)
    raise ValueError(f"box_mesh needs a 2D or 3D box, got a {box.dim}D one")


def disk_mesh(disk: Disk, n: int, *, curved: bool = False) -> skfem.MeshTri:
    """Mesh a disk with rings of vertices ``2 R / n`` apart.

    The centre and ``m = ceil(n / 2)`` concentric rings of radii ``k R / m``,
    ``k = 1, ..., m``, ring ``k`` with ``6 k`` vertices uniform in angle (the
    first at angle 0), joined by their Delaunay triangulation: about
    ``6 m^2`` near-equilateral triangles with sides close to ``h = R / m``,
    which is ``2 R / n`` for even ``n``, the spacing of the grid with ``n``
    cells per side of the disk's bounding box (ADR 0001).

    The outer ring lies on the circle, so the straight-edged mesh covers the
    inscribed polygon of ``6 m`` sides, and the slivers between its edges and
    the circle, at most ``R (1 - cos(pi / (6 m)))`` (about ``0.14 R / m^2``)
    wide, lie outside it; :func:`~maesolvers.fem.interpolant` extends a
    finite-element function there.

    With ``curved=True`` the same vertices and cells make a quadratic mesh
    (scikit-fem's ``MeshTri2``), for isoparametric P2 elements: each cell is
    the image of the reference triangle under the quadratic map through its
    three vertices and the three nodes of its edges. An inner edge's node is
    its midpoint, so every cell off the circle stays a straight-edged
    triangle; a boundary edge's node is moved out along the radius onto the
    circle, at the middle of the edge's arc, so the cell's outer edge is the
    parabola through three points of the circle. That parabola lies inside
    the circle between its nodes, within about ``R (pi / (6 m))^4 / 32`` of
    it, so thinner slivers remain outside the mesh.

    Parameters
    ----------
    disk
        The disk.
    n
        Cells per side of the bounding box, at least 1; odd ``n`` gives the
        mesh of ``n + 1``.
    curved
        Whether the boundary cells follow the circle (a ``MeshTri2``) or are
        straight-edged (a ``MeshTri``).

    Returns
    -------
    skfem.MeshTri
        With ``1 + 3 m (m + 1)`` vertices, the ``6 m`` of the outer ring on
        the circle. A ``MeshTri2`` for ``curved=True``, whose points
        (``mesh.p``) are those vertices, in the same order, followed by the
        node of each edge, in the order of ``mesh.facets``.

    Raises
    ------
    ValueError
        For ``n`` below 1.
    """
    rings = -(-integer("n", n, 1) // 2)
    radius = np.repeat(np.arange(1, rings + 1), 6 * np.arange(1, rings + 1))
    count = 6 * radius
    position = np.arange(len(radius)) - (3 * radius * (radius - 1))
    angle = 2.0 * np.pi * position / count
    ring = (disk.radius / rings) * radius[:, None]
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    vertices = np.asarray(disk.center) + np.concatenate(
        [np.zeros((1, 2)), ring * circle]
    )
    cells = Delaunay(vertices).simplices
    mesh = skfem.MeshTri(
        np.ascontiguousarray(vertices.T), np.ascontiguousarray(cells.T, dtype=np.int32)
    )
    if not curved:
        return mesh
    return _curved(mesh, disk)


def _curved(mesh: skfem.MeshTri, disk: Disk) -> skfem.MeshTri2:
    """Return the quadratic mesh of a disk's mesh, boundary edge nodes on the circle.

    scikit-fem numbers the degrees of freedom of P2 on a mesh of triangles
    vertices first, then one per facet in the order of ``mesh.facets``, and
    ``MeshTri2`` takes its points in that order.
    """
    p = np.asarray(mesh.p, dtype=float)
    a, b = np.asarray(mesh.facets)
    nodes = 0.5 * (p[:, a] + p[:, b])
    outer = np.asarray(mesh.boundary_facets())
    centre = np.asarray(disk.center, dtype=float)[:, None]
    out = nodes[:, outer] - centre
    nodes[:, outer] = centre + disk.radius * out / np.linalg.norm(out, axis=0)
    return skfem.MeshTri2(
        np.ascontiguousarray(np.concatenate([p, nodes], axis=1)),
        np.ascontiguousarray(mesh.t),
    )


def domain_mesh(domain: Domain, n: int, *, curved: bool = False) -> skfem.Mesh:
    """Mesh a domain with ``n`` cells per side of its bounding box.

    Parameters
    ----------
    domain
        A 2D or 3D :class:`~maesolvers.core.domains.Box`
        (:func:`box_mesh`) or a :class:`~maesolvers.core.domains.Disk`
        (:func:`disk_mesh`).
    n
        Cells per side of the bounding box, at least 1.
    curved
        Whether the boundary cells of a disk follow the circle, for
        isoparametric P2 elements (:func:`disk_mesh`). A box's faces are
        flat, so its mesh is the same either way.

    Returns
    -------
    skfem.Mesh
        Triangles in 2D, tetrahedra in 3D; for a disk with ``curved=True``,
        a ``MeshTri2``.

    Raises
    ------
    TypeError
        For another domain.
    ValueError
        For a box that is not 2D or 3D, or ``n`` below 1.
    """
    if isinstance(domain, Box):
        return box_mesh(domain, n)
    if isinstance(domain, Disk):
        return disk_mesh(domain, n, curved=curved)
    raise TypeError(f"domain_mesh meshes a Box or a Disk, got {type(domain).__name__}")


def lagrange_basis(mesh: skfem.Mesh, degree: int = 2) -> skfem.CellBasis:
    """Return the continuous Lagrange elements of a degree on a mesh.

    Parameters
    ----------
    mesh
        A mesh of straight-edged triangles (``MeshTri``) or tetrahedra
        (``MeshTet``), such as :func:`domain_mesh` returns, or a mesh of
        quadratic triangles (``MeshTri2``), such as
        ``domain_mesh(disk, n, curved=True)`` returns. Curved tetrahedra
        (``MeshTet2``) are refused.
    degree
        1 (P1) or 2 (P2); 2 on a ``MeshTri2``, whose cells are the images of
        the reference triangle under quadratic maps, so that P2 there is
        isoparametric.

    Returns
    -------
    skfem.CellBasis
        With scikit-fem's default quadrature, exact for polynomials of
        degree ``2 * degree`` on a straight-edged cell. On a ``MeshTri2``
        the basis maps each cell by scikit-fem's isoparametric mapping.

    Raises
    ------
    TypeError
        For a mesh of other cells, or one that is not affine other than a
        ``MeshTri2``, such as the curved ``MeshTet2``.
    ValueError
        For another degree, or degree 1 on a ``MeshTri2``.
    """
    degree = integer("degree", degree, 1)
    kind = next(
        (k for k in (skfem.MeshTri1, skfem.MeshTet1) if isinstance(mesh, k)), None
    )
    if kind is None:
        raise TypeError(
            "lagrange_basis needs a mesh of triangles or tetrahedra, got "
            f"{type(mesh).__name__}"
        )
    if not mesh.affine:
        if not isinstance(mesh, skfem.MeshTri2):
            raise TypeError(
                "lagrange_basis needs a mesh of affine (straight-edged) cells or "
                f"a MeshTri2 of quadratic triangles, got {type(mesh).__name__}"
            )
        if degree != 2:
            raise ValueError(
                f"a MeshTri2 takes degree 2, the isoparametric element, got {degree}"
            )
    element = _ELEMENTS.get((kind, degree))
    if element is None:
        raise ValueError(f"degree must be 1 or 2, got {degree}")
    return skfem.Basis(mesh, element())
