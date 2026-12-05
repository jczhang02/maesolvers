"""The geometric discretisation of Oliker and Prussner (1988).

V. I. Oliker and L. D. Prussner, "On the numerical solution of the equation
z_xx z_yy - z_xy^2 = f and its discretizations, I", Numer. Math. 54 (1988),
271-293. A nodal function ``z``, with the Dirichlet data at the boundary
nodes, stands for its lower convex envelope ``Gamma(z)``: the lower part of
the convex hull of the points ``(x_i, z_i)``, a convex function, piecewise
linear on the triangles of a mesh that the values choose. The Monge-Ampere
measure of ``Gamma(z)`` at an interior node is the area of its
subdifferential there, the convex polygon whose corners are the gradients of
the faces around the node (eq. (2.2)), and the discrete problem (2.1) asks
for the convex nodal function whose measure at every interior node is a
given mass ``mu_i``, the integral of ``f`` over a cell around the node.

The kernels are module-level pure functions: :func:`lower_hull`, the
faces of ``Gamma(z)``; :func:`convex_envelope`, ``Gamma(z)`` at points;
:func:`subgradient_measure`, the measure at the nodes;
:func:`measure_jacobian`, its derivative (Lemma 4.1); :func:`local_solves`,
which lowers every interior node at once until its measure, with its
neighbours held, is its mass, and :func:`sweep`, those values lowered onto
their envelope: one run of the paper's first algorithm (Theorem 3.4,
Appendix A). The node sets are :func:`lattice_nodes` and
:func:`ring_nodes`. :class:`OlikerPrussner` composes them into a
:class:`~maesolvers.classical.schemes.Scheme`; the iterations
:class:`~maesolvers.classical.iterations.Newton`,
:class:`~maesolvers.classical.iterations.NodalSweep` (the first algorithm)
and :class:`~maesolvers.classical.iterations.SweepNewton` (Newton with the
runs as a fallback, after the second) solve it.
Everything here needs numpy and scipy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, KDTree

from maesolvers.classical.grid import BoxGrid
from maesolvers.classical.schemes import Scheme
from maesolvers.core._params import floats, integer, nonnegative, points
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.domains import Box, ConvexPolygon, Disk, Field
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, UnsupportedProblemError

_LOWER = 1e-12
"""A hull facet whose unit normal has a vertical component below ``-_LOWER`` is a
lower face; the vertical walls over the boundary have it at the rounding level."""

_SLIVER = 1e-10
"""A face whose corners span a parallelogram of area at most ``_SLIVER`` times the
product of its two sides at a corner is a sliver: Qhull's triangulation of a flat
polygon with collinear corners can leave triangles of zero area."""

_FLAT = 1e-9
"""Two faces are coplanar, and the edge between them not a true edge, when their
gradients differ by at most ``_FLAT`` times ``1 + max |gradient|``."""

_INSIDE = 1e-12
"""A point lies in a triangle when its barycentric coordinates there are above
``-_INSIDE``."""

_WALK = 10_000
"""Most steps of the walk that locates a point among the faces."""

_BLOCK = 2**22
"""Entries of a block of the brute-force searches."""

_LOCAL = 2**19
"""Neighbour slots in a block of the local solves of a sweep."""

Adjacency = Literal["edges", "triangulation"]
Layout = Literal["lattice", "rings"]


class LowerHull(NamedTuple):
    """The faces of the lower convex envelope of a nodal function.

    Attributes
    ----------
    triangles : numpy.ndarray
        Shape ``(F, 3)``: the node indices of each face, counterclockwise in
        the plane. Coplanar faces are split into triangles; a node that lies
        on a face without being one of its corners is in no triangle.
    gradients : numpy.ndarray
        Shape ``(F, 2)``: the gradient of the affine function on each face,
        from its three corners.
    neighbors : numpy.ndarray
        Shape ``(F, 3)``: the face across the edge opposite each corner, -1
        where that edge lies on the boundary of the domain.
    """

    triangles: np.ndarray
    gradients: np.ndarray
    neighbors: np.ndarray


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the scalar cross product of 2D vectors, over the last axis."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _check_nodal(
    nodes: ArrayLike, values: ArrayLike, boundary: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the nodes ``(M, 2)``, values ``(M,)`` and boundary mask ``(M,)`` as arrays."""
    x = points(np.asarray(nodes, dtype=float), 2).reshape(-1, 2)
    z = np.asarray(values, dtype=float)
    b = np.asarray(boundary, dtype=bool)
    if z.shape != (len(x),) or b.shape != (len(x),):
        raise ValueError(
            f"values and boundary need shape ({len(x)},), got {z.shape} and {b.shape}"
        )
    if not np.all(np.isfinite(z)):
        raise ValueError("the nodal values must be finite")
    return x, z, b


def lower_hull(nodes: ArrayLike, values: ArrayLike, boundary: ArrayLike) -> LowerHull:
    """Return the faces of the lower convex envelope of the points ``(x_i, z_i)``.

    The convex hull of the points and of a copy of each boundary point
    raised above all the values, the vertical cylinder of the paper's
    Lemma 3.3: its lower part is the graph of the largest convex function
    below the values, over the convex hull of the nodes, and the copies keep
    the hull three-dimensional when all the values are coplanar. Qhull
    triangulates it; the triangles come out counterclockwise.

    Parameters
    ----------
    nodes
        Shape ``(M, 2)``.
    values
        Shape ``(M,)``, finite.
    boundary
        Shape ``(M,)``, boolean: the nodes on the boundary of the convex hull
        of the nodes, among them all its corners.

    Returns
    -------
    LowerHull
    """
    x, z, b = _check_nodal(nodes, values, boundary)
    lift = 1.0 + float(np.ptp(z))
    walls = np.flatnonzero(b)
    lifted = np.concatenate(
        [np.column_stack([x, z]), np.column_stack([x[walls], z[walls] + lift])]
    )
    hull = ConvexHull(lifted)
    lower = hull.equations[:, 2] < -_LOWER
    faces = np.flatnonzero(lower)
    renumber = np.full(len(hull.equations), -1)
    renumber[faces] = np.arange(len(faces))
    triangles = np.array(hull.simplices[faces])
    neighbors = renumber[hull.neighbors[faces]]
    if triangles.size and int(np.max(triangles)) >= len(x):
        raise RuntimeError("a raised boundary copy reached the lower hull")
    corner = x[triangles]
    e1, e2 = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    turn = _cross(e1, e2)
    sliver = np.abs(turn) <= _SLIVER * np.linalg.norm(e1, axis=1) * np.linalg.norm(
        e2, axis=1
    )
    flip = (turn < 0.0) & ~sliver
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    neighbors[flip] = neighbors[flip][:, [0, 2, 1]]
    gradients = np.zeros((len(triangles), 2))
    gradients[~sliver] = _gradients(x, z, triangles[~sliver])
    if np.any(sliver):
        # a sliver lies in a flat polygon: its plane is the polygon's, and its
        # corners take the order that its neighbours' shared edges give
        plane = hull.equations[faces[sliver]]
        gradients[sliver] = -plane[:, :2] / plane[:, 2:3]
        _orient_slivers(triangles, neighbors, np.flatnonzero(sliver))
    return LowerHull(triangles, gradients, neighbors)


def _orient_slivers(
    triangles: np.ndarray, neighbors: np.ndarray, slivers: np.ndarray
) -> None:
    """Order the corners of each sliver against a neighbour's, in place.

    Two faces of a consistently oriented triangulation run their shared edge
    in opposite directions; a sliver has no orientation of its own, so it
    takes the one its first oriented neighbour gives, and slivers next to
    slivers wait for them.
    """
    pending = [int(f) for f in slivers]
    waiting = set(pending)
    while pending:
        left = []
        for f in pending:
            for k in range(3):
                g = int(neighbors[f, k])
                if g < 0 or g in waiting:
                    continue
                u, v = triangles[f, (k + 1) % 3], triangles[f, (k + 2) % 3]
                row = triangles[g].tolist()
                if row[(row.index(int(u)) + 1) % 3] == v:
                    triangles[f] = triangles[f, [0, 2, 1]]
                    neighbors[f] = neighbors[f, [0, 2, 1]]
                waiting.discard(f)
                break
            else:
                left.append(f)
        if len(left) == len(pending):
            return
        pending = left


def _gradients(x: np.ndarray, z: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return the gradient of the affine interpolant of ``z`` on each triangle."""
    p = x[triangles]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = (
        z[triangles[:, 1]] - z[triangles[:, 0]],
        z[triangles[:, 2]] - z[triangles[:, 0]],
    )
    det = _cross(e1, e2)
    gx = (d1 * e2[:, 1] - d2 * e1[:, 1]) / det
    gy = (d2 * e1[:, 0] - d1 * e2[:, 0]) / det
    return np.column_stack([gx, gy])


def _barycentric(x: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of points ``x`` ``(..., 2)`` in triangles ``(..., 3, 2)``."""
    a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]
    det = _cross(b - a, c - a)
    l1 = _cross(x - a, c - a) / det
    l2 = _cross(b - a, x - a) / det
    return np.stack([1.0 - l1 - l2, l1, l2], axis=-1)


def _locate(x: np.ndarray, nodes: np.ndarray, hull: LowerHull) -> np.ndarray:
    """Return the face each point lies in, -1 for a point outside every face.

    A walk from the face whose centroid is nearest: while a point is not in
    its face, it crosses the edge opposite the face's most negative
    barycentric coordinate. A point beyond an edge on the boundary of the
    hull is outside, since the faces cover a convex polygon. Points still
    walking after ``_WALK`` steps are searched among every face, in blocks.
    """
    t, nb = hull.triangles, hull.neighbors
    found = np.full(len(x), -1)
    if len(x) == 0 or len(t) == 0:
        return found
    corners = nodes[t]
    _, seed = KDTree(corners.mean(axis=1)).query(x)
    face = np.asarray(seed).reshape(len(x))
    walking = np.arange(len(x))
    for _ in range(_WALK):
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = _barycentric(x[walking], corners[face[walking]])
        lam[~np.isfinite(lam)] = -np.inf  # a sliver holds no point
        worst = np.argmin(lam, axis=1)
        inside = lam[np.arange(walking.size), worst] >= -_INSIDE
        found[walking[inside]] = face[walking[inside]]
        across = nb[face[walking], worst]
        step = ~inside & (across >= 0)
        face[walking[step]] = across[step]
        walking = walking[step]
        if walking.size == 0:
            return found
    size = max(1, _BLOCK // len(t))
    for lo in range(0, walking.size, size):
        block = walking[lo : lo + size]
        with np.errstate(divide="ignore", invalid="ignore"):
            score = _barycentric(x[block, None, :], corners[None]).min(axis=-1)
        score[~np.isfinite(score)] = -np.inf
        best = np.argmax(score, axis=1)
        inside = score[np.arange(block.size), best] >= -_INSIDE
        found[block[inside]] = best[inside]
    return found


def _planes(
    x: np.ndarray, nodes: np.ndarray, values: np.ndarray, hull: LowerHull
) -> np.ndarray:
    """``Gamma`` at points ``x`` ``(m, 2)``: the face's affine function where a point lies.

    A point in no face (outside the convex hull of the nodes) takes the
    largest of all the faces' affine functions, a convex extension.
    """
    t, g = hull.triangles, hull.gradients
    origin, height = nodes[t[:, 0]], values[t[:, 0]]
    face = _locate(x, nodes, hull)
    out = np.empty(len(x))
    inside = face >= 0
    f = face[inside]
    out[inside] = height[f] + np.sum(g[f] * (x[inside] - origin[f]), axis=-1)
    outside = np.flatnonzero(~inside)
    size = max(1, _BLOCK // max(1, len(t)))
    for lo in range(0, outside.size, size):
        block = outside[lo : lo + size]
        affine = height[None] + np.einsum(
            "mfk,fk->mf", x[block, None, :] - origin[None], g
        )
        out[block] = affine.max(axis=1)
    return out


def convex_envelope(
    nodes: ArrayLike,
    values: ArrayLike,
    boundary: ArrayLike,
    hull: LowerHull | None = None,
) -> np.ndarray:
    """Return ``Gamma(z)`` at the nodes: the values lowered onto the lower convex hull.

    A node that is a corner of a face keeps its value; any other node, on a
    face or above the hull, takes the hull's value there, never more than
    its own. The boundary nodes keep theirs.

    Parameters
    ----------
    nodes, values, boundary
        As in :func:`lower_hull`.
    hull
        The :func:`lower_hull` of the same arguments, if already computed.

    Returns
    -------
    numpy.ndarray
        Shape ``(M,)``.
    """
    x, z, b = _check_nodal(nodes, values, boundary)
    hull = lower_hull(x, z, b) if hull is None else hull
    out = z.copy()
    corner = np.zeros(len(x), dtype=bool)
    corner[hull.triangles.ravel()] = True
    other = np.flatnonzero(~corner & ~b)
    out[other] = np.minimum(z[other], _planes(x[other], x, z, hull))
    return out


def _measure(hull: LowerHull, count: int) -> np.ndarray:
    """Return the area of the subdifferential at each node, from the faces around it.

    The faces around a node, in counterclockwise order, give the corners of
    its subdifferential in counterclockwise order; the shoelace formula sums
    one term per face and corner, the face's gradient and the next face's,
    both taken relative to the gradient of a face at the node, which leaves
    the sum unchanged and keeps it accurate. Nodes in no face, and nodes on
    the boundary of the hull, get 0.
    """
    t, g, nb = hull.triangles, hull.gradients, hull.neighbors
    area = np.zeros(count)
    reference = np.zeros((count, 2))
    reference[t.ravel()] = np.repeat(g, 3, axis=0)
    rim = np.zeros(count, dtype=bool)
    for k in range(3):
        node, after = t[:, k], nb[:, (k + 1) % 3]
        rim[node[after < 0]] = True
        rim[t[after < 0, (k + 2) % 3]] = True
        ok = after >= 0
        a = g[ok] - reference[node[ok]]
        c = g[after[ok]] - reference[node[ok]]
        np.add.at(area, node[ok], 0.5 * _cross(a, c))
    area[rim] = 0.0
    return area


def subgradient_measure(
    nodes: ArrayLike, values: ArrayLike, boundary: ArrayLike
) -> np.ndarray:
    """Return the Monge-Ampere measure of ``Gamma(z)`` at each node, eq. (2.2).

    The area of the subdifferential of the lower convex envelope at each
    interior node: of the polygon whose corners are the gradients of the
    faces around it; 0 at a node that is not a corner of any face (it lies
    on a face, or above the hull) and at the boundary nodes. For the
    nodal values of ``|x|^2 / 2`` it is the area of each node's Voronoi
    cell; for those of a quadratic on a lattice of nodes, ``det D^2 u``
    times the area of a lattice cell, away from the boundary (Nochetto-Zhang
    2019, Lemma 5.3).

    Parameters
    ----------
    nodes, values, boundary
        As in :func:`lower_hull`.

    Returns
    -------
    numpy.ndarray
        Shape ``(M,)``, nonnegative up to rounding.
    """
    x, z, b = _check_nodal(nodes, values, boundary)
    area = _measure(lower_hull(x, z, b), len(x))
    area[b] = 0.0
    return area


def _edges(hull: LowerHull) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every edge of the faces once: its two nodes, and the faces on either side.

    The second face is -1 for an edge on the boundary of the hull.
    """
    t, nb = hull.triangles, hull.neighbors
    first, second, left, right = [], [], [], []
    faces = np.arange(len(t))
    for k in range(3):
        across = nb[:, (k + 2) % 3]
        once = (across < 0) | (faces < across)
        first.append(t[once, k])
        second.append(t[once, (k + 1) % 3])
        left.append(faces[once])
        right.append(across[once])
    return (
        np.concatenate(first),
        np.concatenate(second),
        np.concatenate(left),
        np.concatenate(right),
    )


def measure_jacobian(nodes: ArrayLike, hull: LowerHull) -> sp.csr_matrix:
    """Return the derivative of :func:`subgradient_measure` in the nodal values.

    Lemma 4.1: raising the value at ``x_j`` by ``delta`` moves the side of
    the subdifferential at ``x_i`` that is dual to the edge ``x_i x_j`` out by
    ``delta / |x_i - x_j|``, so ``d mu_i / d z_j = w_ij = |Q_ij| / |x_i - x_j|``
    with ``|Q_ij|`` the jump of the gradient across the edge, and
    ``d mu_i / d z_i = -sum_j w_ij``. The weights are symmetric and
    nonnegative, so minus the matrix is a weighted graph Laplacian. An edge
    inside a flat face has weight 0; a node that is in no face has a zero
    row, and the matrix is singular unless every interior node is a corner
    of the hull with a positive measure (Lemma 4.3).

    Parameters
    ----------
    nodes
        Shape ``(M, 2)``.
    hull
        :func:`lower_hull` of the nodal values.

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape ``(M, M)``, rows and columns over every node.
    """
    x = points(np.asarray(nodes, dtype=float), 2).reshape(-1, 2)
    i, j, left, right = _edges(hull)
    inner = right >= 0
    i, j, left, right = i[inner], j[inner], left[inner], right[inner]
    g = hull.gradients
    jump = np.linalg.norm(g[left] - g[right], axis=-1)
    w = jump / np.linalg.norm(x[i] - x[j], axis=-1)
    m = len(x)
    off = sp.coo_matrix(
        (np.concatenate([w, w]), (np.concatenate([i, j]), np.concatenate([j, i]))),
        shape=(m, m),
    ).tocsr()
    return sp.csr_matrix(off - sp.diags(np.asarray(off.sum(axis=1)).ravel()))


def _true_edges(hull: LowerHull) -> tuple[np.ndarray, np.ndarray]:
    """Return the true edges of the envelope (Section 2.4), in both directions.

    An edge between two faces that are not coplanar, or on the boundary of
    the hull; the edges inside a flat face, which split it into triangles,
    are not true edges.
    """
    i, j, left, right = _edges(hull)
    g = hull.gradients
    scale = 1.0 + (float(np.max(np.abs(g))) if g.size else 0.0)
    jump = np.zeros(len(i))
    inner = right >= 0
    jump[inner] = np.max(np.abs(g[left[inner]] - g[right[inner]]), axis=-1)
    true = ~inner | (jump > _FLAT * scale)
    return np.concatenate([i[true], j[true]]), np.concatenate([j[true], i[true]])


def _flat_faces(hull: LowerHull) -> np.ndarray:
    """Label each face with its flat polygon: the coplanar faces joined across edges."""
    _, _, left, right = _edges(hull)
    g = hull.gradients
    scale = 1.0 + (float(np.max(np.abs(g))) if g.size else 0.0)
    inner = right >= 0
    left, right = left[inner], right[inner]
    same = np.max(np.abs(g[left] - g[right]), axis=-1) <= _FLAT * scale
    f = len(hull.triangles)
    graph = sp.coo_matrix(
        (np.ones(int(same.sum())), (left[same], right[same])), shape=(f, f)
    )
    return connected_components(graph, directed=False)[1]


def _sort_rings(
    centre: np.ndarray, owner: np.ndarray, neighbour: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sort each node's neighbours counterclockwise; return them padded, and their counts.

    ``owner[k]`` and ``neighbour[k]`` are one pair; ``centre`` is the
    position of each owner, by owner index into a compact range.
    """
    d = nodes[neighbour] - centre[owner]
    order = np.lexsort((np.arctan2(d[:, 1], d[:, 0]), owner))
    owner, neighbour = owner[order], neighbour[order]
    count = np.bincount(owner, minlength=len(centre))
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    slot = np.arange(len(owner)) - start[owner]
    rings = np.full((len(centre), max(1, int(np.max(count, initial=0)))), -1)
    rings[owner, slot] = neighbour
    return rings, count


def _rings(
    x: np.ndarray,
    z: np.ndarray,
    unknown: np.ndarray,
    hull: LowerHull,
    adjacency: Adjacency,
    boundary: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the neighbours of each unknown that the sweep lowers it among.

    Returns groups ``(positions, rings, counts)``: indices into ``unknown``,
    padded rings of node indices, counterclockwise, and their lengths.
    """
    if adjacency == "triangulation":
        # Every node a corner: the hull of the envelope plus a small strictly
        # convex term, which splits each flat polygon by Delaunay's rule.
        span = float(np.ptp(x, axis=0).max())
        bump = 1e-7 * (1.0 + float(np.ptp(z))) / span**2
        tri = lower_hull(
            x, z + bump * np.sum((x - x.mean(axis=0)) ** 2, axis=1), boundary
        )
        i, j, _, _ = _edges(tri)
        owner, nb = np.concatenate([i, j]), np.concatenate([j, i])
        slot = np.full(len(x), -1)
        slot[unknown] = np.arange(len(unknown))
        keep = slot[owner] >= 0
        rings, count = _sort_rings(x[unknown], slot[owner[keep]], nb[keep], x)
        return [(np.arange(len(unknown)), rings, count)]
    # Section 2.4: a corner of the hull with a positive measure (type 3) takes
    # the nodes its true edges join it to; any other node (types 1 and 2),
    # the corners of the flat polygons whose closure holds it.
    slot = np.full(len(x), -1)
    slot[unknown] = np.arange(len(unknown))
    owner, nb = _true_edges(hull)
    strict = np.bincount(owner, minlength=len(x))[unknown] >= 3
    keep = (slot[owner] >= 0) & strict[np.maximum(slot[owner], 0)]
    rings, count = _sort_rings(x[unknown], slot[owner[keep]], nb[keep], x)
    positions = np.flatnonzero(strict)
    groups = [(positions, rings[positions], count[positions])]
    flat = np.flatnonzero(~strict)
    if flat.size:
        owner, nb = _flat_rings(x, unknown[flat], hull)
        rings, count = _sort_rings(x[unknown[flat]], owner, nb, x)
        groups.append((flat, rings, count))
    return groups


def _flat_rings(
    x: np.ndarray, nodes: np.ndarray, hull: LowerHull
) -> tuple[np.ndarray, np.ndarray]:
    """Return the corners of the flat polygons that hold each node, as pairs.

    A node's polygons are those of the faces it is a corner of, of the face
    it lies in, and of the faces across the edges of that face it lies on.
    The corners of a polygon are the corners of its nodes' convex hull in
    the plane.
    """
    t, nbs = hull.triangles, hull.neighbors
    label = _flat_faces(hull)
    position = np.full(len(x), -1)
    position[nodes] = np.arange(len(nodes))
    pair_node, pair_face = [], []
    for k in range(3):
        p = position[t[:, k]]
        pair_node.append(p[p >= 0])
        pair_face.append(np.flatnonzero(p >= 0))
    located = _locate(x[nodes], x, hull)
    inside = np.flatnonzero(located >= 0)
    face = located[inside]
    pair_node.append(inside)
    pair_face.append(face)
    lam = _barycentric(x[nodes[inside]], x[t[face]])
    for k in range(3):
        on = (lam[:, k] <= _INSIDE) & (nbs[face, k] >= 0)
        pair_node.append(inside[on])
        pair_face.append(nbs[face[on], k])
    holder = np.unique(
        np.column_stack([np.concatenate(pair_node), label[np.concatenate(pair_face)]]),
        axis=0,
    )
    polygons, which = np.unique(holder[:, 1], return_inverse=True)
    # the faces of each polygon, grouped
    order = np.argsort(label, kind="stable")
    first = np.searchsorted(label[order], polygons)
    last = np.searchsorted(label[order], polygons, side="right")
    corners: list[np.ndarray] = []
    for lo, hi in zip(first.tolist(), last.tolist(), strict=True):
        members = np.unique(t[order[lo:hi]])
        if hi - lo > 1 and len(members) > 3:
            members = members[ConvexHull(x[members]).vertices]
        corners.append(members)
    size = np.array([len(c) for c in corners])
    flat_corners = np.concatenate(corners)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    reps = size[which]
    owner = np.repeat(holder[:, 0], reps)
    offset = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
    nb = flat_corners[np.repeat(start[which], reps) + offset]
    pairs = np.unique(np.column_stack([owner, nb]), axis=0)
    pairs = pairs[pairs[:, 1] != nodes[pairs[:, 0]]]
    return pairs[:, 0], pairs[:, 1]


def _local_depths(
    apex: np.ndarray,
    height: np.ndarray,
    ring_xy: np.ndarray,
    ring_z: np.ndarray,
    count: np.ndarray,
    mass: np.ndarray,
) -> np.ndarray:
    """How far to lower each apex until its local measure is its mass (Theorem 3.4).

    Node ``a`` at height ``height - delta`` with its ring ``y_1, ..., y_k``
    (counterclockwise, padded) held: the faces ``(a, y_j, y_(j+1))`` have
    gradients ``r_j + delta q_j``, affine in ``delta``, so the area of the
    polygon they span is a quadratic in ``delta`` while the ring stays the
    set of neighbours on the lower hull of ``a`` and the ring. A neighbour
    leaves it where the gradient jump across its edge to ``a`` falls to 0;
    between two such depths the quadratic is solved, and at each the
    neighbour that leaves is dropped (the paper's 3.4.2, (c) and (f)).
    Returns ``delta >= 0``, 0 where the measure already reaches the mass.
    """
    n, kmax = ring_z.shape
    depth = np.zeros(n)
    rel = ring_xy - apex[:, None, :]
    rz = ring_z - height[:, None]
    active = np.arange(kmax)[None, :] < count[:, None]
    pending = np.flatnonzero(mass > 0.0)
    lo = np.zeros(n)
    while pending.size:
        y = rel[pending]
        zy = rz[pending]
        act = active[pending]
        k = act.sum(axis=1)
        # compact the active neighbours to the front, keeping their order
        order = np.argsort(~act, axis=1, kind="stable")
        y = np.take_along_axis(y, order[..., None], axis=1)
        zy = np.take_along_axis(zy, order, axis=1)
        act = np.take_along_axis(act, order, axis=1)
        col = np.arange(kmax)[None, :]
        nxt = np.where(col + 1 < k[:, None], col + 1, 0)
        prv = np.where(col > 0, col - 1, k[:, None] - 1)
        y2 = np.take_along_axis(y, nxt[..., None], axis=1)
        z2 = np.take_along_axis(zy, nxt, axis=1)
        det = _cross(y, y2)
        det = np.where(act & (det != 0.0), det, 1.0)
        # gradient of the plane through (a, -delta), (y_j, z_j), (y_(j+1), z_(j+1))
        r = (
            np.stack(
                [zy * y2[..., 1] - z2 * y[..., 1], z2 * y[..., 0] - zy * y2[..., 0]], -1
            )
            / det[..., None]
        )
        q = (
            np.stack([y2[..., 1] - y[..., 1], y[..., 0] - y2[..., 0]], -1)
            / det[..., None]
        )
        r = np.where(act[..., None], r, 0.0)
        q = np.where(act[..., None], q, 0.0)
        shift = r.sum(axis=1, keepdims=True) / np.maximum(k, 1)[:, None, None]
        rs = r - shift
        rn = np.take_along_axis(rs, nxt[..., None], axis=1)
        qn = np.take_along_axis(q, nxt[..., None], axis=1)
        a0 = 0.5 * np.sum(np.where(act, _cross(rs, rn), 0.0), axis=1)
        a1 = 0.5 * np.sum(np.where(act, _cross(rs, qn) + _cross(q, rn), 0.0), axis=1)
        a2 = 0.5 * np.sum(np.where(act, _cross(q, qn), 0.0), axis=1)
        # jump across the edge (a, y_j), between faces j - 1 and j: s0 + delta s1
        rp = np.take_along_axis(r, prv[..., None], axis=1)
        qp = np.take_along_axis(q, prv[..., None], axis=1)
        normal = np.stack([-y[..., 1], y[..., 0]], -1)
        s0 = np.sum((r - rp) * normal, axis=-1)
        s1 = np.sum((q - qp) * normal, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            leave = np.where(act & (s1 < 0.0) & (k[:, None] > 3), -s0 / s1, np.inf)
        # a neighbour already off the hull at the current depth leaves there
        leave = np.maximum(leave, lo[pending][:, None])
        alpha = leave.min(axis=1)
        target = mass[pending]
        rest = target - a0
        disc = np.maximum(a1 * a1 + 4.0 * a2 * rest, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.where(rest > 0.0, 2.0 * rest / (a1 + np.sqrt(disc)), 0.0)
        root = np.where(np.isfinite(root), root, 0.0)
        done = root <= alpha
        depth[pending[done]] = np.maximum(root[done], 0.0)
        again = np.flatnonzero(~done)
        if again.size == 0:
            break
        drop = np.argmin(leave[again], axis=1)
        rows = pending[again]
        source = np.take_along_axis(order[again], drop[:, None], axis=1)[:, 0]
        active[rows, source] = False
        lo[rows] = alpha[again]
        pending = rows
    return depth


def local_solves(
    nodes: ArrayLike,
    values: ArrayLike,
    boundary: ArrayLike,
    masses: ArrayLike,
    adjacency: Adjacency = "edges",
) -> np.ndarray:
    """Lower every interior node at once until its local measure is its mass.

    The values of one run of the paper's first algorithm before they are
    lowered onto their envelope, the ``z2`` of its ``main`` (Appendix A,
    S2 and S3): from the envelope ``Gamma(z)``, each interior node is
    lowered, with every other node held, until the measure of the lower
    hull of the node and its neighbours is its mass (Theorem 3.4 and its
    ``newz``); a node whose measure already reaches its mass stays. A new
    value can lie above the envelope of the new values, off the paper's
    surface ``S``; :func:`sweep` lowers it.

    The neighbours (Section 2.4) of a node that is a corner of the hull with
    a positive measure are those joined to it by a true edge, between two
    faces that are not coplanar; of any other node, the corners of the flat
    polygon (or the two polygons, on an edge) that holds it. With
    ``adjacency="triangulation"`` they are instead its neighbours in a
    triangulation of the envelope with every node a corner, each flat
    polygon split by Delaunay's rule; the two differ only where faces are
    coplanar.

    Parameters
    ----------
    nodes, values, boundary
        As in :func:`lower_hull`.
    masses
        Shape ``(M,)``, nonnegative at the interior nodes; read there only.
    adjacency
        ``"edges"`` (Section 2.4) or ``"triangulation"``.

    Returns
    -------
    numpy.ndarray
        Shape ``(M,)``: the new values; the boundary values unchanged.
    """
    x, z, b = _check_nodal(nodes, values, boundary)
    mu = np.asarray(masses, dtype=float)
    if mu.shape != z.shape:
        raise ValueError(f"masses need shape {z.shape}, got {mu.shape}")
    if adjacency not in ("edges", "triangulation"):
        raise ValueError(
            f"adjacency must be 'edges' or 'triangulation', got {adjacency!r}"
        )
    hull = lower_hull(x, z, b)
    lowered = convex_envelope(x, z, b, hull)
    if np.any(lowered != z):
        z = lowered
        hull = lower_hull(x, z, b)
    unknown = np.flatnonzero(~b)
    new = z.copy()
    for positions, rings, count in _rings(x, z, unknown, hull, adjacency, b):
        size = max(1, _LOCAL // rings.shape[1])
        for lo in range(0, len(positions), size):
            node = unknown[positions[lo : lo + size]]
            safe = np.maximum(rings[lo : lo + size], 0)
            depth = _local_depths(
                x[node], z[node], x[safe], z[safe], count[lo : lo + size], mu[node]
            )
            new[node] = z[node] - depth
    return new


def sweep(
    nodes: ArrayLike,
    values: ArrayLike,
    boundary: ArrayLike,
    masses: ArrayLike,
    adjacency: Adjacency = "edges",
) -> np.ndarray:
    """One run of the paper's first algorithm, lowered onto its envelope.

    :func:`local_solves`, then :func:`convex_envelope` of its values. From a
    nodal function whose measures are at most the masses, such as the
    envelope of the boundary data, the runs decrease monotonically to the
    solution of the discrete problem (Theorem 3.5), at least linearly
    (Theorem 3.6).

    Parameters
    ----------
    nodes, values, boundary, masses, adjacency
        As in :func:`local_solves`.

    Returns
    -------
    numpy.ndarray
        Shape ``(M,)``: the new envelope at the nodes; the boundary values
        unchanged.
    """
    x, _, b = _check_nodal(nodes, values, boundary)
    return convex_envelope(x, local_solves(x, values, b, masses, adjacency), b)


def lattice_nodes(
    domain: Box | Disk | ConvexPolygon, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the nodes of a lattice in the domain, with nodes on its boundary.

    On a box, the ``(n + 1)^2`` nodes of ``BoxGrid(box, n)``, in its order.
    On a disk or a convex polygon, the nodes of the grid of ``n`` cells per
    side of the bounding box farther than ``h / 2`` from the boundary
    (``h`` the smaller spacing), in the grid's order, then nodes on the
    boundary at most ``h`` apart: on a circle uniform in angle from angle 0,
    on a polygon every corner and each side cut evenly. The interior nodes
    are translation invariant away from the boundary, the setting of
    Nochetto-Zhang 2019, where the discretisation is exact on quadratics.

    Parameters
    ----------
    domain
        A 2D :class:`~maesolvers.core.domains.Box`, a
        :class:`~maesolvers.core.domains.Disk` or a
        :class:`~maesolvers.core.domains.ConvexPolygon`.
    n
        Cells per side of the bounding box, at least 2.

    Returns
    -------
    tuple of numpy.ndarray
        The nodes ``(M, 2)`` and the boundary mask ``(M,)``.
    """
    n = integer("n", n, 2)
    grid = BoxGrid(domain.bbox, n)
    if isinstance(domain, Box):
        return np.array(grid.nodes), ~np.array(grid.interior)
    h = min(grid.h)
    inside = np.array(grid.nodes)
    inside = inside[domain.interior(inside)]
    inside = inside[domain.boundary_distance(inside) > 0.5 * h]
    if isinstance(domain, Disk):
        count = max(3, int(np.ceil(2.0 * np.pi * domain.radius / h)))
        angle = 2.0 * np.pi * np.arange(count) / count
        rim = np.asarray(domain.center) + domain.radius * np.column_stack(
            [np.cos(angle), np.sin(angle)]
        )
    else:
        corners = np.asarray(domain.vertices)
        sides = []
        for a, c in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            cuts = max(1, int(np.ceil(np.linalg.norm(c - a) / h)))
            t = np.arange(cuts)[:, None] / cuts
            sides.append(a + t * (c - a))
        rim = np.concatenate(sides)
    nodes = np.concatenate([inside, rim])
    boundary = np.arange(len(nodes)) >= len(inside)
    return nodes, boundary


def ring_nodes(polygon: ConvexPolygon, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the paper's nodes, the corners of polygons homothetic to the domain.

    Oliker-Prussner, Appendix B, Figs. 1 and 2: ``m = ceil(n / 2)`` copies
    of the polygon scaled about the mean of its corners by ``k / m``,
    ``k = m, ..., 1``, with nodes at their corners only, then the centre;
    the outer copy is the boundary. On the regular hexagon of T34, ``n = 4``
    gives the 13 nodes of Fig. 1 and ``n = 8`` the 25 of Fig. 2, numbered
    as there (node ``k`` of the paper is row ``k - 1``).

    Parameters
    ----------
    polygon
        The domain.
    n
        Cells per side of the bounding box, at least 2: ``m = ceil(n / 2)``
        rings.

    Returns
    -------
    tuple of numpy.ndarray
        The nodes ``(M, 2)`` and the boundary mask ``(M,)``, ``M = m k + 1``
        for ``k`` corners.
    """
    m = -(-integer("n", n, 2) // 2)
    corners = np.asarray(polygon.vertices)
    centre = corners.mean(axis=0)
    rings = [centre + (k / m) * (corners - centre) for k in range(m, 0, -1)]
    nodes = np.concatenate([*rings, centre[None]])
    boundary = np.arange(len(nodes)) < len(corners)
    return nodes, boundary


class OPGrid(NamedTuple):
    """What :meth:`OlikerPrussner.discretize` returns.

    Attributes
    ----------
    nodes : numpy.ndarray
        Shape ``(M, 2)``.
    boundary : numpy.ndarray
        Shape ``(M,)``, boolean.
    unknown : numpy.ndarray
        The indices of the interior nodes, the unknowns, in node order.
    boundary_values : numpy.ndarray
        The Dirichlet data at the boundary nodes, in node order.
    f : numpy.ndarray
        ``f`` at the unknowns.
    cells : numpy.ndarray
        The area of each unknown's Voronoi cell among all the nodes, the
        measure of ``|x|^2 / 2``.
    masses : numpy.ndarray
        The mass ``mu_i`` of each unknown.
    laplacian : scipy.sparse.csr_matrix
        :func:`measure_jacobian` at ``|x|^2 / 2``, over every node: the
        finite-volume Laplacian on the Voronoi cells, times their areas.
    floor : float
        The weight of ``laplacian`` in :meth:`OlikerPrussner.jacobian`.
    adjacency : str
        The neighbours of :func:`sweep`.
    """

    nodes: np.ndarray
    boundary: np.ndarray
    unknown: np.ndarray
    boundary_values: np.ndarray
    f: np.ndarray
    cells: np.ndarray
    masses: np.ndarray
    laplacian: sp.csr_matrix
    floor: float
    adjacency: Adjacency

    def full(self, v: np.ndarray) -> np.ndarray:
        """Return the values at every node, the unknowns ``v`` and the boundary data."""
        out = np.empty(len(self.nodes))
        out[self.boundary] = self.boundary_values
        out[self.unknown] = v
        return out


def _envelope_field(nodes: np.ndarray, values: np.ndarray, hull: LowerHull) -> Field:
    """``Gamma`` as a field: piecewise linear on the hull's faces, convex beyond."""

    def u(p: np.ndarray) -> np.ndarray:
        p = points(p, 2)
        flat = np.asarray(p, dtype=float).reshape(-1, 2)
        if len(flat) == 0:
            return np.zeros(p.shape[:-1])
        return _planes(flat, nodes, values, hull).reshape(p.shape[:-1])

    return u


@dataclass(frozen=True, kw_only=True)
class OlikerPrussner(Scheme):
    """The discretisation of Oliker and Prussner (1988): the measure of the subdifferential.

    The unknowns are the values at the interior nodes; with the Dirichlet
    data at the boundary nodes they stand for their lower convex envelope
    ``Gamma(z)``, and the equation at an interior node ``x_i`` is

        |subdifferential of Gamma(z) at x_i| = mu_i,

    eq. (2.1), with the area from eq. (2.2) (:func:`subgradient_measure`).
    The masses are ``mu_i = f(x_i) |V_i|``, ``V_i`` the Voronoi cell of
    ``x_i`` among all the nodes: the rule of the paper's last example,
    ``f`` at the node times the area of a polygon around it, which makes the
    scheme exact on ``|x|^2 / 2`` with any nodes and on every quadratic at
    the lattice nodes away from the boundary (Nochetto-Zhang 2019); or the
    ``masses`` given. :meth:`residual` divides by ``|V_i|``, so it reads as
    a discrete ``det D^2 u - f``. A discrete solution is convex by
    construction. The domain must be convex and the boundary data convex
    along each straight piece of the boundary, as the trace of a convex
    solution is; elsewhere the envelope passes below the data.

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box (ADR 0001), at least 2:
        :func:`lattice_nodes` (``h = 1/n`` on the unit square,
        ``(n + 1)^2`` nodes) or :func:`ring_nodes`.
    layout
        ``"lattice"`` (:func:`lattice_nodes`) on a box, a disk or a convex
        polygon; ``"rings"`` (:func:`ring_nodes`), the paper's nodes, on a
        convex polygon only.
    masses
        None for ``f(x_i) |V_i|``, or one nonnegative mass per interior
        node, in node order: the paper's examples take them from the nodal
        values of the exact solution, ``subgradient_measure(nodes, u(nodes),
        boundary)`` (``benchmarks/oliker_prussner.md``).
    adjacency
        The neighbours a :meth:`sweep` lowers each node on: ``"edges"``, the
        paper's Section 2.4, or ``"triangulation"`` (:func:`sweep`).
    jacobian_floor
        Nonnegative: :meth:`jacobian` adds this times the Jacobian at
        ``|x|^2 / 2``, which keeps it invertible where a node is in a flat
        face (where ``f = 0``, or on a start that is not strictly convex);
        0 for Lemma 4.1's matrix alone. It changes the Newton steps, not
        the solution.

    Attributes
    ----------
    domains : tuple of type
        ``(Box, Disk, ConvexPolygon)``; ``layout="rings"`` needs a
        ``ConvexPolygon``.
    boundaries : tuple of type
        ``(Dirichlet,)``.
    dims : tuple of int
        ``(2,)``.
    """

    domains: ClassVar[tuple[type, ...]] = (Box, Disk, ConvexPolygon)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2,)

    n: int = 64
    layout: Layout = "lattice"
    masses: tuple[float, ...] | None = None
    adjacency: Adjacency = "edges"
    jacobian_floor: float = 1e-3

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 2))
        if self.layout not in ("lattice", "rings"):
            raise ValueError(
                f"layout must be 'lattice' or 'rings', got {self.layout!r}"
            )
        if self.adjacency not in ("edges", "triangulation"):
            raise ValueError(
                f"adjacency must be 'edges' or 'triangulation', got {self.adjacency!r}"
            )
        if self.masses is not None:
            masses = floats("masses", self.masses)
            if min(masses) < 0.0:
                raise ValueError(f"masses must be nonnegative, got {masses}")
            object.__setattr__(self, "masses", masses)
        object.__setattr__(
            self, "jacobian_floor", nonnegative("jacobian_floor", self.jacobian_floor)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a 2D Dirichlet problem on a domain of the layout.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        domains = self.domains if self.layout == "lattice" else (ConvexPolygon,)
        return (
            isinstance(problem.domain, domains)
            and isinstance(problem.boundary, self.boundaries)
            and problem.dim in self.dims
        )

    def nodes(self, problem: Problem) -> tuple[np.ndarray, np.ndarray]:
        """Return the nodes of the problem's domain and their boundary mask.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        tuple of numpy.ndarray
            ``(M, 2)`` and ``(M,)``.
        """
        domain = problem.domain
        if self.layout == "rings":
            assert isinstance(domain, ConvexPolygon)  # supports guarantees it
            return ring_nodes(domain, self.n)
        assert isinstance(domain, (Box, Disk, ConvexPolygon))
        return lattice_nodes(domain, self.n)

    def discretize(self, problem: Problem) -> OPGrid:
        """Build the nodes, the masses and the Voronoi Laplacian.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        OPGrid

        Raises
        ------
        UnsupportedProblemError
            If :meth:`supports` is False.
        ValueError
            If ``f`` is negative or not finite at an interior node, or
            ``masses`` does not have one entry per interior node.
        """
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"OlikerPrussner does not support {problem.name}: it needs a 2D "
                "Dirichlet problem on a Box, a Disk or a ConvexPolygon, and "
                "layout='rings' a ConvexPolygon"
            )
        assert isinstance(problem.boundary, Dirichlet)  # supports guarantees it
        x, b = self.nodes(problem)
        unknown = np.flatnonzero(~b)
        f = np.asarray(f_of_x(problem)(x[unknown]), dtype=float)
        if not np.all(np.isfinite(f)) or np.any(f < 0.0):
            raise ValueError(
                f"OlikerPrussner needs a finite f >= 0 at the interior nodes, and "
                f"{problem.name} has f from {np.min(f)} to {np.max(f)} there"
            )
        q = 0.5 * np.sum(x**2, axis=1)
        hull = lower_hull(x, q, b)
        cells = _measure(hull, len(x))[unknown]
        if self.masses is None:
            masses = f * cells
        else:
            masses = np.array(self.masses)
            if masses.shape != unknown.shape:
                raise ValueError(
                    f"masses has {masses.size} entries; {problem.name} has "
                    f"{unknown.size} interior nodes"
                )
        return OPGrid(
            nodes=x,
            boundary=b,
            unknown=unknown,
            boundary_values=np.asarray(problem.boundary.g(x[b]), dtype=float),
            f=f,
            cells=cells,
            masses=masses,
            laplacian=measure_jacobian(x, hull),
            floor=self.jacobian_floor,
            adjacency=self.adjacency,
        )

    def rhs(self, grid: OPGrid) -> np.ndarray:
        """Return ``f`` at the unknowns.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.f

    def envelope(self, grid: OPGrid, v: np.ndarray) -> np.ndarray:
        """Return the unknowns lowered onto the convex envelope, ``Gamma(z)``.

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
        return convex_envelope(grid.nodes, grid.full(v), grid.boundary)[grid.unknown]

    def measure(self, grid: OPGrid, v: np.ndarray) -> np.ndarray:
        """Return the measure of the envelope at the unknowns, :func:`subgradient_measure`.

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
        return subgradient_measure(grid.nodes, grid.full(v), grid.boundary)[
            grid.unknown
        ]

    def residual(self, grid: OPGrid, v: np.ndarray) -> np.ndarray:
        """Return ``(measure - mu) / |V_i|`` at the unknowns, a discrete ``det D^2 u - f``.

        The measure is that of the envelope, so a node above it has measure
        0.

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
        return (self.measure(grid, v) - grid.masses) / grid.cells

    def jacobian(self, grid: OPGrid, v: np.ndarray) -> sp.csc_matrix:
        """Return the derivative of :meth:`residual`, Lemma 4.1, with the floor.

        ``(measure_jacobian(z) + jacobian_floor * laplacian) / |V_i|`` on the
        unknowns; the floor's term is the Jacobian at ``|x|^2 / 2``, so it is
        that of a Hessian ``jacobian_floor`` times the identity. The matrix is
        minus an M-matrix.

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
        z = grid.full(v)
        hull = lower_hull(grid.nodes, z, grid.boundary)
        full = measure_jacobian(grid.nodes, hull) + grid.floor * grid.laplacian
        u = grid.unknown
        return (sp.diags(1.0 / grid.cells) @ full[u][:, u]).tocsc()

    def solve_laplace(self, grid: OPGrid, rhs: np.ndarray) -> np.ndarray:
        """Solve ``laplace u = rhs`` with the boundary data, by finite volumes on the Voronoi cells.

        ``sum_j w_ij (u_j - u_i) = |V_i| rhs_i`` with the weights of
        ``laplacian``, ``|V_i cap V_j| / |x_i - x_j|``: the Newton start.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        rhs
            At the unknowns.

        Returns
        -------
        numpy.ndarray
        """
        u = grid.unknown
        known = np.flatnonzero(grid.boundary)
        lap = grid.laplacian
        right = grid.cells * np.asarray(rhs, dtype=float) - lap[u][:, known] @ (
            grid.boundary_values
        )
        return np.asarray(spsolve(lap[u][:, u].tocsc(), right))

    def strict(self, grid: OPGrid, v: np.ndarray) -> np.ndarray:
        """Return True at the unknowns that are strict corners of the envelope or have no mass.

        A node is a strict corner when at least three true edges (between
        faces that are not coplanar) meet there, so that its subdifferential
        is a polygon with a positive area. When every unknown is, the
        measure's Jacobian is invertible (Lemma 4.3); a node of mass 0 (where
        ``f = 0``) lies in a flat face at the solution, and
        ``jacobian_floor`` keeps its row invertible.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        numpy.ndarray
            Boolean, one entry per unknown.
        """
        z = convex_envelope(grid.nodes, grid.full(v), grid.boundary)
        owner, _ = _true_edges(lower_hull(grid.nodes, z, grid.boundary))
        corner = np.bincount(owner, minlength=len(grid.nodes))[grid.unknown] >= 3
        return corner | (grid.masses == 0.0)

    def initial(self, grid: OPGrid) -> np.ndarray:
        """Return the envelope of the boundary data at the unknowns, the paper's start.

        Every measure is then 0, at most every mass (Lemma 3.3).

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        top = float(np.max(grid.boundary_values)) + 1.0
        return self.envelope(grid, np.full(len(grid.unknown), top))

    def sweep(self, grid: OPGrid, v: np.ndarray) -> np.ndarray:
        """Return the unknowns after one run of the first algorithm, :func:`sweep`.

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
        mu = np.zeros(len(grid.nodes))
        mu[grid.unknown] = grid.masses
        new = sweep(grid.nodes, grid.full(v), grid.boundary, mu, grid.adjacency)
        return new[grid.unknown]

    def solution(self, grid: OPGrid, v: np.ndarray) -> Solution:
        """Return the envelope as the solution: the nodes, its values, piecewise linear between.

        The values are those of ``Gamma(z)``, a node above it lowered onto
        it; ``u`` is ``Gamma`` itself, linear on each face, and beyond the
        nodes' convex hull (the slivers of a disk) the largest of the faces'
        affine functions. A piecewise linear function has no Hessian, so
        ``node_hessian`` and ``hessian`` are None; it is convex by
        construction.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The unknowns.

        Returns
        -------
        Solution
        """
        z = convex_envelope(grid.nodes, grid.full(v), grid.boundary)
        hull = lower_hull(grid.nodes, z, grid.boundary)
        return Solution(
            u=_envelope_field(grid.nodes, z, hull),
            nodes=grid.nodes,
            values=z,
            interior=~grid.boundary,
            unknowns=len(grid.unknown),
            info={"nodes": len(grid.nodes)},
        )
