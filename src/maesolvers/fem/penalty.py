"""The C0 interior penalty discretisation of the Monge-Ampere equation, on scikit-fem.

The method of Brenner-Gudi-Neilan-Sung 2011 (2D) and Brenner-Neilan 2012
(3D): continuous Lagrange elements of degree ``k`` on a simplicial mesh, and
the discrete equations ``F_h(u_h) = 0`` of eq. (2.7) and (3.10),

    <F_h(w), v> = int (f - det D^2 w) v dx
                + sum_{e interior} int_e [[ {{cof D^2 w}} grad w ]] v ds
                - sum_{e boundary} int_e (cof(D^2 w) grad v . n) (w - g) ds
                + sum_{e boundary} (sigma / h_e) int_e (w - g) v ds,

for every ``v`` of the space, with ``D^2`` the Hessian on each cell,
``cof`` its cofactor matrix, ``{{.}}`` the average and ``[[.]]`` the jump of
the normal component across an interior facet ``e``, ``h_e`` the diameter of
``e`` and ``sigma`` the penalty. The Dirichlet data enter weakly, by
Nitsche's method, so every degree of freedom is an unknown. The
linearisation of ``F_h`` at the exact solution is Nitsche's method for
``-div(cof(D^2 u) grad .)`` (the paper's Remark 2.2).

The mesh is one of straight-edged triangles or tetrahedra, or of quadratic
triangles (scikit-fem's ``MeshTri2``, ``domain_mesh(disk, n, curved=True)``),
whose curved cells are the images of the reference triangle under quadratic
maps: there the elements of degree ``k`` are mapped by those maps
(isoparametric for ``k = 2``; for ``k = 3`` and ``4`` the geometry stays
quadratic), their Hessians follow by the chain rule through the map
(:class:`HessianLagrange`), and the normals and the facet measure of a
curved boundary facet are those of the parabola, from scikit-fem's
isoparametric mapping.

The vanishing moment term ``A_h`` of the paper's eq. (4.3) is the C0
interior penalty form of the biharmonic operator,

    <A_h v, w> = int D^2 v : D^2 w dx
               - sum_{e interior} int_e ({{d_nn v}} [[grad w]] + [[grad v]] {{d_nn w}}
                                         - (sigma / h_e) [[grad v]] [[grad w]]) ds.

This module needs scikit-fem (the ``fem`` extra); the solver classes of
:mod:`maesolvers.fem.c0ip` import it when a solve starts.
"""

from __future__ import annotations

import functools
import hashlib
from fractions import Fraction
from itertools import product
from typing import Any

import numpy as np
import scipy.sparse as sp
import skfem
from skfem.element import DiscreteField
from skfem.mapping import MappingAffine

from maesolvers.core.domains import Field
from maesolvers.core.solver import Solution
from maesolvers.fem.functions import solution as fem_solution
from maesolvers.fem.linear import PoissonSolver, poisson


def exponents(dim: int, degree: int) -> np.ndarray:
    """Return the exponents of the monomials of total degree at most ``degree``.

    Parameters
    ----------
    dim
        Number of variables.
    degree
        The largest total degree, at least 0.

    Returns
    -------
    numpy.ndarray
        Shape ``(m, dim)``, ``m`` the binomial coefficient
        ``(degree + dim)`` choose ``dim``, one row per monomial.
    """
    rows = [e for e in product(range(degree + 1), repeat=dim) if sum(e) <= degree]
    return np.array(rows, dtype=int).reshape(-1, dim)


def _rational(x: float) -> Fraction:
    """Round a node coordinate such as 1/3 to the fraction of small denominator it is."""
    return Fraction(float(x)).limit_denominator(1000)


def _inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Invert a square matrix of fractions exactly, by Gauss-Jordan elimination."""
    size = len(matrix)
    rows = [
        [*row, *(Fraction(int(i == j)) for j in range(size))]
        for i, row in enumerate(matrix)
    ]
    for col in range(size):
        pivot = next(r for r in range(col, size) if rows[r][col] != 0)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        head = rows[col][col]
        rows[col] = [x / head for x in rows[col]]
        for r in range(size):
            factor = rows[r][col]
            if r != col and factor != 0:
                rows[r] = [
                    x - factor * y for x, y in zip(rows[r], rows[col], strict=True)
                ]
    return [row[size:] for row in rows]


@functools.cache
def second_derivative_table(
    element: type[skfem.ElementH1],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the second derivatives of a Lagrange element's basis, as monomials.

    A Lagrange basis function of degree ``k`` is the polynomial that is 1 at
    its own node and 0 at the others. Its monomial coefficients are a column
    of the inverse of the Vandermonde matrix at the reference nodes, which
    are rational (``1/3``, ``1/4``, ...), so they are computed exactly, in
    fractions, and rounded once.

    Parameters
    ----------
    element
        A scikit-fem Lagrange element class of full degree ``k``, whose
        ``doflocs`` are its reference nodes in the order of its basis.

    Returns
    -------
    tuple of numpy.ndarray
        The exponents of the monomials of degree at most ``k - 2``, shape
        ``(m, d)``, and the table ``T`` of shape ``(N, d, d, m)``: the
        second derivative ``d^2 phi_i / dX_a dX_b`` of basis function ``i``
        in the reference coordinates is ``sum_j T[i, a, b, j] X^e_j``.

    Raises
    ------
    ValueError
        If the element's nodes are not as many as the monomials of its
        degree (not a full Lagrange element).
    """
    nodes = np.asarray(element.doflocs, dtype=float)
    dim, degree = nodes.shape[1], int(element.maxdeg)
    powers = exponents(dim, degree)
    if len(powers) != len(nodes):
        raise ValueError(
            f"{element.__name__} has {len(nodes)} nodes, not the {len(powers)} "
            f"monomials of degree {degree}: not a full Lagrange element"
        )
    rational = [[_rational(c) for c in node] for node in nodes]
    vandermonde = [[_monomial(node, e) for e in powers.tolist()] for node in rational]
    inverse = _inverse(vandermonde)  # column i: the coefficients of basis i
    lower = exponents(dim, max(degree - 2, 0))
    index = {tuple(e): j for j, e in enumerate(lower.tolist())}
    table = [
        [[[Fraction(0)] * len(lower) for _ in range(dim)] for _ in range(dim)]
        for _ in nodes
    ]
    for m, e in enumerate(powers.tolist()):
        for a, b in product(range(dim), repeat=2):
            reduced = list(e)
            first = reduced[a]
            reduced[a] -= 1
            second = reduced[b]
            reduced[b] -= 1
            if first <= 0 or second <= 0:
                continue
            j = index[tuple(reduced)]
            for i in range(len(nodes)):
                table[i][a][b][j] += inverse[m][i] * first * second
    return lower, np.array(table, dtype=float)


def _monomial(point: list[Fraction], exponent: list[int]) -> Fraction:
    """``prod_a point[a] ** exponent[a]`` in exact arithmetic."""
    out = Fraction(1)
    for x, e in zip(point, exponent, strict=True):
        out *= x**e
    return out


def reference_hessian(element: type, X: np.ndarray, i: int) -> np.ndarray:
    """Return the second derivatives of a Lagrange basis function, reference coordinates.

    Parameters
    ----------
    element
        A scikit-fem Lagrange element class of full degree, as
        :func:`second_derivative_table` takes.
    X
        Reference points, shape ``(d, ...)``.
    i
        The basis function.

    Returns
    -------
    numpy.ndarray
        Shape ``(d, d, ...)``: ``d^2 phi_i / dX_a dX_b`` at each point.
    """
    lower, table = second_derivative_table(element)
    monomials = np.prod(
        np.asarray(X)[None, ...] ** lower.reshape(lower.shape + (1,) * (X.ndim - 1)),
        axis=1,
    )
    return np.einsum("abj,j...->ab...", table[i], monomials)


_MAP_HESSIANS = "_maesolvers_map_hessians"
"""The attribute of an isoparametric mapping under which :func:`map_hessian`
keeps what it computed, one entry per set of reference points and cells."""


def _key(X: np.ndarray, tind: Any) -> tuple[Any, ...]:
    """Return a key for reference points and cells: their shapes and digests."""
    parts: list[Any] = [X.shape, _digest(X)]
    if tind is not None:
        cells = np.asarray(tind)
        parts += [cells.shape, _digest(cells)]
    return tuple(parts)


def _digest(a: np.ndarray) -> str:
    """Return the BLAKE2 digest of an array's bytes, keyed by its dtype."""
    data = np.ascontiguousarray(a)
    return hashlib.blake2b(
        data.tobytes(), digest_size=16, person=data.dtype.str.encode()
    ).hexdigest()


def map_hessian(mapping: Any, X: np.ndarray, tind: Any = None) -> np.ndarray:
    """Return the second derivatives of an isoparametric map at reference points.

    The map of a cell is ``F(X) = sum_i P_i N_i(X)``, ``N_i`` the basis of the
    mesh's own Lagrange element (P2 on a ``MeshTri2``) and ``P_i`` the cell's
    nodes, so ``d^2 F / dX_j dX_k = sum_i P_i d^2 N_i / dX_j dX_k``, through
    :func:`reference_hessian`. On a quadratic cell it is constant, and zero
    on a cell whose edge nodes are the midpoints of its edges. Kept on the
    mapping, since every basis function of an element asks for it at the same
    points.

    Parameters
    ----------
    mapping
        scikit-fem's ``MappingIsoparametric`` of a mesh.
    X
        Reference points, shape ``(d, points)`` for every cell or
        ``(d, cells, points)``, one set per cell of ``tind``.
    tind
        The cells, or None for every cell.

    Returns
    -------
    numpy.ndarray
        Shape ``(d, d, d, cells, points)``: ``out[c, j, k]`` is
        ``d^2 F_c / dX_j dX_k``.
    """
    cache = mapping.__dict__.setdefault(_MAP_HESSIANS, {})
    key = _key(X, tind)
    if key not in cache:
        mesh = mapping.mesh
        nodes = np.asarray(mesh.doflocs, dtype=float)
        dofs = np.asarray(mesh.dofs.element_dofs)
        if tind is not None:
            dofs = dofs[:, tind]
        d = nodes.shape[0]
        width = X.shape[-1]
        out = np.zeros((d, d, d, dofs.shape[1], width))
        for i in range(dofs.shape[0]):
            second = reference_hessian(type(mapping.elem), X, i)
            if X.ndim == 2:
                second = second[:, :, None, :]
            out += nodes[:, dofs[i]][:, None, None, :, None] * second[None]
        cache[key] = out
    return cache[key]


class HessianLagrange:
    """Mixin that gives a scikit-fem Lagrange element its exact second derivatives.

    Listed before the element class (``class P3(HessianLagrange,
    skfem.ElementTriP3)``), it adds ``hess``, the Hessian of each basis
    function in the physical coordinates, to the fields that ``gbasis``
    returns, so that a form reads ``v.hess`` and ``Basis.interpolate``
    returns the Hessian of a finite-element function.

    On a straight-edged cell the Hessian is the reference one, from
    :func:`second_derivative_table`, pulled back by the cell's affine map. On
    a curved cell, the image of the reference cell under an isoparametric map
    ``F`` (a ``MeshTri2``), a basis function is ``phi(x) = Phi(X(x))`` and the
    chain rule gives

        D^2 phi = DF^(-T) (D^2 Phi - sum_c (d phi / dx_c) D^2 F_c) DF^(-1),

    whose second term, the map's own second derivatives
    (:func:`map_hessian`), does not vanish on a curved cell.
    """

    doflocs: np.ndarray
    maxdeg: int

    def reference_hessian(self, X: np.ndarray, i: int) -> np.ndarray:
        """Second derivatives of basis function ``i`` in the reference coordinates.

        Parameters
        ----------
        X
            Reference points, shape ``(d, ...)``.
        i
            The basis function.

        Returns
        -------
        numpy.ndarray
            Shape ``(d, d, ...)``.
        """
        return reference_hessian(type(self), X, i)

    def gbasis(
        self, mapping: Any, X: np.ndarray, i: int, tind: Any = None
    ) -> tuple[DiscreteField]:
        """Basis function ``i`` at the reference points: value, gradient and Hessian."""
        element: Any = super()  # the scikit-fem element after the mixin
        (field,) = element.gbasis(mapping, X, i, tind=tind)
        inverse = mapping.invDF(X, tind)  # d X_i / d x_a, shape (d, d, cells, points)
        reference = self.reference_hessian(X, i)
        if isinstance(mapping, MappingAffine):
            if X.ndim == 2:
                hess = np.einsum("iakl,ijl,jbkl->abkl", inverse, reference, inverse)
            else:
                hess = np.einsum("iakl,ijkl,jbkl->abkl", inverse, reference, inverse)
        else:
            if X.ndim == 2:
                reference = reference[:, :, None, :]
            curvature = np.einsum(
                "ckl,cijkl->ijkl", np.asarray(field.grad), map_hessian(mapping, X, tind)
            )
            hess = np.einsum(
                "iakl,ijkl,jbkl->abkl", inverse, reference - curvature, inverse
            )
        return (DiscreteField(value=np.asarray(field), grad=field.grad, hess=hess),)


class ElementTriP2(HessianLagrange, skfem.ElementTriP2):
    """scikit-fem's quadratic triangle with exact second derivatives."""


class ElementTriP3(HessianLagrange, skfem.ElementTriP3):
    """scikit-fem's cubic triangle with exact second derivatives."""


class ElementTriP4(HessianLagrange, skfem.ElementTriP4):
    """scikit-fem's quartic triangle with exact second derivatives."""


class ElementTetP2(HessianLagrange, skfem.ElementTetP2):
    """scikit-fem's quadratic tetrahedron with exact second derivatives."""


ELEMENTS: dict[tuple[int, int], type[HessianLagrange]] = {
    (2, 2): ElementTriP2,
    (2, 3): ElementTriP3,
    (2, 4): ElementTriP4,
    (3, 2): ElementTetP2,
}
"""The Lagrange element of each dimension and degree; scikit-fem 12 has no
tetrahedron of degree 3 or 4."""


# Matrix kernels on arrays of shape (d, d, ...), the layout of scikit-fem.


def det(h: np.ndarray) -> np.ndarray:
    """Return the determinant of each 2 x 2 or 3 x 3 matrix of ``h``, shape ``(d, d, ...)``."""
    if h.shape[0] == 2:
        return h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]
    return np.einsum("i...,i...->...", h[0], np.cross(h[1], h[2], axis=0))


def cof(h: np.ndarray) -> np.ndarray:
    """Return the cofactor matrix of each 2 x 2 or 3 x 3 matrix of ``h``, shape ``(d, d, ...)``.

    ``cof(A)_ij = (-1)^(i + j) det(A without row i and column j)``, so
    ``cof(A) = det(A) A^(-T)`` and ``d det(A)[B] = cof(A) : B``. In 2D
    ``cof(A) = [[a_22, -a_21], [-a_12, a_11]]``; in 3D its rows are the cross
    products of the other two rows of ``A``.
    """
    if h.shape[0] == 2:
        return np.array([[h[1, 1], -h[1, 0]], [-h[0, 1], h[0, 0]]])
    return np.array(
        [
            np.cross(h[1], h[2], axis=0),
            np.cross(h[2], h[0], axis=0),
            np.cross(h[0], h[1], axis=0),
        ]
    )


def cof_derivative(h: np.ndarray, dh: np.ndarray) -> np.ndarray:
    """Return the derivative of :func:`cof` at ``h`` in the direction ``dh``.

    Linear in ``dh``: ``cof(dh)`` in 2D, where ``cof`` is linear; in 3D the
    rows ``dh_j x h_k + h_j x dh_k`` for the cyclic ``(i, j, k)``.
    """
    if h.shape[0] == 2:
        return cof(dh)
    rows = []
    for j, k in ((1, 2), (2, 0), (0, 1)):
        rows.append(np.cross(dh[j], h[k], axis=0) + np.cross(h[j], dh[k], axis=0))
    return np.array(rows)


def _normal_flux(n: Any, matrix: np.ndarray, vector: Any) -> np.ndarray:
    """``n . (matrix vector)`` at every point: shapes ``(d, ...)``, ``(d, d, ...)``."""
    return np.einsum("i...,ij...,j...->...", n, matrix, vector)


def flux_derivative(h: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Return the derivative of ``n^T cof(h)`` in ``h``, shape ``(d, d, d, ...)``.

    ``out[a, b, c]`` is the ``c`` component of ``n^T cof_derivative(h,
    E_ab)``, with ``E_ab`` the matrix unit, so that ``n^T
    cof_derivative(h, dh) = sum_ab dh_ab out[a, b]`` for every ``dh``: the
    Jacobian forms contract it with a trial function's Hessian instead of
    evaluating :func:`cof_derivative` for every pair of basis functions.
    """
    d = h.shape[0]
    out = np.empty((d, d, d, *h.shape[2:]))
    for a, b in product(range(d), repeat=2):
        unit = np.zeros_like(h)
        unit[a, b] = 1.0
        out[a, b] = np.einsum("i...,ij...->j...", n, cof_derivative(h, unit))
    return out


# The forms. A field of the current iterate comes in through w, interpolated on
# the same quadrature points: "u" on cells and boundary facets, "u0" and "u1"
# on the two sides of the interior facets, whose normal w.n points out of
# side 0 for both bases.


@skfem.LinearForm
def _cell_residual(v: Any, w: Any) -> np.ndarray:
    return (w["f"] - det(w["u"].hess)) * v


@skfem.LinearForm
def _inner_residual(v: Any, w: Any) -> np.ndarray:
    mean = 0.5 * (cof(w["u0"].hess) + cof(w["u1"].hess))
    jump = w["u0"].grad - w["u1"].grad
    return _normal_flux(w.n, mean, jump) * v


@skfem.LinearForm
def _outer_residual(v: Any, w: Any) -> np.ndarray:
    misfit = w["u"] - w["g"]
    flux = _normal_flux(w.n, cof(w["u"].hess), v.grad)
    return -flux * misfit + w["sigma"] / w["he"] * misfit * v


# In the Jacobian forms the parts of the iterate that do not depend on the
# basis functions come in precomputed: "cof" on the cells; on an interior facet
# "flux", n^T {{cof}}, and "varied", the derivative of n^T cof . jump / 2 on the
# trial function's side (flux_derivative contracted with the jump); on a
# boundary facet "flux", n^T cof, and "varied", flux_derivative times the
# misfit u - g.


@skfem.BilinearForm
def _cell_jacobian(du: Any, v: Any, w: Any) -> np.ndarray:
    return -np.einsum("ij...,ij...->...", w["cof"], du.hess) * v


def _inner_jacobian(sign: float) -> skfem.BilinearForm:
    """Return the interior-facet Jacobian for trial functions of one side.

    ``sign`` is ``+1`` for side 0 and ``-1`` for side 1, the sign of the
    side's gradient in the jump.
    """

    @skfem.BilinearForm
    def form(du: Any, v: Any, w: Any) -> np.ndarray:
        first = sign * np.einsum("i...,i...->...", w["flux"], du.grad)
        second = np.einsum("ij...,ij...->...", w["varied"], du.hess)
        return (first + second) * v

    return form


@skfem.BilinearForm
def _outer_jacobian(du: Any, v: Any, w: Any) -> np.ndarray:
    varied = np.einsum("ijk...,ij...,k...->...", w["varied"], du.hess, v.grad)
    flux = np.einsum("i...,i...->...", w["flux"], v.grad)
    return -varied - flux * du + w["sigma"] / w["he"] * du * v


@skfem.BilinearForm
def _cell_moment(du: Any, v: Any, w: Any) -> np.ndarray:
    return np.einsum("ij...,ij...->...", du.hess, v.hess)


def _inner_moment(trial: float, test: float) -> skfem.BilinearForm:
    """Return the interior-facet part of ``A_h`` for trial and test functions of given sides.

    ``trial`` and ``test`` are ``+1`` for side 0 and ``-1`` for side 1, the
    sign of the side's normal derivative in the jump.
    """

    @skfem.BilinearForm
    def form(du: Any, v: Any, w: Any) -> np.ndarray:
        n = w.n
        jump_u = trial * np.einsum("i...,i...->...", du.grad, n)
        jump_v = test * np.einsum("i...,i...->...", v.grad, n)
        mean_u = 0.5 * _normal_flux(n, du.hess, n)
        mean_v = 0.5 * _normal_flux(n, v.hess, n)
        penalty = w["sigma"] / w["he"] * jump_u * jump_v
        return penalty - mean_u * jump_v - jump_u * mean_v

    return form


def _facet_diameters(mesh: skfem.Mesh, facets: np.ndarray) -> np.ndarray:
    """Return each facet's diameter, the longest distance between two of its vertices.

    On a ``MeshTri2`` a curved facet is the arc of a parabola between its
    two vertices. On an arc whose tangent turns by less than a quarter turn
    the distance from one point to a second grows as the second moves away
    along the arc, so no two points are further apart than its end points:
    its diameter is the chord, which this returns. The boundary edges of
    :func:`~maesolvers.fem.disk_mesh` span at most ``60`` degrees of the
    circle, and their parabolas turn by about as much.
    """
    corners = np.asarray(mesh.p)[:, np.asarray(mesh.facets)[:, facets]]  # (d, k, m)
    longest = np.zeros(len(facets))
    for a, b in product(range(corners.shape[1]), repeat=2):
        if a < b:
            longest = np.maximum(
                longest, np.linalg.norm(corners[:, a] - corners[:, b], axis=0)
            )
    return longest


def _trace(basis: Any, x: np.ndarray) -> Any:
    """Evaluate the finite-element function ``x`` at the quadrature points, with ``hess``."""
    return basis.interpolate(x)


def _points(x: Any) -> np.ndarray:
    """scikit-fem's global coordinates, shape ``(d, ...)``, as points ``(..., d)``."""
    return np.moveaxis(np.asarray(x), 0, -1)


class Discretization:
    """The C0 interior penalty equations of one problem on one mesh.

    Parameters
    ----------
    mesh
        An affine mesh of triangles or tetrahedra, or a ``MeshTri2`` of
        quadratic triangles, such as ``domain_mesh(disk, n, curved=True)``;
        for degrees 3 and 4 on a ``MeshTri2`` the vertices of each cell must
        be in increasing order, as scikit-fem's ``MeshTri`` sorts them (the
        two degrees of freedom of an edge are oriented by them).
    degree
        The degree ``k`` of the Lagrange elements, in :data:`ELEMENTS`.
    penalty
        The penalty ``sigma`` of the boundary and, in :meth:`moment`, of the
        interior facets.
    f
        The right-hand side, read at the cells' quadrature points.
    g
        The Dirichlet data, read at the boundary facets' quadrature points.
    poisson_solver
        The ``solver`` of :meth:`poisson`'s linear solve, one of
        :data:`~maesolvers.fem.linear.POISSON_SOLVERS`.
    poisson_rtol
        The ``rtol`` of that solve.

    Attributes
    ----------
    basis : skfem.CellBasis
        The Lagrange elements, with Hessians, on the cells.
    inner : tuple of skfem.InteriorFacetBasis
        The same on the interior facets, seen from side 0 and side 1.
    outer : skfem.FacetBasis
        The same on the boundary facets.
    poisson_report : dict or None
        The ``report`` of the last :meth:`poisson` solve
        (:func:`maesolvers.fem.poisson`), None before the first.
    newton_reports : list of dict
        One report per Newton system solved iteratively, appended by
        :meth:`C0IP.solve_linear <maesolvers.fem.C0IP.solve_linear>`; empty
        while every system is solved directly.

    Raises
    ------
    TypeError
        For a mesh that is neither affine nor a ``MeshTri2``, such as the
        curved tetrahedra of a ``MeshTet2``.
    ValueError
        For a degree without an element in the mesh's dimension, or a
        degree above 2 on a ``MeshTri2`` whose cells' vertices are not in
        increasing order.
    """

    def __init__(
        self,
        mesh: skfem.Mesh,
        degree: int,
        penalty: float,
        f: Field,
        g: Field,
        *,
        poisson_solver: PoissonSolver = "auto",
        poisson_rtol: float = 1e-10,
    ) -> None:
        if not mesh.affine and not isinstance(mesh, skfem.MeshTri2):
            raise TypeError(
                "the C0 interior penalty method needs a mesh of affine "
                "(straight-edged) cells or a MeshTri2 of quadratic triangles, "
                f"got {type(mesh).__name__}"
            )
        element = ELEMENTS.get((mesh.dim(), degree))
        if element is None:
            raise ValueError(
                f"no Lagrange element of degree {degree} in {mesh.dim()}D; the "
                f"degrees are {sorted(k for d, k in ELEMENTS if d == mesh.dim())}"
            )
        if (
            not mesh.affine
            and degree > 2
            and not np.all(np.diff(np.asarray(mesh.t), axis=0) > 0)
        ):
            raise ValueError(
                f"degree {degree} on a MeshTri2 needs the vertices of each cell "
                "in increasing order, which orient the degrees of freedom of its "
                "edges; build the mesh from a MeshTri, which sorts them"
            )
        elem: Any = element()  # a skfem.Element, through the mixin's second base
        cell_order, facet_order = 2 * degree + 2, 3 * degree
        self.degree = degree
        self.penalty = float(penalty)
        self.basis = skfem.Basis(mesh, elem, intorder=cell_order)
        dofs = self.basis.dofs
        self.inner = tuple(
            skfem.InteriorFacetBasis(
                mesh, elem, intorder=facet_order, side=side, dofs=dofs
            )
            for side in (0, 1)
        )
        self.outer = skfem.FacetBasis(mesh, elem, intorder=facet_order, dofs=dofs)
        self.source = f
        self.data = g
        self.f = np.asarray(f(_points(self.basis.global_coordinates())), dtype=float)
        self.g = np.asarray(g(_points(self.outer.global_coordinates())), dtype=float)
        width = self.inner[0].X.shape[-1]
        self.inner_he = np.repeat(
            _facet_diameters(mesh, self.inner[0].find)[:, None], width, axis=1
        )
        self.outer_he = np.repeat(
            _facet_diameters(mesh, self.outer.find)[:, None],
            self.outer.X.shape[-1],
            axis=1,
        )
        self._moment: sp.csr_matrix | None = None
        self.poisson_solver: PoissonSolver = poisson_solver
        self.poisson_rtol = poisson_rtol
        self.poisson_report: dict[str, Any] | None = None
        self.newton_reports: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        """The number of degrees of freedom, every one an unknown."""
        return int(self.basis.N)

    def interpolate(self, field: Field) -> np.ndarray:
        """Return the Lagrange interpolant of a field: its values at the nodes."""
        return np.asarray(field(np.asarray(self.basis.doflocs).T), dtype=float)

    def rhs(self) -> np.ndarray:
        """Return ``f`` at the nodes (the discrete equations read it at quadrature points)."""
        return self.interpolate(self.source)

    def poisson(self) -> np.ndarray:
        """Return the solution of ``laplace u = d f^(1/d)``, ``u = g`` at the boundary nodes.

        Through :func:`maesolvers.fem.poisson` in the scheme's elements, with
        ``poisson_solver`` and ``poisson_rtol``; ``f`` is read at the cells'
        quadrature points and clipped at 0. The solve's report is kept in
        ``poisson_report``.
        """
        d = self.basis.mesh.dim()

        def source(x: np.ndarray) -> np.ndarray:
            return d * np.maximum(np.asarray(self.source(x), dtype=float), 0.0) ** (
                1 / d
            )

        report: dict[str, Any] = {}
        x = poisson(
            self.basis,
            source,
            self.data,
            solver=self.poisson_solver,
            rtol=self.poisson_rtol,
            report=report,
        )
        self.poisson_report = report
        return x

    def residual(self, x: np.ndarray) -> np.ndarray:
        """Return ``<F_h(x), v>`` for every basis function ``v``.

        Parameters
        ----------
        x
            The degrees of freedom of the iterate.

        Returns
        -------
        numpy.ndarray
            Shape ``(size,)``.
        """
        u = _trace(self.basis, x)
        out = _cell_residual.assemble(self.basis, u=u, f=self.f)
        u0, u1 = (_trace(b, x) for b in self.inner)
        out = out + _inner_residual.assemble(self.inner[0], u0=u0, u1=u1)
        ub = _trace(self.outer, x)
        out = out + _outer_residual.assemble(
            self.outer, u=ub, g=self.g, he=self.outer_he, sigma=self.penalty
        )
        return np.asarray(out)

    def jacobian(self, x: np.ndarray) -> sp.csr_matrix:
        """Return the Jacobian of :meth:`residual` at ``x``, rows the test functions.

        Parameters
        ----------
        x
            The degrees of freedom of the iterate.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape ``(size, size)``.
        """
        u = _trace(self.basis, x)
        out = _cell_jacobian.assemble(self.basis, cof=cof(u.hess))
        u0, u1 = (_trace(b, x) for b in self.inner)
        n = np.asarray(self.inner[0].normals)
        mean = 0.5 * (cof(u0.hess) + cof(u1.hess))
        flux = np.einsum("i...,ij...->j...", n, mean)
        jump = np.asarray(u0.grad - u1.grad)
        for side, sign, iterate in ((0, 1.0, u0), (1, -1.0, u1)):
            varied = 0.5 * np.einsum(
                "ijk...,k...->ij...", flux_derivative(iterate.hess, n), jump
            )
            out = out + _inner_jacobian(sign).assemble(
                self.inner[side], self.inner[0], flux=flux, varied=varied
            )
        ub = _trace(self.outer, x)
        n = np.asarray(self.outer.normals)
        misfit = np.asarray(ub) - self.g
        out = out + _outer_jacobian.assemble(
            self.outer,
            flux=np.einsum("i...,ij...->j...", n, cof(ub.hess)),
            varied=flux_derivative(ub.hess, n) * misfit,
            he=self.outer_he,
            sigma=self.penalty,
        )
        return sp.csr_matrix(out)

    def moment(self) -> sp.csr_matrix:
        """Return the matrix of ``A_h``, the C0 interior penalty biharmonic form.

        Assembled once per discretisation.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape ``(size, size)``, symmetric.
        """
        if self._moment is None:
            out = _cell_moment.assemble(self.basis)
            for (trial, s), (test, t) in product(enumerate((1.0, -1.0)), repeat=2):
                out = out + _inner_moment(s, t).assemble(
                    self.inner[trial],
                    self.inner[test],
                    he=self.inner_he,
                    sigma=self.penalty,
                )
            self._moment = sp.csr_matrix(out)
        return self._moment

    def solution(self, x: np.ndarray, info: dict[str, Any] | None = None) -> Solution:
        """Return the finite-element function of ``x`` as a solver's Solution.

        Through :func:`maesolvers.fem.solution`, with every degree of freedom
        counted as an unknown. After a :meth:`poisson` solve, ``info`` gains
        ``"poisson"``, its ``poisson_report``, and after a Newton system
        solved iteratively ``"newton_solves"``, its ``newton_reports`` as a
        tuple.
        """
        if self.poisson_report is not None:
            info = {**(info or {}), "poisson": dict(self.poisson_report)}
        if self.newton_reports:
            solves = tuple(dict(report) for report in self.newton_reports)
            info = {**(info or {}), "newton_solves": solves}
        return fem_solution(self.basis, x, unknowns=self.size, info=info)
