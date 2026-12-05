"""The Argyris element in scaled local coordinates, and the forms of fourth-order methods.

The Argyris element is the conforming ``C^1`` triangle of degree 5: at each
vertex the value, the gradient and the Hessian, and at each edge's midpoint
the normal derivative, 21 degrees of freedom (Ciarlet 1978, Section 2.2).
scikit-fem's ``ElementTriArgyris`` has these degrees of freedom, but builds
each cell's basis from the monomials of the global coordinates, whose
Vandermonde matrix grows worse conditioned as the cell shrinks: the L2
projection of the quintic ``x^5 - 2 x^2 y^3 + y + 0.5``, which lies in the
space, misses it by ``5.30e-6`` in L2 at ``n = 64``, an error that grows about
like ``h^-5`` (``benchmarks/feng_neilan_element.csv``;
``benchmarks/feng_neilan.md``, Finding 1). :class:`ArgyrisElement` builds the
same space from the monomials of the cell's own scaled coordinates
``(x - c) / s``, ``c`` the centroid and ``s`` the longest edge, and misses it
by ``1.24e-13``.

The forms here are those of a Galerkin method in ``H^2`` for the
Monge-Ampere operator: the bi-Laplacian, the Laplacian, the load, the normal
derivative on the boundary, ``det D^2 u_h`` tested against the basis and its
derivative, the cofactor form; and the L2 projection of Dirichlet data onto
the degrees of freedom that fix the trace on an axis-aligned boundary.
:func:`argyris_solution` turns an Argyris function into a solver's
:class:`~maesolvers.core.solver.Solution`.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.sparse as sp
import skfem
from scipy.sparse.linalg import spsolve

from maesolvers.core.domains import Field, HessianField
from maesolvers.core.solver import Solution
from maesolvers.fem.functions import _field, _Locator

_DEGREE = 5
"""The degree of the Argyris polynomials."""

_MONOMIALS = tuple(
    (a, b) for a in range(_DEGREE + 1) for b in range(_DEGREE + 1) if a + b <= _DEGREE
)
"""The exponents of the monomials of degree at most 5, in scikit-fem's order."""

_DERIVATIVES = tuple(
    diff for k in range(3) for diff in itertools.product(range(2), repeat=k)
)
"""The derivatives the element evaluates: the value, the gradient, the Hessian."""


def _derivative_table(diff: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate each monomial by ``diff``: its coefficient and its monomial.

    ``d^diff (x^a y^b) = c x^(a - dx) y^(b - dy)``; returns ``c`` per monomial
    (0 where the derivative vanishes) and the index of ``(a - dx, b - dy)``.
    """
    dx = sum(1 for d in diff if d == 0)
    dy = len(diff) - dx
    index = {m: k for k, m in enumerate(_MONOMIALS)}
    coefficient = np.zeros(len(_MONOMIALS))
    target = np.zeros(len(_MONOMIALS), dtype=np.intp)
    for k, (a, b) in enumerate(_MONOMIALS):
        if a >= dx and b >= dy:
            coefficient[k] = np.prod(np.arange(a - dx + 1, a + 1)) * np.prod(
                np.arange(b - dy + 1, b + 1)
            )
            target[k] = index[a - dx, b - dy]
    return coefficient, target


_TABLES = {diff: _derivative_table(diff) for diff in _DERIVATIVES}
""":func:`_derivative_table` of every derivative the element evaluates."""

ORDER = {"u": 0, "u_x": 1, "u_y": 1, "u_xx": 2, "u_xy": 2, "u_yy": 2, "u_n": 1}
"""The order of the derivative each degree of freedom of the element takes."""

NODAL = ("u", "u_x", "u_y", "u_xx", "u_xy", "u_yy")
"""The degrees of freedom at each vertex, in the order of ``basis.nodal_dofs``."""


class ArgyrisElement(skfem.ElementTriArgyris):
    """The Argyris element, its cell bases in scaled local coordinates.

    The degrees of freedom and their global orientation are scikit-fem's
    ``ElementTriArgyris``: per vertex ``u``, ``u_x``, ``u_y``, ``u_xx``,
    ``u_xy``, ``u_yy``, per edge the normal derivative ``u_n`` at its
    midpoint, the normal the rotated edge from its lower to its higher
    vertex index, outward on the boundary. Each cell's basis is a quintic in
    ``((x - c) / s, (y - c_y) / s)``, ``c`` the cell's centroid and ``s`` its
    longest edge, so that the matrix that maps the coefficients to the
    degrees of freedom stays well conditioned as the mesh is refined.

    An instance builds the bases of one mesh, on first use, and keeps them;
    using it on a second mesh raises ValueError. Make one per basis, as
    :func:`argyris_basis` does.
    """

    def __init__(self) -> None:
        super().__init__()
        self._mesh: skfem.Mesh | None = None
        self._centre = np.zeros((2, 0))
        self._scale = np.zeros(0)
        self._coefficients = np.zeros((0, len(_MONOMIALS), len(_MONOMIALS)))

    def _prepare(self, mesh: skfem.Mesh) -> None:
        """Build the cells' coefficient matrices on ``mesh``, or check it is the same."""
        if self._mesh is not None:
            if mesh is not self._mesh:
                raise ValueError(
                    "an ArgyrisElement holds the bases of one mesh; make one per mesh"
                )
            return
        corners = np.asarray(mesh.p, dtype=float)[:, np.asarray(mesh.t)]
        edges = corners[:, [1, 2, 0], :] - corners
        self._centre = corners.mean(axis=1)
        self._scale = np.sqrt(np.sum(edges**2, axis=0)).max(axis=0)
        self._pbasis_init(self.maxdeg, self.dim, self.derivatives, self.tensorial_basis)
        self._coefficients = np.linalg.inv(self._eval_dofs(mesh))
        self.V = self._coefficients
        self._mesh = mesh

    def gdof(self, F: Mapping[tuple[int, ...], Any], w: Mapping[str, Any], i: int):
        """Degree of freedom ``i`` of the monomials ``F`` read in local coordinates.

        scikit-fem's ``_eval_dofs`` calls it with the vertices, midpoints and
        normals of every cell in ``w``; the monomials are evaluated at the
        local coordinates of those points, and a derivative of order ``k``
        is divided by ``s^k``, the chain rule of ``(x - c) / s``.
        """
        s = self._scale
        local = dict(w)
        local["v"] = (np.asarray(w["v"]) - self._centre[None]) / s
        local["e"] = (np.asarray(w["e"]) - self._centre[None]) / s

        def scaled(function: Any, order: int) -> Any:
            return lambda *x: function(*x) / s**order

        local_F = {diff: scaled(f, len(diff)) for diff, f in F.items()}
        return super().gdof(local_F, local, i)

    def gbasis(
        self,
        mapping: Any,
        X: np.ndarray,
        i: int,
        tind: np.ndarray | None = None,
    ) -> tuple[skfem.DiscreteField]:
        """Basis function ``i`` and its first and second derivatives at ``X``.

        Parameters
        ----------
        mapping
            The mesh's affine mapping.
        X
            Reference points, shape ``(2, q)`` for every cell or
            ``(2, cells, q)`` per cell.
        i
            The local index of the basis function, 0 to 20.
        tind
            The cells, all by default.

        Returns
        -------
        tuple of skfem.DiscreteField
            One field with ``value`` of shape ``(cells, q)``, ``grad`` of
            shape ``(2, cells, q)`` and ``hess`` of shape ``(2, 2, cells, q)``.
        """
        self._prepare(mapping.mesh)
        if tind is None:
            tind = np.arange(mapping.mesh.t.shape[1])
        x = mapping.F(X, tind=tind)
        s = self._scale[tind][:, None]
        xi = (x[0] - self._centre[0, tind][:, None]) / s
        eta = (x[1] - self._centre[1, tind][:, None]) / s
        xp, yp = [np.ones_like(xi)], [np.ones_like(eta)]
        for _ in range(_DEGREE):
            xp.append(xp[-1] * xi)
            yp.append(yp[-1] * eta)
        monomials = np.stack([xp[a] * yp[b] for a, b in _MONOMIALS])
        coefficients = self._coefficients[tind, :, i]
        fields: list[np.ndarray] = []
        for k in range(3):
            out = np.zeros((2,) * k + xi.shape)
            for diff in itertools.product(range(2), repeat=k):
                factor, target = _TABLES[diff]
                weights = np.zeros_like(coefficients)
                live = factor != 0.0
                weights[:, target[live]] = coefficients[:, live] * factor[live]
                out[diff] = np.einsum("tm,mtq->tq", weights, monomials) / s**k
            fields.append(out)
        return (skfem.DiscreteField(value=fields[0], grad=fields[1], hess=fields[2]),)


def argyris_basis(mesh: skfem.Mesh, intorder: int = 11) -> skfem.CellBasis:
    """Return the Argyris elements on a mesh of triangles.

    Parameters
    ----------
    mesh
        An affine mesh of triangles, such as
        :func:`~maesolvers.fem.box_mesh` returns.
    intorder
        The degree of the polynomials the cell quadrature integrates
        exactly; 11 integrates ``det D^2 u_h v_h`` of quintics exactly.

    Returns
    -------
    skfem.CellBasis
        On a new :class:`ArgyrisElement`.

    Raises
    ------
    TypeError
        For a mesh of other cells, or one that is not affine.
    """
    if not isinstance(mesh, skfem.MeshTri1) or not mesh.affine:
        raise TypeError(
            "argyris_basis needs an affine mesh of triangles, got "
            f"{type(mesh).__name__}"
        )
    return skfem.Basis(mesh, ArgyrisElement(), intorder=intorder)


def boundary_basis(basis: skfem.CellBasis, intorder: int = 12) -> skfem.FacetBasis:
    """Return the basis of ``basis``'s element on the mesh's boundary facets.

    Parameters
    ----------
    basis
        The cell basis, whose element it shares.
    intorder
        The degree of the polynomials the facet quadrature integrates
        exactly; 12 integrates the product of two quintics and a quadratic.

    Returns
    -------
    skfem.FacetBasis
    """
    mesh = basis.mesh
    return skfem.FacetBasis(
        mesh, basis.elem, facets=mesh.boundary_facets(), intorder=intorder
    )


def dof_scale(basis: skfem.CellBasis, h: float) -> np.ndarray:
    """Return ``h^-k`` for each degree of freedom, ``k`` the order of its derivative.

    The basis function of a degree of freedom of order ``k`` is of size
    ``h^k``, so the degree of freedom is this factor times an unknown of the
    size of the function's values, the degree of freedom times ``h^k``. A
    system in those unknowns, ``D A D`` for ``D`` the diagonal of these
    factors, is equilibrated: the bi-Laplacian of the Argyris element
    otherwise mixes entries ``(laplace phi_i, laplace phi_j)`` of sizes
    ``h^(k_i + k_j - 2)``, from ``h^-2`` to ``h^2``.

    Parameters
    ----------
    basis
        Argyris elements.
    h
        The mesh size.

    Returns
    -------
    numpy.ndarray
        Shape ``(basis.N,)``.
    """
    scale = np.ones(basis.N)
    nodal = np.asarray(basis.nodal_dofs)
    for k, name in enumerate(NODAL):
        scale[nodal[k]] = h ** -ORDER[name]
    scale[np.asarray(basis.facet_dofs)[0]] = h ** -ORDER["u_n"]
    return scale


def trace_dofs(basis: skfem.CellBasis) -> np.ndarray:
    """Return the degrees of freedom that fix the function on the boundary.

    On a boundary edge the function is the quintic of the value and the
    first and second derivatives along the edge at its two ends. On an
    edge parallel to ``x`` those are ``u``, ``u_x``, ``u_xx``, on one
    parallel to ``y`` ``u``, ``u_y``, ``u_yy``; at a corner of a box both.
    The normal derivatives, ``u_xy`` and the edges' ``u_n`` are free.

    Parameters
    ----------
    basis
        Argyris elements on a mesh whose boundary edges are parallel to the
        axes, such as a box's.

    Returns
    -------
    numpy.ndarray
        The sorted indices.

    Raises
    ------
    ValueError
        If a boundary edge is not parallel to an axis.
    """
    mesh = basis.mesh
    ends = np.asarray(mesh.facets)[:, mesh.boundary_facets()]
    p = np.asarray(mesh.p, dtype=float)
    delta = np.abs(p[:, ends[1]] - p[:, ends[0]])
    along_x = delta[1] <= 1e-12 * delta[0]
    along_y = delta[0] <= 1e-12 * delta[1]
    if not np.all(along_x | along_y):
        raise ValueError("trace_dofs needs boundary edges parallel to the axes")
    nodal = {name: np.asarray(basis.nodal_dofs)[k] for k, name in enumerate(NODAL)}
    x_vertices = np.unique(ends[:, along_x])
    y_vertices = np.unique(ends[:, along_y])
    fixed = [
        nodal["u"][np.union1d(x_vertices, y_vertices)],
        nodal["u_x"][x_vertices],
        nodal["u_xx"][x_vertices],
        nodal["u_y"][y_vertices],
        nodal["u_yy"][y_vertices],
    ]
    return np.unique(np.concatenate(fixed))


def _points(w: Any) -> np.ndarray:
    """Return the quadrature points of a form, shape ``(..., 2)``."""
    return np.moveaxis(np.asarray(w.x), 0, -1)


def project_trace(
    facets: skfem.FacetBasis, g: Field, trace: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Project Dirichlet data onto the trace degrees of freedom in L2 on the boundary.

    Minimises ``int_dOmega (u_h - g)^2`` over the degrees of freedom
    ``trace`` (:func:`trace_dofs`); it reads ``g`` at the facets'
    quadrature points only, so it needs no derivative of the data, and
    reproduces data that are polynomials of degree 5 along each edge.

    Parameters
    ----------
    facets
        The basis on the boundary facets (:func:`boundary_basis`).
    g
        The Dirichlet data.
    trace
        The degrees of freedom to set.
    scale
        :func:`dof_scale`, which equilibrates the projection.

    Returns
    -------
    numpy.ndarray
        The values of the degrees of freedom ``trace``.
    """

    @skfem.BilinearForm
    def mass(u, v, w):
        return u * v

    @skfem.LinearForm
    def data(v, w):
        return g(_points(w)) * v

    d = scale[trace]
    matrix = sp.csr_array(mass.assemble(facets))[trace][:, trace]
    rhs = np.asarray(data.assemble(facets))[trace]
    scaled = sp.diags_array(d) @ matrix @ sp.diags_array(d)
    return d * np.asarray(spsolve(sp.csc_array(scaled), d * rhs))


def biharmonic(basis: skfem.CellBasis) -> sp.csr_array:
    """Assemble ``(laplace w, laplace v)``.

    Parameters
    ----------
    basis
        ``H^2``-conforming elements, such as :func:`argyris_basis`.

    Returns
    -------
    scipy.sparse.csr_array
        Row ``i``, column ``j``: ``(laplace phi_j, laplace phi_i)``.
    """

    @skfem.BilinearForm
    def form(u, v, w):
        return (u.hess[0, 0] + u.hess[1, 1]) * (v.hess[0, 0] + v.hess[1, 1])

    return sp.csr_array(form.assemble(basis))


def stiffness(basis: skfem.CellBasis) -> sp.csr_array:
    """Assemble ``(grad w, grad v)``, the Laplacian of the Poisson start.

    Parameters
    ----------
    basis
        ``H^1``-conforming elements.

    Returns
    -------
    scipy.sparse.csr_array
    """

    @skfem.BilinearForm
    def form(u, v, w):
        return u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]

    return sp.csr_array(form.assemble(basis))


def load(basis: skfem.CellBasis, source: Field) -> np.ndarray:
    """Assemble ``(source, v)`` by the basis's quadrature.

    Parameters
    ----------
    basis
        Any elements.
    source
        A field.

    Returns
    -------
    numpy.ndarray
        Shape ``(basis.N,)``.
    """

    @skfem.LinearForm
    def form(v, w):
        return source(_points(w)) * v

    return np.asarray(form.assemble(basis))


def normal_derivatives(facets: skfem.FacetBasis, weight: Field | None) -> np.ndarray:
    """Assemble ``<weight, d v / d nu>`` on the boundary, ``nu`` the outward normal.

    Parameters
    ----------
    facets
        The basis on the boundary facets (:func:`boundary_basis`).
    weight
        A field on the boundary, or None for ``1``.

    Returns
    -------
    numpy.ndarray
        Shape ``(N,)``, ``N`` the size of the cell basis.
    """

    @skfem.LinearForm
    def form(v, w):
        flux = v.grad[0] * w.n[0] + v.grad[1] * w.n[1]
        return flux if weight is None else weight(_points(w)) * flux

    return np.asarray(form.assemble(facets))


def monge_ampere_vector(basis: skfem.CellBasis, dofs: np.ndarray) -> np.ndarray:
    """Assemble ``(det D^2 u_h, v)`` for the function of ``dofs``.

    Parameters
    ----------
    basis
        ``H^2``-conforming elements.
    dofs
        Shape ``(basis.N,)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(basis.N,)``.
    """

    @skfem.LinearForm
    def form(v, w):
        h = w.uh.hess
        return (h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]) * v

    return np.asarray(form.assemble(basis, uh=basis.interpolate(dofs)))


def monge_ampere_matrix(basis: skfem.CellBasis, dofs: np.ndarray) -> sp.csr_array:
    """Assemble the derivative of :func:`monge_ampere_vector`, ``(cof D^2 u_h : D^2 w, v)``.

    In 2D ``cof D^2 u : D^2 w = u_yy w_xx - u_xy w_xy - u_yx w_yx + u_xx w_yy``.

    Parameters
    ----------
    basis
        ``H^2``-conforming elements.
    dofs
        Shape ``(basis.N,)``: the function at which to differentiate.

    Returns
    -------
    scipy.sparse.csr_array
        Row ``i``, column ``j``: ``(cof D^2 u_h : D^2 phi_j, phi_i)``; not
        symmetric.
    """

    @skfem.BilinearForm
    def form(u, v, w):
        h = w.uh.hess
        return (
            h[1, 1] * u.hess[0, 0]
            - h[0, 1] * u.hess[1, 0]
            - h[1, 0] * u.hess[0, 1]
            + h[0, 0] * u.hess[1, 1]
        ) * v

    return sp.csr_array(form.assemble(basis, uh=basis.interpolate(dofs)))


def _evaluate(
    basis: skfem.CellBasis, dofs: np.ndarray, x: np.ndarray, cells: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Value and Hessian at ``x[i]`` of the polynomial of the function on ``cells[i]``.

    Returns shapes ``(m,)`` and ``(m, 2, 2)``.
    """
    reference = basis.mapping.invF(x.T[:, :, None], tind=cells)
    value = np.zeros(len(x))
    hess = np.zeros((len(x), 2, 2))
    for i in range(basis.Nbfun):
        phi = basis.elem.gbasis(basis.mapping, reference, i, tind=cells)[0]
        weight = dofs[basis.element_dofs[i, cells]]
        value += weight * np.asarray(phi)[:, 0]
        hess += weight[:, None, None] * np.moveaxis(np.asarray(phi.hess)[..., 0], -1, 0)
    return value, hess


def argyris_solution(
    basis: skfem.CellBasis,
    dofs: np.ndarray,
    *,
    unknowns: int | None = None,
    info: Mapping[str, Any] | None = None,
) -> Solution:
    """Return an Argyris function as the Solution of a solver's ``finalize``.

    The fields, which :class:`~maesolvers.core.result.Result` takes over:

    - ``nodes``: the mesh vertices, shape ``(M, 2)``;
    - ``values``: the function there, its ``u`` degrees of freedom;
    - ``node_hessian``: its Hessian there, its ``u_xx``, ``u_xy`` and
      ``u_yy`` degrees of freedom, which the Argyris element shares between
      the cells around a vertex, so the Hessian is continuous there;
    - ``interior``: the vertices off the mesh's boundary;
    - ``u`` and ``hessian``: the cell's quintic and its Hessian at any
      point, continued past the mesh from the nearest boundary cell.

    Parameters
    ----------
    basis
        Argyris elements (:func:`argyris_basis`).
    dofs
        Shape ``(basis.N,)``: the degrees of freedom; copied.
    unknowns
        The number of unknowns of the method; by default every degree of
        freedom.
    info
        Method-specific entries for ``Result.info``.

    Returns
    -------
    Solution

    Raises
    ------
    TypeError
        For another element.
    ValueError
        If ``dofs`` does not match the basis.
    """
    if not isinstance(basis.elem, skfem.ElementTriArgyris):
        raise TypeError(
            f"argyris_solution needs Argyris elements, got {type(basis.elem).__name__}"
        )
    dofs = np.array(dofs, dtype=float)
    if dofs.shape != (basis.N,):
        raise ValueError(
            f"dofs must have shape ({basis.N},), the basis's size, got {dofs.shape}"
        )
    dofs.setflags(write=False)
    mesh = basis.mesh
    locator = _Locator(mesh)
    nodal = np.asarray(basis.nodal_dofs)
    uxx, uxy, uyy = (dofs[nodal[k]] for k in (3, 4, 5))
    node_hessian = np.stack(
        [np.stack([uxx, uxy], axis=-1), np.stack([uxy, uyy], axis=-1)], axis=-2
    )
    interior = np.ones(mesh.p.shape[1], dtype=bool)
    interior[mesh.boundary_nodes()] = False
    hessian: HessianField = _field(
        locator, lambda x, cells: _evaluate(basis, dofs, x, cells)[1], (2, 2)
    )
    return Solution(
        u=_field(locator, lambda x, cells: _evaluate(basis, dofs, x, cells)[0], ()),
        hessian=hessian,
        nodes=np.asarray(mesh.p, dtype=float).T,
        values=dofs[nodal[0]],
        node_hessian=node_hessian,
        interior=interior,
        unknowns=int(basis.N) if unknowns is None else unknowns,
        info=dict(info or {}),
    )
