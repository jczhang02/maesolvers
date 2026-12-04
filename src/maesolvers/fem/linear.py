"""Linear finite-element solves: the Poisson equation.

The Poisson equation is the start of the Monge-Ampere iterations, as in the
finite-difference family: ``laplace u = d f^(1/d)`` (``2 sqrt(f)`` in 2D)
with the Dirichlet data, and the linear model problem the finite-element
infrastructure is checked on (``benchmarks/fem_poisson.md``).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import skfem
from scipy.sparse.linalg import spsolve
from skfem.models import laplace

from maesolvers.core.domains import Field


def poisson(basis: skfem.CellBasis, source: Field, boundary: Field) -> np.ndarray:
    """Solve ``laplace u = source`` on the mesh, ``u = boundary`` on its boundary.

    The Galerkin solution in the basis: ``int grad u . grad v = -int source v``
    for every ``v`` of the basis that vanishes on the mesh's boundary, with
    the boundary degrees of freedom set to ``boundary`` at their locations
    (the nodal interpolant of the data). ``source`` is integrated by the
    basis's quadrature; the linear system is solved by SciPy's sparse direct
    solver.

    On a curved boundary the mesh's boundary is a polygon: the boundary
    degrees of freedom of degree 2 at the edges' midpoints lie inside the
    domain, on the chords, and ``boundary`` is read there. That is exact
    when ``boundary`` is the solution itself continued inside, as for the
    catalogue problems whose data come from their exact solution, and costs
    an error of order ``h^2`` when it is not (T8's ``g = 0``,
    ``benchmarks/fem_poisson.md``).

    Parameters
    ----------
    basis
        Lagrange elements on a mesh, such as
        :func:`~maesolvers.fem.lagrange_basis` returns.
    source
        The right-hand side, a :data:`~maesolvers.core.domains.Field`.
    boundary
        The Dirichlet data, a :data:`~maesolvers.core.domains.Field` read at
        the boundary degrees of freedom.

    Returns
    -------
    numpy.ndarray
        Shape ``(basis.N,)``: the degrees of freedom of the solution.
    """

    @skfem.LinearForm
    def load(v, w):
        return -source(np.moveaxis(w.x, 0, -1)) * v

    stiffness = sp.csr_array(laplace.assemble(basis))
    rhs = np.asarray(load.assemble(basis))
    fixed = np.asarray(basis.get_dofs().flatten())
    free = np.setdiff1d(np.arange(len(rhs)), fixed)
    x = np.zeros(len(rhs))
    x[fixed] = boundary(np.asarray(basis.doflocs)[:, fixed].T)
    inner = stiffness[free][:, free]
    x[free] = spsolve(inner, rhs[free] - stiffness[free][:, fixed] @ x[fixed])
    return x
