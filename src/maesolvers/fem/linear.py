"""Linear finite-element solves: the Poisson equation.

The Poisson equation is the start of the Monge-Ampere iterations, as in the
finite-difference family: ``laplace u = d f^(1/d)`` (``2 sqrt(f)`` in 2D)
with the Dirichlet data, and the linear model problem the finite-element
infrastructure is checked on (``benchmarks/fem_poisson.md``).
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import skfem
from scipy.sparse.linalg import LinearOperator, cg, spilu, spsolve
from skfem.models import laplace

from maesolvers.core._params import positive
from maesolvers.core.domains import Field

PoissonSolver = Literal["auto", "direct", "cg-jacobi", "cg-ilu"]
"""The type of :func:`poisson`'s ``solver``."""

POISSON_SOLVERS: tuple[str, ...] = ("auto", "direct", "cg-jacobi", "cg-ilu")
"""The values of :func:`poisson`'s ``solver``: ``"auto"`` picks one of the others."""

DIRECT_LIMIT = 100_000
"""The most degrees of freedom of a 3D basis that ``solver="auto"`` solves directly.

Above it ``"auto"`` takes conjugate gradients: SciPy's direct solve of P2 on
the unit cube at ``n = 32``, ``2.7e5`` degrees of freedom, had not finished
when its run was stopped (``benchmarks/fem_poisson.md``, Finding 4). Every 3D
receipt before the iterative solve, up to P2 at ``n = 20`` (68921 degrees of
freedom), lies below it, so ``"auto"`` solves those as they were solved.
"""

_ILU_DROP_TOL = 1e-2
"""Drop tolerance of the incomplete LU of ``solver="cg-ilu"``.

Smaller tolerances keep more of the factors and save conjugate gradient
steps, but SciPy's incomplete LU of P2 on the unit cube then takes far
longer to compute than the steps it saves.
"""

_ILU_FILL = 4.0
"""Fill factor of that incomplete LU: at most four times the matrix's nonzeros."""

_MAX_STEPS: int | None = None
"""The most conjugate gradient steps; None for SciPy's ten times the unknowns."""


def poisson(
    basis: skfem.CellBasis,
    source: Field,
    boundary: Field,
    *,
    solver: PoissonSolver = "auto",
    rtol: float = 1e-10,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Solve ``laplace u = source`` on the mesh, ``u = boundary`` on its boundary.

    The Galerkin solution in the basis: ``int grad u . grad v = -int source v``
    for every ``v`` of the basis that vanishes on the mesh's boundary, with
    the boundary degrees of freedom set to ``boundary`` at their locations
    (the nodal interpolant of the data). ``source`` is integrated by the
    basis's quadrature.

    The linear system, symmetric and positive definite, is solved by SciPy:
    ``"direct"`` by its sparse direct solver (SuperLU), ``"cg-jacobi"`` and
    ``"cg-ilu"`` by conjugate gradients from zero, preconditioned by the
    inverse of the diagonal or by an incomplete LU factorisation
    (``spilu``, with no pivoting and a symmetric fill-reducing order). The
    incomplete LU drops entries by size, so its factors are not each
    other's transposes and the guarantee of conjugate gradients, which
    needs a symmetric preconditioner, does not hold for it; the iteration
    still stops only at ``rtol``. ``"auto"``, the default, is ``"direct"``
    in 2D and up to :data:`DIRECT_LIMIT` degrees of freedom in 3D, and
    ``"cg-jacobi"`` above it (``benchmarks/fem_poisson.md``, Finding 4).

    On a curved boundary the mesh's boundary is a polygon, and ``boundary``
    is read on it: at the vertices, on the curve, and for degree 2 at the
    edges' midpoints, inside the domain. That is exact when ``boundary`` is
    the solution itself continued inside, as for the catalogue problems
    whose data come from their exact solution. When it is not (T8's
    ``g = 0``), the solution of the polygon's problem differs from the
    domain's by order ``h^2``, and for degree 2 its Hessian by order 1 on
    the cells along the boundary (``benchmarks/fem_poisson.md``, Finding 2).
    That is the straight-edged mesh: isoparametric P2 on a curved mesh
    (``domain_mesh(disk, n, curved=True)``) reads ``boundary`` on the curve
    at every boundary degree of freedom, and removes both.

    Parameters
    ----------
    basis
        Lagrange elements on a mesh, such as
        :func:`~maesolvers.fem.lagrange_basis` returns, isoparametric P2 on
        a ``MeshTri2`` among them.
    source
        The right-hand side, a :data:`~maesolvers.core.domains.Field`.
    boundary
        The Dirichlet data, a :data:`~maesolvers.core.domains.Field` read at
        the boundary degrees of freedom.
    solver
        The solve of the linear system, one of :data:`POISSON_SOLVERS`.
    rtol
        Positive; conjugate gradients stop when the residual of the system
        is at most ``rtol`` times its right-hand side, in the Euclidean
        norm. The error of the solution can be larger, by up to the
        condition number of the system. The direct solve ignores it.
    report
        A dict, or None. If given, it is updated with the solve used:
        ``solver``, with ``"auto"`` resolved; for conjugate gradients also
        ``rtol``, ``iterations``, ``converged`` and ``residual``, the
        relative residual of the solution returned, computed anew from it.
        SciPy stops on the residual its recursion updates, which drifts from
        the true one by rounding, so ``converged`` can hold with ``residual``
        a little above ``rtol``.

    Returns
    -------
    numpy.ndarray
        Shape ``(basis.N,)``: the degrees of freedom of the solution.

    Raises
    ------
    ValueError
        For an unknown ``solver`` or an ``rtol`` that is not positive.

    Warns
    -----
    RuntimeWarning
        When conjugate gradients stop at the most steps (ten times the
        unknowns) above ``rtol``; the solution is their last iterate.
    """
    if solver not in POISSON_SOLVERS:
        raise ValueError(f"solver must be one of {POISSON_SOLVERS}, got {solver!r}")
    rtol = positive("rtol", rtol)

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
    b = rhs[free] - stiffness[free][:, fixed] @ x[fixed]
    chosen = _resolve(basis, solver)
    if chosen == "direct":
        x[free] = np.asarray(spsolve(inner, b))
        entries: dict[str, Any] = {"solver": chosen}
    else:
        x[free], entries = _conjugate_gradients(inner, b, chosen, rtol)
    if report is not None:
        report.update(entries)
    return x


def _resolve(basis: skfem.CellBasis, solver: str) -> str:
    """``solver``, or for ``"auto"`` the direct solve in 2D and up to the limit in 3D."""
    if solver != "auto":
        return solver
    if basis.mesh.dim() < 3 or basis.N <= DIRECT_LIMIT:
        return "direct"
    return "cg-jacobi"


def _conjugate_gradients(
    matrix: sp.csr_array, b: np.ndarray, solver: str, rtol: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve by preconditioned conjugate gradients from zero; return the solution and its report."""
    if solver == "cg-jacobi":
        diagonal = np.asarray(matrix.diagonal(), dtype=float)
        preconditioner: Any = sp.diags_array(1.0 / diagonal).tocsr()
    else:
        ilu = spilu(
            sp.csc_matrix(matrix),
            drop_tol=_ILU_DROP_TOL,
            fill_factor=_ILU_FILL,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        preconditioner = LinearOperator(matrix.shape, ilu.solve)
    steps = 0

    def count(_: np.ndarray) -> None:
        nonlocal steps
        steps += 1

    x, info = cg(
        matrix,
        b,
        rtol=rtol,
        atol=0.0,
        maxiter=_MAX_STEPS,
        M=preconditioner,
        callback=count,
    )
    x = np.asarray(x)
    scale = float(np.linalg.norm(b))
    residual = float(np.linalg.norm(b - matrix @ x)) / scale if scale else 0.0
    converged = info == 0
    if not converged:
        warnings.warn(
            f"conjugate gradients ({solver}) stopped after {steps} steps at a "
            f"relative residual of {residual:.3g}, above rtol = {rtol:g}; the "
            "Poisson solution is their last iterate",
            RuntimeWarning,
            stacklevel=3,
        )
    return x, {
        "solver": solver,
        "rtol": rtol,
        "iterations": steps,
        "converged": converged,
        "residual": residual,
    }
