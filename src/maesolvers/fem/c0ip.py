"""The C0 interior penalty method: a finite-element scheme, its iteration and the preset.

Brenner-Gudi-Neilan-Sung 2011 (2D) and Brenner-Neilan 2012 (3D) discretise
``det D^2 u = f`` with continuous Lagrange elements whose discrete
linearisation is Nitsche's method for the linearised operator
``-div(cof(D^2 u) grad .)``, and solve the discrete equations by Newton's
method from a start that the vanishing moment regularisation
``-eps laplace^2 u + det D^2 u = f`` supplies, ``eps`` taken down to 0.

Composed as the finite-difference solvers are (ADR 0004): the scheme
:class:`C0IP` (mesh, elements, residual, Jacobian and the biharmonic form of
the regularisation), the iteration :class:`MomentNewton` (Newton's method on
``eps A_h u + F_h(u) = 0`` for each ``eps`` of a schedule), and the preset
:class:`FEC0IP`, which builds the scheme from flat parameters.

Importing this module needs numpy and scipy only; scikit-fem, in the ``fem``
extra, is imported when a scheme discretises a problem, which raises an
ImportError that names the extra without it.
"""

# No `from __future__ import annotations` here: jsonargparse reads the field types
# of the dataclasses below (ADR 0005), and with postponed annotations it cannot
# evaluate those of the preset (see the note in maesolvers.classical.iterations).

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast, get_args

import numpy as np
import scipy.sparse as sp

from maesolvers.classical.iterations import SchemeIteration
from maesolvers.classical.schemes import Scheme
from maesolvers.core._params import boolean, floats, integer, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.callbacks import Callback
from maesolvers.core.domains import Box, Disk, Field
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, Trace

DEGREES: dict[int, tuple[int, ...]] = {2: (2, 3, 4), 3: (2,)}
"""The element degrees of :class:`C0IP` in each dimension: scikit-fem 12 has
Lagrange triangles up to degree 4 and tetrahedra up to degree 2."""

PENALTIES: dict[int, float] = {2: 100.0, 3: 150.0}
"""The papers' penalty ``sigma`` in each dimension: Brenner-Gudi-Neilan-Sung
2011 in 2D, Brenner-Neilan 2012 in 3D."""

SCHEDULES: dict[int, tuple[float, ...]] = {
    2: (1e-2, 1e-4, 1e-6, 0.0),
    3: (1e-1, 1e-3, 1e-5, 1e-7, 0.0),
}
"""The papers' schedule of the vanishing moment parameter in each dimension."""

PoissonSolve = Literal["auto", "direct", "cg-jacobi", "cg-ilu"]
"""The solves of the Poisson start, :func:`maesolvers.fem.poisson`'s ``solver``;
spelled out here, since :mod:`maesolvers.fem.linear` needs scikit-fem."""

NewtonSolve = Literal["direct", "gmres-lu"]
"""The solves of the Newton systems, :class:`C0IP`'s ``newton_solver``."""

GMRES_RESTART = 10
"""Krylov vectors GMRES keeps between restarts, under ``"gmres-lu"``.

SciPy's GMRES ends a cycle when the preconditioned residual meets the
tolerance, and checks the true residual only then; a second cycle tightens
the first's target where the two differ (``benchmarks/c0ip.md``, Finding 6).
"""

GMRES_STEPS = 30
"""The most GMRES steps of one Newton system, three cycles: with the complete
factors as the preconditioner GMRES took two to four on average and at most
14 in the whole solves of Finding 6, and more mean poor factors."""

ACCEPT = 100.0
"""A GMRES solution is kept up to a relative residual of ``ACCEPT`` times
``newton_rtol``: at the end of a stage the right-hand side, the residual of
the equations, is at the rounding level, where GMRES cannot always reach
``newton_rtol`` itself."""


def _discretization_module() -> Any:
    """Import :mod:`maesolvers.fem.penalty`, or raise an ImportError naming the extra."""
    try:
        import skfem  # noqa: F401
    except ImportError as error:
        from maesolvers.fem import HINT

        raise ImportError(HINT) from error
    from maesolvers.fem import penalty

    return penalty


@dataclass(frozen=True, kw_only=True)
class C0IP(Scheme):
    """The C0 interior penalty scheme of Brenner-Gudi-Neilan-Sung 2011.

    Continuous Lagrange elements of degree ``k`` on the mesh
    :func:`~maesolvers.fem.domain_mesh` makes of the domain, and the
    discrete equations of the paper's eq. (2.7) (eq. (3.10) of Brenner-Neilan
    2012 in 3D): the residual ``(f - det D^2 u_h) v`` on the cells, the jump
    of ``{{cof D^2 u_h}} grad u_h`` across the interior facets, and Nitsche's
    terms for the Dirichlet data on the boundary facets, with the penalty
    ``sigma / h_e`` (``h_e`` the facet's diameter). Every degree of freedom
    is an unknown; the data enter weakly. See
    :mod:`maesolvers.fem.penalty` for the forms.

    The grid an iteration receives from :meth:`discretize` is a
    :class:`~maesolvers.fem.penalty.Discretization`; the unknowns are its
    degrees of freedom.

    On a disk the cells are straight by default, so the mesh covers the
    inscribed polygon and the data are read on it; with ``curved=True``
    each boundary cell's outer edge is the parabola through three points of
    the circle (``domain_mesh(disk, n, curved=True)``), the elements are
    mapped by the cells' quadratic maps, isoparametric for ``k = 2``, and
    the Hessians, normals and facet measures follow the curved cells.

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box (``h = 1/n`` on the unit
        box, ADR 0001), at least 1: each square or cube cell split into
        triangles or tetrahedra on a box, rings ``2 R / n`` apart on a disk
        (:func:`~maesolvers.fem.domain_mesh`).
    degree
        The degree ``k`` of the elements: 2, 3 or 4 in 2D, 2 in 3D. The
        paper's analysis needs ``k >= 3``; its tables also print ``k = 2``.
    penalty
        The penalty ``sigma``, positive, or None for the papers' value in
        the problem's dimension (:data:`PENALTIES`: ``100`` in 2D, ``150`` in
        3D).
    curved
        Whether a disk's boundary cells follow the circle (True) or are
        straight-edged (False, the default). The geometry is quadratic at
        every degree, so for ``k = 3`` and ``4`` the elements are of higher
        degree than the map. A box's mesh is the same either way.
    poisson_solver
        The linear solve of the Poisson start (:meth:`poisson`), the
        ``solver`` of :func:`maesolvers.fem.poisson`: ``"auto"``, the
        default, is the sparse direct solve in 2D and up to ``1e5`` degrees
        of freedom in 3D and conjugate gradients with a Jacobi preconditioner
        above; ``"direct"``, ``"cg-jacobi"`` or ``"cg-ilu"`` choose one. The
        Newton steps solve as ``newton_solver`` says, whatever it is. A
        result started from the Poisson solution records the solve in
        ``info["poisson"]``.
    poisson_rtol
        Positive; the relative residual at which conjugate gradients stop.
    newton_solver
        The linear solve of each Newton step (:meth:`solve_linear`):
        ``"direct"``, the default, SciPy's SuperLU in COLAMD order, or
        ``"gmres-lu"``, SciPy's GMRES preconditioned by SuperLU's factors of
        the Jacobian in the minimum degree order of ``A^T + A`` without
        pivoting. A result with a system solved by GMRES records each such
        solve in ``info["newton_solves"]``.
    newton_rtol
        Positive; the relative residual at which GMRES stops.

    Raises
    ------
    ValueError
        On construction, for ``n`` below 1, a degree outside 2 to 4, a
        penalty, ``poisson_rtol`` or ``newton_rtol`` that is not positive,
        or an unknown ``poisson_solver`` or ``newton_solver``.
    TypeError
        On construction, for a ``curved`` that is not a bool.
    """

    domains: ClassVar[tuple[type, ...]] = (Box, Disk)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...]] = (2, 3)

    n: int = 32
    degree: int = 2
    penalty: float | None = None
    curved: bool = False
    poisson_solver: PoissonSolve = "auto"
    poisson_rtol: float = 1e-10
    newton_solver: NewtonSolve = "direct"
    newton_rtol: float = 1e-10

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 1))
        degree = integer("degree", self.degree, 2)
        if degree > max(DEGREES[2]):
            raise ValueError(f"degree must be 2, 3 or 4, got {degree}")
        object.__setattr__(self, "degree", degree)
        if self.penalty is not None:
            object.__setattr__(self, "penalty", positive("penalty", self.penalty))
        object.__setattr__(self, "curved", boolean("curved", self.curved))
        if self.poisson_solver not in get_args(PoissonSolve):
            raise ValueError(
                f"poisson_solver must be one of {get_args(PoissonSolve)}, "
                f"got {self.poisson_solver!r}"
            )
        rtol = positive("poisson_rtol", self.poisson_rtol)
        object.__setattr__(self, "poisson_rtol", rtol)
        if self.newton_solver not in get_args(NewtonSolve):
            raise ValueError(
                f"newton_solver must be one of {get_args(NewtonSolve)}, "
                f"got {self.newton_solver!r}"
            )
        rtol = positive("newton_rtol", self.newton_rtol)
        object.__setattr__(self, "newton_rtol", rtol)

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a Dirichlet problem on a box or disk the degree runs on.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
            True for a 2D or 3D ``Box`` or a ``Disk`` with a ``Dirichlet``
            boundary, when :data:`DEGREES` has the degree in the problem's
            dimension.
        """
        return (
            isinstance(problem.domain, self.domains)
            and isinstance(problem.boundary, self.boundaries)
            and self.degree in DEGREES.get(problem.dim, ())
        )

    def discretize(self, problem: Problem) -> Any:
        """Mesh the domain and set up the elements and the data.

        The mesh is ``domain_mesh(problem.domain, n, curved=curved)``: on a
        disk with ``curved=True``, a ``MeshTri2`` whose boundary cells follow
        the circle.

        Parameters
        ----------
        problem
            A problem the scheme supports.

        Returns
        -------
        maesolvers.fem.penalty.Discretization

        Raises
        ------
        ImportError
            Without scikit-fem; the message names the ``fem`` extra.
        """
        penalty = _discretization_module()
        from maesolvers.fem.meshes import domain_mesh

        boundary = cast(Dirichlet, problem.boundary)
        mesh = domain_mesh(problem.domain, self.n, curved=self.curved)
        sigma = PENALTIES[problem.dim] if self.penalty is None else self.penalty
        return penalty.Discretization(
            mesh,
            self.degree,
            sigma,
            f_of_x(problem),
            boundary.g,
            poisson_solver=self.poisson_solver,
            poisson_rtol=self.poisson_rtol,
        )

    def rhs(self, grid: Any) -> np.ndarray:
        """Return ``f`` at the nodes of the elements.

        The equations read ``f`` at the cells' quadrature points, never at the
        nodes, so a right-hand side that is infinite at a vertex (T3, T28)
        is no obstacle; this is the value the scheme interface asks for.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.rhs()

    def residual(self, grid: Any, v: np.ndarray) -> np.ndarray:
        """Return the residual ``<F_h(v), phi_i>`` for every basis function ``phi_i``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The degrees of freedom.

        Returns
        -------
        numpy.ndarray
        """
        return grid.residual(v)

    def jacobian(self, grid: Any, v: np.ndarray) -> sp.csr_matrix:
        """Return the Jacobian of :meth:`residual` at ``v``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The degrees of freedom.

        Returns
        -------
        scipy.sparse.csr_matrix
        """
        return grid.jacobian(v)

    def moment(self, grid: Any) -> sp.csr_matrix:
        """Return the matrix of ``A_h``, the vanishing moment term of the regularisation.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric.
        """
        return grid.moment()

    def interpolate(self, grid: Any, field: Field) -> np.ndarray:
        """Return the degrees of freedom of the Lagrange interpolant of a field.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        field
            A function of points of shape ``(..., d)``.

        Returns
        -------
        numpy.ndarray
        """
        return grid.interpolate(field)

    def poisson(self, grid: Any) -> np.ndarray:
        """Return the Poisson start: ``laplace u = d f^(1/d)`` with the Dirichlet data.

        The start of the finite-difference Newton solvers, in the elements
        (:func:`maesolvers.fem.poisson`): its Laplacian is that of a solution
        with ``f`` spread evenly over the eigenvalues of the Hessian, and it
        meets the data at the boundary nodes, where the papers' ``|x|^2``
        does not. Its linear system is solved as ``poisson_solver`` says.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        return grid.poisson()

    def solve_linear(
        self, grid: Any, matrix: sp.spmatrix, rhs: np.ndarray
    ) -> np.ndarray:
        """Solve a Newton system ``matrix x = rhs`` as ``newton_solver`` says.

        :class:`MomentNewton` calls it for each step (the scheme owns the
        linear solve, as for :class:`~maesolvers.classical.iterations.Newton`).
        ``"direct"`` factors the matrix with SciPy's SuperLU in COLAMD order,
        with partial pivoting, as every Newton step did before the option.
        ``"gmres-lu"`` factors it with SuperLU in the minimum degree order of
        ``A^T + A`` (``MMD_AT_PLUS_A``) with the diagonal as the pivot
        wherever it is nonzero (``diag_pivot_thresh=0``), and runs SciPy's
        GMRES from zero, restarted every :data:`GMRES_RESTART` steps and at
        most :data:`GMRES_STEPS` in all, with these factors as the
        preconditioner on the left, until the residual is at most
        ``newton_rtol`` times ``rhs`` in the Euclidean norm. The order
        suits the symmetric pattern of the C0 interior penalty matrices but
        not partial pivoting, whose row exchanges spoil it; without them the
        factors can be inaccurate, and GMRES corrects them, as iterative
        refinement does after the static pivoting of SuperLU_DIST
        (``benchmarks/c0ip.md``, Finding 6).

        A GMRES solution whose relative residual, computed anew, is above
        :data:`ACCEPT` times ``newton_rtol``, or a factorisation that finds
        the matrix exactly singular, are set aside with a RuntimeWarning and
        the system solved directly. Each solve under ``"gmres-lu"`` appends to the grid's
        ``newton_reports`` a dict with ``iterations``, the GMRES steps,
        ``residual``, the relative residual of the GMRES solution (NaN when
        the factorisation failed), and ``direct``, whether the system was
        then solved directly.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        matrix
            The Jacobian, square and sparse.
        rhs
            The right-hand side.

        Returns
        -------
        numpy.ndarray
            The solution.

        Raises
        ------
        RuntimeError
            From the direct solve, for an exactly singular matrix.

        Warns
        -----
        RuntimeWarning
            When ``"gmres-lu"`` falls back on the direct solve.
        """
        if self.newton_solver == "direct":
            return _sparse_solve(matrix, rhs)
        x, report = _gmres_lu(matrix, rhs, self.newton_rtol)
        grid.newton_reports.append(report)
        return x

    def solution(self, grid: Any, v: np.ndarray) -> Solution:
        """Return the finite-element function as the solution fields of the result.

        Through :func:`maesolvers.fem.solution`: the mesh vertices as the
        nodes, and for ``k = 2`` the Hessian, constant on each cell and
        averaged at the vertices. After a :meth:`poisson` solve on the grid,
        its ``info["poisson"]`` reports that solve: ``solver``, and for
        conjugate gradients ``rtol``, ``iterations``, ``converged`` and
        ``residual`` (the ``report`` of :func:`maesolvers.fem.poisson`).
        After a Newton system solved by ``"gmres-lu"``, its
        ``info["newton_solves"]`` holds the report of each such solve, in
        order (:meth:`solve_linear`).

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The degrees of freedom.

        Returns
        -------
        Solution
        """
        return grid.solution(v)


class _MomentScheme(Protocol):
    """The scheme methods :class:`MomentNewton` calls: those its ``requires`` names."""

    def residual(self, grid: Any, v: np.ndarray) -> np.ndarray: ...
    def jacobian(self, grid: Any, v: np.ndarray) -> sp.spmatrix: ...
    def moment(self, grid: Any) -> sp.spmatrix: ...
    def interpolate(self, grid: Any, field: Field) -> np.ndarray: ...
    def poisson(self, grid: Any) -> np.ndarray: ...


def _squared_norm(x: np.ndarray) -> np.ndarray:
    """``|x|^2``, the papers' first iterate."""
    return np.sum(np.asarray(x, dtype=float) ** 2, axis=-1)


def _sparse_solve(matrix: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
    """Solve with SuperLU in its default column order, COLAMD.

    The minimum degree order of ``A^T + A`` suits the symmetric pattern but
    not SuperLU's partial pivoting: on T2 at ``n = 64`` it took 18 times as
    long to factor, with six times the fill (benchmarks/c0ip.md).
    """
    from scipy.sparse.linalg import splu

    return splu(sp.csc_matrix(matrix), permc_spec="COLAMD").solve(rhs)


def _unpivoted_lu(matrix: sp.csc_matrix) -> Any:
    """SuperLU's factors in the minimum degree order of ``A^T + A``.

    The pivots are the diagonal wherever it is nonzero (``diag_pivot_thresh=0``).
    """
    from scipy.sparse.linalg import splu

    return splu(
        matrix,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )


def _gmres_lu(
    matrix: sp.spmatrix, rhs: np.ndarray, rtol: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve by GMRES preconditioned by the unpivoted factors, or directly if it fails.

    Returns the solution and the report :meth:`C0IP.solve_linear` describes.
    """
    from scipy.sparse.linalg import LinearOperator, gmres

    a = sp.csc_matrix(matrix)
    scale = float(np.linalg.norm(rhs))
    steps = 0
    try:
        factors = _unpivoted_lu(a)
    except RuntimeError as error:  # exactly singular
        residual = float("nan")
        reason = f"the factorisation without pivoting failed ({error})"
    else:

        def count(_: float) -> None:
            nonlocal steps
            steps += 1

        x, _ = gmres(
            a,
            rhs,
            rtol=rtol,
            atol=0.0,
            restart=GMRES_RESTART,
            maxiter=GMRES_STEPS // GMRES_RESTART,
            M=LinearOperator(a.shape, factors.solve),
            callback=count,
            callback_type="pr_norm",
        )
        x = np.asarray(x)
        residual = float(np.linalg.norm(rhs - a @ x)) / scale if scale else 0.0
        if residual <= ACCEPT * rtol:
            return x, {"iterations": steps, "residual": residual, "direct": False}
        reason = (
            f"GMRES stopped after {steps} steps at a relative residual of "
            f"{residual:.3g}, above {ACCEPT:g} newton_rtol = {ACCEPT * rtol:g}"
        )
    warnings.warn(
        f"{reason}; the Newton system is solved directly",
        RuntimeWarning,
        stacklevel=3,
    )
    x = _sparse_solve(matrix, rhs)
    return x, {"iterations": steps, "residual": residual, "direct": True}


def _solve_step(
    scheme: object, grid: Any, matrix: sp.spmatrix, rhs: np.ndarray
) -> np.ndarray:
    """Solve a Newton system by the scheme's ``solve_linear``, or by SuperLU."""
    solve_linear = getattr(scheme, "solve_linear", None)
    if solve_linear is None:
        return _sparse_solve(matrix, rhs)
    return solve_linear(grid, matrix, rhs)


@dataclass(frozen=True, kw_only=True)
class MomentNewton(SchemeIteration):
    """Newton's method continued in the vanishing moment parameter ``eps``.

    The iteration of Brenner-Gudi-Neilan-Sung 2011, Section 4: for each
    ``eps`` of ``epsilons`` in turn, Newton's method on

        eps A_h u + F_h(u) = 0,

    the paper's eq. (4.3), with ``A_h`` the scheme's :meth:`C0IP.moment` and
    ``F_h`` its :meth:`C0IP.residual`, each stage from the last iterate of
    the one before. The step is the full Newton step of eq. (4.4), without
    damping. With the last ``eps`` 0, the default, the final stage solves
    the scheme's equations, whatever the path to them.

    The first stage starts from the Poisson solution of
    :meth:`C0IP.poisson` by default. The papers start from ``|x|^2``
    (``start="quadratic"``); from there the full Newton step diverges at
    ``n = 16`` already on a quadratic ``u`` (``benchmarks/c0ip.md``,
    Finding 1).

    A stage stops when the step is small,
    ``max |du| <= tol * max(1, max |u|)``, or after ``max_iter`` steps; a
    stage that does not converge hands its last iterate on. The run stops
    early, as diverged, when a linear solve fails or gives a step that is
    not finite.

    Each Newton system is solved by the scheme's
    ``solve_linear(grid, matrix, rhs)`` where it has that method
    (:meth:`C0IP.solve_linear`, whose ``newton_solver`` chooses the solve),
    and by SciPy's SuperLU in COLAMD order otherwise.

    Parameters
    ----------
    scheme
        A scheme with ``residual(grid, v)``, its sparse
        ``jacobian(grid, v)``, the sparse ``moment(grid)``,
        ``interpolate(grid, field)`` and ``poisson(grid)``, such as
        :class:`C0IP`.
    max_iter
        Most Newton steps in each stage, at least 1.
    tol
        Positive tolerance on the relative step.
    epsilons
        The schedule of ``eps``, one or more numbers at least 0, or None
        for the papers' schedule in the problem's dimension
        (:data:`SCHEDULES`: ``1e-2, 1e-4, 1e-6, 0`` in 2D,
        ``1e-1, 1e-3, 1e-5, 1e-7, 0`` in 3D).
    start
        The first iterate: ``"poisson"``, the scheme's Poisson solution, or
        ``"quadratic"``, the interpolant of ``|x|^2`` of the papers.

    Raises
    ------
    ValueError
        On construction, for an ``eps`` below 0 or an unknown start.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = (
        "residual",
        "jacobian",
        "moment",
        "interpolate",
        "poisson",
    )

    max_iter: int = 20
    tol: float = 1e-10
    epsilons: tuple[float, ...] | None = None
    start: Literal["poisson", "quadratic"] = "poisson"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.epsilons is not None:
            epsilons = floats("epsilons", self.epsilons)
            if not epsilons or min(epsilons) < 0.0:
                raise ValueError(
                    f"epsilons must be one or more numbers >= 0, got {epsilons}"
                )
            object.__setattr__(self, "epsilons", epsilons)
        if self.start not in ("poisson", "quadratic"):
            raise ValueError(
                f"start must be 'poisson' or 'quadratic', got {self.start!r}"
            )

    @property
    def _scheme(self) -> _MomentScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_MomentScheme, self.scheme)

    def schedule(self, problem: Problem) -> tuple[float, ...]:
        """Return ``epsilons``, or the papers' schedule in the problem's dimension.

        Parameters
        ----------
        problem
            The problem.

        Returns
        -------
        tuple of float
        """
        if self.epsilons is not None:
            return self.epsilons
        return SCHEDULES.get(problem.dim, SCHEDULES[2])

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Return the first iterate: the Poisson start or the interpolant of ``|x|^2``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
        """
        if self.start == "quadratic":
            return self._scheme.interpolate(context, _squared_norm)
        return self._scheme.poisson(context)

    def newton_step(
        self, context: Any, iterate: np.ndarray, epsilon: float
    ) -> tuple[np.ndarray, float] | None:
        """One Newton step on ``eps A_h u + F_h(u) = 0``.

        Parameters
        ----------
        context
            The scheme's grid.
        iterate
            The current unknowns; not modified.
        epsilon
            The regularisation parameter ``eps``.

        Returns
        -------
        tuple or None
            The next unknowns and the relative step
            ``max |du| / max(1, max |u|)`` at them, or None when the linear
            solve fails or the step is not finite.
        """
        residual = self._scheme.residual(context, iterate)
        jacobian = self._scheme.jacobian(context, iterate)
        if epsilon:
            moment = self._scheme.moment(context)
            residual = residual + epsilon * (moment @ iterate)
            jacobian = jacobian + epsilon * moment
        try:
            step = _solve_step(self.scheme, context, jacobian, -residual)
        except RuntimeError:  # an exactly singular matrix
            return None
        if not np.all(np.isfinite(step)):
            return None
        new = iterate + step
        scale = max(1.0, float(np.max(np.abs(new))))
        return new, float(np.max(np.abs(step))) / scale

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One Newton step at the last ``eps`` of the schedule.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        iterate
            The current unknowns.

        Returns
        -------
        tuple or None
            As :meth:`newton_step`.
        """
        return self.newton_step(context, iterate, self.schedule(problem)[-1])

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether the relative Newton step is at most ``tol``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The relative step.

        Returns
        -------
        bool
        """
        return measure <= self.tol

    def run(
        self, problem: Problem, context: Any, callbacks: Sequence[Callback]
    ) -> Trace[np.ndarray]:
        """Run Newton's method at each ``eps`` of the schedule in turn.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            Each gets ``on_step_end`` with ``{"update": value}`` after every
            Newton step, of every stage.

        Returns
        -------
        Trace
            ``iterations`` and ``history`` cover every stage; ``converged``
            is that of the last stage. ``info["stages"]`` lists each stage's
            ``epsilon``, ``iterations`` and ``converged``, and
            ``info["stop"]`` is ``"converged"``, ``"max_iter"`` (the last
            stage ran out of steps) or ``"diverged"``.
        """
        iterate = self.initial_guess(problem, context)
        history: list[float] = []
        stages: list[dict[str, Any]] = []
        stop = "converged"
        for epsilon in self.schedule(problem):
            done, steps = False, 0
            while steps < self.max_iter:
                stepped = self.newton_step(context, iterate, epsilon)
                if stepped is None:
                    stop = "diverged"
                    break
                iterate, measure = stepped
                steps += 1
                history.append(measure)
                for callback in callbacks:
                    callback.on_step_end(self, len(history), {self.measure: measure})
                if self.converged(problem, context, measure):
                    done = True
                    break
            stages.append({"epsilon": epsilon, "iterations": steps, "converged": done})
            if stop == "diverged":
                break
        converged = stop != "diverged" and stages[-1]["converged"]
        if stop != "diverged" and not converged:
            stop = "max_iter"
        info = {"stages": tuple(stages), "stop": stop}
        return Trace(iterate, len(history), converged, tuple(history), info)


# A preset lists its mixin before the iteration, as the classical presets do
# (maesolvers.classical.presets): a type checker sees MomentNewton as the
# mixin's base, while at run time the base is empty, so the mixin does not copy
# the iteration's fields and their defaults.
if TYPE_CHECKING:
    _IterationBase = MomentNewton
else:

    class _IterationBase:
        """Empty at run time; a type checker sees MomentNewton."""


@dataclass(frozen=True, kw_only=True)
class _C0IPPreset(_IterationBase):
    """The fields and support of a preset on :class:`C0IP`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = C0IP.domains
    boundaries: ClassVar[tuple[type, ...]] = C0IP.boundaries
    dims: ClassVar[tuple[int, ...] | None] = C0IP.dims

    scheme: C0IP = field(init=False, repr=False)
    n: int = C0IP.n
    degree: int = C0IP.degree
    penalty: float | None = C0IP.penalty
    curved: bool = C0IP.curved

    def __post_init__(self) -> None:
        scheme = C0IP(
            n=self.n, degree=self.degree, penalty=self.penalty, curved=self.curved
        )
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", scheme.n)
        object.__setattr__(self, "degree", scheme.degree)
        object.__setattr__(self, "penalty", scheme.penalty)
        object.__setattr__(self, "curved", scheme.curved)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FEC0IP(_C0IPPreset, MomentNewton):
    """The C0 interior penalty method of Brenner-Gudi-Neilan-Sung 2011, with its iteration.

    ``FEC0IP(n=n, degree=k, penalty=sigma, curved=c, ...)`` is
    ``MomentNewton(scheme=C0IP(n=n, degree=k, penalty=sigma, curved=c), ...)``:
    Newton's method on the C0 interior penalty equations, through the
    vanishing moment continuation of the papers (``eps = 1e-2, 1e-4, 1e-6,
    0`` in 2D, ``1e-1, 1e-3, 1e-5, 1e-7, 0`` in 3D) with their penalties
    (``sigma = 100`` in 2D, ``150`` in 3D), started from the Poisson
    solution rather than the papers' ``|x|^2`` (:class:`MomentNewton`).
    Quadratic elements by default, which every table of the 2D and the 3D
    paper prints and which run in both dimensions (``docs/methods/c0ip.md``).

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box (``h = 1/n`` on the
        unit box, ADR 0001), at least 1.
    degree
        The degree of the Lagrange elements: 2, 3 or 4 in 2D, 2 in 3D.
    penalty
        The penalty ``sigma`` of Nitsche's boundary terms and of the
        regularisation's interior facets; None for the papers' value in the
        problem's dimension.
    curved
        Whether a disk's boundary cells follow the circle; False, the
        default, keeps them straight (:class:`C0IP`).
    max_iter
        Most Newton steps in each stage of the continuation.
    tol
        Tolerance on the relative Newton step.
    epsilons
        The schedule of the vanishing moment parameter, ending at 0 for the
        scheme's own equations; None for the papers' schedule in the
        problem's dimension.
    start
        The first iterate, ``"poisson"`` or the papers' ``"quadratic"``.
    """


__all__ = ["C0IP", "DEGREES", "FEC0IP", "PENALTIES", "SCHEDULES", "MomentNewton"]
