"""Iterations: the half of a classical solver that solves a scheme's equations.

An iteration is a :class:`SchemeIteration`, an
:class:`~maesolvers.core.solver.IterativeSolver` with a
:class:`~maesolvers.classical.schemes.Scheme` part (ADR 0004):
``Newton(scheme=Standard9(n=64))``. The scheme decides which problems the
solver supports; the iteration names in :attr:`SchemeIteration.requires` the
methods it calls beyond the base four, and checks in
:meth:`~maesolvers.core.solver.Solver.check` that the scheme provides them.
The same scheme under two iterations can reach different discrete solutions
(``benchmarks/standard_fd.md``, Finding 2).
"""

# No `from __future__ import annotations` here. jsonargparse reads the field types
# (ADR 0005); with postponed annotations in this module, jsonargparse 4.52 fails to
# evaluate the dataclass-generated __init__ of the presets (AttributeError in
# _postponed_annotations.get_types) and leaves every parameter of FDNewton and
# FDPoisson, plain int and float included, Unvalidated. Guarded by
# test_every_numeric_solver_parameter_is_checked_against_its_type.

import dataclasses
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, cast

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, bicgstab, spilu, spsolve

from maesolvers.classical.grid import BoxGrid
from maesolvers.classical.malbr import convex_extension
from maesolvers.classical.schemes import Scheme
from maesolvers.core._params import boolean, integer, positive
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.callbacks import Callback
from maesolvers.core.domains import Box
from maesolvers.core.problem import Problem
from maesolvers.core.solver import IterativeSolver, Solution, Trace, check_part

_BACKTRACKS = 40
"""Halvings of the Newton step before the line search gives up."""

_SUFFICIENT_DECREASE = 1e-4
"""Armijo constant: a step of length ``t`` must cut the max residual by ``1e-4 t``."""

_ILU_DROP_TOL = 1e-4
"""Drop tolerance of the incomplete LU that preconditions ``PolicyIteration``'s BiCGSTAB."""

_ILU_FILL = 10.0
"""Fill factor of that incomplete LU: at most ten times the matrix's nonzeros."""

_DAMPINGS = 80
"""Largest power ``k`` of the damping factor :class:`PositiveNewton` tries in a step
(``0.7^80`` is about ``4e-13``)."""


@dataclass(frozen=True, kw_only=True)
class SchemeIteration(IterativeSolver[Any, np.ndarray]):
    """Base class of an iteration that solves a scheme's discrete equations.

    The plug-in point for a new iteration: a subclass is decorated with
    ``@dataclass(frozen=True, kw_only=True)``, sets the class variables
    ``measure`` and :attr:`requires`, gives ``tol`` a default, and implements
    :meth:`~maesolvers.core.solver.IterativeSolver.initial_guess`,
    :meth:`~maesolvers.core.solver.IterativeSolver.step` and
    :meth:`~maesolvers.core.solver.IterativeSolver.converged`. The context of
    every hook is the scheme's grid and the iterate is the vector of
    unknowns; this class asks the scheme for the support, the grid and the
    solution fields. It handles an equation form (ADR 0009) only when its
    own class and its scheme's both declare it in ``forms``, a preset's
    class as well as the iteration's, since the declaration of a class
    does not pass to its subclasses.

    Parameters
    ----------
    scheme
        The scheme whose equations the iteration solves, an instance of a
        frozen-dataclass subclass of
        :class:`~maesolvers.classical.schemes.Scheme`.
    max_iter
        Most steps, an integer of at least 1.
    tol
        Positive tolerance of the subclass's stopping criterion.

    Attributes
    ----------
    requires : tuple of str
        Methods the iteration calls on the scheme beyond the four of
        :class:`~maesolvers.classical.schemes.Scheme`.

    Raises
    ------
    TypeError
        On construction, if ``scheme`` is not an instance of a subclass of
        :class:`~maesolvers.classical.schemes.Scheme` that carries its own
        ``@dataclass(frozen=True)`` decorator and takes keyword arguments
        only.
    ValueError
        On construction, if ``tol`` is not positive.
    """

    requires: ClassVar[tuple[str, ...]] = ()

    scheme: Scheme
    tol: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_scheme(self, self.scheme)
        object.__setattr__(self, "tol", positive("tol", self.tol))

    def supports(self, problem: Problem) -> bool:
        """Whether the scheme supports the problem.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return self.scheme.supports(problem)

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms that the iteration's class and its scheme both declare.

        Returns
        -------
        frozenset of str
        """
        return super().handled_forms() & self.scheme.handled_forms()

    def check(self, problem: Problem) -> None:
        """Raise if the scheme lacks a required method or the problem.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        TypeError
            If the scheme lacks a method named in :attr:`requires`.
        UnsupportedProblemError
            If the scheme does not support the problem.
        """
        missing = [
            name
            for name in self.requires
            if not callable(getattr(self.scheme, name, None))
        ]
        if missing:
            raise TypeError(
                f"{type(self).__name__} needs a scheme with {', '.join(missing)}, "
                f"which {type(self.scheme).__name__} does not have"
            )
        super().check(problem)

    def setup(self, problem: Problem) -> Any:
        """Discretise the problem with the scheme.

        Parameters
        ----------
        problem
            A problem that passed :meth:`check`.

        Returns
        -------
        Any
            The scheme's grid, the context of the other hooks.
        """
        return self.scheme.discretize(problem)

    def finalize(self, problem: Problem, context: Any, state: np.ndarray) -> Solution:
        """Return the scheme's solution fields for the final iterate.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        state
            The final unknowns.

        Returns
        -------
        Solution
        """
        return self.scheme.solution(context, state)


def _check_scheme(iteration: object, scheme: object) -> None:
    """Raise TypeError unless ``scheme`` is an instance of a well-defined Scheme.

    The scheme's class must pass the check a solver class passes: its own
    frozen dataclass decorator and keyword-only fields.
    """
    check_part(f"{type(iteration).__name__}.scheme", scheme, Scheme)


class _JacobianScheme(Protocol):
    """The scheme methods :class:`Newton` and :class:`Howard` call.

    ``rhs``, and the methods their ``requires`` names.
    """

    def rhs(self, grid: Any) -> np.ndarray: ...
    def residual(self, grid: Any, v: np.ndarray) -> np.ndarray: ...
    def jacobian(self, grid: Any, v: np.ndarray) -> sp.spmatrix: ...
    def solve_laplace(self, grid: Any, rhs: np.ndarray) -> np.ndarray: ...


def _solve_step(
    scheme: object, grid: Any, matrix: sp.spmatrix, rhs: np.ndarray
) -> np.ndarray:
    """Solve a step's linear system ``matrix x = rhs``, as the scheme chooses.

    By the scheme's ``solve_linear(grid, matrix, rhs)`` where it has that
    method, for a Jacobian whose structure a factorisation does not use;
    by SciPy's sparse LU factorisation otherwise. :class:`Newton` and
    :class:`Howard` call it.
    """
    solve_linear = getattr(scheme, "solve_linear", None)
    if solve_linear is None:
        return np.asarray(spsolve(matrix, rhs))
    return solve_linear(grid, matrix, rhs)


class _LaplaceScheme(Protocol):
    """The scheme methods :func:`_convex_start` calls."""

    def rhs(self, grid: Any) -> np.ndarray: ...
    def solve_laplace(self, grid: Any, rhs: np.ndarray) -> np.ndarray: ...


def _convex_start(scheme: _LaplaceScheme, problem: Problem, grid: Any) -> np.ndarray:
    """Solve ``laplace u = d f^(1/d)``, the trace of the convex branch, for the unknowns.

    In 2D ``laplace u = 2 sqrt(f)``: numpy takes the square root for
    ``** 0.5``, so the 2D start is ``2 sqrt(f)`` exactly.
    """
    d = problem.dim
    return scheme.solve_laplace(grid, d * scheme.rhs(grid) ** (1.0 / d))


class _PoissonScheme(Protocol):
    """The scheme methods :class:`PoissonIteration` calls: ``rhs`` and its ``requires``."""

    def rhs(self, grid: Any) -> np.ndarray: ...
    def second_derivatives(
        self, grid: Any, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def solve_laplace(self, grid: Any, rhs: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class Newton(SchemeIteration):
    """Damped Newton on a scheme's residual, from a Poisson start or another solver's iterate.

    Starts from ``laplace u = d f^(1/d)`` in dimension ``d`` (``2 sqrt(f)``
    in 2D), a lower bound for the Laplacian of the convex solution by the
    inequality of the arithmetic and geometric means of the Hessian's
    eigenvalues (Loeper-Rapetti 2005 in 2D), or, if ``start`` is given,
    from the final iterate of that solver, and takes Newton steps halved
    until the max residual decreases. Nothing in the iteration prefers the
    convex root, so on a non-monotone scheme it may converge to a non-convex
    one; a start on a monotone scheme, such as
    :class:`~maesolvers.classical.presets.FDMonotone`, puts it next to the
    convex root (Froese-Oberman 2011, J. Comput. Phys., Section 7.1).

    Newton declares the equation forms ``rhs_u``, ``rhs_gradient`` and
    ``target_density`` (ADR 0009): it solves a problem whose ``f`` is an
    :class:`~maesolvers.core.problem.RHS`, or a transport problem with a
    target density, when its scheme and ``start`` declare the form too. The
    scheme's residual and Jacobian then carry the right-hand side at the
    iterate, and the Poisson start and the stopping scale read the
    scheme's ``rhs(grid)``, a reference value of it (for
    :class:`~maesolvers.classical.schemes.Standard9`, ``F`` at the discrete
    harmonic function with the boundary data; for
    :class:`~maesolvers.classical.second_boundary.SecondBoundary`,
    ``f / g`` at the start map).

    Parameters
    ----------
    scheme
        A scheme with ``residual(grid, v)``, its sparse ``jacobian(grid, v)``
        and ``solve_laplace(grid, rhs)``. Each step solves its linear system
        by SciPy's sparse LU factorisation, or, if the scheme has a method
        ``solve_linear(grid, matrix, rhs)``, by that method, for a scheme
        whose Jacobian has a structure a factorisation does not use, such
        as the M-matrix of a wide stencil
        (:meth:`TwoScale.solve_linear <maesolvers.fem.TwoScale.solve_linear>`,
        :meth:`SemiLagrangian.solve_linear
        <maesolvers.classical.semilagrangian.SemiLagrangian.solve_linear>`).
    max_iter
        Most Newton steps on ``scheme``.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``, the residual
        as the scheme defines it (:meth:`Standard9.residual
        <maesolvers.classical.schemes.Standard9.residual>` scales it next to
        a curved boundary).
    start
        None, or a :class:`SchemeIteration` whose scheme has the same
        unknowns, such as ``FDMonotone(n)`` or
        ``PoissonIteration(scheme=Standard9(n), max_iter=1)``. :meth:`run`
        then runs ``start`` first, with its own ``max_iter`` and ``tol``
        (its ``setup`` and ``run``, not its ``finalize``), and steps from its
        final unknowns, converged or not, instead of calling
        :meth:`initial_guess`. ``Result.info["iterations"]``, ``converged``,
        ``history`` and the callbacks cover the steps on ``scheme`` only;
        ``info["start_iterations"]`` and ``info["start_converged"]`` report
        the start, and ``time`` includes it.

    Raises
    ------
    TypeError
        On construction, if ``start`` is neither None nor an instance of a
        well-defined subclass of :class:`SchemeIteration`.
    """

    forms = frozenset({"rhs_u", "rhs_gradient", "target_density"})

    measure: ClassVar[str] = "residual"
    requires: ClassVar[tuple[str, ...]] = ("residual", "jacobian", "solve_laplace")

    max_iter: int = 50
    tol: float = 1e-10
    start: SchemeIteration | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.start is not None:
            check_part(f"{type(self).__name__}.start", self.start, SchemeIteration)

    def supports(self, problem: Problem) -> bool:
        """Whether the scheme, and ``start`` if given, support the problem.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return super().supports(problem) and (
            self.start is None or self.start.supports(problem)
        )

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms that the class, the scheme and ``start`` all handle.

        Returns
        -------
        frozenset of str
        """
        own = super().handled_forms()
        return own if self.start is None else own & self.start.handled_forms()

    def check(self, problem: Problem) -> None:
        """Raise if the scheme lacks a required method, or a part the problem.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        TypeError
            If the scheme lacks a method named in :attr:`requires`, or
            ``start.check`` raises it.
        UnsupportedProblemError
            If the scheme or ``start`` does not support the problem.
        """
        super().check(problem)
        if self.start is not None:
            self.start.check(problem)

    @property
    def _scheme(self) -> _JacobianScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_JacobianScheme, self.scheme)

    def run(
        self, problem: Problem, context: Any, callbacks: Sequence[Callback]
    ) -> Trace[np.ndarray]:
        """Step from :meth:`initial_guess`, or from the final iterate of ``start``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            Each gets ``on_step_end`` with ``{"residual": value}`` after every
            step on the scheme; none sees the steps of ``start``.

        Returns
        -------
        Trace
            With a ``start``, its ``info`` holds ``start_iterations`` and
            ``start_converged``.

        Raises
        ------
        ValueError
            If ``start`` ends with another number of unknowns than the scheme
            has.

        Warns
        -----
        RuntimeWarning
            If ``start`` did not converge; Newton steps from its last iterate.
        """
        if self.start is None:
            return super().run(problem, context, callbacks)
        begun = self.start.run(problem, self.start.setup(problem), ())
        unknowns = self._scheme.rhs(context).shape
        if np.shape(begun.state) != unknowns:
            raise ValueError(
                f"{type(self).__name__}.start has {np.size(begun.state)} unknowns "
                f"on {problem.name}, the scheme {unknowns[0]}"
            )
        if not begun.converged:
            warnings.warn(
                f"{type(self).__name__}.start did not converge on {problem.name} "
                f"in {begun.iterations} steps; Newton steps from its last iterate",
                RuntimeWarning,
                stacklevel=3,  # the caller of solve
            )
        trace = self.run_from(problem, context, callbacks, begun.state)
        info = {
            "start_iterations": begun.iterations,
            "start_converged": begun.converged,
        }
        return dataclasses.replace(trace, info={**trace.info, **info})

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Solve ``laplace u = d f^(1/d)``, the convex branch's trace.

        In 2D ``laplace u = 2 sqrt(f)``. :meth:`run` calls it only if
        ``start`` is None.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The unknowns.
        """
        return _convex_start(self._scheme, problem, context)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One Newton step, halved until the max residual decreases.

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
            The next unknowns and their max residual. An iterate that already
            meets the stopping criterion (a warm start) is returned unchanged.
            None when no step length decreases the residual (rounding level).
        """
        r = self._scheme.residual(context, iterate)
        norm = float(np.max(np.abs(r)))
        if self.converged(problem, context, norm):
            return iterate, norm
        direction = self._direction(context, iterate, r)
        t = 1.0
        for _ in range(_BACKTRACKS):
            candidate = iterate + t * direction
            new_norm = float(np.max(np.abs(self._scheme.residual(context, candidate))))
            if new_norm < (1.0 - _SUFFICIENT_DECREASE * t) * norm:
                return candidate, new_norm
            t *= 0.5
        return None

    def _direction(
        self, context: Any, iterate: np.ndarray, r: np.ndarray
    ) -> np.ndarray:
        """Newton's direction ``-J^{-1} r``, by sparse LU or the scheme's ``solve_linear``."""
        jacobian = self._scheme.jacobian(context, iterate)
        return _solve_step(self._scheme, context, jacobian, -r)

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether the max residual is at most ``tol * max(1, max |f|)``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The max residual.

        Returns
        -------
        bool
        """
        scale = max(1.0, float(np.max(np.abs(self._scheme.rhs(context)))))
        return measure <= self.tol * scale


@dataclass(frozen=True, kw_only=True)
class PoissonIteration(SchemeIteration):
    """The Poisson iteration (M2) of Benamou, Froese and Oberman (2010).

    Iterates

        laplace u^{k+1} = sqrt((u^k_xx)^2 + (u^k_yy)^2 + 2 (u^k_xy)^2 + 2 f)

    with the boundary data, from ``laplace u^0 = sqrt(2 f)``. The right-hand
    side is the Laplacian of a convex solution of the discrete equation, so
    the iteration selects the convex branch where Newton's method on the same
    scheme may not (Froese-Oberman 2011, Section 8.1).

    Parameters
    ----------
    scheme
        A scheme with ``second_derivatives(grid, v)`` and
        ``solve_laplace(grid, rhs)``.
    max_iter
        Most iterations.
    tol
        Stop when successive iterates differ by at most ``tol`` at every node.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = ("second_derivatives", "solve_laplace")

    max_iter: int = 10_000
    tol: float = 1e-12

    @property
    def _scheme(self) -> _PoissonScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_PoissonScheme, self.scheme)

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Solve ``laplace u = sqrt(2 f)``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The unknowns.
        """
        return self._scheme.solve_laplace(
            context, np.sqrt(2.0 * self._scheme.rhs(context))
        )

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """One Poisson solve.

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
        tuple
            The next unknowns and the max change at the nodes.
        """
        uxx, uyy, uxy = self._scheme.second_derivatives(context, iterate)
        f = self._scheme.rhs(context)
        new = self._scheme.solve_laplace(
            context, np.sqrt(uxx**2 + uyy**2 + 2.0 * uxy**2 + 2.0 * f)
        )
        return new, float(np.max(np.abs(new - iterate)))

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether successive iterates differ by at most ``tol``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The max change at the nodes.

        Returns
        -------
        bool
        """
        return measure <= self.tol


class _PolicyScheme(Protocol):
    """The scheme methods :class:`PolicyIteration` calls: ``rhs`` and its ``requires``."""

    def rhs(self, grid: Any) -> np.ndarray: ...
    def policy_system(
        self, grid: Any, v: np.ndarray
    ) -> tuple[sp.spmatrix, np.ndarray]: ...
    def solve_laplace(self, grid: Any, rhs: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class PolicyIteration(SchemeIteration):
    """Policy iteration (Howard's algorithm) on a scheme in HJB form.

    For a scheme whose residual is a maximum over controls of linear
    operators, ``max over policies of A v - F``, each step finds the optimal
    policy at the current unknowns and solves its linear system,
    ``A v_new = F`` (Chen-Wan-Lin 2018, Section 5.1; Howard 1960). When the
    matrix of every policy is an M-matrix and the set of policies does not
    depend on ``v``, as for a monotone scheme, the iteration converges from
    any start (Bokanowski, Maroso and Zidani 2009); it is Newton's method
    with full steps and the policy's matrix as the Jacobian. A scheme whose
    set of competing policies depends on ``v``, such as :class:`MixedHJB
    <maesolvers.classical.mixed.MixedHJB>` with its default
    ``wide_search``, has no such guarantee: the iteration can cycle and
    stop at ``max_iter``.

    Starts from ``laplace u = d f^(1/d)``, as :class:`Newton` does; in 2D
    ``laplace u = 2 sqrt(f)``, the solution for the control ``a = 1/2``
    (Chen-Wan-Lin 2018, eq. (50)).

    Parameters
    ----------
    scheme
        A scheme with ``policy_system(grid, v)``, which returns the sparse
        ``A`` and the vector ``F`` of the optimal policy at ``v``, and
        ``solve_laplace(grid, rhs)``.
    max_iter
        Most steps.
    tol
        Stop when ``max |A v - F| <= tol`` at the current unknowns, the
        paper's tolerance on the residual by default.
    krylov_tol
        None solves each policy's system by sparse LU. A positive value
        solves it by BiCGSTAB to that relative residual, preconditioned by
        an incomplete LU (drop tolerance ``1e-4``), and by LU, with a
        ``RuntimeWarning``, if BiCGSTAB fails; the paper uses GMRES with an
        incomplete LU. Needed where the
        LU fills in, as for the 17-point wide stencil at many nodes from
        ``n = 256`` on.

    Notes
    -----
    A step measures the residual at the unknowns it starts from, as
    Howard's algorithm does, and returns them unchanged once that residual
    is at most ``tol``. So ``Result.info["history"]`` holds the residual of
    each iterate before its update, the last one at most ``tol`` when the
    solve converged, and ``iterations`` counts the policies evaluated,
    the paper's "number of policy iterations".
    """

    measure: ClassVar[str] = "residual"
    requires: ClassVar[tuple[str, ...]] = ("policy_system", "solve_laplace")

    max_iter: int = 100
    tol: float = 1e-6
    krylov_tol: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.krylov_tol is not None:
            object.__setattr__(
                self, "krylov_tol", positive("krylov_tol", self.krylov_tol)
            )

    @property
    def _scheme(self) -> _PolicyScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_PolicyScheme, self.scheme)

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Solve ``laplace u = d f^(1/d)``, in 2D ``laplace u = 2 sqrt(f)``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The unknowns.
        """
        return _convex_start(self._scheme, problem, context)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """Evaluate the optimal policy at ``iterate`` and solve its system.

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
            The next unknowns and the max residual at ``iterate``; ``iterate``
            itself once that residual is at most ``tol``. None if the solve
            of the policy's system is not finite.
        """
        matrix, rhs = self._scheme.policy_system(context, iterate)
        norm = float(np.max(np.abs(matrix @ iterate - rhs)))
        if self.converged(problem, context, norm):
            return iterate, norm
        new = self._solve(sp.csc_matrix(matrix), rhs, iterate)
        if not np.all(np.isfinite(new)):
            return None
        return new, norm

    def _solve(
        self, matrix: sp.csc_matrix, rhs: np.ndarray, guess: np.ndarray
    ) -> np.ndarray:
        """Solve the policy's system, by LU or by BiCGSTAB with an incomplete LU."""
        if self.krylov_tol is not None:
            # Natural order and diagonal pivots: the incomplete LU of an
            # M-matrix then has positive pivots whatever it drops.
            ilu = spilu(
                matrix,
                drop_tol=_ILU_DROP_TOL,
                fill_factor=_ILU_FILL,
                permc_spec="NATURAL",
                diag_pivot_thresh=0.0,
            )
            new, info = bicgstab(
                matrix,
                rhs,
                x0=guess,
                rtol=self.krylov_tol,
                atol=0.0,
                M=LinearOperator(matrix.shape, ilu.solve),
            )
            if info == 0:
                return np.asarray(new)
            warnings.warn(
                f"BiCGSTAB stopped with info {info} on a policy system of "
                f"{rhs.size} unknowns; solving it by sparse LU, which "
                "can take long and much memory on a large grid",
                RuntimeWarning,
                stacklevel=2,
            )
        return np.asarray(spsolve(matrix, rhs))

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether the max residual is at most ``tol``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The max residual.

        Returns
        -------
        bool
        """
        return measure <= self.tol


@dataclass(frozen=True, kw_only=True)
class Howard(SchemeIteration):
    """Howard's algorithm: full Newton steps, stopped when a step is small.

    Starts from ``laplace u = d f^(1/d)`` (``2 sqrt(f)`` in 2D), as
    :class:`Newton` does, and takes full steps ``v - J^{-1} r(v)`` with the
    scheme's (generalised) Jacobian ``J``, without a line search. For a
    scheme whose equation is a maximum of affine maps with M-matrix linear
    parts and whose ``jacobian`` is the linear part of the maximising map,
    such as :class:`~maesolvers.classical.semilagrangian.SemiLagrangian`, a
    step solves the equation of the maximising control, so this is Howard's
    policy iteration: it converges from any start, monotonically and
    superlinearly (Bokanowski-Maroso-Zidani 2009; Feng-Jensen 2017,
    Algorithm 1 and Theorem 5.2), and the start is the control
    ``B = Id / 2`` of Feng and Jensen. On another scheme it is undamped
    Newton. :class:`PolicyIteration` runs the same algorithm on a scheme that
    provides ``policy_system`` instead, and stops on the residual.

    Each step's linear system is solved as under :class:`Newton`: by the
    scheme's ``solve_linear(grid, matrix, rhs)`` where it has that method,
    by SciPy's sparse LU factorisation otherwise. The semi-Lagrangian
    scheme's (:meth:`SemiLagrangian.solve_linear
    <maesolvers.classical.semilagrangian.SemiLagrangian.solve_linear>`) runs
    a capped number of Krylov steps before the factorisation, since a
    factorisation fills in on its wide stencil; on
    :class:`~maesolvers.classical.schemes.Standard9`, whose Jacobian is not
    an M-matrix, every step is the factorisation, as in :class:`Newton`.

    Parameters
    ----------
    scheme
        A scheme with ``residual(grid, v)``, its sparse ``jacobian(grid, v)``
        and ``solve_laplace(grid, rhs)``, and optionally
        ``solve_linear(grid, matrix, rhs)``.
    max_iter
        Most steps.
    tol
        Stop when a step changes no unknown by more than ``tol``; Feng and
        Jensen's ``1e-6``.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = ("residual", "jacobian", "solve_laplace")

    max_iter: int = 50
    tol: float = 1e-6

    @property
    def _scheme(self) -> _JacobianScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_JacobianScheme, self.scheme)

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Solve ``laplace u = d f^(1/d)``, ``2 sqrt(f)`` in 2D, as :class:`Newton` does.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The unknowns.
        """
        return _convex_start(self._scheme, problem, context)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """One full Newton step.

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
        tuple
            The next unknowns and the max change at the unknowns.
        """
        r = self._scheme.residual(context, iterate)
        jacobian = self._scheme.jacobian(context, iterate)
        new = iterate - _solve_step(self._scheme, context, jacobian, r)
        return new, float(np.max(np.abs(new - iterate)))

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether the last step changed no unknown by more than ``tol``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The max change at the unknowns.

        Returns
        -------
        bool
        """
        return measure <= self.tol


class _SweepScheme(Protocol):
    """The scheme methods :class:`NodalSweep` calls."""

    def initial(self, grid: Any) -> np.ndarray: ...
    def sweep(self, grid: Any, v: np.ndarray) -> np.ndarray: ...
    def strict(self, grid: Any, v: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class NodalSweep(SchemeIteration):
    """The first algorithm of Oliker and Prussner (1988): runs of local solves.

    Repeats the scheme's ``sweep``: every interior node lowered at once, its
    neighbours held, until its measure is its mass. From the scheme's
    ``initial`` unknowns, for
    :class:`~maesolvers.classical.oliker_prussner.OlikerPrussner` the
    convex envelope of the boundary data, whose measures are 0, the runs
    decrease monotonically to the discrete solution, at least linearly
    (Theorems 3.5 and 3.6); the rate falls as the nodes multiply.

    With ``until_strict=True`` the runs also stop as soon as the scheme's
    ``strict`` holds at every unknown, for ``OlikerPrussner`` when every
    interior node with a positive mass is a corner of the envelope with a
    positive measure, where the measure's Jacobian is invertible (Lemma
    4.3): there the paper's second algorithm hands over to Newton's
    method (:class:`SweepNewton`). The run counts as converged then.

    Parameters
    ----------
    scheme
        A scheme with ``initial(grid)``, ``sweep(grid, v)`` and
        ``strict(grid, v)``.
    max_iter
        Most runs.
    tol
        Stop when a run changes no unknown by more than ``tol``.
    until_strict
        Also stop, converged, once ``strict`` holds at every unknown.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = ("initial", "sweep", "strict")

    max_iter: int = 10_000
    tol: float = 1e-10
    until_strict: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "until_strict", boolean("until_strict", self.until_strict)
        )

    @property
    def _scheme(self) -> _SweepScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_SweepScheme, self.scheme)

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Return the scheme's ``initial`` unknowns, the envelope of the boundary data.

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
        return self._scheme.initial(context)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """One run: the scheme's ``sweep``.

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
        tuple
            The next unknowns and the max change at the unknowns.
        """
        new = self._scheme.sweep(context, iterate)
        return new, float(np.max(np.abs(new - iterate), initial=0.0))

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether the last run changed no unknown by more than ``tol``.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The max change at the unknowns.

        Returns
        -------
        bool
        """
        return measure <= self.tol

    def run_from(
        self,
        problem: Problem,
        context: Any,
        callbacks: Sequence[Callback],
        iterate: np.ndarray,
    ) -> Trace[np.ndarray]:
        """Run from ``iterate`` until converged, or ``max_iter``, or every unknown strict.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            Each gets ``on_step_end`` with ``{"update": value}`` after every run.
        iterate
            The first unknowns.

        Returns
        -------
        Trace
            With ``until_strict``, its ``info["strict"]`` says whether every
            unknown ended strict.
        """
        if not self.until_strict:
            return super().run_from(problem, context, callbacks, iterate)
        history: list[float] = []
        converged = strict = False
        while len(history) < self.max_iter:
            iterate, update = self.step(problem, context, iterate)
            history.append(update)
            for callback in callbacks:
                callback.on_step_end(self, len(history), {self.measure: update})
            strict = bool(np.all(self._scheme.strict(context, iterate)))
            if strict or self.converged(problem, context, update):
                converged = True
                break
        return Trace(
            iterate, len(history), converged, tuple(history), {"strict": strict}
        )


class _Offset(Callback):
    """Forward ``on_step_end`` to the callbacks with the step numbers shifted."""

    def __init__(self, callbacks: Sequence[Callback], offset: int) -> None:
        self.callbacks = callbacks
        self.offset = offset

    def on_step_end(self, solver: Any, step: int, metrics: Mapping[str, float]) -> None:
        """Pass the step on, ``offset`` later.

        Parameters
        ----------
        solver
            The solver.
        step
            The step within the current round.
        metrics
            The step's metrics.
        """
        for callback in self.callbacks:
            callback.on_step_end(solver, step + self.offset, metrics)


@dataclass(frozen=True, kw_only=True)
class SweepNewton(Newton):
    """Newton's method with runs of local solves where it fails, after Oliker and Prussner (1988).

    The paper's second algorithm (Appendix A, ``main``) attempts Newton's
    method once every value lies on the envelope and, when it fails,
    repeats the runs of the first algorithm a predetermined number of times
    before it attempts Newton again. This iteration takes :class:`Newton`'s
    steps from its start (the Poisson start, or ``start``), whose envelope
    is on that surface at once; if they stop unconverged, after
    ``max_iter`` steps or where the line search finds no decrease, it runs
    :class:`NodalSweep` from the last iterate (each run first lowers the
    values onto their envelope, as the paper's runs start from it) until
    every unknown is strict (the scheme's ``strict``, where the measure's
    Jacobian is invertible, Lemma 4.3) or for ``sweeps`` runs, and takes
    Newton's steps again, at most ``fallbacks`` times.

    Parameters
    ----------
    scheme
        A scheme with Newton's ``residual``, ``jacobian`` and
        ``solve_laplace``, and ``initial``, ``sweep`` and ``strict``, such
        as
        :class:`~maesolvers.classical.oliker_prussner.OlikerPrussner`.
    max_iter
        Most Newton steps in each round.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``.
    start
        As in :class:`Newton`.
    sweeps
        Most runs of local solves in a fallback.
    fallbacks
        Most fallbacks; 0 for :class:`Newton` alone.

    Notes
    -----
    ``Result.info["iterations"]`` and ``history`` count the Newton steps of
    every round; ``info["newton_rounds"]`` lists the steps of each round and
    ``info["fallback_sweeps"]`` the runs of each fallback.

    It declares no equation form beyond ``f(x)`` (ADR 0009), unlike
    :class:`Newton`: the runs of :class:`NodalSweep` match the masses of
    ``f(x)`` and handle no other form.
    """

    forms = frozenset()

    requires: ClassVar[tuple[str, ...]] = (
        "residual",
        "jacobian",
        "solve_laplace",
        "initial",
        "sweep",
        "strict",
    )

    max_iter: int = 100
    sweeps: int = 500
    fallbacks: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "sweeps", integer("sweeps", self.sweeps, 1))
        object.__setattr__(self, "fallbacks", integer("fallbacks", self.fallbacks, 0))

    def run_from(
        self,
        problem: Problem,
        context: Any,
        callbacks: Sequence[Callback],
        iterate: np.ndarray,
    ) -> Trace[np.ndarray]:
        """Take Newton's steps from ``iterate``, with a fallback to runs where they fail.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            Each gets ``on_step_end`` with ``{"residual": value}`` after every
            Newton step, numbered across the rounds; none sees the runs.
        iterate
            The first unknowns.

        Returns
        -------
        Trace
            Its ``info`` holds ``newton_rounds`` and ``fallback_sweeps``.
        """
        trace = super().run_from(problem, context, callbacks, iterate)
        history = list(trace.history)
        rounds = [trace.iterations]
        swept: list[int] = []
        while not trace.converged and len(swept) < self.fallbacks:
            runs = NodalSweep(
                scheme=self.scheme, max_iter=self.sweeps, until_strict=True
            )
            begun = runs.run_from(problem, context, (), trace.state)
            swept.append(begun.iterations)
            offset = (_Offset(callbacks, len(history)),) if callbacks else ()
            trace = super().run_from(problem, context, offset, begun.state)
            history += trace.history
            rounds.append(trace.iterations)
        info = {"newton_rounds": tuple(rounds), "fallback_sweeps": tuple(swept)}
        return Trace(trace.state, len(history), trace.converged, tuple(history), info)


@dataclass(frozen=True, kw_only=True)
class ConvexExtension(SchemeIteration):
    """The start of Benamou-Collino-Mirebeau 2016 (Remark 4.1), from the boundary data alone.

    A start for :class:`Newton` and :class:`PositiveNewton`, given as their
    ``start``: ``PositiveNewton(scheme=MALBR(n=n),
    start=ConvexExtension(scheme=MALBR(n=n)))`` is the paper's solver. Its
    unknowns are the strictly convex ``V = Sigma + epsilon |x|^2`` at the
    interior nodes of the scheme's grid, ``Sigma`` the maximal convex
    extension of ``g - epsilon |x|^2`` into the square, a 3D convex hull
    (:func:`~maesolvers.classical.malbr.convex_extension`). ``V`` equals
    ``g`` on the boundary, and ``f`` does not enter it. It is computed
    directly, in no step: :meth:`run` returns it with 0 steps, converged,
    and ``epsilon`` in ``Trace.info``, so a solve of the start alone has
    ``Result.info["epsilon"]``.

    Parameters
    ----------
    scheme
        A scheme whose grid, what its ``discretize`` returns, has a 2D
        :class:`~maesolvers.classical.grid.BoxGrid` as ``box_grid``, and
        whose unknowns are the values at the grid's interior nodes in flat
        order, such as :class:`~maesolvers.classical.malbr.MALBR` or
        :class:`~maesolvers.classical.monotone.Monotone17`.
    max_iter
        Not read: the start takes no step.
    tol
        Not read: the start takes no step.
    epsilon_fraction
        ``epsilon`` is this fraction, in ``(0, 1]``, of the largest value at
        which ``g - epsilon |x|^2`` is convex at the samples of every side;
        the paper does not state its ``epsilon``.
    subdivisions
        Samples of ``g`` per cell along each side, at least 1; the default
        12 samples every point where an arm of :class:`MALBR
        <maesolvers.classical.malbr.MALBR>`'s 48-point stencil leaves the
        square, so that the scheme's operator at the start is positive at
        every node.

    Raises
    ------
    ValueError
        On construction, if ``epsilon_fraction`` is not in ``(0, 1]`` or
        ``subdivisions`` is not an integer of at least 1; in :meth:`run`, if
        the boundary data are not strictly convex along every side.
    TypeError
        In :meth:`run`, if the scheme's grid has no 2D ``box_grid``.
    """

    measure: ClassVar[str] = "update"

    max_iter: int = 1
    tol: float = 1.0
    epsilon_fraction: float = 0.5
    subdivisions: int = 12

    def __post_init__(self) -> None:
        super().__post_init__()
        fraction = positive("epsilon_fraction", self.epsilon_fraction)
        if fraction > 1.0:
            raise ValueError(f"epsilon_fraction must be at most 1, got {fraction}")
        object.__setattr__(self, "epsilon_fraction", fraction)
        object.__setattr__(
            self, "subdivisions", integer("subdivisions", self.subdivisions, 1)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the scheme supports the problem, a 2D box with Dirichlet data.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return (
            super().supports(problem)
            and isinstance(problem.domain, Box)
            and isinstance(problem.boundary, Dirichlet)
            and problem.dim == 2
        )

    def _extension(self, problem: Problem, context: Any) -> tuple[np.ndarray, float]:
        """``V`` at the interior nodes of the context's ``box_grid``, and ``epsilon``."""
        grid = getattr(context, "box_grid", None)
        if not isinstance(grid, BoxGrid) or grid.dim != 2:
            raise TypeError(
                f"{type(self).__name__} needs a scheme whose grid has a 2D "
                f"box_grid, and {type(self.scheme).__name__}'s has none"
            )
        assert isinstance(problem.boundary, Dirichlet)  # supports guarantees it
        return convex_extension(
            grid, problem.boundary.g, self.epsilon_fraction, self.subdivisions
        )

    def run(
        self, problem: Problem, context: Any, callbacks: Sequence[Callback]
    ) -> Trace[np.ndarray]:
        """Return the start, in no step.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            Not called: there is no step.

        Returns
        -------
        Trace
            The unknowns, 0 steps, converged, and ``info["epsilon"]``.
        """
        values, epsilon = self._extension(problem, context)
        return Trace(values, 0, True, (), {"epsilon": epsilon})

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Return ``V`` at the interior nodes.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.

        Returns
        -------
        numpy.ndarray
            The unknowns.
        """
        return self._extension(problem, context)[0]

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Return the iterate unchanged; :meth:`run` takes no step.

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
        tuple
            ``iterate`` and the change, 0.
        """
        return iterate, 0.0

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether a step changed the unknowns by at most ``tol``; a step changes none.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        measure
            The change.

        Returns
        -------
        bool
        """
        return measure <= self.tol


class _PositiveScheme(Protocol):
    """The scheme methods :class:`PositiveNewton` calls: ``rhs`` and its ``requires``."""

    def rhs(self, grid: Any) -> np.ndarray: ...
    def operator(self, grid: Any, v: np.ndarray) -> np.ndarray: ...
    def jacobian(self, grid: Any, v: np.ndarray) -> sp.spmatrix: ...
    def solve_laplace(self, grid: Any, rhs: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, kw_only=True)
class PositiveNewton(Newton):
    """Newton's method damped to keep the operator positive, after Benamou-Collino-Mirebeau 2016.

    Footnote 2 of the paper: from the unknowns ``u``, with Newton's
    direction ``v``, the next unknowns are ``u + delta^k v``, ``delta``
    the ``damping``, with ``k >= 0`` the smallest integer such that the
    operator ``D(u + delta^k v)`` is positive at every unknown and the max
    residual ``r(k) = max |D(u + delta^k v) - f|`` is a local minimum in
    ``k``. Here that is ``r(k) <= r(k + 1)``: the smallest such ``k``
    also has ``r(k) < r(k - 1)`` unless the operator is not positive at
    ``k - 1``, where the literal two-sided minimum is waived; with it, no
    power qualifies at the first step on the paper's smoothed cone
    (``benchmarks/ma_lbr.md``, Finding 6). It tries ``k`` up to 80 and
    stops, unconverged, where none qualifies. Unlike :class:`Newton`'s
    halving, the rule does not ask the residual to decrease, and it keeps
    every iterate where the operator is positive,
    where Theorem 1.21 of the paper makes :class:`MALBR
    <maesolvers.classical.malbr.MALBR>`'s refined operator equal to the
    extensive one. The paper starts it from :class:`ConvexExtension`, at
    which the operator is positive; from a start where it is not, the
    first step must reach a positive iterate.

    The residual is the paper's ``D u - f``, the scheme's ``operator``
    minus its ``rhs``, which is :class:`MALBR
    <maesolvers.classical.malbr.MALBR>`'s ``residual``; one evaluation of
    the operator per trial gives both the residual and the positivity. The
    stopping rule is :class:`Newton`'s, which the paper does not state.

    Parameters
    ----------
    scheme
        A scheme with ``operator(grid, v)``, its sparse ``jacobian(grid, v)``
        and ``solve_laplace(grid, rhs)``, whose equation is ``operator =
        rhs``, such as :class:`~maesolvers.classical.malbr.MALBR`.
    max_iter
        Most steps.
    tol
        Stop when ``max |operator - f| <= tol * max(1, max |f|)``.
    start
        As in :class:`Newton`; the paper's is :class:`ConvexExtension`.
    damping
        ``delta``, in ``(0, 1)``; the paper's 0.7.

    Notes
    -----
    It declares no equation form beyond ``f(x)`` (ADR 0009), unlike
    :class:`Newton`: with a right-hand side that depends on ``u``, ``rhs``
    is not the right-hand side at the iterate.
    """

    forms = frozenset()

    requires: ClassVar[tuple[str, ...]] = ("operator", "jacobian", "solve_laplace")

    damping: float = 0.7

    def __post_init__(self) -> None:
        super().__post_init__()
        damping = positive("damping", self.damping)
        if damping >= 1.0:
            raise ValueError(f"damping must be below 1, got {damping}")
        object.__setattr__(self, "damping", damping)

    @property
    def _positive(self) -> _PositiveScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_PositiveScheme, self.scheme)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One Newton step, damped by the smallest power that footnote 2 admits.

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
            The next unknowns and their max residual. An iterate that already
            meets the stopping criterion is returned unchanged. None when no
            power up to 80 qualifies.
        """
        f = self._positive.rhs(context)
        r = self._positive.operator(context, iterate) - f
        norm = float(np.max(np.abs(r)))
        if self.converged(problem, context, norm):
            return iterate, norm
        damped = self._damped(context, iterate, self._direction(context, iterate, r))
        return None if damped is None else damped[:2]

    def _damped(
        self, context: Any, iterate: np.ndarray, direction: np.ndarray
    ) -> tuple[np.ndarray, float, int] | None:
        """Return the iterate of the smallest admissible power, its max residual and the power."""
        f = self._positive.rhs(context)
        # the iterate of power k - 1 and its residual, if the operator is positive there
        held: tuple[np.ndarray, float] | None = None
        for k in range(_DAMPINGS + 2):
            candidate = iterate + self.damping**k * direction
            value = self._positive.operator(context, candidate)
            norm = float(np.max(np.abs(value - f)))
            if held is not None and held[1] <= norm:  # r(k - 1) <= r(k)
                return held[0], held[1], k - 1
            positive = k <= _DAMPINGS and bool(np.all(value > 0.0))
            held = (candidate, norm) if positive else None
        return None
