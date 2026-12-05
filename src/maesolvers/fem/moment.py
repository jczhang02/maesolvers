"""The vanishing moment method of Feng and Neilan (2011) on Argyris elements.

The method replaces ``det D^2 u = f``, ``u = g`` on the boundary, by the
fourth-order problem

    -eps laplace^2 u + det D^2 u = f,    u = g  and  laplace u = eps  on the boundary,

eqs. (1.7) to (1.9) of X. Feng and M. Neilan, J. Sci. Comput. 47 (2011)
303-327, which the paper assumes to have a unique convex solution that tends
to the convex solution as ``eps`` tends to 0. Its Galerkin form, eq. (2.5),
tests with every ``v_h`` of the space that vanishes on the boundary:

    -eps (laplace u_h, laplace v_h) + (det D^2 u_h, v_h)
        = (f, v_h) - <eps^2, d v_h / d nu>.

:class:`ArgyrisMoment` is that form on the Argyris elements of a box (the
scheme, ADR 0004), :class:`MomentContinuation` solves it by Newton's method,
continued from large ``eps`` to the target as the paper does (the iteration),
and :class:`FEVanishingMoment` is the preset.

Importing this module needs no scikit-fem; a solve imports it, and raises an
ImportError naming the ``fem`` extra without it.
"""

# No `from __future__ import annotations` here, as in maesolvers.classical.iterations:
# jsonargparse reads the field types of the preset (ADR 0005).

import itertools
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, cast

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from maesolvers.classical.iterations import SchemeIteration
from maesolvers.classical.schemes import Scheme
from maesolvers.core._params import floats, integer, nonnegative
from maesolvers.core.boundary import Dirichlet
from maesolvers.core.callbacks import Callback
from maesolvers.core.domains import Box, Field
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Solution, Solver, Trace

PAPER_SCHEDULE = (
    0.75,
    0.5,
    0.1,
    0.075,
    0.05,
    0.025,
    0.0125,
    0.005,
    0.0025,
    0.00125,
    0.0005,
)
"""The ``eps`` of Feng-Neilan 2011, Table 1, from which the continuation descends."""


def _argyris() -> ModuleType:
    """Import :mod:`maesolvers.fem.argyris`; ImportError naming the fem extra without it."""
    from maesolvers.fem import HINT

    try:
        import skfem  # noqa: F401
    except ImportError as error:
        raise ImportError(HINT) from error
    from maesolvers.fem import argyris

    return argyris


@dataclass(frozen=True, eq=False)
class MomentGrid:
    """What :meth:`ArgyrisMoment.discretize` returns: the space and the parts of the form.

    The unknowns of the scheme are the free degrees of freedom, those that
    the Dirichlet data do not fix, each divided by :attr:`scale`: a value as
    it is, a derivative of order ``k`` times ``h^k``, so that every unknown
    is of the size of a value of the function.

    Attributes
    ----------
    basis : skfem.CellBasis
        The Argyris elements on the box's mesh.
    h : float
        The mesh size, the longest side of the box over ``n``.
    epsilon : float
        The target ``eps`` of the scheme.
    free, fixed : numpy.ndarray
        The indices of the free and of the fixed degrees of freedom.
    boundary : numpy.ndarray
        The values of the fixed degrees of freedom, the projected data.
    scale : numpy.ndarray
        ``h^-k`` at the free degrees of freedom, ``k`` the order of the
        derivative each one takes: the degree of freedom over its unknown.
    bilaplacian : scipy.sparse.csr_array
        ``(laplace phi_j, laplace phi_i)``, rows the free degrees of freedom.
    load : numpy.ndarray
        ``(f, phi_i)`` at the free degrees of freedom.
    moment : numpy.ndarray
        ``<phi, d phi_i / d nu>`` at the free degrees of freedom, ``phi``
        the boundary value of ``laplace u``; for the method's
        ``laplace u = eps``, ``<1, d phi_i / d nu>``, which the residual
        multiplies by ``eps``.
    moment_is_epsilon : bool
        Whether ``laplace u = eps`` on the boundary, the method's condition.
    source : Field
        The right-hand side ``f``.
    """

    basis: Any
    h: float
    epsilon: float
    free: np.ndarray
    fixed: np.ndarray
    boundary: np.ndarray
    scale: np.ndarray
    bilaplacian: Any
    load: np.ndarray
    moment: np.ndarray
    moment_is_epsilon: bool
    source: Field

    def dofs(self, v: np.ndarray) -> np.ndarray:
        """Return every degree of freedom of the scaled unknowns ``v``."""
        x = np.zeros(self.basis.N)
        x[self.fixed] = self.boundary
        x[self.free] = self.scale * v
        return x


@dataclass(frozen=True, kw_only=True)
class ArgyrisMoment(Scheme):
    """The vanishing moment equation on Argyris elements (Feng-Neilan 2011, eq. 2.5).

    On a 2D box with Dirichlet data, the mesh of :func:`~maesolvers.fem.box_mesh`
    with ``n`` cells per side (``h = 1/n`` on the unit square, ADR 0001),
    each split along its diagonal, carries the Argyris elements of degree 5
    in scaled local coordinates (:class:`~maesolvers.fem.argyris.ArgyrisElement`).
    The degrees of freedom that fix the function on the boundary (the value
    and the first and second tangential derivatives at the boundary
    vertices) take the L2 projection of ``g`` on the boundary, since the
    paper does not say how ``g`` enters ``V_g^h`` when it is not a
    piecewise quintic; every other one is an unknown. The residual is that
    of eq. (2.5) with the boundary condition ``laplace u = eps`` of eq.
    (1.9), whose term ``<eps^2, d v / d nu>`` the boundary quadrature
    integrates; the cell quadrature is exact for polynomials of degree 11.

    Parameters
    ----------
    n
        Cells per side of the box, at least 2.
    epsilon
        The ``eps`` of the regularised equation, at least 0; None takes
        ``h^2``, the relation ``h = eps^(1/2)`` that the paper's Tests 3 and
        4 find best. At 0 the scheme is the Galerkin form of ``det D^2 u = f``
        itself, with no boundary condition on ``laplace u``.

    Raises
    ------
    ValueError
        On construction, if ``n`` is below 2 or ``epsilon`` is negative.
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = (2,)

    n: int = 32
    epsilon: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", integer("n", self.n, 2))
        if self.epsilon is not None:
            object.__setattr__(self, "epsilon", nonnegative("epsilon", self.epsilon))

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is on a 2D box with Dirichlet data.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return (
            isinstance(problem.domain, Box)
            and problem.dim == 2
            and isinstance(problem.boundary, Dirichlet)
        )

    def discretize(
        self, problem: Problem, laplacian: Field | None = None
    ) -> MomentGrid:
        """Build the space, project the data and assemble the linear parts of the form.

        Parameters
        ----------
        problem
            A 2D box problem with Dirichlet data and ``f`` a field of ``x``.
        laplacian
            The boundary value of ``laplace u``; None for the method's
            ``laplace u = eps``. A field replaces eq. (1.9) by
            ``laplace u = laplacian``, the boundary condition of the paper's
            Test 2, whose exact solutions solve the regularised equation.

        Returns
        -------
        MomentGrid
        """
        argyris = _argyris()
        from maesolvers.fem.meshes import box_mesh

        domain = cast(Box, problem.domain)
        boundary = cast(Dirichlet, problem.boundary)
        source = f_of_x(problem)
        h = max(hi - lo for lo, hi in zip(domain.lo, domain.hi, strict=True)) / self.n
        epsilon = h**2 if self.epsilon is None else self.epsilon
        basis = argyris.argyris_basis(box_mesh(domain, self.n))
        facets = argyris.boundary_basis(basis)
        scale = argyris.dof_scale(basis, h)
        fixed = argyris.trace_dofs(basis)
        free = np.setdiff1d(np.arange(basis.N), fixed)
        values = argyris.project_trace(facets, boundary.g, fixed, scale)
        moment = argyris.normal_derivatives(facets, laplacian)
        return MomentGrid(
            basis=basis,
            h=h,
            epsilon=epsilon,
            free=free,
            fixed=fixed,
            boundary=values,
            scale=scale[free],
            bilaplacian=argyris.biharmonic(basis)[free],
            load=argyris.load(basis, source)[free],
            moment=moment[free],
            moment_is_epsilon=laplacian is None,
            source=source,
        )

    def rhs(self, grid: MomentGrid) -> np.ndarray:
        """Return ``f`` at the locations of the free degrees of freedom.

        A vertex for a vertex's value and derivatives, an edge's midpoint for
        its normal derivative; :class:`MomentContinuation` does not use it.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
        """
        locations = np.asarray(grid.basis.doflocs)[:, grid.free].T
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(grid.source(locations), dtype=float)

    def regularization(self, grid: MomentGrid) -> float:
        """Return the target ``eps`` of the grid, ``epsilon`` or ``h^2``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        float
        """
        return grid.epsilon

    def start(self, grid: MomentGrid) -> np.ndarray:
        """Solve ``laplace u = 2 sqrt(f)`` with the data on the same elements.

        The Poisson start of the classical iterations, a lower bound for the
        Laplacian of the convex solution; the paper does not state its first
        guess, and finds Newton insensitive to it for large ``eps``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.

        Returns
        -------
        numpy.ndarray
            The scaled unknowns.
        """
        argyris = _argyris()
        basis, free, fixed = grid.basis, grid.free, grid.fixed

        def source(x: np.ndarray) -> np.ndarray:
            return 2.0 * np.sqrt(np.maximum(grid.source(x), 0.0))

        stiffness = argyris.stiffness(basis)
        rhs = -argyris.load(basis, source)[free] - stiffness[free][:, fixed] @ (
            grid.boundary
        )
        d = sp.diags_array(grid.scale)
        matrix = sp.csc_array(d @ stiffness[free][:, free] @ d)
        return np.asarray(spsolve(matrix, grid.scale * rhs))

    def residual(self, grid: MomentGrid, v: np.ndarray, epsilon: float) -> np.ndarray:
        """Return the residual of eq. (2.5) at the free degrees of freedom, scaled.

        ``-eps (laplace u, laplace phi_i) + (det D^2 u, phi_i) - (f, phi_i)
        + eps <phi, d phi_i / d nu>``, with ``phi = eps`` for the method,
        times ``h^-k``, ``k`` the order of the degree of freedom ``i``.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The scaled unknowns.
        epsilon
            The ``eps`` of the equation.

        Returns
        -------
        numpy.ndarray
        """
        argyris = _argyris()
        x = grid.dofs(v)
        moment = epsilon * grid.moment if grid.moment_is_epsilon else grid.moment
        r = (
            -epsilon * (grid.bilaplacian @ x)
            + argyris.monge_ampere_vector(grid.basis, x)[grid.free]
            - grid.load
            + epsilon * moment
        )
        return grid.scale * r

    def jacobian(self, grid: MomentGrid, v: np.ndarray, epsilon: float) -> sp.csc_array:
        """Return the derivative of :meth:`residual` in the scaled unknowns.

        ``-eps (laplace phi_j, laplace phi_i) + (cof D^2 u : D^2 phi_j, phi_i)``
        at the free degrees of freedom, scaled on both sides.

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The scaled unknowns.
        epsilon
            The ``eps`` of the equation.

        Returns
        -------
        scipy.sparse.csc_array
        """
        argyris = _argyris()
        free = grid.free
        cofactor = argyris.monge_ampere_matrix(grid.basis, grid.dofs(v))[free]
        matrix = (cofactor - epsilon * grid.bilaplacian)[:, free]
        d = sp.diags_array(grid.scale)
        return sp.csc_array(d @ matrix @ d)

    def solution(self, grid: MomentGrid, v: np.ndarray) -> Solution:
        """Return the Argyris function of the unknowns ``v`` as the solution fields.

        The mesh vertices are the nodes; the values and the Hessians there
        are the degrees of freedom (:func:`~maesolvers.fem.argyris_solution`).

        Parameters
        ----------
        grid
            From :meth:`discretize`.
        v
            The scaled unknowns.

        Returns
        -------
        Solution
        """
        argyris = _argyris()
        return argyris.argyris_solution(
            grid.basis,
            grid.dofs(v),
            unknowns=len(grid.free),
            info={"mesh_size": grid.h},
        )


class _MomentScheme(Protocol):
    """The scheme methods :class:`MomentContinuation` calls."""

    def regularization(self, grid: Any) -> float: ...
    def start(self, grid: Any) -> np.ndarray: ...
    def residual(self, grid: Any, v: np.ndarray, epsilon: float) -> np.ndarray: ...
    def jacobian(self, grid: Any, v: np.ndarray, epsilon: float) -> Any: ...


class Level(NamedTuple):
    """One ``eps`` of the continuation: the context of its Newton steps.

    Attributes
    ----------
    grid : Any
        The scheme's grid.
    epsilon : float
        The ``eps`` of the equation the steps solve.
    """

    grid: Any
    epsilon: float


class _Continued(Callback):
    """Forwards a level's steps to a callback, numbered across levels, with ``eps``."""

    def __init__(self, callback: Callback, offset: int, epsilon: float) -> None:
        self.callback, self.offset, self.epsilon = callback, offset, epsilon

    def on_step_end(
        self, solver: Solver, step: int, metrics: Mapping[str, float]
    ) -> None:
        metrics = {**metrics, "epsilon": self.epsilon}
        self.callback.on_step_end(solver, self.offset + step, metrics)


@dataclass(frozen=True, kw_only=True)
class MomentContinuation(SchemeIteration):
    """Newton's method on a vanishing moment scheme, continued in ``eps``.

    Feng and Neilan (2011, Section 5, Test 1) solve the regularised equation
    for a decreasing sequence of ``eps``, each by Newton's method from the
    solution of the one before, "needing only 1-3 Newton iterations at the
    finer level", since for small ``eps`` Newton needs a guess close to the
    solution. This iteration does the same: from the scheme's ``start``, it
    solves at every ``eps`` of ``schedule`` above the scheme's target, then
    at the target, each by undamped Newton steps on the scheme's residual
    and Jacobian, and stops at the first level that does not converge.

    Parameters
    ----------
    scheme
        A scheme with ``regularization(grid)``, the target ``eps``,
        ``start(grid)``, the first iterate, and ``residual(grid, v, eps)``
        and its sparse ``jacobian(grid, v, eps)``, such as
        :class:`ArgyrisMoment`.
    schedule
        A strictly decreasing sequence of positive ``eps``; those above the
        target are solved first. By default the ``eps`` of the paper's
        Table 1, from ``0.75`` to ``5e-4``; ``()`` solves at the target
        alone.
    max_iter
        Most Newton steps at each ``eps``.
    tol
        A level has converged when a Newton step changes no scaled unknown
        by more than ``tol``: the values at the vertices, and the
        derivatives times ``h`` or ``h^2``. Newton converges quadratically,
        so the iterate after that step is far closer; the changes stall at
        the rounding level, about ``1e-10`` at ``n = 111``, which a smaller
        ``tol`` may not reach.

    Raises
    ------
    ValueError
        On construction, if ``schedule`` is not a strictly decreasing
        sequence of positive numbers.

    Notes
    -----
    ``Result.info`` holds ``epsilon``, the target; ``levels``, one entry per
    ``eps`` solved, with its ``epsilon``, ``iterations`` and ``converged``;
    and ``stop``: ``"converged"``, ``"max_iter"`` if a level ran out of
    steps, or ``"diverged"`` if a Newton step was not finite. ``iterations``
    and ``history`` count every Newton step of every level, and the
    callbacks see them numbered across levels, with the level's ``epsilon``
    beside the ``update``.
    """

    measure: ClassVar[str] = "update"
    requires: ClassVar[tuple[str, ...]] = (
        "regularization",
        "start",
        "residual",
        "jacobian",
    )

    schedule: tuple[float, ...] = PAPER_SCHEDULE
    max_iter: int = 20
    tol: float = 1e-8

    def __post_init__(self) -> None:
        super().__post_init__()
        # An empty schedule solves at the target alone.
        schedule = floats("schedule", self.schedule) if self.schedule != () else ()
        if any(e <= 0.0 for e in schedule) or any(
            a <= b for a, b in itertools.pairwise(schedule)
        ):
            raise ValueError(
                "schedule must be a strictly decreasing sequence of positive "
                f"numbers, got {schedule}"
            )
        object.__setattr__(self, "schedule", schedule)

    @property
    def _scheme(self) -> _MomentScheme:
        """The scheme, typed by the methods :meth:`check` makes sure it has."""
        return cast(_MomentScheme, self.scheme)

    def epsilons(self, grid: Any) -> tuple[float, ...]:
        """Return the ``eps`` the continuation solves, the target last.

        Parameters
        ----------
        grid
            The scheme's grid.

        Returns
        -------
        tuple of float
        """
        target = self._scheme.regularization(grid)
        return (*(e for e in self.schedule if e > target), target)

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Return the scheme's start.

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
        return self._scheme.start(context)

    def levels(
        self, problem: Problem, grid: Any, callbacks: Sequence[Callback] = ()
    ) -> Iterator[tuple[float, Trace[np.ndarray]]]:
        """Solve at each ``eps`` of :meth:`epsilons` in turn; yield each level's result.

        The first level starts from :meth:`initial_guess`, every other from
        the level before; the levels stop after the first that does not
        converge. :meth:`run` takes the last.

        Parameters
        ----------
        problem
            The problem.
        grid
            The scheme's grid, from :meth:`setup`.
        callbacks
            Each gets ``on_step_end`` after every Newton step, numbered
            across levels, with ``{"update": ..., "epsilon": ...}``.

        Yields
        ------
        tuple
            The level's ``eps`` and the :class:`~maesolvers.core.solver.Trace`
            of its Newton steps, whose ``state`` the scheme's ``solution``
            turns into the solution at that ``eps``.
        """
        iterate = self.initial_guess(problem, grid)
        steps = 0
        for epsilon in self.epsilons(grid):
            continued = [_Continued(c, steps, epsilon) for c in callbacks]
            trace = self.run_from(problem, Level(grid, epsilon), continued, iterate)
            steps += trace.iterations
            yield epsilon, trace
            if not trace.converged:
                return
            iterate = trace.state

    def run(
        self, problem: Problem, context: Any, callbacks: Sequence[Callback]
    ) -> Trace[np.ndarray]:
        """Run :meth:`levels` to the target, or to the first level that does not converge.

        Parameters
        ----------
        problem
            The problem.
        context
            The scheme's grid.
        callbacks
            As in :meth:`levels`.

        Returns
        -------
        Trace
            The last level's iterate; ``info`` holds ``epsilon``, ``levels``
            and ``stop``.
        """
        history: list[float] = []
        levels: list[dict[str, Any]] = []
        last: Trace[np.ndarray] | None = None
        for epsilon, trace in self.levels(problem, context, callbacks):
            history.extend(trace.history)
            levels.append(
                {
                    "epsilon": epsilon,
                    "iterations": trace.iterations,
                    "converged": trace.converged,
                }
            )
            last = trace
        assert last is not None  # the target is always a level
        if last.converged:
            stop = "converged"
        elif last.iterations < self.max_iter:
            stop = "diverged"
        else:
            stop = "max_iter"
        info = {
            "epsilon": self._scheme.regularization(context),
            "levels": tuple(levels),
            "stop": stop,
        }
        return Trace(last.state, len(history), last.converged, tuple(history), info)

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One undamped Newton step at the level's ``eps``.

        Parameters
        ----------
        problem
            The problem.
        context
            The :class:`Level`: the grid and the ``eps``.
        iterate
            The current scaled unknowns.

        Returns
        -------
        tuple or None
            The next unknowns and the largest change of one; None if the
            step is not finite (a singular Jacobian, an overflow).
        """
        grid, epsilon = cast(Level, context)
        residual = self._scheme.residual(grid, iterate, epsilon)
        if not np.all(np.isfinite(residual)):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MatrixRankWarning)
            jacobian = self._scheme.jacobian(grid, iterate, epsilon)
            direction = np.asarray(spsolve(jacobian, -residual))
        if not np.all(np.isfinite(direction)):
            return None
        return iterate + direction, float(np.max(np.abs(direction)))

    def converged(self, problem: Problem, context: Any, measure: float) -> bool:
        """Whether the Newton step changed no scaled unknown by more than ``tol``.

        Parameters
        ----------
        problem
            The problem.
        context
            The :class:`Level`.
        measure
            The largest change of a scaled unknown.

        Returns
        -------
        bool
        """
        return measure <= self.tol


# A preset lists its mixin before the iteration, as in maesolvers.classical.presets.
if TYPE_CHECKING:
    _IterationBase = MomentContinuation
else:

    class _IterationBase:
        """Empty at run time; a type checker sees MomentContinuation."""


@dataclass(frozen=True, kw_only=True)
class _MomentPreset(_IterationBase):
    """The fields and support of the preset on :class:`ArgyrisMoment`.

    Listed first among the preset's bases, so its ``__post_init__`` builds
    the scheme from ``n`` and ``epsilon`` before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = ArgyrisMoment.domains
    boundaries: ClassVar[tuple[type, ...]] = ArgyrisMoment.boundaries
    dims: ClassVar[tuple[int, ...] | None] = ArgyrisMoment.dims

    scheme: ArgyrisMoment = field(init=False, repr=False)
    n: int = ArgyrisMoment.n
    epsilon: float | None = ArgyrisMoment.epsilon

    def __post_init__(self) -> None:
        scheme = ArgyrisMoment(n=self.n, epsilon=self.epsilon)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", scheme.n)
        object.__setattr__(self, "epsilon", scheme.epsilon)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FEVanishingMoment(_MomentPreset, MomentContinuation):
    """The vanishing moment method of Feng and Neilan (2011) on Argyris elements.

    ``FEVanishingMoment(n=n, epsilon=e, ...)`` is
    ``MomentContinuation(scheme=ArgyrisMoment(n=n, epsilon=e), ...)``: the
    regularised equation ``-eps laplace^2 u + det D^2 u = f`` with
    ``u = g`` and ``laplace u = eps`` on the boundary, in its Galerkin form
    on the Argyris elements of the box with ``n`` cells per side, solved by
    Newton's method continued from ``eps = 0.75`` down the ``eps`` of the
    paper's Table 1 to the target.

    Parameters
    ----------
    n
        Cells per side of the box (``h = 1/n`` on the unit square, ADR
        0001), at least 2; ``6 (n + 1)^2 + 3 n^2 + 2 n`` degrees of freedom.
    epsilon
        The target ``eps``, at least 0; None takes ``h^2``, the paper's best
        relation ``h = eps^(1/2)`` (Tests 3 and 4).
    schedule
        The larger ``eps`` solved first, as in :class:`MomentContinuation`.
    max_iter
        Most Newton steps at each ``eps``.
    tol
        A level has converged when a Newton step changes no scaled unknown
        by more than ``tol``.
    """
