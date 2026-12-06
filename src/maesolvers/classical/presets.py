"""Presets: named solvers for the common pairs of a scheme and an iteration.

A preset (ADR 0004) is an iteration whose scheme is built from flat
parameters, so the simple call ``FDPoisson(n=64).solve(problem)`` stays and
its :attr:`~maesolvers.core.solver.Solver.hparams` stay flat. The presets are
what :data:`maesolvers.registry.SOLVERS` and the comparison tables list, and
like every solver they declare their support on the class.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, TypedDict, TypeVar

from maesolvers.classical.filtered import Filtered
from maesolvers.classical.hybrid import Hybrid
from maesolvers.classical.iterations import (
    Howard,
    Newton,
    PoissonIteration,
    PolicyIteration,
    SchemeIteration,
    SweepNewton,
)
from maesolvers.classical.malbr import MALBR
from maesolvers.classical.meshfree import Meshfree
from maesolvers.classical.mixed import MixedHJB
from maesolvers.classical.monotone import Monotone17, stencil_dimension
from maesolvers.classical.multigrid import Multigrid
from maesolvers.classical.oliker_prussner import Adjacency, Layout, OlikerPrussner
from maesolvers.classical.schemes import Standard9
from maesolvers.classical.second_boundary import SecondBoundary
from maesolvers.classical.semilagrangian import SemiLagrangian
from maesolvers.classical.standard_box import StandardBox
from maesolvers.core._params import integer
from maesolvers.core.domains import Box
from maesolvers.core.problem import Problem, equation_forms
from maesolvers.core.solver import UnsupportedProblemError
from maesolvers.core.transport import can_check_mass_balance, check_mass_balance

# A preset lists its mixin before the iteration, so at run time the mixin's
# ``super()`` reaches the iteration and ``self`` has the iteration's fields. A type
# checker learns that from this base. At run time the base is an empty class:
# inheriting the iteration there would copy its fields, with SchemeIteration's
# defaults, into the mixin, and they would override the defaults of the preset's
# own iteration.
if TYPE_CHECKING:
    _IterationBase = SchemeIteration
else:

    class _IterationBase:
        """Empty at run time; a type checker sees SchemeIteration."""


@dataclass(frozen=True, kw_only=True)
class _Standard9Preset(_IterationBase):
    """The fields and support of a preset on :class:`Standard9`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from ``n`` and ``spline_degree`` before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = Standard9.domains
    boundaries: ClassVar[tuple[type, ...]] = Standard9.boundaries
    dims: ClassVar[tuple[int, ...] | None] = Standard9.dims

    scheme: Standard9 = field(init=False, repr=False)
    n: int = Standard9.n
    spline_degree: int = Standard9.spline_degree

    def __post_init__(self) -> None:
        scheme = Standard9(n=self.n, spline_degree=self.spline_degree)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", scheme.n)
        object.__setattr__(self, "spline_degree", scheme.spline_degree)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDNewton(_Standard9Preset, Newton):
    """The standard 9-point scheme solved by damped Newton.

    ``FDNewton(n=n, spline_degree=k, ...)`` is
    ``Newton(scheme=Standard9(n=n, spline_degree=k), ...)``. On a singular
    problem it may converge to a non-convex discrete root
    (``benchmarks/standard_fd.md``, Finding 2). It declares the equation
    forms ``rhs_u`` and ``rhs_gradient`` (ADR 0009), so it solves a problem
    whose ``f`` is an :class:`~maesolvers.core.problem.RHS`
    ``F(x, u, grad u)`` (``benchmarks/equation_forms_rhs.md``).

    Parameters
    ----------
    n
        Cells per side of the grid over the domain's bounding box
        (``h = 1/n`` on the unit square, ADR 0001), at least 2; on a box
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns.
    max_iter
        Most Newton steps.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``; next to a
        curved boundary the residual is row-scaled
        (:meth:`Standard9.residual
        <maesolvers.classical.schemes.Standard9.residual>`), so the test
        there is looser by the inverse of the smallest step fraction.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes on a box, 1 to 5; a grid with fewer than ``spline_degree``
        cells per side takes degree ``n``. On a curved domain the solution
        off the nodes is the Clough-Tocher interpolant, whatever the degree.
    """

    forms = frozenset({"rhs_u", "rhs_gradient"})

    start: None = field(default=None, init=False, repr=False)


@dataclass(frozen=True, kw_only=True)
class FDPoisson(_Standard9Preset, PoissonIteration):
    """The standard 9-point scheme solved by the Poisson iteration.

    ``FDPoisson(n=n, spline_degree=k, ...)`` is
    ``PoissonIteration(scheme=Standard9(n=n, spline_degree=k), ...)``, the
    "standard finite differences" column of Froese-Oberman 2011, Table 3.

    Parameters
    ----------
    n
        Cells per side of the grid over the domain's bounding box
        (``h = 1/n`` on the unit square, ADR 0001), at least 2; on a box
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns.
    max_iter
        Most iterations.
    tol
        Stop when successive iterates differ by at most ``tol`` at every node.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes on a box, 1 to 5; a grid with fewer than ``spline_degree``
        cells per side takes degree ``n``. On a curved domain the solution
        off the nodes is the Clough-Tocher interpolant, whatever the degree.
    """


_SquareSchemeT = TypeVar(
    "_SquareSchemeT", Monotone17, Hybrid, Filtered, MixedHJB, MALBR
)


class _SquareBoxCheck(_IterationBase, Generic[_SquareSchemeT]):
    """The ``check`` of a preset whose scheme needs a box with equal sides.

    Listed among a preset's bases before the iteration, whose ``check`` it
    extends.
    """

    domains: ClassVar[tuple[type, ...]]
    boundaries: ClassVar[tuple[type, ...]]
    dims: ClassVar[tuple[int, ...] | None]
    scheme: _SquareSchemeT

    def check(self, problem: Problem) -> None:
        """Raise if the problem is not a box with equal sides and a Dirichlet boundary.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        UnsupportedProblemError
            If the scheme does not support the problem; the message names the
            equal sides when the preset declares the problem's domain,
            boundary and dimension and handles its equation forms, and the
            forms it does not handle otherwise (ADR 0009).
        """
        if (
            self._declares(problem)
            and equation_forms(problem) <= self.handled_forms()
            and not self.scheme.supports(problem)
        ):
            raise UnsupportedProblemError(
                f"{type(self).__name__} does not support {problem.name}: "
                f"{type(self.scheme).__name__} needs a Box with equal sides"
            )
        super().check(problem)

    def _declares(self, problem: Problem) -> bool:
        """Whether the preset's class declares the problem's domain, boundary and dimension."""
        return (
            isinstance(problem.domain, self.domains)
            and isinstance(problem.boundary, self.boundaries)
            and problem.dim in (self.dims or ())
        )


@dataclass(frozen=True, kw_only=True)
class _Monotone17Preset(_SquareBoxCheck[Monotone17]):
    """The fields and support of a preset on :class:`Monotone17`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = Monotone17.domains
    boundaries: ClassVar[tuple[type, ...]] = Monotone17.boundaries
    dims: ClassVar[tuple[int, ...] | None] = Monotone17.dims

    scheme: Monotone17 = field(init=False, repr=False)
    n: int = Monotone17.n
    stencil: Literal[9, 17, 19, 33] | None = Monotone17.stencil
    boundary: Literal["narrow", "interpolate"] = Monotone17.boundary
    jacobian_floor: float = Monotone17.jacobian_floor
    spline_degree: int = Monotone17.spline_degree

    def __post_init__(self) -> None:
        scheme = Monotone17(
            n=self.n,
            stencil=self.stencil,
            boundary=self.boundary,
            jacobian_floor=self.jacobian_floor,
            spline_degree=self.spline_degree,
        )
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", scheme.n)
        object.__setattr__(self, "stencil", scheme.stencil)
        object.__setattr__(self, "jacobian_floor", scheme.jacobian_floor)
        object.__setattr__(self, "spline_degree", scheme.spline_degree)
        super().__post_init__()

    def check(self, problem: Problem) -> None:
        """Raise if the scheme does not support the problem.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        UnsupportedProblemError
            If the scheme does not support the problem; the message names the
            stencil's dimension when that is what is missing, as for a 3D
            problem with the default 17-point stencil.
        """
        dim = self.scheme.dim
        if self._declares(problem) and dim is not None and problem.dim != dim:
            raise UnsupportedProblemError(
                f"{type(self).__name__} does not support {problem.name}: the "
                f"{self.scheme.stencil}-point stencil is {dim}D"
            )
        super().check(problem)


@dataclass(frozen=True, kw_only=True)
class FDMonotone(_Monotone17Preset, Newton):
    """The monotone wide-stencil scheme solved by damped Newton.

    ``FDMonotone(n=n, stencil=s, ...)`` is
    ``Newton(scheme=Monotone17(n=n, stencil=s, ...), ...)``, the monotone
    columns of Froese-Oberman 2011, Table 3 (SIAM J. Numer. Anal. and
    J. Comput. Phys.), and with ``stencil=19`` the 3D scheme of the SIAM
    paper's Table 4 (``FDMonotone(n=31, stencil=19).solve(T9)``). Newton
    uses the scheme's generalised Jacobian, so it is a semi-smooth Newton
    method; ``max_iter`` is higher than ``Newton``'s, because T2 needs about
    60 steps with the 9-point stencil (``docs/methods/monotone17.md``).

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit box, ADR 0001), so
        ``(n + 1)^d`` nodes and ``(n - 1)^d`` unknowns; at least 2.
    stencil
        Points of the stencil: 9, 17 or 33 for a 2D problem, 19 for a 3D
        one. None (the default) takes the problem's dimension: 17 points in
        2D, the 19-point scheme in 3D.
    boundary
        ``"narrow"`` or ``"interpolate"``, as in :class:`Monotone17`.
    jacobian_floor
        The floor of the Jacobian's factors, times ``1 / (2 h^2)``, as in
        :class:`Monotone17`.
    max_iter
        Most Newton steps.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.
    """

    start: None = field(default=None, init=False, repr=False)
    max_iter: int = 200


@dataclass(frozen=True, kw_only=True)
class _HybridPreset(_SquareBoxCheck[Hybrid]):
    """The fields and support of a preset on :class:`Hybrid`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = Hybrid.domains
    boundaries: ClassVar[tuple[type, ...]] = Hybrid.boundaries
    dims: ClassVar[tuple[int, ...] | None] = Hybrid.dims

    scheme: Hybrid = field(init=False, repr=False)
    start: FDMonotone = field(init=False, repr=False)
    n: int = Hybrid.n
    stencil: Literal[9, 17, 33] = Hybrid.stencil
    boundary: Literal["narrow", "interpolate"] = Hybrid.boundary
    jacobian_floor: float = Hybrid.jacobian_floor
    spline_degree: int = Hybrid.spline_degree
    epsilon: float | None = Hybrid.epsilon
    band: float = Hybrid.band

    def __post_init__(self) -> None:
        if stencil_dimension(integer("stencil", self.stencil, 1)) != 2:
            raise ValueError(
                f"{type(self).__name__}'s stencil must be 9, 17 or 33 points, got "
                f"{self.stencil}: its standard scheme, Standard9, is 2D"
            )
        scheme = Hybrid(
            n=self.n,
            stencil=self.stencil,
            boundary=self.boundary,
            jacobian_floor=self.jacobian_floor,
            spline_degree=self.spline_degree,
            epsilon=self.epsilon,
            band=self.band,
        )
        start = FDMonotone(
            n=scheme.n,
            stencil=scheme.stencil,
            boundary=scheme.boundary,
            jacobian_floor=scheme.jacobian_floor,
            spline_degree=scheme.spline_degree,
            tol=self.tol,
        )
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "start", start)
        for name in (
            "n",
            "stencil",
            "jacobian_floor",
            "spline_degree",
            "epsilon",
            "band",
        ):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDHybrid(_HybridPreset, Newton):
    """The hybrid scheme of Froese-Oberman 2011 solved by damped Newton.

    ``FDHybrid(n=n, stencil=s, epsilon=e, band=b, tol=t, ...)`` is
    ``Newton(scheme=Hybrid(n=n, stencil=s, epsilon=e, band=b, ...),
    start=FDMonotone(n=n, stencil=s, tol=t, ...), tol=t, ...)``: Newton on
    the hybrid scheme from the root of the monotone scheme, which the
    Poisson start does not reach on T2 (``benchmarks/hybrid.md``). It is
    the column "Hybrid" of Froese-Oberman 2011, Table 3 (J. Comput. Phys.):
    the standard 9-point scheme where the data are regular, the monotone
    wide-stencil scheme within ``band`` grid steps of the boundary and of
    where ``f`` is at most ``epsilon`` or at least ``1 / epsilon``.
    The start keeps ``FDMonotone``'s budget of 200 steps whatever
    ``max_iter``; ``Result.info["start_iterations"]`` and
    ``info["start_converged"]`` report it.

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit square, ADR 0001), so
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns; at least 2.
    stencil
        Points of the monotone scheme's stencil: 9, 17 or 33.
    boundary
        ``"narrow"`` or ``"interpolate"``, as in :class:`Monotone17`.
    jacobian_floor
        The floor of the monotone Jacobian's factors, times ``1 / (2 h^2)``,
        as in :class:`Monotone17`.
    epsilon
        The threshold of the switching rule, or None for ``h``.
    band
        Radius in grid steps of the monotone neighbourhood, at least 0.
    max_iter
        Most Newton steps on the hybrid scheme.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``, on the hybrid
        scheme and on the start.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.
    """

    max_iter: int = 200


@dataclass(frozen=True, kw_only=True)
class _FilteredPreset(_SquareBoxCheck[Filtered]):
    """The fields and support of a preset on :class:`Filtered`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme, :class:`Standard9` filtered with :class:`Monotone17` on one grid,
    from the flat fields before the iteration checks it. The support is
    Monotone17's in 2D, which Standard9's contains.
    """

    domains: ClassVar[tuple[type, ...]] = Monotone17.domains
    boundaries: ClassVar[tuple[type, ...]] = Monotone17.boundaries
    dims: ClassVar[tuple[int, ...] | None] = Standard9.dims

    scheme: Filtered = field(init=False, repr=False)
    n: int = Monotone17.n
    stencil: Literal[9, 17, 33] = 17  # Monotone17's default, a 2D stencil
    boundary: Literal["narrow", "interpolate"] = Monotone17.boundary
    jacobian_floor: float = Monotone17.jacobian_floor
    epsilon: float | None = None
    spline_degree: int = Monotone17.spline_degree

    def __post_init__(self) -> None:
        monotone = Monotone17(
            n=self.n,
            stencil=self.stencil,
            boundary=self.boundary,
            jacobian_floor=self.jacobian_floor,
            spline_degree=self.spline_degree,
        )
        if monotone.dim != 2:
            raise ValueError(
                f"{type(self).__name__}'s stencil must be 9, 17 or 33 points, got "
                f"{monotone.stencil}: its accurate scheme, Standard9, is 2D"
            )
        accurate = Standard9(n=monotone.n, spline_degree=monotone.spline_degree)
        scheme = Filtered(accurate=accurate, monotone=monotone, epsilon=self.epsilon)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", monotone.n)
        object.__setattr__(self, "stencil", monotone.stencil)
        object.__setattr__(self, "jacobian_floor", monotone.jacobian_floor)
        object.__setattr__(self, "epsilon", scheme.epsilon)
        object.__setattr__(self, "spline_degree", monotone.spline_degree)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDFiltered(_FilteredPreset, Newton):
    """The filtered scheme of Froese and Oberman (2013) solved by Newton.

    ``FDFiltered(n=n, stencil=s, ...)`` is ``Newton(scheme=Filtered(
    accurate=Standard9(n=n), monotone=Monotone17(n=n, stencil=s, ...)))``
    with ``max_iter=200``: the standard 9-point scheme where it nearly agrees
    with the monotone wide-stencil scheme, the monotone scheme where they
    differ by more than twice the filter width (``docs/methods/filtered.md``).

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit square, ADR 0001), so
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns; at least 2.
    stencil
        Points of the monotone scheme's stencil: 9, 17 or 33.
    boundary
        ``"narrow"`` or ``"interpolate"``, as in :class:`Monotone17`.
    jacobian_floor
        The floor of the monotone Jacobian's factors, times ``1 / (2 h^2)``,
        as in :class:`Monotone17`.
    epsilon
        The filter width; None takes Froese and Oberman's
        ``sqrt(h) + dtheta / 10``, as in :class:`Filtered`.
    max_iter
        Most Newton steps.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.
    """

    start: None = field(default=None, init=False, repr=False)
    max_iter: int = 200


@dataclass(frozen=True, kw_only=True)
class _MixedPreset(_SquareBoxCheck[MixedHJB]):
    """The fields and support of a preset on :class:`MixedHJB`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = MixedHJB.domains
    boundaries: ClassVar[tuple[type, ...]] = MixedHJB.boundaries
    dims: ClassVar[tuple[int, ...] | None] = MixedHJB.dims

    scheme: MixedHJB = field(init=False, repr=False)
    n: int = MixedHJB.n
    angles: int | None = MixedHJB.angles
    wide_search: Literal["outside", "everywhere", "only"] = MixedHJB.wide_search
    spline_degree: int = MixedHJB.spline_degree

    def __post_init__(self) -> None:
        scheme = MixedHJB(
            n=self.n,
            angles=self.angles,
            wide_search=self.wide_search,
            spline_degree=self.spline_degree,
        )
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", scheme.n)
        object.__setattr__(self, "angles", scheme.angles)
        object.__setattr__(self, "wide_search", scheme.wide_search)
        object.__setattr__(self, "spline_degree", scheme.spline_degree)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDMixed(_MixedPreset, PolicyIteration):
    """The monotone mixed scheme of Chen, Wan and Lin (2018) solved by policy iteration.

    ``FDMixed(n=n, angles=M, ...)`` is
    ``PolicyIteration(scheme=MixedHJB(n=n, angles=M, ...), ...)``, the
    "proposed mixed stencil scheme" of Chen-Wan-Lin 2018, Tables 1 to 4:
    the standard 7-point stencil for the controls where it is monotone, the
    semi-Lagrangian wide stencil for the others. By default the wide
    stencil competes only where neither 7-point stationary point, eq. (30),
    lies in its region, the rule the paper's tables follow; that rule is
    not monotone everywhere, and policy iteration can then cycle or reach a
    second root (``benchmarks/chen_wan_lin2018.md``, Findings 2, 5 to 7): on
    the catalogue's T4 it cycles from ``n = 48`` on, the default ``n = 64``
    included, where ``wide_search="everywhere"`` converges.
    ``wide_search="everywhere"`` is the monotone maximum over all controls
    (``docs/methods/chen_wan_lin2018.md``).

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit square, ADR 0001), so
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns; at least 2. The
        paper's ``N`` is ``n`` (``benchmarks/chen_wan_lin2018.md``,
        Finding 1).
    angles
        The number ``M`` of angles of the wide-stencil search, at least 1;
        None takes ``n``, the paper's ``M = N``.
    wide_search
        Where the wide-stencil controls compete: ``"outside"`` (the paper's
        tables), ``"everywhere"`` (its Section 5.2, monotone) or ``"only"``
        (the pure semi-Lagrangian scheme); :class:`MixedHJB`.
    max_iter
        Most policy iterations.
    tol
        Stop when the max residual of the HJB equation is at most ``tol``,
        the paper's ``1e-6`` by default.
    krylov_tol
        None solves each policy's system by sparse LU; a value, by BiCGSTAB
        with an incomplete LU (:class:`PolicyIteration`).
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.
    """


@dataclass(frozen=True, kw_only=True)
class _StandardBoxPreset(_IterationBase):
    """The fields and support of a preset on :class:`StandardBox`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from ``n`` and ``spline_degree`` before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = StandardBox.domains
    boundaries: ClassVar[tuple[type, ...]] = StandardBox.boundaries
    dims: ClassVar[tuple[int, ...] | None] = StandardBox.dims

    scheme: StandardBox = field(init=False, repr=False)
    n: int = StandardBox.n
    spline_degree: int = StandardBox.spline_degree

    def __post_init__(self) -> None:
        scheme = StandardBox(n=self.n, spline_degree=self.spline_degree)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "n", scheme.n)
        object.__setattr__(self, "spline_degree", scheme.spline_degree)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDMultigrid(_StandardBoxPreset, Multigrid):
    """The standard scheme on a 2D or 3D box solved by full multigrid.

    ``FDMultigrid(n=n, spline_degree=k, ...)`` is
    ``Multigrid(scheme=StandardBox(n=n, spline_degree=k), ...)``, the
    FMG-FAS method of Liu, Froese, Oberman and Xiao (2017): one full
    multigrid cycle, then FAS V-cycles until the residual meets ``tol``, with
    the nonlinear Gauss-Seidel smoother that picks the convex root at each
    node (``docs/methods/multigrid.md``). It supports 2D and 3D boxes with
    equal sides and Dirichlet data.

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit box, ADR 0001), at least 2;
        a power of 2 gives the paper's nested grids.
    ordering
        ``"lexicographic"`` or ``"red-black"``, the order of the Gauss-Seidel
        sweeps.
    pre_sweeps, post_sweeps
        Sweeps before and after the coarse-grid correction.
    coarsest_sweeps
        Sweeps on the grid of 2 cells per side.
    max_iter
        Most cycles, the full multigrid cycle included.
    tol
        Stop when the RMS of the residual over the unknowns is at most
        ``tol * max(1, max |f|)``; the history reports the paper's relative
        residual (:class:`~maesolvers.classical.multigrid.Multigrid`).
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.
    """


class _SecondBoundaryShared(TypedDict):
    """The fields the filtered scheme and its monotone start share."""

    n: int
    stencil: Literal[9, 17, 33]
    directions: int | None
    box: Box | None
    jacobian_floor: float
    spline_degree: int


@dataclass(frozen=True, kw_only=True)
class _SecondBoundaryPreset(_IterationBase):
    """The fields and support of a preset on :class:`SecondBoundary`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    filtered scheme and the monotone start from the flat fields before the
    iteration checks them.
    """

    domains: ClassVar[tuple[type, ...]] = SecondBoundary.domains
    boundaries: ClassVar[tuple[type, ...]] = SecondBoundary.boundaries
    dims: ClassVar[tuple[int, ...] | None] = SecondBoundary.dims

    scheme: SecondBoundary = field(init=False, repr=False)
    start: Newton = field(init=False, repr=False)
    n: int = SecondBoundary.n
    stencil: Literal[9, 17, 33] = SecondBoundary.stencil
    epsilon: float | None = SecondBoundary.epsilon
    directions: int | None = SecondBoundary.directions
    box: Box | None = SecondBoundary.box
    jacobian_floor: float = SecondBoundary.jacobian_floor
    spline_degree: int = SecondBoundary.spline_degree

    def __post_init__(self) -> None:
        shared: _SecondBoundaryShared = {
            "n": self.n,
            "stencil": self.stencil,
            "directions": self.directions,
            "box": self.box,
            "jacobian_floor": self.jacobian_floor,
            "spline_degree": self.spline_degree,
        }
        scheme = SecondBoundary(interior="filtered", epsilon=self.epsilon, **shared)
        monotone = SecondBoundary(interior="monotone", **shared)
        start = Newton(scheme=monotone, max_iter=200, tol=self.tol)
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "start", start)
        for name in (*shared, "epsilon"):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDTransport(_SecondBoundaryPreset, Newton):
    """The second boundary value problem by the method of Benamou-Froese-Oberman 2014.

    ``FDTransport(n=n, ...)`` is ``Newton(scheme=SecondBoundary(n=n,
    interior="filtered", ...), start=Newton(scheme=SecondBoundary(n=n,
    interior="monotone", ...), max_iter=200, tol=tol), ...)``: the filtered
    compact scheme with the transport condition on the boundary ring, solved
    by Newton from the root of the monotone scheme on the same grid, which
    Newton on the filtered scheme does not reach from the Poisson start on
    a domain embedded in the square (``benchmarks/bfo2014.md``). Its
    ``check`` also runs :func:`~maesolvers.core.transport.check_mass_balance`
    where that can compute both sides; on a domain or target of your own it
    warns that the balance is unchecked and solves.

    It declares the equation form ``target_density`` (ADR 0009), as its
    scheme and its start do, so it solves ``Transport(target, density=g)``,
    ``det D^2 u = f / g(grad u)``, with ``g`` inside the paper's operators
    (:class:`~maesolvers.classical.second_boundary.SecondBoundary`) and
    the mass balance ``int_X f = int_Y g``.

    Parameters
    ----------
    n
        Cells per side of the square (``h = side / n``, ADR 0001), so
        ``(n + 1)^2`` unknowns; at least 2.
    stencil
        Points of the monotone stencil: 9 (the paper's), 17 or 33.
    epsilon
        The filter width, or None for the paper's ``sqrt(h) + dtheta``.
    directions
        Directions of the boundary equation, or None for the face normals
        of a Box target and 512 for any other, as in :class:`SecondBoundary`.
    box
        The square the grid covers, or None for the domain's bounding box.
    jacobian_floor
        The floor of the monotone Jacobian's factors, times ``1 / (2 h^2)``.
    max_iter
        Most Newton steps on the filtered scheme; the start keeps a budget
        of 200 steps whatever ``max_iter``.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``, on the
        filtered scheme and on the start; with a target density ``g``,
        ``f / g`` at the start map in place of ``f``
        (:meth:`SecondBoundary.rhs
        <maesolvers.classical.second_boundary.SecondBoundary.rhs>`).
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5.

    Attributes
    ----------
    forms : frozenset of str
        ``{"target_density"}``.
    """

    forms = frozenset({"target_density"})

    max_iter: int = 200

    def check(self, problem: Problem) -> None:
        """Raise unless the scheme supports the problem and its mass balances.

        The balance is checked where
        :func:`~maesolvers.core.transport.can_check_mass_balance` is True:
        a :class:`~maesolvers.core.domains.Box`,
        :class:`~maesolvers.core.domains.Disk` or
        :class:`~maesolvers.core.domains.Ellipse` domain and target. On
        another domain or target, which the scheme supports through its
        support function, it warns instead; an imbalance then shows in
        ``Result.info["u_anchor"]``, the constant that absorbs it.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        UnsupportedProblemError
            If the scheme does not support the problem.
        ValueError
            If the problem is out of mass balance
            (:func:`~maesolvers.core.transport.check_mass_balance`).

        Warns
        -----
        UserWarning
            If the mass balance cannot be checked.
        """
        super().check(problem)
        if can_check_mass_balance(problem):
            check_mass_balance(problem)
        else:
            warnings.warn(
                f"FDTransport does not check the mass balance of {problem.name}: "
                "check_mass_balance integrates over a Box, Disk or Ellipse domain "
                "and knows the volume of such a target only; compare the integral "
                "of f with the target's volume yourself, or read "
                'Result.info["u_anchor"]',
                UserWarning,
                stacklevel=3,
            )


@dataclass(frozen=True, kw_only=True)
class _SemiLagrangianPreset(_IterationBase):
    """The fields and support of a preset on :class:`SemiLagrangian`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = SemiLagrangian.domains
    boundaries: ClassVar[tuple[type, ...]] = SemiLagrangian.boundaries
    dims: ClassVar[tuple[int, ...] | None] = SemiLagrangian.dims

    scheme: SemiLagrangian = field(init=False, repr=False)
    n: int = SemiLagrangian.n
    stencil_factor: float = SemiLagrangian.stencil_factor
    directions: int = SemiLagrangian.directions

    def __post_init__(self) -> None:
        scheme = SemiLagrangian(
            n=self.n, stencil_factor=self.stencil_factor, directions=self.directions
        )
        object.__setattr__(self, "scheme", scheme)
        for name in ("n", "stencil_factor", "directions"):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDSemiLagrangian(_SemiLagrangianPreset, Howard):
    """The semi-Lagrangian scheme of Feng and Jensen (2017) solved by Howard's algorithm.

    ``FDSemiLagrangian(n=n, stencil_factor=m, directions=d, ...)`` is
    ``Howard(scheme=SemiLagrangian(n=n, stencil_factor=m, directions=d),
    ...)``: the HJB form of the equation, with semi-Lagrangian second
    differences of stencil size ``m h`` along ``d`` directions, on the
    nodes of a uniform grid instead of the paper's unstructured triangular
    grid (``docs/methods/feng_jensen2017.md``).

    Parameters
    ----------
    n
        Cells per side of the grid over the domain's bounding box
        (``h = 1/n`` on the unit square, ADR 0001), at least 2.
    stencil_factor
        ``m`` in the stencil size ``k = m h``, positive.
    directions
        Number of stencil directions over ``[0, pi)``, even and at least 4.
    max_iter
        Most steps of Howard's algorithm.
    tol
        Stop when a step changes no unknown by more than ``tol``.
    """


@dataclass(frozen=True, kw_only=True)
class _MALBRPreset(_SquareBoxCheck[MALBR]):
    """The fields and support of a preset on :class:`MALBR`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme and the start from the flat fields before the iteration checks
    them.
    """

    domains: ClassVar[tuple[type, ...]] = MALBR.domains
    boundaries: ClassVar[tuple[type, ...]] = MALBR.boundaries
    dims: ClassVar[tuple[int, ...] | None] = MALBR.dims

    scheme: MALBR = field(init=False, repr=False)
    start: FDMonotone = field(init=False, repr=False)
    n: int = MALBR.n
    boundary_layer: int = MALBR.boundary_layer
    boundary_width: int = MALBR.boundary_width
    jacobian_floor: float = MALBR.jacobian_floor
    spline_degree: int = MALBR.spline_degree

    def __post_init__(self) -> None:
        scheme = MALBR(
            n=self.n,
            boundary_layer=self.boundary_layer,
            boundary_width=self.boundary_width,
            jacobian_floor=self.jacobian_floor,
            spline_degree=self.spline_degree,
        )
        start = FDMonotone(
            n=scheme.n,
            jacobian_floor=scheme.jacobian_floor,
            spline_degree=scheme.spline_degree,
            tol=self.tol,
        )
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "start", start)
        for name in (
            "n",
            "boundary_layer",
            "boundary_width",
            "jacobian_floor",
            "spline_degree",
        ):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDMALBR(_MALBRPreset, Newton):
    """The MA-LBR scheme of Benamou, Collino and Mirebeau (2016) solved by damped Newton.

    ``FDMALBR(n=n, tol=t, ...)`` is ``Newton(scheme=MALBR(n=n, ...),
    start=FDMonotone(n=n, tol=t, ...), tol=t, max_iter=200)``: the monotone
    and consistent scheme of lattice basis reduction, with the stencil
    refined at every evaluation by the paper's Algorithm 2, from the 8-point
    stencil inside and the 48-point stencil on the layer of 4 nodes along
    the boundary, the paper's choice (Section 4). Newton uses the scheme's
    generalised Jacobian, so it is a semi-smooth Newton method. It starts
    from the root of the monotone 17-point scheme, which is close to the
    solution, so Newton takes fewer steps and the refinement descends less
    deep: from ``Newton``'s Poisson start the iterates are far from convex,
    the refinement descends deep into the tree, the operator has kinks, and
    on the smoothed cone T24 at ``n = 200`` the line search stalls
    (``benchmarks/ma_lbr.md``, Finding 2). The monotone root does not make
    the operator positive: at some nodes a superbase that the refinement
    visits has a nonpositive second difference, so the operator is not
    positive there, nor at some node along the first Newton steps. The
    paper starts from a convex extension of the boundary data and damps the
    step by powers of 0.7, keeping the operator positive
    (``docs/methods/ma_lbr.md``). The start keeps ``FDMonotone``'s budget of
    200 steps whatever ``max_iter``; ``Result.info["start_iterations"]`` and
    ``info["start_converged"]`` report it.

    Parameters
    ----------
    n
        Cells per side (``h = 1/n`` on the unit square, ADR 0001), so
        ``(n + 1)^2`` nodes and ``(n - 1)^2`` unknowns; at least 2.
    boundary_layer
        The interior nodes within this many steps of the boundary take the
        wide stencil, as in :class:`MALBR`.
    boundary_width
        The width of the wide stencil, 4 for its 48 points, as in
        :class:`MALBR`.
    jacobian_floor
        The floor of the derivatives in the Jacobian, times ``1 / (2 h^2)``,
        as in :class:`MALBR`, and of the start's, as in :class:`Monotone17`.
    max_iter
        Most Newton steps on the MA-LBR scheme.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``, on the MA-LBR
        scheme and on the start.
    spline_degree
        Degree of the tensor spline that evaluates the solution off the
        nodes, 1 to 5; a grid with fewer than ``spline_degree`` cells per
        side takes degree ``n``.
    """

    max_iter: int = 200


@dataclass(frozen=True, kw_only=True)
class _OlikerPrussnerPreset(_IterationBase):
    """The fields and support of a preset on :class:`OlikerPrussner`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = OlikerPrussner.domains
    boundaries: ClassVar[tuple[type, ...]] = OlikerPrussner.boundaries
    dims: ClassVar[tuple[int, ...] | None] = OlikerPrussner.dims

    scheme: OlikerPrussner = field(init=False, repr=False)
    n: int = OlikerPrussner.n
    layout: Layout = OlikerPrussner.layout
    adjacency: Adjacency = OlikerPrussner.adjacency
    jacobian_floor: float = OlikerPrussner.jacobian_floor

    def __post_init__(self) -> None:
        scheme = OlikerPrussner(
            n=self.n,
            layout=self.layout,
            adjacency=self.adjacency,
            jacobian_floor=self.jacobian_floor,
        )
        object.__setattr__(self, "scheme", scheme)
        for name in ("n", "layout", "adjacency", "jacobian_floor"):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class OlikerPrussnerNewton(_OlikerPrussnerPreset, SweepNewton):
    """The discretisation of Oliker and Prussner (1988) solved by Newton with runs.

    ``OlikerPrussnerNewton(n=n, ...)`` is ``SweepNewton(scheme=
    OlikerPrussner(n=n, ...), ...)``: the measure of the subdifferential of
    the convex envelope of the nodal values, with the masses
    ``f(x_i) |V_i|`` on the Voronoi cells of a lattice of nodes, solved by
    Newton's method with the Jacobian of Lemma 4.1 from the Poisson start,
    and, where it fails, by the runs of local solves of the paper's first
    algorithm from the envelope of its last iterate until every node is a
    strict corner (Lemma 4.3), then Newton again: the paper's second
    algorithm, from another start (``benchmarks/oliker_prussner.md``). The
    solution is the envelope, piecewise linear on the faces of the lower
    hull; it has no Hessian.

    Parameters
    ----------
    n
        Cells per side of the domain's bounding box (``h = 1/n`` on the unit
        square, ADR 0001), at least 2, as in :class:`OlikerPrussner`.
    layout
        ``"lattice"`` or ``"rings"``, as in :class:`OlikerPrussner`.
    adjacency
        ``"edges"`` or ``"triangulation"``, the neighbours of a run, as in
        :class:`OlikerPrussner`.
    jacobian_floor
        The weight of the Voronoi Laplacian added to the Jacobian, as in
        :class:`OlikerPrussner`.
    max_iter
        Most Newton steps in each round.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``, the residual
        ``(measure - mu_i) / |V_i|``.
    sweeps
        Most runs of local solves in a fallback.
    fallbacks
        Most fallbacks.
    """

    start: None = field(default=None, init=False, repr=False)


@dataclass(frozen=True, kw_only=True)
class _MeshfreePreset(_IterationBase):
    """The fields and support of a preset on :class:`Meshfree`.

    Listed first among a preset's bases, so its ``__post_init__`` builds the
    scheme from the flat fields before the iteration checks it.
    """

    domains: ClassVar[tuple[type, ...]] = Meshfree.domains
    boundaries: ClassVar[tuple[type, ...]] = Meshfree.boundaries
    dims: ClassVar[tuple[int, ...] | None] = Meshfree.dims

    scheme: Meshfree = field(init=False, repr=False)
    n: int = Meshfree.n
    frames: int | None = Meshfree.frames
    clearance: float = Meshfree.clearance
    boundary_density: float = Meshfree.boundary_density
    jacobian_floor: float = Meshfree.jacobian_floor

    def __post_init__(self) -> None:
        scheme = Meshfree(
            n=self.n,
            frames=self.frames,
            clearance=self.clearance,
            boundary_density=self.boundary_density,
            jacobian_floor=self.jacobian_floor,
        )
        object.__setattr__(self, "scheme", scheme)
        for name in ("n", "frames", "clearance", "boundary_density", "jacobian_floor"):
            object.__setattr__(self, name, getattr(scheme, name))
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class FDMeshfree(_MeshfreePreset, Newton):
    """The meshfree monotone scheme of Froese (2017) solved by damped Newton.

    ``FDMeshfree(n=n, ...)`` is ``Newton(scheme=Meshfree(n=n, ...), ...)``:
    the monotone scheme of B. D. Froese, "Convergent approximation of
    non-continuous surfaces of prescribed Gaussian curvature" (arXiv
    1601.06315), eq. (24), on a uniform grid inside the domain with points
    much closer together on its boundary, solved by Newton's method with
    the scheme's generalised Jacobian from the Poisson start; the paper
    solves the same discrete equations by an explicit iteration
    (``benchmarks/froese_meshfree.md``). It declares the equation form
    ``rhs_gradient`` (ADR 0009) and not ``rhs_u``, so it solves prescribed
    Gaussian curvature, ``det D^2 u = kappa(x) (1 + |grad u|^2)^2``, T60.

    Parameters
    ----------
    n
        Cells across the shortest side of the bounding box (``h = 1/n`` on
        the unit square and on the half disk, ADR 0001), at least 2.
    frames
        The number of frames, ``K``, as in :class:`Meshfree`; None takes
        ``ceil(h^(-1/4))``.
    clearance
        The least distance from a grid point to the boundary, in units of
        ``h``, as in :class:`Meshfree`.
    boundary_density
        The ``c`` of the ``ceil(c h^(-3/2)) + 2`` points on a straight side,
        as in :class:`Meshfree`.
    jacobian_floor
        The floor of the Jacobian's factors, times ``1 / (2 h^2)``, as in
        :class:`Meshfree`.
    max_iter
        Most Newton steps.
    tol
        Stop when ``max |residual| <= tol * max(1, max |f|)``, ``f`` the
        right-hand side at the discrete harmonic function for an RHS.
    """

    forms = frozenset({"rhs_gradient"})

    start: None = field(default=None, init=False, repr=False)
    max_iter: int = 200
