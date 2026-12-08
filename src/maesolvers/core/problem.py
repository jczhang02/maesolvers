"""The problem definition: find convex ``u`` with ``det D^2 u = f``.

The right-hand side is a :data:`~maesolvers.core.domains.Field` ``f(x)`` or
an :class:`RHS` ``F(x, u, grad u)`` (ADR 0009).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import KW_ONLY, dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from maesolvers.core.boundary import BoundaryCondition, Dirichlet, Transport
from maesolvers.core.domains import Domain, Field

Observable = Callable[[Field], float]
"""Maps a solution ``u`` (a :data:`Field`) to one number, such as ``u(0, 0)``."""

EQUATION_FORMS = frozenset({"target_density", "rhs_u", "rhs_gradient"})
"""Every equation form a problem can have, the names a ``forms`` declaration takes.

``"target_density"``: a :class:`~maesolvers.core.boundary.Transport` problem
with a ``density``; ``"rhs_u"`` and ``"rhs_gradient"``: a problem whose ``f``
is an :class:`RHS` that depends on ``u`` and on ``grad u`` (ADR 0009).
"""

RHSFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""Maps ``x`` and ``p`` of shape ``(..., d)`` and ``u`` of shape ``(...)`` to ``(...)``."""

_DEPENDENCES = ("u", "gradient")
"""The names an :class:`RHS` declares its dependence by, in this order."""


@dataclass(frozen=True)
class RHS:
    """A right-hand side ``F(x, u, p)`` that depends on the solution, ``p = grad u``.

    The equation is ``det D^2 u = F(x, u, grad u)`` (ADR 0009), such as
    prescribed Gaussian curvature,
    ``det D^2 u = K(x) (1 + |grad u|^2)^((d + 2) / 2)``. A right-hand side of
    ``x`` alone stays a :data:`~maesolvers.core.domains.Field`. An RHS gives
    its problem the equation forms ``rhs_u`` and ``rhs_gradient`` of its
    dependence, which a solver solves only if it declares them; it is not
    callable, so code written for a ``Field`` cannot call it as one.

    Parameters
    ----------
    function
        ``F``, a numpy function of ``x`` (points of shape ``(..., d)``),
        ``u`` (values of shape ``(...)``) and ``p`` (gradients of shape
        ``(..., d)``) with values of shape ``(...)``; it must take arrays
        of any leading shape, and ``u`` and ``p`` away from the solution's.
    depends
        What ``F`` depends on besides ``x``: ``"u"``, ``"gradient"`` or both,
        a collection of names, never empty. Keyword-only. The derivative in
        a variable not named here is taken to be zero, whatever ``function``
        does.
    derivative_u
        ``F_u``, of the same arguments and shape as ``function``, or None
        for central differences (:meth:`derivatives`). Keyword-only; only
        with ``"u"`` in ``depends``.
    derivative_p
        ``F_p``, the gradient of ``F`` in ``p``, of the same arguments with
        values of shape ``(..., d)``, or None for central differences.
        Keyword-only; only with ``"gradient"`` in ``depends``.
    torch_function
        ``F`` written in torch, of tensors of the same shapes, or None.
        Keyword-only. A neural loss uses it when given, so that the loss has
        the second derivatives of ``F`` in the network's parameters too;
        otherwise it uses ``function`` through its linearisation
        (:func:`maesolvers.neural.functional.rhs_values`).

    Attributes
    ----------
    forms : frozenset of str
        ``"rhs_u"`` and ``"rhs_gradient"`` for the dependences declared.

    Raises
    ------
    TypeError
        If ``function`` is not callable, a derivative or ``torch_function``
        is neither callable nor None, or ``depends`` is a string or not a
        collection.
    ValueError
        If ``depends`` is empty or names something else, or a derivative is
        given for a variable not in ``depends``.

    Examples
    --------
    Gaussian curvature ``1 / R^2`` in 2D, ``det D^2 u = (1 + |p|^2)^2 / R^2``:

    >>> R = 2.0
    >>> curvature = RHS(
    ...     lambda x, u, p: (1.0 + np.sum(p**2, axis=-1)) ** 2 / R**2,
    ...     depends={"gradient"},
    ... )
    >>> sorted(curvature.forms)
    ['rhs_gradient']
    """

    function: RHSFunction
    _: KW_ONLY
    depends: Collection[str]
    derivative_u: RHSFunction | None = None
    derivative_p: RHSFunction | None = None
    torch_function: Callable[[Any, Any, Any], Any] | None = None

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError(
                f"RHS.function must be callable, got {type(self.function).__name__}"
            )
        for name in ("derivative_u", "derivative_p", "torch_function"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(
                    f"RHS.{name} must be callable or None, got {type(value).__name__}"
                )
        depends = self.depends
        if isinstance(depends, str) or not isinstance(
            depends, (set, frozenset, tuple, list)
        ):
            raise TypeError(
                "RHS.depends must be a collection of 'u' and 'gradient', such as "
                f"{{'gradient'}}, got {depends!r}"
            )
        names = frozenset(depends)
        if not names:
            raise ValueError(
                "RHS.depends is empty: a right-hand side of x alone is a Field, "
                "not an RHS"
            )
        unknown = sorted(map(repr, names - set(_DEPENDENCES)))
        if unknown:
            raise ValueError(
                f"RHS.depends names {', '.join(unknown)}; an RHS depends on "
                "'u', 'gradient' or both"
            )
        for name, variable in (("derivative_u", "u"), ("derivative_p", "gradient")):
            if getattr(self, name) is not None and variable not in names:
                raise ValueError(
                    f"RHS.{name} is given but depends does not name {variable!r}"
                )
        object.__setattr__(self, "depends", names)

    @property
    def forms(self) -> frozenset[str]:
        """The equation forms of the dependences declared: ``rhs_u``, ``rhs_gradient``."""
        return frozenset(f"rhs_{name}" for name in self.depends)

    def _arguments(
        self, x: object, u: object, p: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the arguments as float arrays, or raise if their shapes disagree."""
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        p = np.asarray(p, dtype=float)
        if x.ndim == 0 or u.shape != x.shape[:-1] or p.shape != x.shape:
            raise ValueError(
                f"RHS: for points of shape {x.shape} u must have shape "
                f"{x.shape[:-1]} and p {x.shape}, got {u.shape} and {p.shape}"
            )
        return x, u, p

    def values(self, x: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Evaluate ``F(x, u, p)``.

        Parameters
        ----------
        x
            Points of shape ``(..., d)``.
        u
            Values of shape ``(...)``.
        p
            Gradients of shape ``(..., d)``.

        Returns
        -------
        numpy.ndarray
            Shape ``(...)``, float64.

        Raises
        ------
        ValueError
            If the shapes of the arguments disagree, or ``function`` returns
            another shape.
        """
        x, u, p = self._arguments(x, u, p)
        out = np.asarray(self.function(x, u, p), dtype=float)
        if out.shape != u.shape:
            raise ValueError(
                f"RHS.function returned shape {out.shape} for points of shape {x.shape}"
            )
        return out

    def derivatives(
        self, x: np.ndarray, u: np.ndarray, p: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``F_u`` and ``F_p`` at the arguments.

        What Newton's Jacobian and the linearisation of a neural loss need
        (ADR 0009): ``derivative_u`` and ``derivative_p`` when given;
        otherwise central differences of ``function`` with the step of
        :func:`~maesolvers.core.transport.target_density_gradient`,
        ``eps ** (1/3) * max(1, |u|)`` in ``u`` and
        ``eps ** (1/3) * max(1, |p|)`` along each axis in ``p`` at each
        point (about ``6e-6``), so their error is of the order of
        ``1e-10`` relative to ``F``'s scale for a smooth ``F``; and zero for
        a variable not in ``depends``.

        Parameters
        ----------
        x
            Points of shape ``(..., d)``.
        u
            Values of shape ``(...)``.
        p
            Gradients of shape ``(..., d)``.

        Returns
        -------
        tuple of numpy.ndarray
            ``F_u`` of shape ``(...)`` and ``F_p`` of shape ``(..., d)``,
            float64.

        Raises
        ------
        ValueError
            If the shapes of the arguments disagree, or a given derivative
            returns another shape.
        """
        x, u, p = self._arguments(x, u, p)
        step = np.finfo(float).eps ** (1.0 / 3.0)
        if "u" not in self.depends:
            du = np.zeros_like(u)
        elif self.derivative_u is not None:
            du = np.asarray(self.derivative_u(x, u, p), dtype=float)
            if du.shape != u.shape:
                raise ValueError(
                    f"RHS.derivative_u returned shape {du.shape} for points of "
                    f"shape {x.shape}"
                )
        else:
            h = step * np.maximum(1.0, np.abs(u))
            du = (self.values(x, u + h, p) - self.values(x, u - h, p)) / (2.0 * h)
        if "gradient" not in self.depends:
            dp = np.zeros_like(p)
        elif self.derivative_p is not None:
            dp = np.asarray(self.derivative_p(x, u, p), dtype=float)
            if dp.shape != p.shape:
                raise ValueError(
                    f"RHS.derivative_p returned shape {dp.shape} for points of "
                    f"shape {x.shape}"
                )
        else:
            h = step * np.maximum(1.0, np.linalg.norm(p, axis=-1))
            d = p.shape[-1]
            columns = []
            for i in range(d):
                shift = h[..., None] * np.eye(d)[i]
                forward = self.values(x, u, p + shift)
                columns.append((forward - self.values(x, u, p - shift)) / (2.0 * h))
            dp = np.stack(columns, axis=-1)
        return du, dp


@dataclass(frozen=True, eq=False)
class Problem:
    """Find convex ``u`` with ``det D^2 u = f`` in ``domain``.

    Problems compare by identity: two problems with the same name are still
    different objects, because their callables cannot be compared. The fields
    after ``boundary`` are keyword-only.

    Parameters
    ----------
    name
        Catalogue id, unique within the catalogue.
    domain
        The domain, a :class:`~maesolvers.core.domains.Domain`.
    f
        Right-hand side, positive or zero: a :data:`Field` ``f(x)``, or an
        :class:`RHS` ``F(x, u, grad u)``, which gives the problem the
        equation forms of its dependence (ADR 0009). Code that calls
        ``f(x)`` narrows it first, with :func:`f_of_x`. For a
        :class:`~maesolvers.core.boundary.Transport` problem it is the source
        density, a ``Field``, and the target density is
        ``Transport.density`` (uniform 1 on the target when None).
    boundary
        :class:`~maesolvers.core.boundary.Dirichlet` or
        :class:`~maesolvers.core.boundary.Transport`.
    exact
        The convex exact solution when it is known; for a transport problem,
        any one of the solutions (they differ by a constant).
    observables
        Named numbers computed from a solution, reported by
        :func:`maesolvers.metrics.evaluate`; mainly for problems without an
        exact solution. Each name is an ASCII identifier, such as
        ``u_origin``, so that it is also a valid metric name for MLflow.
    note
        What the problem tests, in one or two sentences.
    """

    name: str
    domain: Domain
    f: Field | RHS
    boundary: BoundaryCondition
    _: KW_ONLY
    exact: Field | None = None
    observables: Mapping[str, Observable] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Problem.name must not be empty")
        if not isinstance(self.domain, Domain):
            raise TypeError(
                f"Problem.domain must be a Domain, got {type(self.domain).__name__}"
            )
        if not (isinstance(self.f, RHS) or callable(self.f)):
            raise TypeError("Problem.f must be callable (a Field) or an RHS")
        if not isinstance(self.boundary, (Dirichlet, Transport)):
            raise TypeError(
                "Problem.boundary must be Dirichlet or Transport, "
                f"got {type(self.boundary).__name__}"
            )
        if isinstance(self.boundary, Transport) and isinstance(self.f, RHS):
            raise TypeError(
                "Problem.f of a transport problem is the source density, a Field "
                "of x alone, not an RHS; the target density goes on "
                "Transport(target, density=g)"
            )
        if (
            isinstance(self.boundary, Transport)
            and self.boundary.target.dim != self.domain.dim
        ):
            raise ValueError(
                f"the transport target is {self.boundary.target.dim}D "
                f"but the domain is {self.domain.dim}D"
            )
        if self.exact is not None and not callable(self.exact):
            raise TypeError("Problem.exact must be callable or None")
        for key, observable in self.observables.items():
            if not (isinstance(key, str) and key.isascii() and key.isidentifier()):
                raise ValueError(
                    f"observable name {key!r} must be an ASCII identifier, "
                    "such as 'u_origin'"
                )
            if not callable(observable):
                raise TypeError(f"observable {key!r} must be callable")
        object.__setattr__(
            self, "observables", MappingProxyType(dict(self.observables))
        )

    @property
    def dim(self) -> int:
        """Space dimension of the domain."""
        return self.domain.dim

    def __repr__(self) -> str:
        return (
            f"Problem({self.name!r}, {self.domain!r}, {type(self.boundary).__name__})"
        )


def equation_forms(problem: Problem) -> frozenset[str]:
    """Return the equation forms of a problem, what its equation has beyond ``f(x)``.

    The forms of ADR 0009. A solver solves a problem only if it, and every
    part it is composed of, declares each of these forms in its class
    variable ``forms``; a problem with none, as every catalogue problem but
    T15a and T60, is one that every solver may support.

    Parameters
    ----------
    problem
        Any problem.

    Returns
    -------
    frozenset of str
        ``"target_density"`` for a
        :class:`~maesolvers.core.boundary.Transport` problem with a
        ``density``; ``"rhs_u"`` and ``"rhs_gradient"`` for the dependences
        of an :class:`RHS`; empty otherwise.
    """
    forms: set[str] = set()
    boundary = problem.boundary
    if isinstance(boundary, Transport) and boundary.density is not None:
        forms.add("target_density")
    if isinstance(problem.f, RHS):
        forms |= problem.f.forms
    return frozenset(forms)


def f_of_x(problem: Problem) -> Field:
    """Return a problem's right-hand side as a function of ``x`` alone.

    The narrowing that code which calls ``problem.f(x)`` does first, since
    ``Problem.f`` may be an :class:`RHS` (ADR 0009). A solver that declares
    neither ``rhs_u`` nor ``rhs_gradient`` never meets an RHS, because the
    forms gate refuses the problem before ``setup``, so for it this only
    tells the type checkers what is true.

    Parameters
    ----------
    problem
        Any problem.

    Returns
    -------
    Field
        ``problem.f``.

    Raises
    ------
    TypeError
        If ``problem.f`` is an :class:`RHS`.

    Examples
    --------
    In the ``setup`` of a solver, at the nodes that carry unknowns:

    >>> f = f_of_x(problem)(nodes[interior])  # doctest: +SKIP
    """
    if isinstance(problem.f, RHS):
        raise TypeError(
            f"{problem.name} has an RHS F(x, u, grad u), not a right-hand side of "
            "x alone; a solver solves it only if it declares the forms "
            f"{', '.join(sorted(problem.f.forms))} (ADR 0009)"
        )
    return problem.f
