"""The solver lifecycle (ADR 0003).

Every solver subclasses :class:`Solver`, whose :meth:`Solver.solve` is fixed:
``check -> setup -> run -> finalize``. A method author writes the hooks; the
base class times the solve, calls the callbacks, records the hyperparameters
and builds the :class:`~maesolvers.core.result.Result`, so every method
reports the same fields. ``setup`` and ``run`` have defaults that build no
context and take no step, so a method that computes its solution in one shot
writes ``finalize`` alone. :class:`IterativeSolver` fills in ``run`` for the
classical iterations.

Solvers are frozen dataclasses: their fields are the hyperparameters, and a
solve keeps its working data in the context returned by ``setup``, never on
the solver.

A solver, and each part that decides what a problem means (a scheme, a
loss), declares in the class variable ``forms`` the equation forms it
handles beyond ``det D^2 u = f(x)`` (ADR 0009); :class:`DeclaresForms` makes
``supports`` False for a problem with any other form, whatever an override
of ``supports`` checks.
"""

from __future__ import annotations

import functools
import inspect
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

import numpy as np

from maesolvers.core._params import integer
from maesolvers.core.callbacks import Callback
from maesolvers.core.domains import Field, HessianField
from maesolvers.core.problem import EQUATION_FORMS, Problem, equation_forms
from maesolvers.core.result import Result

ContextT = TypeVar("ContextT")
StateT = TypeVar("StateT")

_RUN_KEYS = ("time", "iterations", "converged", "history", "unknowns")


class UnsupportedProblemError(ValueError):
    """The solver does not handle the problem's domain, boundary or dimension."""


@dataclass(frozen=True)
class Trace(Generic[StateT]):
    """What :meth:`Solver.run` returns.

    Parameters
    ----------
    state
        The final state (an iterate, a trained network), passed to
        :meth:`Solver.finalize`.
    iterations
        Steps taken.
    converged
        Whether the stopping criterion was met.
    history
        The convergence measure after every step.
    info
        Method-specific entries for ``Result.info`` that only the run knows
        (such as how a start solve ended); the same rules as
        :attr:`Solution.info`, whose entries must not repeat these keys.
    """

    state: StateT
    iterations: int
    converged: bool
    history: tuple[float, ...] = ()
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Solution:
    """What :meth:`Solver.finalize` returns: the method's part of the result.

    Parameters
    ----------
    u, hessian, nodes, values, node_hessian, interior
        As in :class:`~maesolvers.core.result.Result`; all but ``u`` are
        keyword-only.
    unknowns
        Number of unknowns (degrees of freedom, network parameters), or None.
    info
        Method-specific entries for ``Result.info``; must not use the keys
        the base class sets (``time``, ``iterations``, ``converged``,
        ``history``, ``unknowns``). ``stop`` has the meaning
        :class:`~maesolvers.core.result.Result` gives it: set
        ``"stop": "diverged"`` for a run that failed.
    """

    u: Field
    _: KW_ONLY
    hessian: HessianField | None = None
    nodes: np.ndarray | None = None
    values: np.ndarray | None = None
    node_hessian: np.ndarray | None = None
    interior: np.ndarray | None = None
    unknowns: int | None = None
    info: Mapping[str, Any] = field(default_factory=dict)


def _config(obj: object) -> Any:
    """Return the configuration of a part, nested parts included.

    Parameters
    ----------
    obj
        A dataclass instance such as a solver, a tuple, list or mapping of
        parts, or a plain value.

    Returns
    -------
    Any
        ``{"class_path": ..., "init_args": {...}}`` for a dataclass instance,
        built recursively over its init fields; a tuple, list or dict of the
        configurations of the elements for a container; the value itself
        otherwise. This is the form jsonargparse reads (ADR 0005).
        The ``class_path`` of a class exported by ``maesolvers`` is
        ``maesolvers.<Name>``, the form jsonargparse prints, so a record does
        not depend on the internal module layout; of any other class it is
        the dotted module path.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            "class_path": _class_path(type(obj)),
            "init_args": {
                f.name: _config(getattr(obj, f.name)) for f in fields(obj) if f.init
            },
        }
    if isinstance(obj, tuple):
        return tuple(_config(v) for v in obj)
    if isinstance(obj, list):
        return [_config(v) for v in obj]
    if isinstance(obj, Mapping):
        return {k: _config(v) for k, v in obj.items()}
    return obj


def _check_part_definition(cls: type, label: str) -> None:
    """Raise TypeError unless a solver or part class can be rebuilt from its fields.

    Parameters
    ----------
    cls
        A solver or part class (ADR 0004).
    label
        How the error messages name the class.

    Raises
    ------
    TypeError
        If ``cls`` does not carry its own ``@dataclass(frozen=True)``
        decorator (an inherited one does not count: new fields would miss
        from the configuration), if a constructor parameter can be passed by
        position, or if a constructor parameter is not a field (an
        ``InitVar``), which the configuration of :func:`_config` would miss
        (ADR 0005), or if ``forms`` is a field rather than a class variable.
    """
    params = cls.__dict__.get("__dataclass_params__")
    if params is None or not params.frozen or not is_dataclass(cls):
        raise TypeError(
            f"{label} must carry its own @dataclass(frozen=True) decorator "
            "(kw_only=True recommended)"
        )
    parameters = inspect.signature(cls).parameters.values()
    positional = [
        p.name
        for p in parameters
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
    ]
    if positional:
        raise TypeError(
            f"{label} takes keyword arguments only, but "
            f"{', '.join(positional)} can be passed by position; "
            "decorate it with @dataclass(frozen=True, kw_only=True)"
        )
    recorded = {f.name for f in fields(cls) if f.init}
    unrecorded = [p.name for p in parameters if p.name not in recorded]
    if unrecorded:
        raise TypeError(
            f"{label} takes {', '.join(unrecorded)}, which the configuration "
            "cannot record; make every constructor parameter a field"
        )
    if issubclass(cls, DeclaresForms) and any(f.name == "forms" for f in fields(cls)):
        raise TypeError(
            f"{label} has a field forms; declare the equation forms as a class "
            "variable: forms = frozenset({'target_density'})"
        )


def check_part(owner: str, part: object, base: type) -> None:
    """Raise TypeError unless ``part`` is an instance of a well-defined subclass of ``base``.

    Call it in the ``__post_init__`` of a solver or part that takes a part,
    as the shipped composed solvers do, so that passing the class ``MLP``
    for ``MLP()``, or a part of the wrong kind, fails at construction with a
    message that names the field.

    Parameters
    ----------
    owner
        How the error messages name the field, such as ``"Newton.scheme"``.
    part
        The value of the field.
    base
        The part's base class, such as :class:`~maesolvers.classical.Scheme`.

    Raises
    ------
    TypeError
        If ``part`` is a class, is not an instance of ``base``, or its class
        fails the check a solver class passes: its own frozen dataclass
        decorator and keyword-only fields.

    Examples
    --------
    In the ``__post_init__`` of a network that wraps another:

    >>> check_part("PlusQuadratic.network", self.network, Network)  # doctest: +SKIP
    """
    if isinstance(part, type):
        raise TypeError(
            f"{owner} must be an instance, got the class {part.__name__}; "
            f"write {part.__name__}(...)"
        )
    cls = type(part)
    if not isinstance(part, base):
        raise TypeError(f"{owner} must subclass {base.__name__}, got {cls.__name__}")
    _check_part_definition(cls, f"{owner}: {cls.__name__}")


def _class_path(cls: type) -> str:
    """``maesolvers.<Name>`` for a class the package exports, else its module path."""
    # Looked up at call time: the package imports this module.
    package = sys.modules["maesolvers"]
    if getattr(package, cls.__name__, None) is cls:
        return f"maesolvers.{cls.__name__}"
    return f"{cls.__module__}.{cls.__qualname__}"


_GATED = "__maesolvers_forms_gate__"
"""Marks a ``supports`` that :class:`DeclaresForms` has wrapped, against wrapping it twice."""


def _declared_forms(cls: type) -> frozenset[str]:
    """Return the equation forms a class declares in its own body, not inherited ones."""
    return frozenset(cls.__dict__.get("forms", ()))


def _checked_forms(cls: type) -> frozenset[str]:
    """Return the class's own ``forms`` as a frozenset, or raise if it is malformed."""
    declared = cls.__dict__["forms"]
    if isinstance(declared, str) or not isinstance(
        declared, (set, frozenset, tuple, list)
    ):
        raise TypeError(
            f"{cls.__name__}.forms must be a set of equation forms, such as "
            f"frozenset({{'target_density'}}), got {declared!r}"
        )
    forms = frozenset(declared)
    unknown = sorted(map(repr, forms - EQUATION_FORMS))
    if unknown:
        raise ValueError(
            f"{cls.__name__}.forms names {', '.join(unknown)}; the equation forms "
            f"are {', '.join(sorted(EQUATION_FORMS))}"
        )
    return forms


def _gated(function: Callable[[Any, Problem], bool]) -> Callable[[Any, Problem], bool]:
    """Wrap a ``supports`` so that it is False for a problem with a form not handled."""

    @functools.wraps(function)
    def supports(self: DeclaresForms, problem: Problem) -> bool:
        if not equation_forms(problem) <= self.handled_forms():
            return False
        return function(self, problem)

    setattr(supports, _GATED, True)
    return supports


class DeclaresForms:
    """Base of the classes that declare the equation forms they handle (ADR 0009).

    :class:`Solver` and the parts that decide what a problem means, the
    scheme of a classical solver and the loss of a neural one, subclass it.
    A problem's forms are what its equation has beyond ``det D^2 u = f(x)``
    and a uniform target density
    (:func:`~maesolvers.core.problem.equation_forms`). A class declares the
    forms it handles in the class variable ``forms``, a set of names from
    :data:`~maesolvers.core.problem.EQUATION_FORMS`, the empty set by
    default, and it handles no others:

    - the declaration counts only on the class that writes it in its own
      body, so a subclass of a declaring class, which may change the
      equation, handles no form until it declares its own;
    - every ``supports`` a subclass writes, or inherits from a mixin, is
      wrapped when the class is created, so it returns False for a problem
      with a form outside :meth:`handled_forms`, whatever it checks itself.

    So a solver or part written before a form existed refuses the problems
    that have it, instead of solving them as if the form were absent.

    Attributes
    ----------
    forms : frozenset of str
        The equation forms the class itself handles; a ``set``, ``tuple`` or
        ``list`` of names is turned into a frozenset. A class variable, never
        a dataclass field.

    Raises
    ------
    TypeError
        When a subclass is created, if its ``forms`` is not a collection of
        names, or its ``supports`` is not a plain method.
    ValueError
        When a subclass is created, if its ``forms`` names an unknown form.
    """

    # The annotation is for the type checkers only. This module postpones
    # annotations, and jsonargparse evaluates those of a part's bases in the
    # globals of the part's own module, which need not import ClassVar: a
    # runtime annotation here left Filtered's parameters unvalidated.
    if TYPE_CHECKING:
        forms: ClassVar[frozenset[str]]
    forms = frozenset()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "forms" in cls.__dict__:
            cls.forms = _checked_forms(cls)
        function = next(
            (k.__dict__["supports"] for k in cls.__mro__ if "supports" in k.__dict__),
            None,
        )
        if function is None or getattr(function, _GATED, False):
            return
        if not inspect.isfunction(function):
            raise TypeError(
                f"{cls.__name__}.supports must be a method def supports(self, "
                f"problem), got {type(function).__name__}"
            )
        cls.supports = _gated(function)

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms this object handles.

        By default those its class declares in its own body. A solver
        composed of parts overrides this with the intersection of its own
        and its parts' (``SchemeIteration``: its own, its scheme's and its
        start's; ``NeuralSolver``: its loss's).

        Returns
        -------
        frozenset of str
        """
        return _declared_forms(type(self))


def _refuse_forms(solver: Solver, problem: Problem) -> None:
    """Raise UnsupportedProblemError naming each form of the problem the solver lacks."""
    missing = equation_forms(problem) - solver.handled_forms()
    if missing:
        raise UnsupportedProblemError(
            f"{type(solver).__name__} does not support {problem.name}: its equation "
            f"has the form {', '.join(sorted(missing))}, which the solver or one of "
            "its parts does not declare in forms (ADR 0009)"
        )


_HOOKS = ("setup", "run", "finalize")
"""The hooks :meth:`Solver.solve` calls, whose arguments every override must take."""


def _hook_signature(name: str) -> str:
    """Return ``def name(...) -> ...``, a hook's signature as :class:`Solver` declares it."""
    signature = inspect.signature(Solver.__dict__[name])
    returns = str(signature.return_annotation).split("[")[0]
    return f"def {name}({', '.join(signature.parameters)}) -> {returns}"


def _check_hooks(cls: type) -> None:
    """Raise TypeError if an override of a hook cannot take the arguments solve passes.

    :meth:`Solver.solve` passes the arguments by position, so the names of
    the parameters may differ from the base class's, and an override may add
    parameters with defaults. An override whose signature :mod:`inspect`
    cannot read, or that is not a plain function, is not checked.

    Parameters
    ----------
    cls
        A subclass of :class:`Solver`.

    Raises
    ------
    TypeError
        Giving the hook's signature, if an override of ``setup``, ``run`` or
        ``finalize`` cannot take the arguments ``solve`` passes it: it
        accepts fewer of them, requires more, or takes one by keyword only.
    """
    for name in _HOOKS:
        declared = Solver.__dict__[name]
        hook = inspect.getattr_static(cls, name)
        if hook is declared or not inspect.isfunction(hook):
            continue
        try:
            signature = inspect.signature(hook)
        except (TypeError, ValueError):
            continue
        try:
            signature.bind(*inspect.signature(declared).parameters)
        except TypeError:
            raise TypeError(
                f"{cls.__name__}.{name} must be {_hook_signature(name)}, "
                f"got def {name}{signature}"
            ) from None


class Solver(DeclaresForms, ABC, Generic[ContextT, StateT]):
    """Base class of every solver.

    A subclass is decorated with ``@dataclass(frozen=True, kw_only=True)``;
    its fields are its hyperparameters. A subclass without new fields may
    omit ``kw_only=True``, but not the decorator. It declares the problems it supports
    in the class variables ``domains``, ``boundaries`` and, if it is limited
    in dimension, ``dims``, and implements :meth:`finalize`. A solver
    composed of parts (ADR 0004) may instead override :meth:`supports` and
    ask its parts. :meth:`setup` and :meth:`run` have defaults that build no
    context and take no step, so a method that computes its solution in one
    shot overrides :meth:`finalize` alone and computes it there, with
    ``context`` and ``state`` None; a method with working data overrides
    :meth:`setup`, and one with steps :meth:`run` (or subclasses
    :class:`IterativeSolver`, which fills in :meth:`run`). A subclass that defines
    ``__post_init__`` calls ``super().__post_init__()`` from it. A solver
    that handles an equation form (ADR 0009), such as a target density,
    declares it in ``forms`` (:class:`DeclaresForms`); without the
    declaration :meth:`supports` is False for problems with that form,
    whatever an override checks, and :meth:`check` and :meth:`solve` raise
    :class:`UnsupportedProblemError` naming the form.

    Attributes
    ----------
    domains : tuple of type
        Domain classes the solver handles.
    boundaries : tuple of type
        Boundary condition classes the solver handles.
    dims : tuple of int or None
        Space dimensions the solver handles, None for any.
    forms : frozenset of str
        Equation forms the solver's class itself handles, empty by default
        (:class:`DeclaresForms`).

    Raises
    ------
    TypeError
        On construction, or at the latest in :meth:`solve`, if the class
        itself is not decorated as a frozen dataclass (an inherited
        decoration does not count: its new fields would miss from
        :attr:`hparams`), if a constructor parameter can be passed by
        position, if one is not a field (an ``InitVar``), or if an override
        of :meth:`setup`, :meth:`run` or :meth:`finalize` cannot take the
        arguments :meth:`solve` passes it; that message gives the hook's
        signature, such as ``def run(self, problem, context, callbacks) ->
        Trace``. On construction, if the class does not implement
        :meth:`finalize`.
    """

    domains: ClassVar[tuple[type, ...]]
    boundaries: ClassVar[tuple[type, ...]]
    dims: ClassVar[tuple[int, ...] | None] = None

    def __post_init__(self) -> None:
        """Check the class definition; a subclass's own ``__post_init__`` calls it."""
        self._check_definition()

    @classmethod
    def _check_definition(cls) -> None:
        """Raise TypeError if the class misses a declaration its base needs."""
        _check_part_definition(cls, cls.__name__)
        _check_hooks(cls)

    def supports(self, problem: Problem) -> bool:
        """Whether the solver handles the problem's domain, boundary and dimension.

        The default reads the class variables ``domains``, ``boundaries`` and
        ``dims``. This method, and every override of it, is False for a
        problem with an equation form outside :meth:`handled_forms`.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        cls = type(self)
        if not hasattr(cls, "domains") or not hasattr(cls, "boundaries"):
            raise TypeError(
                f"{cls.__name__} must declare domains and boundaries "
                "or override supports"
            )
        return (
            isinstance(problem.domain, cls.domains)
            and isinstance(problem.boundary, cls.boundaries)
            and (cls.dims is None or problem.dim in cls.dims)
        )

    def check(self, problem: Problem) -> None:
        """Raise if the solver cannot solve the problem.

        Override to add checks, and call ``super().check(problem)``. A
        solver of transport problems written as a subclass adds
        :func:`~maesolvers.core.transport.check_mass_balance` there; a
        composed solver has no hook for its parts to add a check, so its
        caller runs ``check_mass_balance`` before :meth:`solve`.

        Raises
        ------
        UnsupportedProblemError
            If :meth:`supports` is False; the message names the equation forms
            of the problem that the solver does not handle, if any.
        """
        _refuse_forms(self, problem)
        if not self.supports(problem):
            raise UnsupportedProblemError(
                f"{type(self).__name__} does not support {problem.name}, a "
                f"{problem.dim}D {type(problem.domain).__name__} problem with a "
                f"{type(problem.boundary).__name__} boundary"
            )

    def setup(self, problem: Problem) -> ContextT:
        """Build the working data of one solve: grid, operators, network.

        The default builds none and returns None, for a method that needs no
        working data between its hooks.

        Parameters
        ----------
        problem
            A problem that passed :meth:`check`.

        Returns
        -------
        ContextT
            Passed to :meth:`run` and :meth:`finalize`.
        """
        return cast("ContextT", None)

    def run(
        self, problem: Problem, context: ContextT, callbacks: Sequence[Callback]
    ) -> Trace[StateT]:
        """Compute the solution; call ``on_step_end`` after every step.

        The default takes no step and returns ``Trace(state=None,
        iterations=0, converged=True)``, for a method that computes its
        solution in one shot, in :meth:`finalize`.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`setup` returned.
        callbacks
            The callbacks of this solve.

        Returns
        -------
        Trace
        """
        return Trace(state=cast("StateT", None), iterations=0, converged=True)

    @abstractmethod
    def finalize(self, problem: Problem, context: ContextT, state: StateT) -> Solution:
        """Turn the final state into the solution fields of the result.

        The one hook every solver implements; a method that computes its
        solution in one shot computes it here, and the time
        ``Result.info["time"]`` reports includes this hook.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`setup` returned, None by default.
        state
            ``Trace.state`` from :meth:`run`, None by default.

        Returns
        -------
        Solution
        """

    @property
    def hparams(self) -> dict[str, Any]:
        """The solver's configuration, ``{"class_path": ..., "init_args": ...}``.

        Nested parts are configurations of the same form, so
        ``type(s)(**s.hparams["init_args"]) == s`` for a solver without parts.
        """
        self._check_definition()
        return _config(self)

    def solve(self, problem: Problem, callbacks: Sequence[Callback] = ()) -> Result:
        """Solve a problem: the forms gate, then ``check -> setup -> run -> finalize``.

        Do not override; implement the hooks instead. Ahead of ADR 0003's
        ``check``, the solve refuses a problem with an equation form outside
        :meth:`handled_forms` (ADR 0009), so that an override of
        :meth:`check` that skips ``super().check(problem)`` cannot let the
        form through.

        Parameters
        ----------
        problem
            The problem.
        callbacks
            Observers of this solve.

        Returns
        -------
        Result
            With ``info`` holding ``time`` (seconds, setup to finalize),
            ``iterations``, ``converged``, ``history``, ``unknowns`` when known,
            and the method's own entries from ``Trace.info`` and
            ``Solution.info``. ``info["stop"]``, when present, says why the
            solve stopped, as :class:`~maesolvers.core.result.Result` defines.

        Raises
        ------
        UnsupportedProblemError
            Before :meth:`check` runs, if the problem has an equation form
            outside :meth:`handled_forms`; the message names the form. Then
            whatever :meth:`check` raises, among them this error if
            :meth:`supports` is False.
        ValueError
            If ``Trace.info`` or ``Solution.info`` sets a key that the solve
            sets itself, or both set one key.
        """
        config = self.hparams
        _refuse_forms(self, problem)  # also if an override of check skips super()
        self.check(problem)
        for callback in callbacks:
            callback.on_solve_start(self, problem)
        start = time.perf_counter()
        context = self.setup(problem)
        trace = self.run(problem, context, callbacks)
        solution = self.finalize(problem, context, trace.state)
        elapsed = time.perf_counter() - start
        for name, entries in (("Trace", trace.info), ("Solution", solution.info)):
            clash = set(entries) & set(_RUN_KEYS)
            if clash:
                raise ValueError(f"{name}.info must not set {sorted(clash)}")
        clash = set(trace.info) & set(solution.info)
        if clash:
            raise ValueError(f"Trace.info and Solution.info both set {sorted(clash)}")
        info: dict[str, Any] = {
            "time": elapsed,
            "iterations": trace.iterations,
            "converged": trace.converged,
            "history": trace.history,
        }
        if solution.unknowns is not None:
            info["unknowns"] = solution.unknowns
        info.update(trace.info)
        info.update(solution.info)
        result = Result(
            problem=problem,
            u=solution.u,
            hessian=solution.hessian,
            nodes=solution.nodes,
            values=solution.values,
            node_hessian=solution.node_hessian,
            interior=solution.interior,
            info=info,
            hparams=config,
        )
        for callback in callbacks:
            callback.on_solve_end(self, result)
        return result


IterateT = TypeVar("IterateT")


@dataclass(frozen=True, kw_only=True)
class IterativeSolver(Solver[ContextT, IterateT]):
    """A solver that repeats one step until a convergence measure is small.

    Subclasses implement :meth:`initial_guess`, :meth:`step`,
    :meth:`converged` and :meth:`Solver.finalize` and set the class variable
    ``measure`` to the name of what :meth:`step` measures (the key of
    ``on_step_end`` metrics). :meth:`Solver.setup` is optional: without an
    override the context is None. Every hook after :meth:`Solver.setup` takes
    the problem and the context first.

    Parameters
    ----------
    max_iter
        Most steps to take, an integer of at least 1.
    """

    max_iter: int = 100
    measure: ClassVar[str]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "max_iter", integer("max_iter", self.max_iter, 1))

    @classmethod
    def _check_definition(cls) -> None:
        super()._check_definition()
        if not isinstance(getattr(cls, "measure", None), str):
            raise TypeError(
                f"{cls.__name__} must set the class variable measure, the name "
                "of what step measures"
            )

    @abstractmethod
    def initial_guess(self, problem: Problem, context: ContextT) -> IterateT:
        """Return the first iterate.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`Solver.setup` returned.

        Returns
        -------
        IterateT
        """

    @abstractmethod
    def step(
        self, problem: Problem, context: ContextT, iterate: IterateT
    ) -> tuple[IterateT, float] | None:
        """One step from ``iterate``.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`Solver.setup` returned.
        iterate
            The current iterate; do not modify it.

        Returns
        -------
        tuple or None
            The next iterate and its convergence measure, or None when no step
            makes progress (the solve then stops unconverged).
        """

    @abstractmethod
    def converged(self, problem: Problem, context: ContextT, measure: float) -> bool:
        """Whether a step's convergence measure meets the stopping criterion.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`Solver.setup` returned.
        measure
            The measure :meth:`step` returned.

        Returns
        -------
        bool
        """

    def run(
        self, problem: Problem, context: ContextT, callbacks: Sequence[Callback]
    ) -> Trace[IterateT]:
        """Step from :meth:`initial_guess` until converged, stalled or ``max_iter``.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`Solver.setup` returned.
        callbacks
            Each gets ``on_step_end`` with ``{measure: value}`` after every step.

        Returns
        -------
        Trace
        """
        return self.run_from(
            problem, context, callbacks, self.initial_guess(problem, context)
        )

    def run_from(
        self,
        problem: Problem,
        context: ContextT,
        callbacks: Sequence[Callback],
        iterate: IterateT,
    ) -> Trace[IterateT]:
        """Step from ``iterate`` until converged, stalled or ``max_iter``.

        What :meth:`run` does after :meth:`initial_guess`; a subclass whose
        first iterate needs more than the context (another solve, say)
        overrides :meth:`run` and calls this.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`Solver.setup` returned.
        callbacks
            Each gets ``on_step_end`` with ``{measure: value}`` after every step.
        iterate
            The first iterate.

        Returns
        -------
        Trace
        """
        history: list[float] = []
        converged = False
        while len(history) < self.max_iter:
            stepped = self.step(problem, context, iterate)
            if stepped is None:
                break
            iterate, measure = stepped
            history.append(float(measure))
            for callback in callbacks:
                callback.on_step_end(self, len(history), {self.measure: float(measure)})
            if self.converged(problem, context, measure):
                converged = True
                break
        return Trace(iterate, len(history), converged, tuple(history))
