"""Compare solvers on the test problems, as README's comparison table does.

:func:`compare` runs each solver on each problem it supports and measures
every run with :func:`~maesolvers.metrics.evaluate` (ADR 0007): a solver with a
``seed`` parameter, such as every neural solver, once per seed, by default
the seeds ``0`` to ``9`` of ADR 0008, and any other solver once. A pair the
solver does not support is not run; its row has the status ``unsupported``
and a reason from :func:`unsupported_reason`. A run that raises, stops as
``"diverged"`` or has a non-finite error is a row with the status
``failed``, never dropped (ADR 0007), and :class:`Comparison` counts it as an
infinite error. A solver is given as an instance, as a class (a preset of
:data:`~maesolvers.SOLVERS`, built with its defaults), or as a factory that
builds it for each problem and seed, so that each pair can have its own
grid::

    from maesolvers import SOLVERS, compare

    comparison = compare({"Mine": MySolver(n=64), "FDPoisson": SOLVERS["FDPoisson"]})
    print(comparison.markdown())
    comparison.to_csv("comparison.csv")

:meth:`Comparison.markdown` writes the three tables of README's section
"Comparison", the max error, the non-convex fraction and the time, with the
problems as rows and the solvers as columns, and their notes;
``benchmarks/run_comparison.py`` runs every preset through :func:`compare`
to write README's table. Needs numpy and scipy only; a neural solver needs
the ``neural`` extra to run, as it does to solve.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import pickle
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, TypeAlias, cast, get_args, get_type_hints

import numpy as np

from maesolvers.catalogue import CATALOGUE, SHARED_TEST_SET
from maesolvers.classical.monotone import Monotone17, stencil_dimension
from maesolvers.core._params import integer, positive
from maesolvers.core.callbacks import Callback
from maesolvers.core.problem import Problem, equation_forms
from maesolvers.core.solver import Solver
from maesolvers.metrics import Summary, evaluate, shared_grid, summarize_errors

__all__ = [
    "FIELDS",
    "RELATIVE_THRESHOLD",
    "SEEDS",
    "STATUSES",
    "Comparison",
    "compare",
    "threshold",
    "unsupported_reason",
]

SEEDS: tuple[int, ...] = tuple(range(10))
"""The seeds of a solver with a ``seed`` parameter: ``0`` to ``9`` (ADR 0008)."""

RELATIVE_THRESHOLD = 1e-2
"""A seed succeeds when its max error is below this share of the oscillation
``max u - min u`` of the exact solution on the shared evaluation grid, which
a constant added to ``u`` does not change: the convention of README's
comparison table, and the default of :func:`compare` and :class:`Comparison`."""

FIELDS = (
    "solver",
    "problem",
    "seed",
    "n",
    "status",
    "reason",
    "max",
    "rms",
    "max_grid",
    "rms_grid",
    "nonconvex_fraction",
    "eigmin",
    "eigmin_exact",
    "time",
    "iterations",
    "unknowns",
    "converged",
    "stop",
    "device",
    "hparams",
)
"""The columns of a row, before the problems' observables.

``solver`` is the solver's name in the comparison and ``problem`` the
problem's; ``seed`` is None for a solver run once; ``n`` is the solver's
parameter ``n``, its grid, None for a solver without one; ``status`` and
``reason`` are as :data:`STATUSES` says; ``max`` to ``unknowns`` are the
fields of :func:`~maesolvers.metrics.evaluate`, None where it does not
report one; ``converged``, ``stop`` and ``device`` come from ``Result.info``
(``device`` is ``"cpu"`` for a solver that does not say); ``hparams`` is
``Solver.hparams`` as JSON. An unsupported pair has only its names, status and
reason; a run whose factory raised has its names, seed, status and reason, and
one that raised later also its grid and ``hparams``. A run's row also holds
the columns its context gave (``context`` of :func:`compare`)."""

STATUSES = ("ok", "failed", "unsupported")
"""``ok``: a finite error; ``failed``: the run raised, stopped as
``"diverged"`` or has a non-finite error (ADR 0007), and ``reason`` says
which (the exception, ``stopped as diverged``, ``non-finite``);
``unsupported``: the solver does not support the problem, and ``reason``
says why (:func:`unsupported_reason`)."""

_INTEGERS = frozenset({"seed", "n", "iterations", "unknowns"})
_FLOATS = frozenset(
    {
        "max",
        "rms",
        "max_grid",
        "rms_grid",
        "nonconvex_fraction",
        "eigmin",
        "eigmin_exact",
        "time",
    }
)
_BOOLEANS = frozenset({"converged"})
_TEXT = frozenset(FIELDS) - _INTEGERS - _FLOATS - _BOOLEANS

Factory: TypeAlias = "Callable[[Problem, int | None], Solver]"
"""Builds the solver for a problem and a seed, None for a solver run once."""

SolverSpec: TypeAlias = "Solver | type[Solver] | Factory"
"""A solver of :func:`compare`: an instance, a class built with its defaults, or a
:data:`Factory`."""

Context: TypeAlias = "Callable[[str, Problem, int | None], AbstractContextManager[Any]]"
"""Gives, from a solver's name, the problem and the seed, the context entered
around that run's solve; a mapping it gives on entering adds columns to the
run's row."""


# Support and the success threshold


def unsupported_reason(solver: Solver, problem: Problem) -> str:
    """Why ``solver`` does not support ``problem``, in a few words for a table cell.

    The equation forms of the problem the solver does not declare (ADR 0009);
    then the first of the boundary condition, the dimension and the domain
    that the solver does not declare, or its scheme for a solver that
    declares none; then, for a solver on
    :class:`~maesolvers.classical.Monotone17`, the stencils of the problem's
    dimension when the scheme's stencil is of another (``3D: stencil=19``
    for ``FDMonotone(stencil=17)`` on a 3D problem; the default stencil
    follows the dimension); ``unsupported`` if none of these is the reason
    (unequal sides of a box, say).

    Parameters
    ----------
    solver
        A solver whose ``supports(problem)`` is False.
    problem
        The problem.

    Returns
    -------
    str
        Such as ``Dirichlet only``, ``2D only`` or ``not on a Disk``.
    """
    missing = equation_forms(problem) - solver.handled_forms()
    if missing:
        return "does not declare " + " and ".join(sorted(missing))
    declared = (
        solver if hasattr(solver, "boundaries") else getattr(solver, "scheme", None)
    )
    boundaries = getattr(declared, "boundaries", None)
    if boundaries is not None and not isinstance(problem.boundary, boundaries):
        return "/".join(kind.__name__ for kind in boundaries) + " only"
    dims = getattr(declared, "dims", None)
    if dims is not None and problem.dim not in dims:
        return "/".join(f"{d}D" for d in dims) + " only"
    domains = getattr(declared, "domains", None)
    if domains is not None and not isinstance(problem.domain, domains):
        return f"not on a {type(problem.domain).__name__}"
    scheme = getattr(solver, "scheme", None)
    if isinstance(scheme, Monotone17) and scheme.dim not in (None, problem.dim):
        hint = get_args(get_type_hints(Monotone17)["stencil"])[0]  # without None
        stencils = get_args(hint)
        return f"{problem.dim}D: stencil=" + "/".join(
            str(s) for s in stencils if stencil_dimension(s) == problem.dim
        )
    return "unsupported"


def threshold(problem: Problem, relative: float = RELATIVE_THRESHOLD) -> float:
    """Return the success threshold of a problem, ``relative`` times its oscillation.

    Parameters
    ----------
    problem
        A problem with an exact solution.
    relative
        The share of the oscillation ``max u - min u`` of the exact solution
        on the shared evaluation grid.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If the problem has no exact solution.
    """
    if problem.exact is None:
        raise ValueError(f"{problem.name} has no exact solution")
    u = problem.exact(shared_grid(problem.domain))
    return relative * float(np.max(u) - np.min(u))


# Running


@dataclass(frozen=True)
class _Fixed:
    """The factory of a solver instance: itself, or itself with the run's seed."""

    solver: Solver

    def __call__(self, problem: Problem, seed: int | None) -> Solver:
        if seed is None:
            return self.solver
        return dataclasses.replace(cast(Any, self.solver), seed=seed)


def _factory(name: str, spec: SolverSpec) -> Factory:
    """Return the factory of a solver as :func:`compare` takes it."""
    if isinstance(spec, Solver):
        return _Fixed(spec)
    if isinstance(spec, type):
        if issubclass(spec, Solver):
            return _Fixed(spec())
        raise TypeError(f"{name}: {spec.__name__} is not a Solver class")
    if callable(spec):
        return spec
    raise TypeError(
        f"{name} must be a solver, a solver class or a factory of a problem and a "
        f"seed, got {type(spec).__name__}"
    )


def _parameters(solver: Solver) -> set[str]:
    """Return the names of the solver's constructor parameters, its init fields."""
    return {f.name for f in dataclasses.fields(cast(Any, solver)) if f.init}


def _seeded(solver: Solver) -> bool:
    """Whether ``solver`` takes a ``seed``, and so runs once per seed."""
    return "seed" in _parameters(solver)


def _build(name: str, factory: Factory, problem: Problem, seed: int | None) -> Solver:
    """Build the solver of ``factory`` for ``problem`` and ``seed``, and check it."""
    return _check(name, factory(problem, seed), seed)


def _check(name: str, solver: Any, seed: int | None) -> Solver:
    """Return what the factory of ``name`` gave for ``seed``, if it is a solver with that seed."""
    if not isinstance(solver, Solver):
        raise TypeError(
            f"the factory of {name} gave a {type(solver).__name__}, not a Solver"
        )
    if seed is not None and getattr(solver, "seed", None) != seed:
        raise ValueError(
            f"the factory of {name} gave a solver with seed "
            f"{getattr(solver, 'seed', None)} for seed {seed}"
        )
    return solver


def _grid(solver: Solver) -> int | None:
    """Return the solver's parameter ``n``, None if it has none."""
    n = getattr(solver, "n", None) if "n" in _parameters(solver) else None
    return n if isinstance(n, int) else None


@dataclass(frozen=True)
class _Task:
    """One run, as a worker process receives it."""

    name: str
    factory: Factory
    problem: str | Problem  # a catalogue problem by its T id, which pickles
    seed: int | None
    callbacks: tuple[Callback, ...]
    context: Context | None
    verbose: bool


def _failed(
    row: dict[str, Any], error: Exception, label: str, verbose: bool
) -> dict[str, Any]:
    """Return ``row`` as a failed run's: the status ``failed`` and the error as the reason."""
    message = " ".join(f"{type(error).__name__}: {error}".split())
    if verbose:
        print(f"{label}: failed, {message}", flush=True)
    return {**row, "status": "failed", "reason": message[:200]}


def _columns(name: str, problem: Problem, entered: Any) -> dict[str, Any]:
    """Return the columns a run's context gave: ``entered`` if a mapping, else none.

    Raises
    ------
    ValueError
        For a column named like one of :data:`FIELDS` or an observable.
    """
    if not isinstance(entered, Mapping):
        return {}
    columns = dict(entered)
    if clash := sorted(set(columns) & {*FIELDS, *problem.observables}):
        raise ValueError(
            f"the context of {name} on {problem.name} gave columns named like the "
            f"row's own: {clash}"
        )
    return columns


def _execute(task: _Task) -> dict[str, Any]:
    """Build the task's solver, run it on the problem, return its row.

    A factory, a context, a solve or an evaluation that raises gives a failed
    row, never an error (ADR 0007); a factory that gives no solver, or one
    with another seed, raises, as at the check of support.
    """
    problem = task.problem
    if isinstance(problem, str):
        problem = CATALOGUE[problem]
    row: dict[str, Any] = {
        "solver": task.name,
        "problem": problem.name,
        "seed": task.seed,
    }
    label = f"{task.name} on {problem.name}"
    if task.seed is not None:
        label += f", seed {task.seed}"
    try:
        built = task.factory(problem, task.seed)
    except Exception as error:  # a failed run is a row, never dropped (ADR 0007)
        return _failed(row, error, label, task.verbose)
    solver = _check(task.name, built, task.seed)
    row["n"] = _grid(solver)
    row["hparams"] = json.dumps(solver.hparams, sort_keys=True)
    entered: Any = None
    try:
        context = (
            nullcontext()
            if task.context is None
            else task.context(task.name, problem, task.seed)
        )
        with context as entered:
            result = solver.solve(problem, callbacks=task.callbacks)
        metrics = evaluate(result)
    except Exception as error:  # a failed run is a row, never dropped (ADR 0007)
        columns = _columns(task.name, problem, entered)
        return {**_failed(row, error, label, task.verbose), **columns}
    columns = _columns(task.name, problem, entered)
    info = result.info
    stop = info.get("stop", "")
    error = metrics.get("max")
    finite = error is None or bool(np.isfinite(error))
    if stop == "diverged" or not finite:  # as seed_error counts a failed seed
        status, reason = "failed", f"stopped as {stop}" if finite else "non-finite"
    else:
        status, reason = "ok", ""
    row.update(
        metrics,
        status=status,
        reason=reason,
        converged=bool(info.get("converged", False)),
        stop=stop,
        device=info.get("device", "cpu"),
    )
    row.update(columns)
    if task.verbose:
        print(f"{label}: {status}, max {row.get('max', 'n/a')}", flush=True)
    return row


def _name(problem: str | Problem) -> str:
    """Return the name of a problem given as itself or by its T id."""
    return problem if isinstance(problem, str) else problem.name


def _problem(item: str | Problem) -> Problem:
    """Return a problem of :func:`compare`, given by its T id or as itself."""
    if isinstance(item, Problem):
        return item
    if isinstance(item, str):
        if item not in CATALOGUE:
            raise ValueError(f"no problem {item!r} in the catalogue")
        return CATALOGUE[item]
    raise TypeError(f"a problem must be a T id or a Problem, got {type(item).__name__}")


def compare(
    solvers: Mapping[str, SolverSpec],
    problems: Iterable[str | Problem] = SHARED_TEST_SET,
    seeds: Iterable[int] = SEEDS,
    *,
    callbacks: Sequence[Callback] = (),
    context: Context | None = None,
    workers: int | None = None,
    relative_threshold: float = RELATIVE_THRESHOLD,
    verbose: bool = False,
) -> Comparison:
    """Run every solver on every problem it supports, and measure each run.

    A solver whose class has the parameter ``seed`` runs once per seed of
    ``seeds`` (ADR 0008), any other solver once. A pair whose solver does not
    support the problem (``solver.supports(problem)`` False) is not run and
    gets one row with the status ``unsupported`` and
    :func:`unsupported_reason`. Every run is measured with
    :func:`~maesolvers.metrics.evaluate`; a run that raises, in its factory,
    its context, its solve or its evaluation, stops as ``"diverged"`` or has
    a non-finite max error is a row with the status ``failed`` and the
    reason (ADR 0007), and the other runs go on.

    Parameters
    ----------
    solvers
        The solvers by the names the table gives them. Each is a solver
        instance (run with ``seed`` replaced by each seed, if it has one), a
        solver class, built with its defaults (so ``SOLVERS`` itself
        compares every preset), or a factory, a callable of the problem and
        the seed (None for a solver run once, and for the check of support)
        that returns the solver, so that each pair gets its own grid, say.
        The check of support calls each factory in this process before any
        run, so a factory that raises there raises from ``compare``; one
        that raises in a run fails that run.
    problems
        The problems, by T id or as :class:`~maesolvers.Problem`; by default
        the shared test set, README's rows.
    seeds
        The seeds of a seeded solver; by default ``0`` to ``9``.
    callbacks
        Passed to every solve. With ``workers``, each run gets a copy.
    context
        Called with the solver's name, the problem and the seed (None for a
        solver run once) before each run, in the process that runs it; the
        context manager it returns is entered around the solve, such as an
        MLflow run (:func:`maesolvers.tracking.run`), inside which a
        :class:`~maesolvers.tracking.MLflowLogger` among ``callbacks`` logs.
        If it gives a mapping on entering (``with ... as columns``), its
        items are added to the run's row, failed or not, as they stand when
        the context exits: the machine or the commit a run ran on, say, which
        a context records as the run starts. None for none.
    workers
        None runs every solve in this process; an integer runs them in that
        many worker processes, started with ``spawn`` (CUDA cannot be
        forked), the seeded runs and those of higher dimension first. Then
        the factories, the callbacks, the context and the problems outside
        the catalogue must pickle: module-level functions and classes, not
        lambdas or closures. A worker inherits the environment, so set
        ``OMP_NUM_THREADS`` and the like before the call to bound its threads.
    relative_threshold
        The success threshold of a seed, as a share of the exact solution's
        oscillation (:func:`threshold`), which :class:`Comparison` uses; by
        default :data:`RELATIVE_THRESHOLD`, ``1e-2``, the convention of
        README's comparison table.
    verbose
        Print a line when each run ends.

    Returns
    -------
    Comparison
        One row per run and per unsupported pair, by problem, solver and
        seed in the order given.

    Raises
    ------
    ValueError
        For no solver, problem or seed, a repeated seed or problem name, an
        unknown T id, an observable named like a column, a factory whose
        solver has another seed than it was given, or a context that gives a
        column named like a column of :data:`FIELDS` or an observable.
    TypeError
        For a solver that is none of the three kinds, a factory that does
        not return a :class:`~maesolvers.Solver`, or, with ``workers``, a task
        that does not pickle.
    Exception
        Whatever a factory raises at the check of support.

    Examples
    --------
    >>> from maesolvers import SOLVERS, compare
    >>> comparison = compare(
    ...     {"FDNewton": SOLVERS["FDNewton"](n=16), "FDPoisson": SOLVERS["FDPoisson"]},
    ...     problems=["T1", "T9"],
    ... )  # doctest: +SKIP
    >>> [row["status"] for row in comparison.rows]  # doctest: +SKIP
    ['ok', 'ok', 'unsupported', 'unsupported']
    """
    if isinstance(problems, (str, Problem)):
        problems = [problems]
    problem_list = tuple(_problem(item) for item in problems)
    seed_list = tuple(integer("seed", seed, 0) for seed in seeds)
    if not solvers or not problem_list or not seed_list:
        raise ValueError("compare needs at least one solver, problem and seed")
    if len(set(seed_list)) < len(seed_list):
        raise ValueError(f"the seeds repeat: {list(seed_list)}")
    names = [problem.name for problem in problem_list]
    if len(set(names)) < len(names):
        raise ValueError(f"the problems' names repeat: {names}")
    for problem in problem_list:
        if clash := sorted(set(problem.observables) & set(FIELDS)):
            raise ValueError(
                f"{problem.name} has observables named like columns: {clash}"
            )
    if workers is not None:
        workers = integer("workers", workers, 1)
    relative_threshold = positive("relative_threshold", relative_threshold)
    factories = {name: _factory(name, spec) for name, spec in solvers.items()}
    rows: list[dict[str, Any]] = []
    tasks: list[_Task] = []
    for problem in problem_list:
        catalogued = CATALOGUE.get(problem.name) is problem
        for name, factory in factories.items():
            solver = _build(name, factory, problem, None)
            if not solver.supports(problem):
                reason = unsupported_reason(solver, problem)
                rows.append(
                    {
                        "solver": name,
                        "problem": problem.name,
                        "status": "unsupported",
                        "reason": reason,
                    }
                )
                continue
            for seed in seed_list if _seeded(solver) else (None,):
                tasks.append(
                    _Task(
                        name,
                        factory,
                        problem.name if catalogued else problem,
                        seed,
                        tuple(callbacks),
                        context,
                        verbose,
                    )
                )
    if workers is None:
        rows += [_execute(task) for task in tasks]
    else:
        try:
            pickle.dumps(tasks)
        except Exception as error:
            raise TypeError(
                "with workers, the factories, the callbacks, the context and the "
                f"problems outside the catalogue must pickle: {error}"
            ) from error
        dims = {problem.name: problem.dim for problem in problem_list}
        # The seeded runs (neural, minutes each) and the higher dimensions first.
        ordered = sorted(tasks, key=lambda t: (t.seed is None, -dims[_name(t.problem)]))
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows += list(pool.map(_execute, ordered))
    solver_names = list(factories)
    rows.sort(
        key=lambda r: (
            names.index(r["problem"]),
            solver_names.index(r["solver"]),
            -1 if r.get("seed") is None else r["seed"],
        )
    )
    return Comparison(
        rows=rows,
        problems=problem_list,
        solvers=tuple(solver_names),
        relative_threshold=relative_threshold,
    )


# Rows


def _parse(key: str, value: Any) -> Any:
    """Return a value of the column ``key`` in its type, from a CSV field or as given."""
    if value is None or value == "":
        return "" if key in _TEXT else None
    if not isinstance(value, str):
        return value
    if key in _INTEGERS:
        return int(value)
    if key in _FLOATS:
        return float(value)
    if key in _BOOLEANS:
        if value not in ("True", "False"):
            raise ValueError(f"{key} must be True or False, got {value!r}")
        return value == "True"
    return value


def _text(value: Any) -> str:
    """Write a value as a CSV field: a float in scientific notation, seven digits."""
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6e}"
    return str(value)


def _float(value: Any) -> float:
    """Return a metric as a float, NaN where it is absent."""
    return math.nan if value is None else float(value)


# Markdown


def _math_span(tex: str) -> str:
    r"""Write ``tex`` as an inline math span of Markdown (GitHub's ``$...$``).

    A trailing ``\%`` goes after the span as a plain ``%``: GitHub drops the
    backslash of ``\%`` inside math, and a bare ``%`` starts a TeX comment.
    """
    if tex.endswith("\\%"):
        return f"${tex[:-2]}$%"
    return f"${tex}$"


def _scientific(x: float) -> str:
    r"""Write a number with three significant digits as TeX, exponent without padding.

    ``7.06 \times 10^{-3}`` for 7.06e-3; infinity is ``\infty``.
    """
    if math.isinf(x):
        return "\\infty"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def _percent(x: float) -> str:
    """Write a fraction as a percentage in TeX, three significant digits, 0 as ``0``."""
    return "0" if x == 0 else f"{100 * x:.3g}\\%"


def _seconds(x: float) -> str:
    """Write seconds as TeX, whole from 100 on, else with three significant digits."""
    return f"{x:.0f}" if x >= 100 else f"{x:.3g}"


def _metric(value: Any, form: Callable[[float], str]) -> str:
    """Write a metric as a math span, ``n/a`` where it is absent or NaN."""
    x = _float(value)
    return "n/a" if math.isnan(x) else _math_span(form(x))


def _reason_text(reason: str) -> str:
    r"""Write a reason of :func:`unsupported_reason` as Markdown, its mathematics as math.

    ``f(x0) <= 0`` becomes ``$f(x_0) \le 0$`` and ``stencil=19`` code.
    """
    reason = reason.replace("f(x0) <= 0", _math_span("f(x_0) \\le 0"))
    return re.sub(r"stencil=\d+", r"`\g<0>`", reason)


def _listing(items: Iterable[str]) -> str:
    """Join words as ``a``, ``a and b``, ``a, b and c``."""
    words = list(items)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _quoted(reason: str) -> str:
    """Write a reason as the note names it: in code, unless it holds math (as in its cell)."""
    text = _reason_text(reason)
    return f"`{reason}`" if text == reason else text


def _classical_cell(row: Mapping[str, Any], key: str) -> str:
    r"""Write one run's cell: the error with its grid, ``\*`` if it did not converge."""
    grid = "" if row["n"] is None else f" ({_math_span(str(row['n']))})"
    if row["status"] == "failed":
        return f"failed{grid}" if key == "max" else "failed"
    mark = "" if row["converged"] else " \\*"
    if key == "max":
        return _metric(row["max"], _scientific) + grid + mark
    form = _percent if key == "nonconvex_fraction" else _seconds
    return _metric(row[key], form) + mark


def _neural_cell(
    rows: Sequence[Mapping[str, Any]], key: str, success: float | None
) -> str:
    """Write a seeded cell: the error's median, 5% to 95% band and successes, or a median.

    ``success`` is the threshold of a successful seed, None for a problem
    without an exact solution, whose max error cell is ``n/a``.
    """
    if key == "max" and success is None:
        return "n/a"
    if success is not None:
        errors = [None if r["status"] == "failed" else _float(r["max"]) for r in rows]
        summary = summarize_errors(errors, success)
        if math.isinf(summary.median):
            return f"failed ({_math_span(f'{summary.failed}/{summary.seeds}')})"
        if key == "max":
            band = f"[{_scientific(summary.q05)}, {_scientific(summary.q95)}]"
            successes = round(summary.success_rate * summary.seeds)
            median = _math_span(_scientific(summary.median))
            fraction = _math_span(f"{successes}/{summary.seeds}")
            return f"{median} {_math_span(band)}, {fraction}"
    values = [_float(r[key]) for r in rows if r["status"] != "failed"]
    form = _percent if key == "nonconvex_fraction" else _seconds
    if not values or np.isnan(values).any():
        return "n/a"
    return _math_span(form(float(np.median(values))))


_TABLES = (
    ("max", "Max error at the primary points"),
    ("nonconvex_fraction", "Non-convex fraction"),
    ("time", "Time in seconds"),
)


class Comparison:
    """The rows of :func:`compare`, written as a CSV or as README's Markdown tables.

    Parameters
    ----------
    rows
        One row per run and per unsupported pair, with the columns of
        :data:`FIELDS`, each value in its type (an integer, a float, a bool,
        a str, None where it is absent), or as the text of a CSV field,
        which the constructor reads; other columns, the problems'
        observables (as floats) and a caller's own, are kept.
    problems
        The problems, by T id or as :class:`~maesolvers.Problem`, in the
        order of the tables' rows; by default those of ``rows`` in their
        order, looked up in the catalogue.
    solvers
        The solvers' names in the order of the tables' columns; by default
        those of ``rows`` in their order.
    relative_threshold
        A seed succeeds when its max error is below this share of the exact
        solution's oscillation (:func:`threshold`); by default
        :data:`RELATIVE_THRESHOLD`, ``1e-2``, the convention of README's
        comparison table.

    Attributes
    ----------
    rows : tuple of dict
        The rows with every column of :data:`FIELDS`: a text column is
        ``""`` where it is absent, any other None.
    problems : tuple of Problem
    solvers : tuple of str
    relative_threshold : float

    Raises
    ------
    ValueError
        For a T id outside the catalogue, a field of :data:`FIELDS` whose
        text is not of its type, or a threshold that is not positive.
    """

    def __init__(
        self,
        rows: Iterable[Mapping[str, Any]],
        problems: Sequence[str | Problem] = (),
        solvers: Sequence[str] = (),
        relative_threshold: float = RELATIVE_THRESHOLD,
    ) -> None:
        raw = [dict(row) for row in rows]
        self.problems: tuple[Problem, ...] = tuple(
            _problem(p) for p in (problems or dict.fromkeys(r["problem"] for r in raw))
        )
        observables = {name for p in self.problems for name in p.observables}
        self.rows: tuple[dict[str, Any], ...] = tuple(
            self._typed(row, observables) for row in raw
        )
        self.solvers: tuple[str, ...] = tuple(
            solvers or dict.fromkeys(r["solver"] for r in self.rows)
        )
        self.relative_threshold = positive("relative_threshold", relative_threshold)

    def __repr__(self) -> str:
        problems = ", ".join(p.name for p in self.problems)
        return (
            f"Comparison({len(self.rows)} rows; problems {problems}; "
            f"solvers {', '.join(self.solvers)})"
        )

    @staticmethod
    def _typed(row: Mapping[str, Any], observables: set[str]) -> dict[str, Any]:
        """``row`` with every column of FIELDS, each value in its type."""
        out = {key: _parse(key, row.get(key)) for key in FIELDS}
        for key, value in row.items():
            if key in out:
                continue
            if key in observables and isinstance(value, str):
                value = float(value) if value else None
            out[key] = value
        return out

    @classmethod
    def read_csv(
        cls,
        path: str | os.PathLike[str],
        problems: Sequence[str | Problem] = (),
        solvers: Sequence[str] = (),
        relative_threshold: float = RELATIVE_THRESHOLD,
    ) -> Comparison:
        """Read a comparison that :meth:`to_csv` wrote.

        Parameters
        ----------
        path
            The CSV file.
        problems, solvers, relative_threshold
            As the class takes them; pass ``problems`` for problems outside
            the catalogue.

        Returns
        -------
        Comparison
        """
        with Path(path).open(newline="") as file:
            rows = list(csv.DictReader(file))
        return cls(rows, problems, solvers, relative_threshold)

    def columns(self) -> list[str]:
        """:data:`FIELDS`, then the observables, then any other column of the rows."""
        columns = list(FIELDS)
        observables = [name for p in self.problems for name in p.observables]
        others = [key for row in self.rows for key in row]
        return list(dict.fromkeys([*columns, *observables, *others]))

    def to_csv(
        self, path: str | os.PathLike[str], columns: Sequence[str] | None = None
    ) -> None:
        """Write the rows to a CSV file, one row per line.

        A float is written in scientific notation with seven significant
        digits, the format of ``benchmarks/comparison.csv``, an absent value
        as an empty field; :meth:`read_csv` reads the file back.

        Parameters
        ----------
        path
            The file; its directory is created if needed.
        columns
            The columns in their order; by default :meth:`columns`.

        Raises
        ------
        ValueError
            If a row has a column that ``columns`` leaves out.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=list(columns or self.columns()), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(
                {key: _text(value) for key, value in row.items()} for row in self.rows
            )

    def _pairs(self) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Return the rows of the tables' problems and solvers, by ``(problem, solver)``."""
        problems = {p.name for p in self.problems}
        pairs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in self.rows:
            if row["problem"] in problems and row["solver"] in self.solvers:
                pairs.setdefault((row["problem"], row["solver"]), []).append(row)
        return pairs

    def _threshold(self, problem: Problem) -> float | None:
        """Return the success threshold on ``problem``, None without an exact solution."""
        if problem.exact is None:
            return None
        return threshold(problem, self.relative_threshold)

    def summary(self, solver: str, problem: str, key: str = "max") -> Summary:
        """Summarize the seeds of one solver on one problem: median, band, successes (ADR 0007).

        A failed run counts as an infinite error; a solver run once is one seed.

        Parameters
        ----------
        solver, problem
            The names of the pair.
        key
            The error to aggregate, a field of
            :func:`~maesolvers.metrics.evaluate`.

        Returns
        -------
        Summary

        Raises
        ------
        KeyError
            If the comparison has no rows of the pair.
        ValueError
            If the solver does not support the problem, or the problem has no
            exact solution.
        """
        rows = self._pairs().get((problem, solver))
        if rows is None:
            raise KeyError(f"the comparison has no rows of {solver} on {problem}")
        if rows[0]["status"] == "unsupported":
            raise ValueError(
                f"{solver} does not support {problem}: {rows[0]['reason']}"
            )
        (owner,) = (p for p in self.problems if p.name == problem)
        errors = [None if r["status"] == "failed" else r[key] for r in rows]
        return summarize_errors(errors, threshold(owner, self.relative_threshold))

    def _cell(
        self, rows: Sequence[Mapping[str, Any]], key: str, problem: Problem
    ) -> str:
        """Write the table cell of one solver on one problem for ``key``."""
        if rows[0]["status"] == "unsupported":
            return _reason_text(rows[0]["reason"])
        if rows[0]["seed"] is not None:
            return _neural_cell(rows, key, self._threshold(problem))
        return _classical_cell(rows[0], key)

    def notes(self, extra: Sequence[str] = (), grids: str = "") -> list[str]:
        """Return the notes under the tables, each derived from the rows it describes.

        On the classical cells (the grid steps), on the seeded ones (the
        seeds, the threshold, the medians), then ``extra``, then the reasons
        of the unsupported pairs; a note whose rows are absent is left out.

        Parameters
        ----------
        extra
            Notes of the caller's own, such as on the machine.
        grids
            How the grids were chosen, a phrase after "the grid $n$ in
            parentheses" (README: ``the largest $N$ of the papers``).

        Returns
        -------
        list of str
        """
        pairs = self._pairs()
        runs = [
            r for rows in pairs.values() for r in rows if r["status"] != "unsupported"
        ]
        classical = {r["problem"] for r in runs if r["seed"] is None}
        seeds = sorted({r["seed"] for r in runs if r["seed"] is not None})
        lines = []
        if classical:
            steps: dict[str, list[str]] = {}
            for problem in self.problems:
                if problem.name in classical:
                    box = problem.domain.bbox
                    side = f"{box.hi[0] - box.lo[0]:g}/n"
                    steps.setdefault(side, []).append(problem.name)
            chosen = f", {grids}" if grids else ""
            lines.append(
                f"A classical cell is one run on the grid $n$ in parentheses{chosen}, "
                "with "
                + ", ".join(
                    f"{_math_span(f'h = {h}')} on {_listing(p)}"
                    for h, p in steps.items()
                )
                + " (ADR 0001), and its error at its own nodes; "
                "`\\*` marks a run whose iteration stopped before its tolerance."
            )
        if seeds:
            share = _math_span(f"{100 * self.relative_threshold:g}" + "\\%")
            lines += [
                f"A neural cell is over seeds {_math_span(str(seeds[0]))} to "
                f"{_math_span(str(seeds[-1]))}: the median, the $5$% to $95$% band "
                "and the number of seeds whose max error on the shared evaluation "
                f"grid is below {share} of the exact solution's "
                "oscillation $\\max u - \\min u$ there; a failed seed counts as an "
                "infinite error (ADR 0007).",
                "The non-convex fraction and the time of a neural cell are medians "
                "over the seeds that did not fail.",
            ]
        lines += extra
        reasons: dict[str, list[str]] = {}
        for problem in self.problems:
            for solver in self.solvers:
                rows = pairs.get((problem.name, solver))
                if rows and rows[0]["status"] == "unsupported":
                    named = reasons.setdefault(rows[0]["reason"], [])
                    if problem.name not in named:
                        named.append(problem.name)
        if reasons:
            lines.append(
                "A cell with a reason marks a solver that does not support the "
                "problem: "
                + "; ".join(
                    f"{_quoted(r)} on {_listing(p)}" for r, p in reasons.items()
                )
                + "."
            )
        return lines

    def markdown(self, extra: Sequence[str] = (), grids: str = "") -> str:
        r"""Write the tables of README's section "Comparison", and their notes.

        Three tables, the max error, the non-convex fraction and the time,
        with the problems as rows and the solvers as columns. A classical
        cell is one run: its error and grid (``\*`` if its iteration did not
        converge); a seeded cell the median, the 5% to 95% band and the
        successful seeds of its max error (ADR 0007), and the medians of the
        other two over the seeds that did not fail; an unsupported pair its
        reason. Then :meth:`notes`.

        Parameters
        ----------
        extra, grids
            As :meth:`notes` takes them.

        Returns
        -------
        str

        Raises
        ------
        ValueError
            If a pair of a problem and a solver has no row.
        """
        pairs = self._pairs()
        missing = [
            f"{solver} on {problem.name}"
            for problem in self.problems
            for solver in self.solvers
            if (problem.name, solver) not in pairs
        ]
        if missing:
            raise ValueError(f"the comparison lacks {', '.join(missing)}")
        lines = []
        for key, title in _TABLES:
            lines += [
                f"**{title}**",
                "",
                "| Problem | "
                + " | ".join(f"`{name}`" for name in self.solvers)
                + " |",
                "|---" * (len(self.solvers) + 1) + "|",
            ]
            for problem in self.problems:
                cells = [
                    self._cell(pairs[problem.name, solver], key, problem)
                    for solver in self.solvers
                ]
                lines.append(f"| {problem.name} | " + " | ".join(cells) + " |")
            lines.append("")
        return "\n".join(lines + self.notes(extra, grids))
