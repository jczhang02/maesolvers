"""The ``maesolvers`` command line (ADR 0005).

``maesolvers solve`` builds a solver from its configuration, as
:func:`maesolvers.from_config` does, picks a catalogue problem by its T id,
solves it and prints :func:`maesolvers.metrics.evaluate` as a table::

    maesolvers solve --config exp.yaml --solver.scheme.n 128 --problem T2
    maesolvers solve --solver FDNewton --solver.n 64 --problem T1 --output t1.json

A configuration file for ``--config`` has the keys ``solver``, a solver
configuration as :func:`maesolvers.from_config` reads it, ``problem``, a T id,
and optionally ``output``, a path relative to the file. Arguments apply in
order, so an override after ``--config`` changes the file's value.
``--print_config`` prints the full configuration without solving, as a file
``--config`` reads back.

``--output`` writes the run as strict JSON: ``run``, the configuration that
reruns it (``{"solver": Result.hparams, "problem": id}``, a ``--config``
file, and ``from_config(run["solver"])`` builds its solver), ``metrics``, the
fields of ``evaluate``, and ``info``, ``Result.info``. numpy scalars and
arrays are written as numbers and lists, and NaN and infinity as null.
``maesolvers solve --help`` lists the options and ``--solver.help FDNewton``
a solver's parameters.

``maesolvers compare`` runs :func:`maesolvers.compare`: a solver configured as
``solve`` takes it, under its class name, beside the presets of
:data:`~maesolvers.SOLVERS` that ``--with`` names (comma-separated, with
their defaults), on the problems of ``--problems`` (T ids, comma-separated;
the shared test set by default) and the seeds of ``--seeds`` (``0`` to ``9``
by default), and prints :meth:`maesolvers.Comparison.markdown`, README's
tables; ``--output`` writes the rows as a CSV, ``--workers`` runs them in
worker processes::

    maesolvers compare --solver my_methods.MyPoisson --solver.n 64 --with FDPoisson,FDNewton
    maesolvers compare --with FDNewton,PenaltyMLP --problems T1,T2 --seeds 0,1 --output out.csv

Needs the ``cli`` extra (jsonargparse); ``python -m maesolvers`` runs the same
command.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from maesolvers import _jsonargparse
from maesolvers.catalogue import CATALOGUE, SHARED_TEST_SET
from maesolvers.comparison import RELATIVE_THRESHOLD, SEEDS, compare
from maesolvers.core.result import Result
from maesolvers.core.solver import Solver, UnsupportedProblemError
from maesolvers.metrics import evaluate
from maesolvers.registry import SOLVERS

if TYPE_CHECKING:
    from jsonargparse import ArgumentParser


def _parser() -> ArgumentParser:
    """Build the ``maesolvers`` parser with its ``solve`` subcommand."""
    jsonargparse = _jsonargparse.module()
    solve = jsonargparse.ArgumentParser(
        description="Solve a catalogue problem and print evaluate as a table."
    )
    solve.add_argument(
        "--config",
        action=jsonargparse.ActionConfigFile,
        help="A YAML or JSON file with the keys solver, problem and output.",
    )
    _jsonargparse.add_solver_argument(solve)
    solve.add_argument(
        "--problem",
        choices=list(CATALOGUE),
        required=True,
        help="The T id of a catalogue problem.",
    )
    solve.add_argument(
        "--output",
        type=jsonargparse.typing.Path_fc | None,
        help="Write the run config, the metrics and Result.info as JSON to this path.",
    )
    parser = jsonargparse.ArgumentParser(
        prog="maesolvers",
        description="Solvers for the Monge-Ampere equation det D^2 u = f.",
    )
    subcommands = parser.add_subcommands()
    subcommands.add_subcommand("solve", solve, help=solve.description)
    comparison = _compare_parser(jsonargparse)
    subcommands.add_subcommand("compare", comparison, help=comparison.description)
    return parser


def _compare_parser(jsonargparse: Any) -> ArgumentParser:
    """Build the parser of the ``compare`` subcommand."""
    parser = jsonargparse.ArgumentParser(
        description="Compare a solver with the presets and print README's tables."
    )
    parser.add_argument(
        "--config",
        action=jsonargparse.ActionConfigFile,
        help="A YAML or JSON file with the keys of these options.",
    )
    _jsonargparse.add_solver_argument(parser, required=False)
    parser.add_argument(
        "--with",
        type=str,
        default="",
        help="Presets of SOLVERS to compare with, comma-separated, e.g. FDPoisson,FDNewton.",
    )
    parser.add_argument(
        "--problems",
        type=str,
        default=",".join(SHARED_TEST_SET),
        help="T ids of catalogue problems, comma-separated; the shared test set by default.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(map(str, SEEDS)),
        help="The seeds of a solver with a seed parameter, comma-separated.",
    )
    parser.add_argument(
        "--workers",
        type=int | None,
        default=None,
        help="Run the solves in this many worker processes; in this one by default.",
    )
    parser.add_argument(
        "--relative_threshold",
        type=float,
        default=RELATIVE_THRESHOLD,
        help="A seed succeeds below this share of the exact solution's oscillation.",
    )
    parser.add_argument(
        "--output",
        type=jsonargparse.typing.Path_fc | None,
        help="Write the rows of the comparison to this CSV file.",
    )
    return parser


def _items(
    parser: ArgumentParser, option: str, text: str, known: Sequence[str]
) -> list[str]:
    """Return the comma-separated names of ``text``, each among ``known``, or exit."""
    items = [item.strip() for item in text.split(",") if item.strip()]
    if unknown := [item for item in items if item not in known]:
        parser.error(
            f"compare: {option} names {', '.join(unknown)}, not among {', '.join(known)}"
        )
    return items


def _seeds(parser: ArgumentParser, text: str) -> list[int]:
    """Return the comma-separated seeds of ``text``, or exit with status 2."""
    try:
        return [int(item) for item in text.split(",") if item.strip()]
    except ValueError:
        parser.error(
            f"compare: --seeds must be integers separated by commas, got {text!r}"
        )


def _compare(parser: ArgumentParser, run: Any) -> None:
    """Run ``maesolvers compare`` from its instantiated namespace."""
    solvers: dict[str, Solver | type[Solver]] = {}
    if run.solver is not None:
        solvers[type(run.solver).__name__] = run.solver
    presets = _items(parser, "--with", run["with"], list(SOLVERS))
    for name in presets:
        if name in solvers:
            parser.error(f"compare: two solvers named {name}")
        solvers[name] = SOLVERS[name]
    if not solvers:
        parser.error(
            "compare: give a solver with --solver, presets with --with, or both"
        )
    problems = _items(parser, "--problems", run.problems, list(CATALOGUE))
    try:
        comparison = compare(
            solvers,
            problems,
            _seeds(parser, run.seeds),
            workers=run.workers,
            relative_threshold=run.relative_threshold,
        )
    except ValueError as error:
        parser.error(f"compare: {error}")
    print(comparison.markdown())
    if run.output is not None:
        comparison.to_csv(Path(run.output))


def _table(result: Result, metrics: Mapping[str, float]) -> str:
    """Format a status line, then one ``name value`` row per metric."""
    info = result.info
    status = "converged" if info["converged"] else "did not converge"
    lines = [
        f"{_solver_name(result)} on {result.problem.name}: "
        f"{status} after {info['iterations']} iterations"
    ]
    width = max(map(len, metrics))
    for name, value in metrics.items():
        text = str(value) if isinstance(value, int) else f"{value:.6g}"
        lines.append(f"{name:<{width}}  {text}")
    return "\n".join(lines)


def _solver_name(result: Result) -> str:
    """Return the solver's class name, from ``result.hparams``."""
    return str(result.hparams["class_path"]).rpartition(".")[2]


def _jsonable(value: Any) -> Any:
    """``value`` in the types of strict JSON.

    numpy scalars become Python scalars, arrays and tuples lists, and a NaN
    or infinite float None, at any depth; anything else that JSON cannot
    hold is left for :func:`json.dumps` to reject.
    """
    if isinstance(value, np.ndarray | np.generic):
        value = value.tolist()
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``maesolvers`` command.

    Parameters
    ----------
    argv
        The arguments after the program name; ``sys.argv[1:]`` if None.

    Raises
    ------
    SystemExit
        With status 2 and a message on standard error without jsonargparse
        (the ``cli`` extra), for a wrong argument, an ``--output`` path that
        cannot be created, a value a constructor or ``compare`` rejects with
        ValueError, a problem the solver does not support (``solve``), or a
        name ``--with`` or ``--problems`` does not know (``compare``); with
        status 0 after ``--help``.
    """
    try:
        _jsonargparse.module()
    except ImportError as error:
        print(f"maesolvers: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    parser = _parser()
    namespace = parser.parse_args(argv)
    command = namespace.subcommand
    try:
        run = parser.instantiate(namespace)[command]
    except ValueError as error:
        parser.error(f"{command}: {error}")
    if command == "compare":
        _compare(parser, run)
        return
    try:
        result = run.solver.solve(CATALOGUE[run.problem])
    except UnsupportedProblemError as error:
        parser.error(f"solve: {error}")
    metrics = evaluate(result)
    print(_table(result, metrics))
    if run.output is not None:
        record = {
            "run": {"solver": result.hparams, "problem": result.problem.name},
            "metrics": metrics,
            "info": result.info,
        }
        text = json.dumps(_jsonable(record), indent=2, allow_nan=False)
        Path(run.output).write_text(text + "\n")
