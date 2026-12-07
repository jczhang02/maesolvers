"""Write the README comparison table from comparison.csv, or check that it is current.

comparison.csv holds one row per run of a preset of ``SOLVERS`` on a problem of
the shared test set (``run_comparison.py`` writes it on a100server): one row
for a classical preset, one per seed for a neural one, and one row with status
``unsupported`` for a pair the preset does not support. This module defines the
receipt (its columns, the grid, the seeds, the options each preset takes, the
device it trains on, and how rerun rows merge into it) and turns the rows into
three tables, the max
error, the non-convex fraction and the time, with the problems as rows and the
presets as columns in the order of ``SOLVERS``, and their notes, which it
derives from the rows. It writes them into README.md between the two marker
lines. It also holds :func:`with_parts`, which the diagnostic runs of the
neural receipts use to swap one part of a preset. It needs numpy and
maesolvers only, so its tests
(tests/test_comparison.py) run without extras. From the repository root::

    python benchmarks/comparison.py          # rewrite the README block
    python benchmarks/comparison.py --check  # exit 1 if README is not current
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import inspect
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, get_args, get_type_hints

import numpy as np

from maesolvers import CATALOGUE, SOLVERS, Monotone17, Problem, Solver
from maesolvers.catalogue import SHARED_TEST_SET
from maesolvers.classical.monotone import stencil_dimension
from maesolvers.metrics import shared_grid, summarize_errors
from maesolvers.neural import NeuralSolver

HERE = Path(__file__).parent
CSV = HERE / "comparison.csv"
README = HERE.parent / "README.md"

N = 361
"""The classical grid: the largest N the papers print in 2D."""
GRIDS: dict[tuple[str, str], int] = {
    ("FDMonotone", "T9"): 31,
    ("SplineElement", "T1"): 16,
    ("SplineElement", "T2"): 16,
    ("SplineElement", "T20"): 16,
    ("SplineElement", "T9"): 2,
    ("FEVanishingMoment", "T1"): 111,
    ("FEVanishingMoment", "T2"): 111,
    ("FEVanishingMoment", "T20"): 111,
    ("FEC0IP", "T9"): 16,
}
"""The classical pairs that run on another grid than :data:`N`: ``FDMonotone`` on
T9, the 19-point scheme, at the largest N of the 3D paper table (31 cells,
about a minute; 361 cells are 46 million unknowns, too many for its direct
factorisations); ``SplineElement``, quintic splines, at the smallest h of the
paper's tables for its configuration, 1/16 in 2D (Table 2) and 1/2 in 3D
(Tables 6 and 7): 361 cells would be 3.3 million unknowns in 2D;
``FEVanishingMoment`` at the paper's finest mesh, ``h = 0.009`` (111 cells,
112 thousand Argyris unknowns, each of its Newton steps a sparse LU
factorisation of half a minute or more on one thread; 361 cells are 1.2
million unknowns); and ``FEC0IP`` on T9 at ``1/h = 16`` of Brenner-Neilan 2012,
Table 1 (35,937 unknowns with quadratic elements; 361 cells would be 377
million): at the table's largest, 20 cells, one Newton step took 684 s on
a100server, and from 8 cells on the second stage of the schedule does not
converge, so a run takes 85 steps, about 16 hours (benchmarks/c0ip.md)."""
PRESET_GRIDS: dict[str, int] = {"FETwoScaleFiltered": 360}
"""The classical presets that take another grid than :data:`N` on every problem,
where :data:`GRIDS` names no grid for the pair: ``FETwoScaleFiltered`` at 360
cells, the even neighbour of 361, since its quadratic elements live on the mesh
of ``n / 2`` cells, whose red refinement is its P1 mesh, and its constructor
refuses an odd ``n``."""
ACCELERATORS: dict[str, str] = {"CPINN": "gpu"}
"""The presets that train on another accelerator than their default, the CPU:
``CPINN`` on a GPU. A step takes its network's Hessian at 10000 points, and its
40000 steps took 21.5 to 24.3 hours on one CPU thread where they finished, and
two to three and a half on an A100 shared by ten runs (benchmarks/c_pinn.md,
Cost). Its times in the table are GPU times, and the notes under the table say
so."""
SEEDS = tuple(range(10))
"""The neural seeds (ADR 0008)."""

START = "<!-- comparison table: written by benchmarks/comparison.py, do not edit -->"
END = "<!-- comparison table end -->"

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
    "gpu",
    "shared",
    "threads",
    "cpu",
    "commit",
    "hparams",
)
"""The columns of comparison.csv. ``device`` is the type of the device that
trained (``cpu``, ``cuda``); for a run on a GPU, ``gpu`` is its model and
``shared`` the number of runs that trained on that GPU at once."""

STATUSES = ("ok", "failed", "unsupported")
"""``ok``: a finite error; ``failed``: an exception, or a failed seed by the rule
of :func:`~maesolvers.metrics.seed_error` (a non-finite error, or a neural run
that stopped as ``"diverged"``; ADR 0007); ``unsupported``: the preset does not
support the problem, and ``reason`` says why."""

RELATIVE_THRESHOLD = 1e-2
"""A neural seed succeeds when its max error is below this share of the
oscillation ``max u - min u`` of the exact solution on the shared evaluation
grid, which a constant added to ``u`` does not change."""


def grid(name: str, problem: str | None = None) -> int:
    """The table's grid of the preset ``name`` on the problem of T id ``problem``.

    The pair's in :data:`GRIDS`, else the preset's in :data:`PRESET_GRIDS`,
    else :data:`N`.
    """
    return GRIDS.get((name, problem or ""), PRESET_GRIDS.get(name, N))


def preset_options(
    name: str, options: Mapping[str, Any], problem: str | None = None
) -> dict[str, Any]:
    """Those of ``options`` that the constructor of the preset ``name`` takes.

    The runner's options (the grid ``n``, the neural ``max_steps``, the
    ``seed``) go to every preset whose signature has them (ADR 0005), and
    only there; an option of value None is left out. The table's grid
    ``n = N`` becomes :func:`grid` of the preset and the problem's T id
    ``problem``.
    A preset of :data:`ACCELERATORS` gets its ``accelerator`` there unless
    ``options`` gives one.
    """
    parameters = inspect.signature(SOLVERS[name]).parameters
    chosen = {k: v for k, v in options.items() if k in parameters and v is not None}
    if chosen.get("n") == N:
        chosen["n"] = grid(name, problem)
    if name in ACCELERATORS and "accelerator" in parameters:
        chosen.setdefault("accelerator", ACCELERATORS[name])
    return chosen


def with_parts(solver: NeuralSolver, **parts: Any) -> NeuralSolver:
    """A :class:`NeuralSolver` with the parts and settings of ``solver``, but ``parts``.

    A preset's parts are fields with ``init=False``, so
    ``dataclasses.replace(preset, optimizer=BFGS())`` cannot swap one; this
    copies every field of :class:`NeuralSolver` from ``solver`` and overrides
    those named in ``parts`` (``optimizer=BFGS()``, say).

    Parameters
    ----------
    solver
        The neural solver to copy, usually a preset.
    **parts
        The fields to replace, by name.

    Returns
    -------
    NeuralSolver

    Raises
    ------
    TypeError
        For a name in ``parts`` that is not a field of :class:`NeuralSolver`.
    """
    fields = {f.name for f in dataclasses.fields(NeuralSolver) if f.init}
    if unknown := sorted(set(parts) - fields):
        raise TypeError(f"not fields of NeuralSolver: {', '.join(unknown)}")
    return NeuralSolver(**{name: getattr(solver, name) for name in fields} | parts)


def unsupported_reason(solver: Solver, problem: Problem) -> str:
    """Why ``solver`` does not support ``problem``, in a few words for a table cell.

    The first of the boundary condition, the dimension and the domain that
    the solver does not declare; then, for a solver on :class:`Monotone17`,
    the stencils of the problem's dimension when the scheme's stencil is of
    another (``3D: stencil=19`` for ``FDMonotone(stencil=17)`` on a 3D
    problem; the default stencil follows the dimension); ``unsupported`` if
    none of these is the reason (unequal sides of a box, say).
    """
    if not isinstance(problem.boundary, solver.boundaries):
        return "/".join(kind.__name__ for kind in solver.boundaries) + " only"
    if solver.dims is not None and problem.dim not in solver.dims:
        return "/".join(f"{d}D" for d in solver.dims) + " only"
    if not isinstance(problem.domain, solver.domains):
        return f"not on a {type(problem.domain).__name__}"
    scheme = getattr(solver, "scheme", None)
    if isinstance(scheme, Monotone17) and scheme.dim not in (None, problem.dim):
        hint = get_args(get_type_hints(Monotone17)["stencil"])[0]  # without None
        stencils = get_args(hint)
        return f"{problem.dim}D: stencil=" + "/".join(
            str(s) for s in stencils if stencil_dimension(s) == problem.dim
        )
    return "unsupported"


def threshold(problem: Problem) -> float:
    """The success threshold of a problem: :data:`RELATIVE_THRESHOLD` of the oscillation."""
    if problem.exact is None:
        raise ValueError(f"{problem.name} has no exact solution")
    u = problem.exact(shared_grid(problem.domain))
    return RELATIVE_THRESHOLD * float(np.max(u) - np.min(u))


def read(path: Path = CSV) -> list[dict[str, str]]:
    """The rows of comparison.csv, as strings."""
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def order(row: Mapping[str, Any]) -> tuple[int, int, int]:
    """Sort key of a row: problem, preset, seed, in the order of the table."""
    seed = row["seed"]
    return (
        SHARED_TEST_SET.index(row["problem"]),
        list(SOLVERS).index(row["solver"]),
        -1 if seed in ("", None) else int(seed),
    )


def merge(
    old: Iterable[Mapping[str, Any]], new: Iterable[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The rows of ``old`` whose pairs ``new`` does not cover, with ``new``, sorted.

    A rerun of some pairs replaces every row of those pairs, whatever their
    seeds; a missing field is empty.
    """
    new = list(new)
    pairs = {(r["solver"], r["problem"]) for r in new}
    kept = [r for r in old if (r["solver"], r["problem"]) not in pairs]
    full = [{key: row.get(key, "") for key in FIELDS} for row in [*kept, *new]]
    return sorted(full, key=order)


def number(text: str) -> float:
    """A CSV number; an empty field is NaN."""
    return float(text) if text else math.nan


def math_span(tex: str) -> str:
    """``tex`` as an inline math span of Markdown (GitHub's ``$...$``).

    A trailing ``\\%`` goes after the span as a plain ``%``: GitHub drops the
    backslash of ``\\%`` inside math, and a bare ``%`` starts a TeX comment.
    """
    if tex.endswith("\\%"):
        return f"${tex[:-2]}$%"
    return f"${tex}$"


def scientific(x: float) -> str:
    """Three significant digits as TeX, exponent without padding.

    ``7.06 \\times 10^{-3}`` for 7.06e-3; infinity is ``\\infty``.
    """
    if math.isinf(x):
        return "\\infty"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def percent(x: float) -> str:
    """A fraction as a percentage in TeX with three significant digits, 0 as ``0``."""
    return "0" if x == 0 else f"{100 * x:.3g}\\%"


def seconds(x: float) -> str:
    """Seconds as TeX, whole from 100 on, else three significant digits."""
    return f"{x:.0f}" if x >= 100 else f"{x:.3g}"


def _metric(value: str, form) -> str:
    """A formatted metric as a math span, ``n/a`` for NaN (a non-finite Hessian)."""
    x = number(value)
    return "n/a" if math.isnan(x) else math_span(form(x))


def _classical_cell(row: Mapping[str, str], key: str) -> str:
    """One run: the error with its grid, ``\\*`` if the iteration did not converge."""
    if row["status"] == "failed":
        return f"failed ({math_span(row['n'])})" if key == "max" else "failed"
    mark = "" if row["converged"] == "True" else " \\*"
    if key == "max":
        error = math_span(scientific(number(row["max"])))
        return f"{error} ({math_span(row['n'])}){mark}"
    form = percent if key == "nonconvex_fraction" else seconds
    return _metric(row[key], form) + mark


def _neural_cell(rows: Sequence[Mapping[str, str]], key: str, problem: Problem) -> str:
    """Seeds: the error's median, 5% to 95% band and successes; else the median."""
    errors = [None if r["status"] == "failed" else number(r["max"]) for r in rows]
    summary = summarize_errors(errors, threshold(problem))
    if math.isinf(summary.median):
        return f"failed ({math_span(f'{summary.failed}/{summary.seeds}')})"
    if key == "max":
        band = math_span(f"[{scientific(summary.q05)}, {scientific(summary.q95)}]")
        successes = round(summary.success_rate * summary.seeds)
        median = math_span(scientific(summary.median))
        return f"{median} {band}, {math_span(f'{successes}/{summary.seeds}')}"
    values = [number(r[key]) for r in rows if r["status"] != "failed"]
    form = percent if key == "nonconvex_fraction" else seconds
    if np.isnan(values).any():
        return "n/a"
    return math_span(form(float(np.median(values))))


def reason_text(reason: str) -> str:
    """A reason of ``unsupported_reason`` as Markdown: its mathematics as math.

    ``f(x0) <= 0`` becomes ``$f(x_0) \\le 0$`` and ``stencil=19`` code.
    """
    reason = reason.replace("f(x0) <= 0", math_span("f(x_0) \\le 0"))
    return re.sub(r"stencil=\d+", r"`\g<0>`", reason)


def cell(rows: Sequence[Mapping[str, str]], key: str) -> str:
    """The table cell of one preset on one problem for ``key``."""
    if rows[0]["status"] == "unsupported":
        return reason_text(rows[0]["reason"])
    if rows[0]["seed"]:
        return _neural_cell(rows, key, CATALOGUE[rows[0]["problem"]])
    return _classical_cell(rows[0], key)


def group(
    rows: Iterable[Mapping[str, str]],
) -> dict[tuple[str, str], list[Mapping[str, str]]]:
    """The rows by ``(problem, solver)``."""
    groups: dict[tuple[str, str], list[Mapping[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["problem"], row["solver"]), []).append(row)
    return groups


TABLES = (
    ("max", "Max error at the primary points"),
    ("nonconvex_fraction", "Non-convex fraction"),
    ("time", "Time in seconds"),
)


def render(rows: Iterable[Mapping[str, str]]) -> str:
    """The README block between the markers: the three tables and their notes."""
    groups = group(rows)
    missing = [
        f"{solver} on {problem}"
        for problem in SHARED_TEST_SET
        for solver in SOLVERS
        if (problem, solver) not in groups
    ]
    if missing:
        raise ValueError(f"comparison.csv lacks {', '.join(missing)}")
    lines = []
    for key, title in TABLES:
        lines += [
            f"**{title}**",
            "",
            "| Problem | " + " | ".join(f"`{name}`" for name in SOLVERS) + " |",
            "|---" * (len(SOLVERS) + 1) + "|",
        ]
        for problem in SHARED_TEST_SET:
            cells = [cell(groups[problem, solver], key) for solver in SOLVERS]
            lines.append(f"| {problem} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines + notes(groups))


def _listing(items: Iterable[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    words = list(items)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _quoted(reason: str) -> str:
    """A reason as the note names it: in code, unless it holds math (then as in the cell)."""
    text = reason_text(reason)
    return f"`{reason}`" if text == reason else text


def _one(rows: Iterable[Mapping[str, str]], key: str, of: str = "") -> str:
    """The value of ``key`` shared by ``rows``; ValueError if they differ.

    ``of`` names the rows in the message (``" of CPINN"``).
    """
    values = {row[key] for row in rows}
    if len(values) != 1:
        listed = ", ".join(sorted(values))
        raise ValueError(f"comparison.csv mixes {key}{of}: {listed}")
    return values.pop()


def _device(device: str, gpu: str, shared: str) -> str:
    """Where a preset's runs trained, as the notes name it.

    ``the device `cpu``` for the CPU; for a GPU also its model and how many
    runs shared it: ``the device `cuda` (NVIDIA A100-SXM4-40GB), $10$ runs at
    a time on one GPU``.
    """
    if not gpu:
        return f"the device `{device}`"
    runs = f"{math_span(shared)} {'run' if shared == '1' else 'runs'} at a time"
    return f"the device `{device}` ({gpu}), {runs} on one GPU"


def _devices(runs: Sequence[Mapping[str, str]]) -> list[str]:
    """The notes on the CPU threads and the devices of ``runs``.

    One note while every preset trained on one device. Otherwise that note
    names the presets that trained elsewhere than the rest, which trained
    on the CPU if any did, and a second note says whose times come from a
    GPU. ValueError if the runs differ in threads or CPU, or the runs of one
    preset in device, GPU or sharing.
    """
    threads, cpu = (_one(runs, key) for key in ("threads", "cpu"))
    where: dict[tuple[str, str, str], list[str]] = {}
    for name in SOLVERS:
        mine = [r for r in runs if r["solver"] == name]
        if mine:
            of = f" of {name}"
            device, gpu, shared = (
                _one(mine, k, of) for k in ("device", "gpu", "shared")
            )
            where.setdefault((device, gpu, shared), []).append(name)
    took = (
        f"Every run took {math_span(threads)} CPU thread{'' if threads == '1' else 's'}"
    )
    if len(where) == 1:
        ((device, _, _),) = where
        return [f"{took} and ran on the device `{device}`; CPU: {cpu}."]
    base = max(where, key=lambda key: (key[0] == "cpu", len(where[key])))
    others = {key: names for key, names in where.items() if key != base}
    exceptions = _listing(
        f"those of {_listing(f'`{n}`' for n in names)}, which ran on {_device(*key)}"
        for key, names in others.items()
    )
    lines = [f"{took} and ran on {_device(*base)}, except {exceptions}; CPU: {cpu}."]
    if on_gpu := [name for key, names in where.items() if key[1] for name in names]:
        lines.append(
            f"The times of {_listing(f'`{n}`' for n in on_gpu)} are times on a GPU, "
            "not comparable with those of the presets on the CPU."
        )
    return lines


def _times(runs: Sequence[Mapping[str, str]]) -> list[str]:
    """The note on where the times come from, when ``runs`` span several commits.

    Each preset's rows were added at the commit of its own run, so the times
    were measured at different dates; none, while one run wrote every row.
    """
    commits = {row["commit"] for row in runs}
    if len(commits) < 2:
        return []
    return [
        f"The runs come from {math_span(str(len(commits)))} commits: a time is that "
        "of the row's own run, at the commit `comparison.csv` records for it, so "
        "times compare only roughly across presets."
    ]


def notes(groups: Mapping[tuple[str, str], Sequence[Mapping[str, str]]]) -> list[str]:
    """The notes under the tables, each derived from the rows it describes."""
    runs = [r for rows in groups.values() for r in rows if r["status"] != "unsupported"]
    devices = _devices(runs)
    classical = [r for r in runs if not r["seed"]]
    seeds = sorted({int(r["seed"]) for r in runs if r["seed"]})
    steps: dict[str, list[str]] = {}
    for problem in SHARED_TEST_SET:
        if any(r["problem"] == problem for r in classical):
            box = CATALOGUE[problem].domain.bbox
            steps.setdefault(f"{box.hi[0] - box.lo[0]:g}/n", []).append(problem)
    reasons: dict[str, list[str]] = {}
    for (problem, _), rows in sorted(groups.items(), key=lambda g: order(g[1][0])):
        if rows[0]["status"] == "unsupported":
            problems = reasons.setdefault(rows[0]["reason"], [])
            if problem not in problems:
                problems.append(problem)
    threshold_percent = f"{100 * RELATIVE_THRESHOLD:g}" + "\\%"
    return [
        "A classical cell is one run on the grid $n$ in parentheses, the largest "
        "$N$ of the papers, with "
        + ", ".join(
            f"{math_span(f'h = {h}')} on {_listing(p)}" for h, p in steps.items()
        )
        + " (ADR 0001), and its error at its own nodes; "
        "`\\*` marks a run whose iteration stopped before its tolerance.",
        f"A neural cell is over seeds {math_span(str(seeds[0]))} to "
        f"{math_span(str(seeds[-1]))}: the median, the $5$% to $95$% band and the "
        "number of seeds whose max error on the shared evaluation grid is below "
        f"{math_span(threshold_percent)} of the exact solution's "
        "oscillation $\\max u - \\min u$ there; a failed seed counts as an infinite "
        "error (ADR 0007).",
        "The non-convex fraction and the time of a neural cell are medians over the "
        "seeds that did not fail.",
        *devices,
        *_times(runs),
        "A cell with a reason marks a preset that does not support the problem: "
        + "; ".join(f"{_quoted(r)} on {_listing(p)}" for r, p in reasons.items())
        + ".",
    ]


def replace_block(text: str, block: str) -> str:
    """``text`` with the lines between the markers replaced by ``block``."""
    start, end = text.find(START), text.find(END)
    if start < 0 or end < start:
        raise ValueError("README.md lacks the comparison table markers")
    return text[: start + len(START)] + "\n" + block + "\n" + text[end:]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if README.md is not current"
    )
    args = parser.parse_args(argv)
    text = README.read_text()
    new = replace_block(text, render(read()))
    if args.check:
        if new != text:
            print("README.md is not current: run python benchmarks/comparison.py")
            return 1
        return 0
    README.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
