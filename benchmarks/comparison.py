"""Write the README comparison table from comparison.csv, or check that it is current.

comparison.csv holds one row per run of a preset of ``SOLVERS`` on a problem of
the shared test set (``run_comparison.py`` writes it on a100server through
:func:`maesolvers.compare`): one row for a classical preset, one per seed for a
neural one, and one row with status ``unsupported`` for a pair the preset does
not support. The library defines the rows, the seeds, the statuses, the
reasons and the success threshold, and writes the tables
(:class:`maesolvers.Comparison`); this module defines what is the receipt's
own: its columns, which add the machine and the commit of each run to the
library's, the grid, the options each preset takes (:class:`Preset`, the
factory :func:`~maesolvers.compare` builds each run with), the device it
trains on, how rerun rows merge into it, and the notes on the machine and the
commits. It writes the tables, the max error, the non-convex fraction and the
time, with the problems as rows and the presets as columns in the order of
``SOLVERS``, and their notes into README.md between the two marker lines. It
also holds :func:`with_parts`, which the diagnostic runs of the neural
receipts use to swap one part of a preset. It needs numpy and maesolvers
only, so its tests (tests/test_comparison.py) run without extras. From the
repository root::

    python benchmarks/comparison.py          # rewrite the README block
    python benchmarks/comparison.py --check  # exit 1 if README is not current
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maesolvers import CATALOGUE, SOLVERS, Comparison, Problem, Solver
from maesolvers import comparison as library
from maesolvers.catalogue import SHARED_TEST_SET

# The library's SEEDS, STATUSES, threshold and unsupported_reason are here too,
# for the scripts and the references of comparison.md.
from maesolvers.comparison import RELATIVE_THRESHOLD
from maesolvers.comparison import SEEDS as SEEDS
from maesolvers.comparison import STATUSES as STATUSES
from maesolvers.comparison import _listing as listing
from maesolvers.comparison import _math_span as math_span
from maesolvers.comparison import threshold as threshold
from maesolvers.comparison import unsupported_reason as unsupported_reason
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
million): at the table's largest, 20 cells, one Newton step took 371.7 s on one
thread of a100server at a load of 44.5 to 47.5, besides 37.5 s once per run to
assemble the moment matrix, and from 8 cells on the second stage of the schedule
does not converge, so a run takes 85 steps, about 9 hours at that time per step
(benchmarks/c0ip.md, Finding 6)."""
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
START = "<!-- comparison table: written by benchmarks/comparison.py, do not edit -->"
END = "<!-- comparison table end -->"

FIELDS = (
    *library.FIELDS[:-1],  # up to device
    "gpu",
    "shared",
    "threads",
    "cpu",
    "commit",
    library.FIELDS[-1],  # hparams
)
"""The columns of comparison.csv: those of :data:`maesolvers.comparison.FIELDS`,
with the receipt's own before ``hparams``. ``device`` is the type of the device
that trained (``cpu``, ``cuda``); for a run on a GPU, ``gpu`` is its model and
``shared`` the number of runs that trained on that GPU at once; ``threads`` is
the CPU threads of a run, ``cpu`` the CPU's model and ``commit`` the checkout's
commit (``run_comparison.py``)."""

GRID_NOTE = "the largest $N$ of the papers"
"""How the notes under the tables say the grids were chosen."""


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


@dataclass(frozen=True)
class Preset:
    """The factory of the preset ``name`` that :func:`maesolvers.compare` takes.

    For a problem and a seed (None for a classical preset, and for the check
    of support), the preset built with :func:`preset_options` of ``options``
    and the seed on the problem's T id: on the table's grid of the pair. A
    module-level class, so that a worker process of ``compare`` unpickles it.
    """

    name: str
    options: Mapping[str, Any]

    def __call__(self, problem: Problem, seed: int | None) -> Solver:
        options = preset_options(
            self.name, {**self.options, "seed": seed}, problem.name
        )
        return SOLVERS[self.name](**options)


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


def read(path: Path = CSV) -> list[dict[str, Any]]:
    """The rows of comparison.csv, each value in its type (:class:`maesolvers.Comparison`).

    The receipt's own columns, ``gpu`` to ``commit``, stay text.
    """
    return list(Comparison.read_csv(path).rows)


def write(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write ``rows`` to ``path`` with the columns of comparison.csv."""
    Comparison(rows).to_csv(path, columns=FIELDS)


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


def table(rows: Iterable[Mapping[str, Any]]) -> Comparison:
    """The comparison of ``rows`` on the shared test set, the presets in table order."""
    problems = [CATALOGUE[name] for name in SHARED_TEST_SET]
    return Comparison(rows, problems, tuple(SOLVERS), RELATIVE_THRESHOLD)


def _one(rows: Iterable[Mapping[str, Any]], key: str, of: str = "") -> str:
    """The value of ``key`` shared by ``rows``; ValueError if they differ.

    ``of`` names the rows in the message (``" of CPINN"``).
    """
    values = {str(row[key]) for row in rows}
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


def _devices(runs: Sequence[Mapping[str, Any]]) -> list[str]:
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
    exceptions = listing(
        f"those of {listing(f'`{n}`' for n in names)}, which ran on {_device(*key)}"
        for key, names in others.items()
    )
    lines = [f"{took} and ran on {_device(*base)}, except {exceptions}; CPU: {cpu}."]
    if on_gpu := [name for key, names in where.items() if key[1] for name in names]:
        lines.append(
            f"The times of {listing(f'`{n}`' for n in on_gpu)} are times on a GPU, "
            "not comparable with those of the presets on the CPU."
        )
    return lines


def _times(runs: Sequence[Mapping[str, Any]]) -> list[str]:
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


def _machine(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """The receipt's notes on the machine and the commits of the runs in ``rows``."""
    runs = [r for r in rows if r["status"] != "unsupported"]
    return [*_devices(runs), *_times(runs)]


def notes(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """The notes under the tables: the library's, with the receipt's on the machine."""
    comparison = table(rows)
    return comparison.notes(_machine(comparison.rows), GRID_NOTE)


def render(rows: Iterable[Mapping[str, Any]]) -> str:
    """The README block between the markers: the three tables and their notes.

    ValueError if a preset lacks a row on a problem of the shared test set.
    """
    comparison = table(rows)
    runs = [r for r in comparison.rows if r["status"] != "unsupported"]
    # without runs the library's error names the missing pairs
    return comparison.markdown(_machine(runs) if runs else (), GRID_NOTE)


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
