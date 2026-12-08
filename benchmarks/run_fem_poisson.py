"""Regenerate fem_poisson.csv: the Poisson solve on the finite-element meshes (issue #35).

No paper is reproduced here: the receipt checks the finite-element
infrastructure (meshes, Lagrange elements, the finite-element Result and
its path through `evaluate`) on its linear model problem, the Poisson
equation, which is also the start of the Monge-Ampere iterations
(fem_poisson.md).

One row per problem, degree and mesh: ``laplace u = laplace u_exact`` with
``u = g`` on the boundary, solved by `maesolvers.fem.poisson` with P1 or P2
elements on ``domain_mesh(problem.domain, n)``, then measured by `evaluate`
through the Result `maesolvers.fem.solution` makes. The problems: T1
(``exp(|x|^2/2)`` on the unit square), T9 (the same on the unit cube),
"expdisk" (the same on the unit disk, with ``g = u``; not a catalogue
problem) and T8 (the unit disk with ``g = 0`` and ``u = (|x|^2 - 1)/2``,
whose Poisson start ``laplace u = 2 sqrt(f) = 2`` this solve is).

Each case names the linear solve, the ``solver`` of `poisson` (issue #113):
SciPy's sparse direct solve for every mesh, and conjugate gradients for P2
on T9 up to n = 32, where the direct solve had not finished. A row solved
iteratively also solves its system directly when a direct case has the same
mesh, and records the largest difference of the two solutions
(``direct_diff``) and the direct solve's time (``direct_s``). Every row
records the 1-minute load average at its start and end.

Each case names its mesh too: "straight" for ``domain_mesh(domain, n)``, and
"curved" for ``domain_mesh(domain, n, curved=True)``, isoparametric P2 on the
disk whose boundary edges follow the circle (issue #112), for expdisk and T8.

Each row is one MLflow run in maesolvers-fem-poisson-<problem>, named
degree=<k>-n=<n>, with -<solver> after it for an iterative solve and -curved
on the curved mesh, unless --no-mlflow is given. The CSV is written after
the last run, so no run sees a dirty checkout. Run it on a100server from the
repository root::

    just remote env OMP_NUM_THREADS=8 python benchmarks/run_fem_poisson.py

``--select T9:cg-jacobi`` runs only the cases of that problem and solve,
``--mesh curved`` only the cases of that mesh (both given, the cases that
match both), and with ``--merge benchmarks/fem_poisson.csv`` the rows of the
CSV given that were not run are kept, in their order, and the rows run take
the place of those with the same problem, degree, ``n``, solver and mesh, or
follow the last row of their problem.
"""

from __future__ import annotations

import argparse
import csv
import numbers
import os
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import T1, T8, T9, Dirichlet, Disk, Problem, Result, tracking
from maesolvers.fem import domain_mesh, lagrange_basis, poisson, solution
from maesolvers.fem.linear import PoissonSolver
from maesolvers.metrics import evaluate

HERE = Path(__file__).parent

EXPDISK = Problem(
    "expdisk",
    Disk((0.0, 0.0), 1.0),
    T1.f,
    T1.boundary,
    exact=T1.exact,
    note="T1's solution exp(|x|^2/2) on the unit disk; not a catalogue problem.",
)


def _exp_laplacian(x: np.ndarray) -> np.ndarray:
    """Laplacian of ``exp(|x|^2/2)`` in any dimension: ``(d + |x|^2) exp(|x|^2/2)``."""
    r2 = np.sum(x**2, axis=-1)
    return (x.shape[-1] + r2) * np.exp(r2 / 2)


def _two(x: np.ndarray) -> np.ndarray:
    """Laplacian of T8's ``(|x|^2 - 1)/2``: 2."""
    return np.full(x.shape[:-1], 2.0)


PLANE = (8, 16, 32, 64, 128, 256)
MESHES = ("straight", "curved")
"""The meshes of a case: straight-edged, or a disk's boundary cells curved."""

Case = tuple[
    Problem,
    Callable[[np.ndarray], np.ndarray],
    dict[int, tuple[int, ...]],
    PoissonSolver,
    str,
]
CASES: tuple[Case, ...] = (
    (T1, _exp_laplacian, {1: PLANE, 2: PLANE}, "direct", "straight"),
    (EXPDISK, _exp_laplacian, {1: PLANE, 2: PLANE}, "direct", "straight"),
    (T8, _two, {1: PLANE, 2: PLANE}, "direct", "straight"),
    # P2 at n = 32 (250k unknowns) had not finished when the first run was
    # stopped: SciPy's direct solve is the limit in 3D (fem_poisson.md, Finding 4).
    (T9, _exp_laplacian, {1: (4, 8, 16, 32), 2: (4, 8, 16)}, "direct", "straight"),
    (T9, _exp_laplacian, {2: (8, 16, 32)}, "cg-jacobi", "straight"),
    (T9, _exp_laplacian, {2: (8, 16, 32)}, "cg-ilu", "straight"),
    (EXPDISK, _exp_laplacian, {2: PLANE}, "direct", "curved"),
    (T8, _two, {2: PLANE}, "direct", "curved"),
)
"""Each problem with the Laplacian of its exact solution, its meshes in ``n`` by
degree, the ``solver`` of `poisson` on them, and the kind of mesh."""

RTOL = 1e-10
"""The ``rtol`` of the iterative solves, `poisson`'s default."""

KEY = ("problem", "degree", "n", "solver", "mesh")
"""The columns that name a row: ``--merge`` replaces the row with the same values."""


def timed(call: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """The value of ``call(*args, **kwargs)`` and its wall time, in seconds."""
    start = time.perf_counter()
    value = call(*args, **kwargs)
    return value, time.perf_counter() - start


def _load() -> float:
    """The 1-minute load average of the machine."""
    return os.getloadavg()[0]


def _has_direct(problem: Problem, degree: int, n: int, kind: str) -> bool:
    """Whether a direct case solves the same problem on the same mesh."""
    return any(
        case[0] is problem
        and case[3] == "direct"
        and case[4] == kind
        and n in case[2].get(degree, ())
        for case in CASES
    )


def selected(select: Sequence[str], meshes: Sequence[str] = ()) -> tuple[Case, ...]:
    """The cases named by ``PROBLEM:SOLVER`` in ``select`` and on ``meshes``.

    An empty ``select`` or ``meshes`` does not filter.
    """
    known = {f"{case[0].name}:{case[3]}" for case in CASES}
    unknown = sorted(set(select) - known)
    if unknown:
        raise ValueError(f"no case {unknown}; the cases are {sorted(known)}")
    unknown = sorted(set(meshes) - set(MESHES))
    if unknown:
        raise ValueError(f"no mesh {unknown}; the meshes are {list(MESHES)}")
    return tuple(
        case
        for case in CASES
        if (not select or f"{case[0].name}:{case[3]}" in select)
        and (not meshes or case[4] in meshes)
    )


def rows(
    log: bool, cases: tuple[Case, ...] = CASES
) -> Iterator[dict[str, int | float | str]]:
    """One row of fem_poisson.csv per problem, degree, mesh and solve."""
    for problem, laplacian, sizes, solver, kind in cases:
        assert problem.exact is not None
        assert isinstance(problem.boundary, Dirichlet)
        boundary = problem.boundary.g
        for degree, meshes in sizes.items():
            for n in meshes:
                load_start = _load()
                mesh, build = timed(
                    domain_mesh, problem.domain, n, curved=kind == "curved"
                )
                basis = lagrange_basis(mesh, degree)
                report: dict[str, Any] = {}
                dofs, solve = timed(
                    poisson,
                    basis,
                    laplacian,
                    boundary,
                    solver=solver,
                    rtol=RTOL,
                    report=report,
                )
                assert report["solver"] == solver
                direct_diff = direct_s = float("nan")
                if solver != "direct" and _has_direct(problem, degree, n, kind):
                    reference, direct_s = timed(
                        poisson, basis, laplacian, boundary, solver="direct"
                    )
                    direct_diff = float(np.max(np.abs(dofs - reference)))
                s, wrap = timed(solution, basis, dofs)
                result = Result(
                    problem,
                    s.u,
                    hessian=s.hessian,
                    nodes=s.nodes,
                    values=s.values,
                    node_hessian=s.node_hessian,
                    interior=s.interior,
                    info={"unknowns": s.unknowns},
                )
                m, measure = timed(evaluate, result)
                row: dict[str, int | float | str] = {
                    "problem": problem.name,
                    "dim": problem.dim,
                    "degree": degree,
                    "n": n,
                    "vertices": len(s.nodes) if s.nodes is not None else 0,
                    "cells": mesh.t.shape[1],
                    "dofs": int(basis.N),
                    "unknowns": s.unknowns or 0,
                    "max": m["max"],
                    "rms": m["rms"],
                    "max_grid": m["max_grid"],
                    "rms_grid": m["rms_grid"],
                    "eigmin": m.get("eigmin", float("nan")),
                    "nonconvex_fraction": m.get("nonconvex_fraction", float("nan")),
                    "mesh_s": build,
                    "solve_s": solve,
                    "solution_s": wrap,
                    "evaluate_s": measure,
                    "solver": solver,
                    "iterations": int(report.get("iterations", 0)),
                    "residual": float(report.get("residual", float("nan"))),
                    "direct_diff": direct_diff,
                    "direct_s": direct_s,
                    "load_start": load_start,
                    "load_end": _load(),
                    "mesh": kind,
                }
                print(
                    ", ".join(
                        f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                        for k, v in row.items()
                    ),
                    flush=True,
                )
                if log:
                    _log(problem, n, degree, row)
                yield row


def metrics(
    row: dict[str, int | float | str], params: dict[str, Any]
) -> dict[str, float]:
    """The columns of a row that are numbers, as MLflow metrics.

    Every Python or numpy real number is a metric; any other value must be
    one of ``params``, and raises otherwise, so that no column is dropped
    without a word (issue #120).

    Raises
    ------
    TypeError
        For a column that is neither a real number nor one of ``params``.
    """
    out: dict[str, float] = {}
    for key, value in row.items():
        if isinstance(value, numbers.Real):
            out[key] = float(value)
        elif key not in params:
            raise TypeError(f"column {key} = {value!r} is neither a number nor a param")
    return out


def _log(
    problem: Problem, n: int, degree: int, row: dict[str, int | float | str]
) -> None:
    """Log one row as an MLflow run."""
    import mlflow

    solver = row["solver"]
    kind = row["mesh"]
    params: dict[str, Any] = {
        "problem": problem.name,
        "dim": problem.dim,
        "n": n,
        "degree": degree,
        "solver": solver,
        "mesh": kind,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }
    if solver != "direct":
        params["rtol"] = RTOL
    name = (
        f"degree={degree}-n={n}"
        + ("" if solver == "direct" else f"-{solver}")
        + ("" if kind == "straight" else f"-{kind}")
    )
    experiment = f"maesolvers-fem-poisson-{problem.name}"
    with tracking.run(experiment, params, run_name=name):
        mlflow.log_metrics(metrics(row, params))


def merge(
    kept: list[dict[str, str]], new: list[dict[str, int | float | str]]
) -> list[dict[str, Any]]:
    """The rows of ``kept``, each replaced by the row of ``new`` with its key.

    A row of ``new`` whose key no row of ``kept`` has follows the last row
    of the table with the same problem, or ends the table.

    Raises
    ------
    ValueError
        If the two have different columns.
    """
    if kept and new and list(kept[0]) != list(new[0]):
        raise ValueError(
            f"the CSV's columns {list(kept[0])} are not the run's {list(new[0])}"
        )

    def key(row: dict[str, Any]) -> tuple[str, ...]:
        return tuple(str(row[k]) for k in KEY)

    fresh = {key(row): row for row in new}
    out: list[dict[str, Any]] = [fresh.pop(key(row), row) for row in kept]
    for row in new:
        if key(row) not in fresh:
            continue
        last = max(
            (i for i, r in enumerate(out) if r["problem"] == row["problem"]),
            default=len(out) - 1,
        )
        out.insert(last + 1, row)
    return out


def main() -> None:
    """Parse the command line and write fem_poisson.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument(
        "--out", type=Path, default=HERE / "fem_poisson.csv", help="the CSV to write"
    )
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="PROBLEM:SOLVER",
        help="run only these cases (repeatable); every case by default",
    )
    parser.add_argument(
        "--mesh",
        action="append",
        default=[],
        choices=MESHES,
        help="run only the cases on this mesh (repeatable); every case by default",
    )
    parser.add_argument(
        "--merge", type=Path, help="keep the rows of this CSV that were not run"
    )
    args = parser.parse_args()
    cases = selected(args.select, args.mesh)
    table: list[dict[str, Any]] = list(rows(not args.no_mlflow, cases))
    if args.merge is not None:  # read only after every run, as the CSV is written
        with args.merge.open(newline="") as fh:
            table = merge(list(csv.DictReader(fh)), table)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
