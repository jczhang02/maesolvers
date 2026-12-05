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

Each row is one MLflow run in maesolvers-fem-poisson-<problem>, named
degree=<k>-n=<n>, unless --no-mlflow is given. The CSV is written after the
last run, so no run sees a dirty checkout. Run it on a100server from the
repository root::

    just remote env OMP_NUM_THREADS=8 python benchmarks/run_fem_poisson.py
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import T1, T8, T9, Dirichlet, Disk, Problem, Result, tracking
from maesolvers.fem import domain_mesh, lagrange_basis, poisson, solution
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
CASES: tuple[
    tuple[Problem, Callable[[np.ndarray], np.ndarray], dict[int, tuple[int, ...]]], ...
] = (
    (T1, _exp_laplacian, {1: PLANE, 2: PLANE}),
    (EXPDISK, _exp_laplacian, {1: PLANE, 2: PLANE}),
    (T8, _two, {1: PLANE, 2: PLANE}),
    # P2 at n = 32 (250k unknowns) had not finished when the first run was
    # stopped: SciPy's direct solve is the limit in 3D (fem_poisson.md, Finding 4).
    (T9, _exp_laplacian, {1: (4, 8, 16, 32), 2: (4, 8, 16)}),
)
"""Each problem with the Laplacian of its exact solution and its meshes, in ``n``, by degree."""


def timed(call: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    """The value of ``call(*args)`` and its wall time, in seconds."""
    start = time.perf_counter()
    value = call(*args)
    return value, time.perf_counter() - start


def rows(log: bool) -> Iterator[dict[str, int | float | str]]:
    """One row of fem_poisson.csv per problem, degree and mesh."""
    for problem, laplacian, sizes in CASES:
        assert problem.exact is not None
        assert isinstance(problem.boundary, Dirichlet)
        boundary = problem.boundary.g
        for degree, meshes in sizes.items():
            for n in meshes:
                mesh, build = timed(domain_mesh, problem.domain, n)
                basis = lagrange_basis(mesh, degree)
                dofs, solve = timed(poisson, basis, laplacian, boundary)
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
                    "vertices": mesh.p.shape[1],
                    "cells": mesh.t.shape[1],
                    "dofs": basis.N,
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


def _log(
    problem: Problem, n: int, degree: int, row: dict[str, int | float | str]
) -> None:
    """Log one row as an MLflow run."""
    import mlflow

    params = {"problem": problem.name, "dim": problem.dim, "n": n, "degree": degree}
    experiment = f"maesolvers-fem-poisson-{problem.name}"
    with tracking.run(experiment, params, run_name=f"degree={degree}-n={n}"):
        mlflow.log_metrics(
            {k: float(v) for k, v in row.items() if isinstance(v, (int, float))}
        )


def main() -> None:
    """Parse the command line and write fem_poisson.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument(
        "--out", type=Path, default=HERE / "fem_poisson.csv", help="the CSV to write"
    )
    args = parser.parse_args()
    table = list(rows(not args.no_mlflow))  # written only after every run
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
