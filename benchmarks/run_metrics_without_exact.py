r"""Diagnostic for ADR 0010: the equation residual and the grid-refinement check.

Not a reproduction: no paper prints these numbers. For problems whose exact
solution is known, it compares what :func:`~maesolvers.metrics.equation_residual`
and :func:`~maesolvers.metrics.grid_refinement` report with the true error,
and runs T7, which has no exact solution, for the guide. One chain per
problem and solver: the solver at each size of ``SIZES`` (``TRANSPORT_SIZES``
for the transport problems), with the parameters of ``SETTINGS``, each solve
one MLflow run named ``diagnostic-metrics-n=<n>`` in
``maesolvers-<solver>-<problem>`` with :func:`~maesolvers.metrics.evaluate`,
the residual, and the refinement check of the pair ending at that size and of
the triple ending there.

The rows go to a CSV outside the repository (``--out``), since the receipt
of a diagnostic is its MLflow runs and its log, and print as each chain
ends. Run it on a100server from the repository root, one BLAS thread per
process::

    just remote-bg metrics-diagnostic env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python benchmarks/run_metrics_without_exact.py \
        --out /jczhang02/maesolvers-data/logs/metrics-diagnostic.csv

``--chains T7:FDPoisson`` runs only the chains named.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections.abc import Callable
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from maesolvers import (
    RHS,
    T1,
    T2,
    T7,
    T8,
    T12,
    T20,
    Box,
    Dirichlet,
    Disk,
    FDMonotone,
    FDNewton,
    FDPoisson,
    FDTransport,
    Problem,
    Result,
    Solver,
    Transport,
    tracking,
)
from maesolvers.metrics import equation_residual, evaluate, grid_refinement

SIZES = (16, 32, 64, 128, 256)
"""Cells per side of the grid over the bounding box."""

TRANSPORT_SIZES = (16, 32, 64, 128)
"""The same for the transport problems, whose Newton solves cost more."""

SQUARE = Box((0.0, 0.0), (1.0, 1.0))


def _sphere(radius: float) -> Callable[[np.ndarray], np.ndarray]:
    def u(x: np.ndarray) -> np.ndarray:
        return -np.sqrt(radius**2 - np.sum(np.asarray(x, dtype=float) ** 2, axis=-1))

    return u


def _rhs2() -> Problem:
    """Test problem 2 of #97 at ``R = 2``: ``F = (1 + |p|^2)^2 / 4``, in ``grad u``."""
    exact = _sphere(2.0)
    return Problem(
        "rhs2",
        SQUARE,
        RHS(
            lambda x, u, p: (1.0 + np.sum(p**2, axis=-1)) ** 2 / 4.0,
            depends={"gradient"},
        ),
        Dirichlet(exact),
        exact=exact,
        note="#97 problem 2, R = 2 (benchmarks/run_equation_forms_rhs.py)",
    )


def _rhs3() -> Problem:
    """Test problem 3 of #97: ``F = (-u)^(-4)`` on the disk of radius 0.5, in ``u``."""
    exact = _sphere(1.0)
    return Problem(
        "rhs3",
        Disk((0.0, 0.0), 0.5),
        RHS(lambda x, u, p: (-u) ** -4.0, depends={"u"}),
        Dirichlet(exact),
        exact=exact,
        note="#97 problem 3 (benchmarks/run_equation_forms_rhs.py)",
    )


def _density_exact(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    wave = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1])
    return 0.5 * np.sum(x**2, axis=-1) - wave / (5.0 * np.pi**2)


def _density_gradient_map(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    s1, c1 = np.sin(np.pi * x[..., 0]), np.cos(np.pi * x[..., 0])
    s2, c2 = np.sin(np.pi * x[..., 1]), np.cos(np.pi * x[..., 1])
    return np.stack(
        [x[..., 0] + s1 * c2 / (5.0 * np.pi), x[..., 1] + c1 * s2 / (5.0 * np.pi)],
        axis=-1,
    )


def _target_density(y: np.ndarray) -> np.ndarray:
    return np.exp(0.5 * np.sum(np.asarray(y, dtype=float) ** 2, axis=-1))


def _density_source(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    c = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1]) / 5.0
    s = np.sin(np.pi * x[..., 0]) * np.sin(np.pi * x[..., 1]) / 5.0
    return ((1.0 + c) ** 2 - s**2) * _target_density(_density_gradient_map(x))


def _density1() -> Problem:
    """Test problem 1 of #97: the unit square onto itself, ``g = exp(|y|^2 / 2)``."""
    return Problem(
        "density1",
        SQUARE,
        _density_source,
        Transport(SQUARE, density=_target_density),
        exact=_density_exact,
        note="#97 problem 1 (tests/density.py)",
    )


PROBLEMS: dict[str, Callable[[], Problem]] = {
    "T1": lambda: T1,
    "T2": lambda: T2,
    "T7": lambda: T7,
    "T8": lambda: T8,
    "T12": lambda: T12,
    "T20": lambda: T20,
    "rhs2": _rhs2,
    "rhs3": _rhs3,
    "density1": _density1,
}

SOLVERS: dict[str, Callable[..., Solver]] = {
    "FDNewton": FDNewton,
    "FDPoisson": FDPoisson,
    "FDMonotone": FDMonotone,
    "FDTransport": FDTransport,
}

SETTINGS: dict[tuple[str, str], dict[str, object]] = {
    ("T7", "FDPoisson"): {"max_iter": 100_000},
}
"""Parameters beyond ``n`` for some chains. The Poisson iteration on T7 takes
about 3.5 times the iterations at each doubling of ``n`` (3627 at ``n = 64``),
past the default ``max_iter`` of 10000 from ``n = 128``."""

CHAINS: tuple[tuple[str, str], ...] = (
    ("T1", "FDNewton"),
    ("T1", "FDPoisson"),
    ("T1", "FDMonotone"),
    ("T2", "FDNewton"),
    ("T2", "FDPoisson"),
    ("T2", "FDMonotone"),
    ("T8", "FDNewton"),
    ("T8", "FDPoisson"),
    ("T20", "FDNewton"),
    ("T20", "FDPoisson"),
    ("T20", "FDMonotone"),
    ("T7", "FDNewton"),
    ("T7", "FDPoisson"),
    ("T7", "FDMonotone"),
    ("rhs2", "FDNewton"),
    ("rhs3", "FDNewton"),
    ("T12", "FDTransport"),
    ("density1", "FDTransport"),
)
"""(problem, solver) pairs, each solved at every size in one worker."""

FIELDS = (
    "problem",
    "solver",
    "n",
    "converged",
    "iterations",
    "max",
    "rms",
    "max_grid",
    "rms_grid",
    "nonconvex_fraction",
    "eigmin",
    "equation_residual_max",
    "equation_residual_rms",
    "refinement_max",
    "refinement_rms",
    "refinement_order_max",
    "refinement_order_rms",
    "u_origin",
    "time",
)


def _finite(metrics: dict[str, object]) -> dict[str, float]:
    """The finite numeric entries, which MLflow takes as metrics."""
    out = {}
    for key, value in metrics.items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if number and math.isfinite(float(value)):
            out[key] = float(value)
    return out


def chain(job: tuple[tuple[str, str], bool]) -> list[dict[str, object]]:
    """Solve one problem with one solver at every size; one row per size.

    ``job`` is the pair (problem, solver) and whether to log to MLflow.
    """
    (problem_name, solver_name), log = job
    problem = PROBLEMS[problem_name]()
    sizes = TRANSPORT_SIZES if isinstance(problem.boundary, Transport) else SIZES
    results: list[Result] = []
    rows = []
    for n in sizes:
        solver = SOLVERS[solver_name](
            n=n, **SETTINGS.get((problem_name, solver_name), {})
        )
        experiment = f"maesolvers-{solver_name.lower()}-{problem_name}"
        if log:
            import mlflow

            with tracking.run(experiment, run_name=f"diagnostic-metrics-n={n}"):
                result = solver.solve(problem, callbacks=[tracking.MLflowLogger()])
                row = _row(problem_name, solver_name, n, result, results)
                mlflow.log_params({"n": n, "diagnostic": "ADR 0010, #102"})
                checks = {
                    key: value
                    for key, value in row.items()
                    if key.startswith(("equation", "refinement"))
                }
                mlflow.log_metrics(_finite(checks))
        else:
            result = solver.solve(problem)
            row = _row(problem_name, solver_name, n, result, results)
        results.append(result)
        rows.append(row)
    return rows


def _row(
    problem_name: str, solver_name: str, n: int, result: Result, earlier: list[Result]
) -> dict[str, object]:
    """Every field of ``FIELDS`` for one solve, given the solves at the smaller sizes."""
    row: dict[str, object] = {"problem": problem_name, "solver": solver_name, "n": n}
    row["converged"] = bool(result.info.get("converged"))
    row["iterations"] = result.info.get("iterations")
    row["time"] = result.info.get("time")
    row.update(evaluate(result))
    row.update(equation_residual(result))
    if earlier:
        row.update(grid_refinement([*earlier[-2:], result]))
    return {key: row.get(key, "") for key in FIELDS}


def _format(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def main() -> None:
    """Run every chain in a process pool, print the rows, write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=8, help="worker processes")
    parser.add_argument("--out", type=Path, required=True, help="the CSV")
    parser.add_argument(
        "--chains",
        nargs="+",
        metavar="PROBLEM:SOLVER",
        help="run only these chains, as T7:FDPoisson (default: every chain)",
    )
    args = parser.parse_args()
    pairs: tuple[tuple[str, str], ...] = CHAINS
    if args.chains:
        pairs = tuple((p, s) for p, _, s in (c.partition(":") for c in args.chains))
        unknown = [f"{p}:{s}" for p, s in pairs if (p, s) not in CHAINS]
        if unknown:
            parser.error(f"no such chain: {', '.join(unknown)}")
    print(f"load at start: {os.getloadavg()[0]:.1f}", flush=True)
    table: list[dict[str, object]] = []
    with get_context("spawn").Pool(args.processes) as pool:
        jobs = [(pair, not args.no_mlflow) for pair in pairs]
        for rows in pool.imap_unordered(chain, jobs):
            table.extend(rows)
            for row in rows:
                print(" ".join(f"{k}={_format(v)}" for k, v in row.items()), flush=True)
    print(f"load at end: {os.getloadavg()[0]:.1f}", flush=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
