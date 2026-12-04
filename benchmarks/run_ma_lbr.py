"""Regenerate ma_lbr.csv: FDMALBR on the four tests of Benamou-Collino-Mirebeau 2016.

Runs FDMALBR with its defaults (the paper's stencils: 8 points inside, 48 on
the layer of 4 nodes along the boundary) on the quadratic T23, the smoothed
cone T24, the flat test, which the catalogue lacks and this script builds,
and the singular T2, over grids of n cells per side (h = 1/n, ADR 0001) from
6 to 200, the range of the paper's Figures 7 and 8. Each row holds the max
error at the nodes, the L2 error h sqrt(sum of squared node errors), the
Newton steps, and the time of one evaluation of the operator at the
solution, next to the values read off the paper's figures at that n
(sources.md, Section 10).

With --checks it writes ma_lbr_checks.csv instead, the work of the stencil
refinement along each Newton solve at n = 30, 60 and 100: the number of
operator evaluations, and for the costliest one and for one at the solution
the seconds, the depth of the tree the refinement descends and the number of
child superbases it generates (ma_lbr.md, Finding 3).

Every solve is one MLflow run in maesolvers-ma_lbr-<problem> unless
--no-mlflow is given. The solves run in --processes worker processes
(default 12), so set one thread each. Run it on a100server from the
repository root::

    just remote-bg ma-lbr env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_ma_lbr.py
    just remote-bg ma-lbr-checks env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_ma_lbr.py --checks
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import (
    FDMALBR,
    T2,
    T23,
    T24,
    Box,
    Dirichlet,
    Problem,
    tracking,
)
from maesolvers.classical import malbr
from maesolvers.metrics import evaluate

HERE = Path(__file__).parent
NS = (6, 8, 10, 15, 20, 30, 50, 70, 100, 150, 200)

R0, EPSILON, X0 = 0.2, 1e-6, np.array([0.5, 0.5])


def _flat_exact(x: np.ndarray) -> np.ndarray:
    r = np.linalg.norm(np.asarray(x, dtype=float) - X0, axis=-1)
    return np.maximum(r - R0, 0.0) ** 2 + 0.5 * EPSILON * r**2


def _flat_f(x: np.ndarray) -> np.ndarray:
    # U = phi(r), phi = ((r - r0)^+)^2 + eps r^2 / 2: det D^2 U = phi'' phi' / r
    # with phi' = 2 (r - r0)^+ + eps r and phi'' = 2 [r > r0] + eps.
    r = np.linalg.norm(np.asarray(x, dtype=float) - X0, axis=-1)
    outside = r > R0
    slope = 2.0 * np.maximum(r - R0, 0.0) / np.maximum(r, R0) + EPSILON
    return (2.0 * outside + EPSILON) * slope


FLAT = Problem(
    "BCM16-flat",
    Box((0.0, 0.0), (1.0, 1.0)),
    _flat_f,
    Dirichlet(_flat_exact),
    exact=_flat_exact,
    note="The flat test of Benamou-Collino-Mirebeau 2016, Section 4: "
    "U = ((|x - x0| - r0)^+)^2 + (eps/2) |x - x0|^2, r0 = 0.2, eps = 1e-6, "
    "x0 = (1/2, 1/2); twice T20's solution plus the perturbation. No T id.",
)

PROBLEMS = {"T23": T23, "T24": T24, "BCM16-flat": FLAT, "T2": T2}

# Values read off the black solid curve (MA-LBR) of the paper's Figures 7 and
# 8 at n = NS, by pixel from the figures embedded in the PDF (sources.md,
# Section 10); None where the curve leaves the plot. Read to about 5 percent.
FIGURE: dict[tuple[str, str], tuple[float | None, ...]] = {
    ("T24", "max"): (
        0.056,
        0.021,
        8.68e-3,
        2.31e-3,
        1.50e-3,
        7.39e-4,
        2.80e-4,
        1.45e-4,
        7.17e-5,
        3.23e-5,
        1.87e-5,
    ),
    ("BCM16-flat", "max"): (
        3.05e-3,
        2.19e-3,
        1.50e-3,
        8.91e-4,
        5.37e-4,
        3.27e-4,
        1.31e-4,
        7.75e-5,
        4.24e-5,
        2.10e-5,
        1.26e-5,
    ),
    ("T2", "max"): (
        2.58e-3,
        1.72e-3,
        1.25e-3,
        6.9e-4,
        4.53e-4,
        2.47e-4,
        1.15e-4,
        7.03e-5,
        3.30e-5,
        1.57e-5,
        1.03e-5,
    ),
    ("T2", "l2"): (
        1.33e-3,
        8.2e-4,
        5.57e-4,
        2.68e-4,
        1.56e-4,
        7.13e-5,
        2.59e-5,
        1.32e-5,
        6.46e-6,
        2.86e-6,
        None,
    ),
}
# Newton steps read off Figure 8 (bottom right); the singular curve sits on
# the plot's floor of 4 below n = 50, and the text says it never exceeds 5.
STEPS: dict[str, tuple[float | None, ...]] = {
    "T24": (7, 7, 7, None, 8, 8, 9, 10, 11, 12, 13),
    "BCM16-flat": (13, None, 12, 12, 12, 14.5, 15.6, 21, 24, 32, 35),
    "T2": (4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5),
}


def figure(problem: str, metric: str, n: int) -> float | str:
    """The value read off the figure at ``n``, or "" without one."""
    values = FIGURE.get((problem, metric))
    value = None if values is None else values[NS.index(n)]
    return "" if value is None else value


def operator_time(solver: FDMALBR, problem: Problem, v: np.ndarray) -> float:
    """Seconds for one evaluation of the scheme's operator at ``v``, best of 3."""
    grid = solver.scheme.discretize(problem)
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        solver.scheme.operator(grid, v)
        best = min(best, time.perf_counter() - start)
    return best


CHECK_NS = (30, 60, 100)

# The refinement work of every operator evaluation in this process, one
# [seconds, depth, largest level, children] per evaluation; filled by the
# wrappers that checks() installs around malbr's _minimise and _Front.children.
WORK: list[list[float]] = []
_MINIMISE = malbr._minimise
_CHILDREN = malbr._Front.children


def _counting_minimise(grid: malbr.LBRGrid, v: np.ndarray) -> malbr._Superbases:
    WORK.append([0.0, 0, 0, 0])
    start = time.perf_counter()
    out = _MINIMISE(grid, v)
    WORK[-1][0] = time.perf_counter() - start
    return out


def _counting_children(self: malbr._Front, de: np.ndarray) -> malbr._Front:
    out = _CHILDREN(self, de)
    record = WORK[-1]
    record[1] += 1
    record[2] = max(record[2], len(out.node))
    record[3] += len(out.node)
    return out


def checks(task: tuple[str, int, bool]) -> dict[str, Any]:
    """One row of ma_lbr_checks.csv: the refinement work of FDMALBR(n=n)."""
    name, n, log = task
    # this worker process only; ty takes a module function for a constant
    malbr._minimise = _counting_minimise  # ty: ignore[invalid-assignment]
    malbr._Front.children = _counting_children
    problem = PROBLEMS[name]
    solver = FDMALBR(n=n)
    WORK.clear()
    if log:
        logger = tracking.MLflowLogger()
        with tracking.run(f"maesolvers-ma_lbr-{name}", run_name=f"check n={n}"):
            result = solver.solve(problem, callbacks=[logger])
    else:
        result = solver.solve(problem)
    solve = list(WORK)
    assert result.values is not None and result.interior is not None
    WORK.clear()
    grid = solver.scheme.discretize(problem)
    solver.scheme.operator(grid, result.values[result.interior])
    final = WORK[-1]
    costliest = max(solve, key=lambda record: record[0])
    print(f"check {name} n={n}: {len(solve)} evaluations", flush=True)
    return {
        "problem": name,
        "n": n,
        "iterations": result.info["iterations"],
        "converged": result.info["converged"],
        "evaluations": len(solve),
        "max_eval_s": f"{costliest[0]:.4f}",
        "max_eval_depth": costliest[1],
        "max_eval_children": costliest[3],
        "deepest": max(record[1] for record in solve),
        "largest_level": max(record[2] for record in solve),
        "final_eval_s": f"{final[0]:.4f}",
        "final_depth": final[1],
        "final_children": final[3],
        "time_s": f"{result.info['time']:.2f}",
    }


def run(task: tuple[str, int, bool]) -> dict[str, Any]:
    """One row of ma_lbr.csv: FDMALBR(n=n) on the problem."""
    name, n, log = task
    problem = PROBLEMS[name]
    solver = FDMALBR(n=n)
    if log:
        logger = tracking.MLflowLogger()
        with tracking.run(f"maesolvers-ma_lbr-{name}", run_name=f"n={n}"):
            result = solver.solve(problem, callbacks=[logger])
        assert logger.evaluation is not None  # set when the solve ends
        m = {**logger.evaluation, **result.info}
    else:
        result = solver.solve(problem)
        m = {**evaluate(result), **result.info}
    assert result.values is not None and result.nodes is not None
    assert result.interior is not None
    assert problem.exact is not None
    error = result.values - problem.exact(result.nodes)
    l2 = float(np.sqrt(np.sum(error**2)) / n)
    seconds = operator_time(solver, problem, result.values[result.interior])
    steps = STEPS.get(name, (None,) * len(NS))[NS.index(n)]
    print(
        f"{name} n={n}: max {m['max']:.4g} l2 {l2:.4g} its {m['iterations']}",
        flush=True,
    )
    return {
        "problem": name,
        "n": n,
        "h": 1.0 / n,
        "max_err_nodes": m["max"],
        "l2_err_nodes": l2,
        "figure_max": figure(name, "max", n),
        "figure_l2": figure(name, "l2", n),
        "iterations": m["iterations"],
        "figure_iterations": "" if steps is None else steps,
        "converged": m["converged"],
        "residual_max": m["residual_max"],
        "superbase_width": m["superbase_width"],
        "operator_time_s": f"{seconds:.4f}",
        "time_s": f"{m['time']:.2f}",
    }


def main() -> None:
    """Parse the command line, run the solves, write ma_lbr.csv or the checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=12, help="worker processes")
    parser.add_argument(
        "--checks", action="store_true", help="write ma_lbr_checks.csv only"
    )
    args = parser.parse_args()
    log = not args.no_mlflow
    order = {name: i for i, name in enumerate(PROBLEMS)}
    if args.checks:
        check_tasks = [(name, n, log) for name in PROBLEMS for n in CHECK_NS]
        check_tasks.sort(key=lambda task: -task[1])
        with Pool(args.processes) as pool:
            rows = pool.map(checks, check_tasks, 1)
        rows.sort(key=lambda r: (order[r["problem"]], r["n"]))
        write(HERE / "ma_lbr_checks.csv", rows)
        return
    tasks = [(name, n, log) for name in PROBLEMS for n in NS]
    tasks.sort(key=lambda task: -task[1])  # the largest grids first
    with Pool(args.processes) as pool:
        rows = pool.map(run, tasks, 1)
    # Write only after every solve, so no run sees a dirty checkout.
    rows.sort(key=lambda r: (order[r["problem"]], r["n"]))
    write(HERE / "ma_lbr.csv", rows)


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as CSV, the header from the first row."""
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
