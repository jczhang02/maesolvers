"""Regenerate ma_lbr.csv: FDMALBR on the four tests of Benamou-Collino-Mirebeau 2016.

Runs FDMALBR with its defaults (the paper's stencils: 8 points inside, 48 on
the layer of 4 nodes along the boundary; Newton from the root of FDMonotone)
on the quadratic T23, the smoothed cone T24, the flat test as printed and
with the 1/2 of Froese-Oberman's T20, which the catalogue lacks and this
script builds, and the singular T2, at the paper's n from 6 to 200 (the range
of its Figures 7 and 8), each on two grids: n cells per side (h = 1/n, ADR
0001) and n + 1 cells, the n x n interior nodes of the paper's words
(ma_lbr.md, Finding 1; T23, exact on both, on the first only). Besides, the
start "poisson" rows run Newton from its Poisson start on MALBR, the preset
of the first commit, on T24 at n = 100, 150, 200 (Finding 2). Each row holds
the max error at the nodes, the L2 error h sqrt(sum of squared node errors),
the Newton steps of the start and on MALBR, and the time of one evaluation
of the operator at the solution, next to the values read off the paper's
figures at that n (sources.md, Section 10). The rows are appended to
ma_lbr.partial.csv as the solves end, then sorted into ma_lbr.csv.

With --checks it writes ma_lbr_checks.csv instead: Newton on MALBR from its
Poisson start and FDMALBR, Newton from the root of FDMonotone, on T23, T24,
the flat test as printed and T2 at n = 30, 60 and 100. Each row holds the
number of operator evaluations along Newton (residuals, Jacobians and line
search trials); for the evaluation that generates the most child superbases,
and for one at the solution, the seconds, the depth of the tree the
refinement descends and the children it generates; the share of the nodes
where the operator is not positive at the start, at worst along Newton and
at the solution, the smallest value of the operator at the start, and the
number of evaluations with such a node (ma_lbr.md, Finding 2).

With --solvers it writes ma_lbr_solvers.csv instead (issue #116): on the
grids of ma_lbr.csv and on T20 at n = 361, four solvers of MALBR: FDMALBR
("fdmalbr"); the paper's, PositiveNewton from ConvexExtension ("paper");
and the two that change one part of FDMALBR each, Newton's halving from
ConvexExtension ("convex-newton") and PositiveNewton from the root of
FDMonotone ("monotone-positive"); and, on the grids of T24, the diagnostic
"two-sided", PositiveNewton with the literal two-sided local minimum of
footnote 2 (ma_lbr.md, Finding 6). Each row holds the errors and steps as in
ma_lbr.csv, why the solve stopped, the operator's smallest value and share
of nonpositive nodes at the start and at the solution, the evaluations of
the operator along the solve and those with a nonpositive node, the power
of the damping at each step of PositiveNewton, the start's epsilon, and the
1-minute load average when the solve began and ended.

Every solve is one MLflow run in maesolvers-ma_lbr-<problem> unless
--no-mlflow is given; a checks run also logs its row as metrics. A --solvers
run is one MLflow run in maesolvers-fdmalbr-<problem>, named
"solver=<solver> n=<n> h=<convention>" ("diagnostic-two-sided n=<n>
h=<convention>"), which logs its row as metrics row_<column>. The solves
run in --processes worker processes (default 12), so set one thread each.
Run it on a100server from the repository root::

    just remote-bg ma-lbr env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_ma_lbr.py
    just remote-bg ma-lbr-checks env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_ma_lbr.py --checks
    just remote-bg ma-lbr-solvers env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 python benchmarks/run_ma_lbr.py --solvers --processes 8
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import (
    FDMALBR,
    MALBR,
    T2,
    T20,
    T23,
    T24,
    Box,
    BoxGrid,
    ConvexExtension,
    Dirichlet,
    Newton,
    PositiveNewton,
    Problem,
    tracking,
)
from maesolvers.classical import iterations, malbr
from maesolvers.metrics import evaluate

HERE = Path(__file__).parent
NS = (6, 8, 10, 15, 20, 30, 50, 70, 100, 150, 200)

R0, EPSILON, X0 = 0.2, 1e-6, np.array([0.5, 0.5])


def flat(name: str, a: float) -> Problem:
    """The flat test with U = a ((|x - x0| - r0)^+)^2 + (eps/2) |x - x0|^2.

    The paper prints a = 1; Froese-Oberman's T20, which it cites, has
    a = 1/2. U = phi(r) is radial, so det D^2 U = phi'' phi' / r with
    phi' = 2 a (r - r0)^+ + eps r and phi'' = 2 a [r > r0] + eps.
    """

    def exact(x: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(np.asarray(x, dtype=float) - X0, axis=-1)
        return a * np.maximum(r - R0, 0.0) ** 2 + 0.5 * EPSILON * r**2

    def f(x: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(np.asarray(x, dtype=float) - X0, axis=-1)
        slope = 2.0 * a * np.maximum(r - R0, 0.0) / np.maximum(r, R0) + EPSILON
        return (2.0 * a * (r > R0) + EPSILON) * slope

    return Problem(
        name,
        Box((0.0, 0.0), (1.0, 1.0)),
        f,
        Dirichlet(exact),
        exact=exact,
        note="The flat test of Benamou-Collino-Mirebeau 2016, Section 4: "
        f"U = {a} ((|x - x0| - r0)^+)^2 + (eps/2) |x - x0|^2, r0 = 0.2, "
        "eps = 1e-6, x0 = (1/2, 1/2). No T id.",
    )


PROBLEMS = {
    "T23": T23,
    "T24": T24,
    "BCM16-flat": flat("BCM16-flat", 1.0),
    "BCM16-flat-half": flat("BCM16-flat-half", 0.5),
    "T2": T2,
}
PAPER_NAME = {"BCM16-flat-half": "BCM16-flat"}
"""The paper's curve for a problem that is a reading of it."""
CONVENTIONS = {"1/n": 0, "1/(n+1)": 1}
"""Cells per side minus the paper's n."""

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
# Newton steps read off Figure 8; the singular curve is below the plot's floor
# of 4 up to about n = 50, and the text says it never exceeds 5.
STEPS: dict[str, tuple[float | None, ...]] = {
    "T24": (7, 7, 7, None, 8, 8, 9, 10, 11, 12, 13),
    "BCM16-flat": (13, None, 12, 12, 12, 14.5, 15.6, 21, 24, 32, 35),
    "T2": (None, None, None, None, None, None, None, 5, 5, 5, 5),
}


def figure(problem: str, metric: str, n: int) -> float | str:
    """The value read off the figure at ``n``, or "" without one."""
    values = FIGURE.get((PAPER_NAME.get(problem, problem), metric))
    value = None if values is None else values[NS.index(n)]
    return "" if value is None else value


def operator_time(scheme: MALBR, problem: Problem, v: np.ndarray) -> float:
    """Seconds for one evaluation of the scheme's operator at ``v``, best of 3."""
    grid = scheme.discretize(problem)
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        scheme.operator(grid, v)
        best = min(best, time.perf_counter() - start)
    return best


CHECK_NS = (30, 60, 100)
CHECK_PROBLEMS = ("T23", "T24", "BCM16-flat", "T2")
STARTS = {"poisson": 0, "monotone": 1}
"""Newton's Poisson start, and FDMALBR's root of FDMonotone; their row order."""

# The refinement work of every operator evaluation in this process, one
# [seconds, depth, largest level, children, share of the nodes where the
# operator is not positive, smallest value] per evaluation; filled by the
# wrappers that checks() installs around malbr's _minimise and _Front.children.
WORK: list[list[float]] = []
_MINIMISE = malbr._minimise
_CHILDREN = malbr._Front.children


def _counting_minimise(grid: malbr.LBRGrid, v: np.ndarray) -> malbr._Superbases:
    WORK.append([0.0, 0, 0, 0, 0.0, 0.0])
    start = time.perf_counter()
    out = _MINIMISE(grid, v)
    WORK[-1][0] = time.perf_counter() - start
    WORK[-1][4] = float(np.mean(out.value <= 0.0))
    WORK[-1][5] = float(np.min(out.value))
    return out


def _counting_children(self: malbr._Front, de: np.ndarray) -> malbr._Front:
    out = _CHILDREN(self, de)
    record = WORK[-1]
    record[1] += 1
    record[2] = max(record[2], len(out.node))
    record[3] += len(out.node)
    return out


def checks(task: tuple[str, str, int, bool]) -> dict[str, Any]:
    """One row of ma_lbr_checks.csv: the refinement work of Newton on MALBR(n=n).

    From Newton's Poisson start (``start`` "poisson") or from the root of
    FDMonotone, as FDMALBR (``start`` "monotone"). With ``log`` the solve is
    the MLflow run ``check n=<n> start=<start>`` in maesolvers-ma_lbr-<problem>,
    and the row's numbers are its metrics ``check_<column>``.
    """
    name, start, n, log = task
    # this worker process only; ty takes a module function for a constant
    malbr._minimise = _counting_minimise  # ty: ignore[invalid-assignment]
    malbr._Front.children = _counting_children
    if not log:
        return _check(name, start, n, ())
    import mlflow

    run_name = f"check n={n} start={start}"
    with tracking.run(f"maesolvers-ma_lbr-{name}", run_name=run_name):
        row = _check(name, start, n, (tracking.MLflowLogger(),))
        mlflow.log_metrics(
            {
                f"check_{key}": float(value)
                for key, value in row.items()
                if key not in ("problem", "start", "n") and value != ""
            }
        )
    return row


def _check(
    name: str, start: str, n: int, callbacks: tuple[tracking.MLflowLogger, ...]
) -> dict[str, Any]:
    """Solve with the counting wrappers installed and summarise WORK."""
    problem = PROBLEMS[name]
    solver: Newton = FDMALBR(n=n)
    if start == "poisson":
        solver = Newton(scheme=MALBR(n=n), max_iter=200)
    WORK.clear()
    result = solver.solve(problem, callbacks=callbacks)
    solve = list(WORK)
    assert result.values is not None and result.interior is not None
    WORK.clear()
    scheme = MALBR(n=n)
    scheme.operator(scheme.discretize(problem), result.values[result.interior])
    final = WORK[-1]
    # by the children generated, which unlike the seconds do not depend on the load
    widest = max(solve, key=lambda record: record[3])
    print(f"check {name} n={n} start={start}: {len(solve)} evaluations", flush=True)
    return {
        "problem": name,
        "start": start,
        "n": n,
        "iterations": result.info["iterations"],
        "start_iterations": result.info.get("start_iterations", ""),
        "converged": result.info["converged"],
        "evaluations": len(solve),
        "max_eval_s": f"{widest[0]:.4f}",
        "max_eval_depth": widest[1],
        "max_eval_children": widest[3],
        "deepest": max(record[1] for record in solve),
        "largest_level": max(record[2] for record in solve),
        "final_eval_s": f"{final[0]:.4f}",
        "final_depth": final[1],
        "final_children": final[3],
        "start_nonpositive": f"{solve[0][4]:.4f}",
        "start_min_operator": f"{solve[0][5]:.4g}",
        "max_nonpositive": f"{max(record[4] for record in solve):.4f}",
        "nonpositive_evaluations": sum(record[4] > 0.0 for record in solve),
        "final_nonpositive": f"{final[4]:.4f}",
        "time_s": f"{result.info['time']:.2f}",
    }


Task = tuple[str, str, str, int, bool]
"""(problem, start, grid convention, the paper's n, log to MLflow)."""

FIELDS = (
    "problem",
    "start",
    "convention",
    "n",
    "cells",
    "h",
    "max_err_nodes",
    "l2_err_nodes",
    "figure_max",
    "figure_l2",
    "iterations",
    "figure_iterations",
    "start_iterations",
    "start_converged",
    "converged",
    "residual_max",
    "superbase_width",
    "operator_time_s",
    "time_s",
)


def tasks(log: bool) -> list[Task]:
    """Every solve of ma_lbr.csv, the largest grids first."""
    out: list[Task] = [
        (name, "monotone", convention, n, log)
        for name in PROBLEMS
        for convention in CONVENTIONS
        for n in NS
        if not (name == "T23" and convention != "1/n")
    ]
    out += [("T24", "poisson", "1/n", n, log) for n in (100, 150, 200)]
    out.sort(key=lambda task: -task[3])
    return out


def run(task: Task) -> dict[str, Any]:
    """One row of ma_lbr.csv: FDMALBR, or Newton from its Poisson start, on a grid."""
    name, start, convention, n, log = task
    problem = PROBLEMS[name]
    cells = n + CONVENTIONS[convention]
    solver: Newton = FDMALBR(n=cells)
    if start == "poisson":
        solver = Newton(scheme=MALBR(n=cells), max_iter=200)
    if log:
        logger = tracking.MLflowLogger()
        run_name = f"n={n} h={convention} start={start}"
        with tracking.run(f"maesolvers-ma_lbr-{name}", run_name=run_name):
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
    l2 = float(np.sqrt(np.sum(error**2)) / cells)
    scheme = MALBR(n=cells)
    seconds = operator_time(scheme, problem, result.values[result.interior])
    paper = PAPER_NAME.get(name, name)
    steps = STEPS.get(paper, (None,) * len(NS))[NS.index(n)]
    print(
        f"{name} n={n} h={convention} start={start}: max {m['max']:.4g} "
        f"l2 {l2:.4g} its {m['iterations']} converged {m['converged']}",
        flush=True,
    )
    return {
        "problem": name,
        "start": start,
        "convention": convention,
        "n": n,
        "cells": cells,
        "h": 1.0 / cells,
        "max_err_nodes": m["max"],
        "l2_err_nodes": l2,
        "figure_max": figure(name, "max", n),
        "figure_l2": figure(name, "l2", n),
        "iterations": m["iterations"],
        "figure_iterations": "" if steps is None else steps,
        "start_iterations": m.get("start_iterations", ""),
        "start_converged": m.get("start_converged", ""),
        "converged": m["converged"],
        "residual_max": m["residual_max"],
        "superbase_width": m["superbase_width"],
        "operator_time_s": f"{seconds:.4f}",
        "time_s": f"{m['time']:.2f}",
    }


def main() -> None:
    """Parse the command line, run the solves, write ma_lbr.csv, the checks or the solvers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=12, help="worker processes")
    parser.add_argument(
        "--checks", action="store_true", help="write ma_lbr_checks.csv only"
    )
    parser.add_argument(
        "--solvers", action="store_true", help="write ma_lbr_solvers.csv only"
    )
    args = parser.parse_args()
    log = not args.no_mlflow
    order = {name: i for i, name in enumerate(PROBLEMS)}
    if args.solvers:
        run_solvers(args.processes, log)
        return
    if args.checks:
        check_tasks = [
            (name, start, n, log)
            for name in CHECK_PROBLEMS
            for start in STARTS
            for n in CHECK_NS
        ]
        check_tasks.sort(key=lambda task: -task[2])
        with Pool(args.processes) as pool:
            rows = pool.map(checks, check_tasks, 1)
        rows.sort(key=lambda r: (order[r["problem"]], STARTS[r["start"]], r["n"]))
        write(HERE / "ma_lbr_checks.csv", rows)
        return
    partial = HERE / "ma_lbr.partial.csv"
    with partial.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        rows = []
        with Pool(args.processes) as pool:
            for row in pool.imap_unordered(run, tasks(log)):
                writer.writerow(row)
                fh.flush()
                rows.append(row)
    # Written only after every solve, so no run sees a dirty checkout.
    rows.sort(key=lambda r: (order[r["problem"]], r["start"], r["convention"], r["n"]))
    write(HERE / "ma_lbr.csv", rows)
    partial.unlink()


# The solvers of issue #116


@dataclass(frozen=True, kw_only=True)
class TwoSidedNewton(PositiveNewton):
    """PositiveNewton with footnote 2's literal two-sided local minimum in k.

    The smallest k with the operator positive and r(k) <= r(k + 1) and, if
    k >= 1, r(k) <= r(k - 1), whether or not the operator is positive at k - 1;
    a diagnostic (ma_lbr.md, Finding 6), not a solver of the library.
    """

    def _damped(
        self, context: Any, iterate: np.ndarray, direction: np.ndarray
    ) -> tuple[np.ndarray, float, int] | None:
        f = self.scheme.rhs(context)
        assert isinstance(self.scheme, MALBR)
        held: tuple[np.ndarray, float] | None = None
        previous = np.inf
        for k in range(iterations._DAMPINGS + 2):
            candidate = iterate + self.damping**k * direction
            value = self.scheme.operator(context, candidate)
            norm = float(np.max(np.abs(value - f)))
            if held is not None and held[1] <= norm:
                POWERS.append(k - 1)
                return held[0], held[1], k - 1
            positive = k <= iterations._DAMPINGS and bool(np.all(value > 0.0))
            held = (candidate, norm) if positive and norm <= previous else None
            previous = norm
        POWERS.append(-1)
        return None


SOLVERS = ("fdmalbr", "paper", "convex-newton", "monotone-positive", "two-sided")
"""The solvers of ma_lbr_solvers.csv, in its row order."""

MAX_ITER = 200
"""FDMALBR's budget of steps on MALBR, which the other solvers take too."""


def solver_for(name: str, cells: int) -> Newton:
    """The solver called ``name`` on ``cells`` cells per side."""
    scheme = MALBR(n=cells)
    convex = ConvexExtension(scheme=scheme)
    monotone = FDMALBR(n=cells).start
    if name == "fdmalbr":
        return FDMALBR(n=cells)
    if name == "paper":
        return PositiveNewton(scheme=scheme, start=convex, max_iter=MAX_ITER)
    if name == "convex-newton":
        return Newton(scheme=scheme, start=convex, max_iter=MAX_ITER)
    if name == "monotone-positive":
        return PositiveNewton(scheme=scheme, start=monotone, max_iter=MAX_ITER)
    if name == "two-sided":
        return TwoSidedNewton(scheme=scheme, start=convex, max_iter=MAX_ITER)
    raise ValueError(f"unknown solver {name}")


# The operator evaluations of the current solve, one [smallest value, share of
# nonpositive nodes] each, and the power of every damped step; filled by the
# wrappers that solvers_row() installs around malbr._minimise and
# PositiveNewton._damped in its worker process.
EVALUATIONS: list[tuple[float, float]] = []
POWERS: list[int] = []
_DAMPED = PositiveNewton._damped


def _recording_minimise(grid: malbr.LBRGrid, v: np.ndarray) -> malbr._Superbases:
    out = _MINIMISE(grid, v)
    EVALUATIONS.append((float(np.min(out.value)), float(np.mean(out.value <= 0.0))))
    return out


def _recording_damped(
    self: PositiveNewton, context: Any, iterate: np.ndarray, direction: np.ndarray
) -> tuple[np.ndarray, float, int] | None:
    out = _DAMPED(self, context, iterate, direction)
    POWERS.append(-1 if out is None else out[2])
    return out


SolverTask = tuple[str, str, str, int, bool]
"""(problem, solver, grid convention, the paper's n or T20's cells, log to MLflow)."""

SOLVER_PROBLEMS = {**PROBLEMS, "T20": T20}
T20_CELLS = 361
"""T20 runs at the grid of the comparison table, n = 361 cells (comparison.md)."""


def solver_tasks(log: bool) -> list[SolverTask]:
    """Every solve of ma_lbr_solvers.csv: T20 first, then the largest grids."""
    main = SOLVERS[:-1]
    out: list[SolverTask] = [("T20", name, "1/n", T20_CELLS, log) for name in main]
    grids = [
        (problem, convention, n)
        for problem in PROBLEMS
        for convention in CONVENTIONS
        for n in NS
        if not (problem == "T23" and convention != "1/n")
    ]
    rest = [(p, name, c, n, log) for p, c, n in grids for name in main]
    rest += [("T24", "two-sided", c, n, log) for c in CONVENTIONS for n in NS]
    rest.sort(key=lambda task: -task[3])
    return out + rest


def solvers_row(task: SolverTask) -> dict[str, Any]:
    """One row of ma_lbr_solvers.csv: one solver of MALBR on one grid."""
    name, solver_name, convention, n, log = task
    # this worker process only; ty takes a module function for a constant
    malbr._minimise = _recording_minimise  # ty: ignore[invalid-assignment]
    PositiveNewton._damped = _recording_damped
    problem = SOLVER_PROBLEMS[name]
    cells = n + CONVENTIONS[convention] if name != "T20" else n
    solver = solver_for(solver_name, cells)
    EVALUATIONS.clear()
    POWERS.clear()
    load_start = os.getloadavg()[0]
    if log:
        import mlflow

        logger = tracking.MLflowLogger()
        prefix = "diagnostic-two-sided" if solver_name == "two-sided" else ""
        run_name = (
            f"{prefix} n={n} h={convention}"
            if prefix
            else f"solver={solver_name} n={n} h={convention}"
        )
        with tracking.run(f"maesolvers-fdmalbr-{name}", run_name=run_name):
            result = solver.solve(problem, callbacks=[logger])
            load_end = os.getloadavg()[0]
            assert logger.evaluation is not None  # set when the solve ends
            row = _solvers_row(task, cells, solver, result, logger.evaluation)
            row["load_start"], row["load_end"] = f"{load_start:.1f}", f"{load_end:.1f}"
            mlflow.log_metrics(_numeric(row))
    else:
        result = solver.solve(problem)
        load_end = os.getloadavg()[0]
        row = _solvers_row(task, cells, solver, result, evaluate(result))
        row["load_start"], row["load_end"] = f"{load_start:.1f}", f"{load_end:.1f}"
    print(
        f"{name} {solver_name} n={n} h={convention}: max {row['max_err_nodes']:.4g} "
        f"its {row['iterations']} stop {row['stop']} powers {row['powers']}",
        flush=True,
    )
    return row


def _numeric(row: dict[str, Any]) -> dict[str, float]:
    """The row's numbers as metrics ``row_<column>``; the flags and words left out."""
    out = {}
    for key, value in row.items():
        if isinstance(value, bool) or key in ("powers", "stop"):
            continue
        try:
            out[f"row_{key}"] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _solvers_row(
    task: SolverTask,
    cells: int,
    solver: Newton,
    result: Any,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """The row of a finished solve; the evaluations of the solve are in EVALUATIONS."""
    name, solver_name, convention, n, _ = task
    problem = SOLVER_PROBLEMS[name]
    info = result.info
    # the first evaluation of MALBR is at the start, the last one in finalize
    start, final = EVALUATIONS[0], EVALUATIONS[-1]
    along = EVALUATIONS[:-1]
    assert result.values is not None and result.nodes is not None
    assert problem.exact is not None
    error = result.values - problem.exact(result.nodes)
    epsilon: float | str = ""
    if isinstance(solver.start, ConvexExtension):
        assert isinstance(problem.boundary, Dirichlet)
        grid = BoxGrid(problem.domain.bbox, cells)
        epsilon = malbr.convex_extension(grid, problem.boundary.g)[1]
    if info["converged"]:
        stop = "converged"
    else:
        stop = "max_iter" if info["iterations"] >= solver.max_iter else "stalled"
    paper = PAPER_NAME.get(name, name)
    in_figure = name != "T20"
    steps = STEPS.get(paper, (None,) * len(NS))[NS.index(n)] if in_figure else None
    return {
        "problem": name,
        "solver": solver_name,
        "convention": convention,
        "n": n,
        "cells": cells,
        "max_err_nodes": metrics["max"],
        "l2_err_nodes": float(np.sqrt(np.sum(error**2)) / cells),
        "figure_max": figure(name, "max", n) if in_figure else "",
        "iterations": info["iterations"],
        "figure_iterations": "" if steps is None else steps,
        "start_iterations": info.get("start_iterations", ""),
        "start_converged": info.get("start_converged", ""),
        "converged": info["converged"],
        "stop": stop,
        "residual_max": info["residual_max"],
        "superbase_width": info["superbase_width"],
        "epsilon": epsilon,
        "start_min_operator": f"{start[0]:.4g}",
        "start_nonpositive": f"{start[1]:.4f}",
        "evaluations": len(along),
        "nonpositive_evaluations": sum(share > 0.0 for _, share in along),
        "final_min_operator": f"{final[0]:.4g}",
        "final_nonpositive": f"{final[1]:.4f}",
        "powers": " ".join(map(str, POWERS)),
        "damped_steps": sum(k > 0 for k in POWERS),
        "max_power": max(POWERS, default=""),
        "time_s": f"{info['time']:.2f}",
    }


def run_solvers(processes: int, log: bool) -> None:
    """Run every solve of solver_tasks and write ma_lbr_solvers.csv."""
    partial = HERE / "ma_lbr_solvers.partial.csv"
    rows = []
    with partial.open("w", newline="") as fh:
        writer: csv.DictWriter | None = None
        with Pool(processes) as pool:
            for row in pool.imap_unordered(solvers_row, solver_tasks(log)):
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                rows.append(row)
    order = {name: i for i, name in enumerate(SOLVER_PROBLEMS)}
    rows.sort(
        key=lambda r: (
            order[r["problem"]],
            SOLVERS.index(r["solver"]),
            r["convention"],
            r["n"],
        )
    )
    # Written only after every solve, so no run sees a dirty checkout.
    write(HERE / "ma_lbr_solvers.csv", rows)
    partial.unlink()


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as CSV, the header from the first row."""
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
