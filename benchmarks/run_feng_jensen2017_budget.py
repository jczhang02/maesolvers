"""Time FDSemiLagrangian at several Krylov budgets, the evidence for KRYLOV_BUDGET.

Each task solves one problem on one grid with one stencil factor by
``FDSemiLagrangian``, with ``maesolvers.classical.semilagrangian.KRYLOV_BUDGET``
set to one of --budgets, in a worker process of its own (one thread), and
records every linear solve of the solve: the start's ``solve_laplace`` and
each Howard step's ``solve_linear``, through ``solve_m_matrix``. For each, the
BiCGSTAB steps and time, the GMRES steps and time where BiCGSTAB stopped short,
and the time of the LU factorisation where GMRES did too. By default the tasks
are the three solves the receipt lacked before #72, at n = 1280: T40 at
m = 2, and T40 turned off the grid at m = 2 and 4 (run_feng_jensen2017.py).

Every task is an MLflow run named ``diagnostic-budget=<B> n=<n> m=<m>`` in
maesolvers-feng_jensen2017-<problem> (``T40_turned`` for T40 turned) unless
--no-mlflow is given, with the solve's time, Howard's steps, the relative max
error at the nodes, the totals of the linear solves, the peak resident memory
and the 1-minute load average at the start and the end, and the records of the
linear solves as the artifact ``linear_solves.json``; each record is also
printed as it ends. A solve still running after --limit seconds stops at its
next Krylov step and is logged with ``stopped`` = 1, and one whose LU
factorisation fails (SuperLU's ``MemoryError``, or an exception with an
overflowed exit code) with ``failed`` = 1, ``lu_failed`` = 1 and the error as
the parameter ``failure``. Run it on a100server::

    just remote-bg w4-semilagrangian-budget env OMP_NUM_THREADS=1 \\
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python benchmarks/run_feng_jensen2017_budget.py --budgets 500 2000 8000
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections.abc import Callable
from multiprocessing import Pool
from typing import Any

import numpy as np
from run_feng_jensen2017 import PROBLEMS, U_MAX

from maesolvers import FDSemiLagrangian, tracking
from maesolvers.classical import _linear, semilagrangian
from maesolvers.metrics import evaluate

TASKS = (("T40", 1280, 2.0), ("T40 turned", 1280, 2.0), ("T40 turned", 1280, 4.0))
"""(problem, n, m) of the solves the receipt lacked before #72."""


class OutOfTime(Exception):
    """Raised from a Krylov step once the solve has run longer than its limit."""


class Recorder:
    """Records the phases of every ``solve_m_matrix`` call in this process.

    :meth:`install` wraps ``bicgstab``, ``gmres`` and ``spsolve`` in
    ``maesolvers.classical._linear``, adding only a callback that counts the
    Krylov steps (and checks the time limit), and ``solve_m_matrix`` in
    ``maesolvers.classical.semilagrangian``, so that each call opens a record.
    """

    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.start = time.perf_counter()
        self.records: list[dict[str, Any]] = []

    def _tick(self) -> None:
        if time.perf_counter() - self.start > self.limit:
            raise OutOfTime

    def install(self) -> None:
        """Wrap the solves of this process; see the class docstring."""
        bicgstab, gmres, spsolve = _linear.bicgstab, _linear.gmres, _linear.spsolve
        solve_m_matrix = _linear.solve_m_matrix

        def counted(record_key: str, method: Callable[..., Any], **extra: Any) -> Any:
            def wrapped(a: Any, b: Any, **kwargs: Any) -> Any:
                record = self.records[-1]
                steps = [0]

                def callback(_: Any) -> None:
                    steps[0] += 1
                    self._tick()

                began = time.perf_counter()
                try:
                    out = method(a, b, callback=callback, **extra, **kwargs)
                finally:
                    record[f"{record_key}_steps"] = steps[0]
                    record[f"{record_key}_s"] = time.perf_counter() - began
                record[f"{record_key}_info"] = int(out[1])
                return out

            return wrapped

        def lu(a: Any, b: Any) -> Any:
            record = self.records[-1]
            began = time.perf_counter()
            record["lu_failed"] = 1
            try:
                out = spsolve(a, b)
            finally:
                record["lu_s"] = time.perf_counter() - began
            record["lu_failed"] = 0
            return out

        def solve(matrix: Any, rhs: np.ndarray, budget: int | None = None) -> Any:
            record: dict[str, Any] = {
                "solve": len(self.records),
                "size": len(rhs),
                "budget": budget,
            }
            self.records.append(record)
            began = time.perf_counter()
            try:
                return solve_m_matrix(matrix, rhs, budget=budget)
            finally:
                record["total_s"] = time.perf_counter() - began
                print(json.dumps(record), flush=True)

        _linear.bicgstab = counted("bicgstab", bicgstab)
        _linear.gmres = counted("gmres", gmres, callback_type="pr_norm")
        # Same call signatures as the functions they wrap, for these calls.
        _linear.spsolve = lu  # ty: ignore[invalid-assignment]
        semilagrangian.solve_m_matrix = solve  # ty: ignore[invalid-assignment]


def totals(records: list[dict[str, Any]]) -> dict[str, float]:
    """The sums over the linear solves of their steps and times, and the counts."""
    out: dict[str, float] = {"linear_solves": len(records)}
    for key in ("bicgstab", "gmres"):
        out[f"{key}_solves"] = sum(f"{key}_steps" in r for r in records)
        out[f"{key}_steps"] = sum(r.get(f"{key}_steps", 0) for r in records)
        out[f"{key}_s"] = sum(r.get(f"{key}_s", 0.0) for r in records)
    out["lu_solves"] = sum("lu_s" in r for r in records)
    out["lu_s"] = sum(r.get("lu_s", 0.0) for r in records)
    out["lu_failed"] = sum(r.get("lu_failed", 0) for r in records)
    return out


def time_one(task: tuple[str, int, float, int, float, bool]) -> dict[str, Any]:
    """Solve one task in this (fresh) process; its metrics."""
    name, n, m, budget, limit, log = task
    semilagrangian.KRYLOV_BUDGET = budget
    recorder = Recorder(limit)
    recorder.install()
    load_start = os.getloadavg()[0]
    solver = FDSemiLagrangian(n=n, stencil_factor=m)
    metrics: dict[str, Any] = {"budget": budget, "load_start": load_start}
    failure = ""
    try:
        result = solver.solve(PROBLEMS[name])
    except OutOfTime:
        metrics.update(stopped=1, time_s=time.perf_counter() - recorder.start)
    except Exception as error:
        # SuperLU fails on a wide-stencil system: MemoryError, or a bare
        # Exception with an overflowed exit code.
        failure = f"{type(error).__name__}: {error}"
        metrics.update(failed=1, time_s=time.perf_counter() - recorder.start)
    else:
        metrics.update(
            stopped=0,
            failed=0,
            time_s=result.info["time"],
            iterations=result.info["iterations"],
            converged=int(result.info["converged"]),
            rel_max_err_nodes=evaluate(result)["max"] / U_MAX[name],
        )
    metrics.update(totals(recorder.records))
    metrics["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    metrics["load_end"] = os.getloadavg()[0]
    if log:
        experiment = f"maesolvers-feng_jensen2017-{name.replace(' ', '_')}"
        run_name = f"diagnostic-budget={budget} n={n} m={m:g}"
        with tracking.run(
            experiment, {"problem": name, "n": n, "m": m}, run_name=run_name
        ):
            import mlflow

            mlflow.log_params({"limit_s": limit, "failure": failure[:500]})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.log_dict({"linear_solves": recorder.records}, "linear_solves.json")
    print(f"{name} n={n} m={m:g} budget={budget}: {json.dumps(metrics)}", flush=True)
    return {"problem": name, "n": n, "m": m, **metrics}


def main() -> None:
    """Parse the command line and time every task at every budget."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--processes", type=int, default=6, help="worker processes")
    parser.add_argument(
        "--limit", type=float, default=4 * 3600.0, help="seconds before a solve stops"
    )
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument(
        "--task",
        nargs=3,
        action="append",
        metavar=("PROBLEM", "N", "M"),
        help="a solve to time instead of the default three (T40_turned for "
        "T40 turned); repeatable",
    )
    args = parser.parse_args()
    tasks = (
        [(p.replace("_", " "), int(n), float(m)) for p, n, m in args.task]
        if args.task
        else list(TASKS)
    )
    work = [
        (name, n, m, budget, args.limit, not args.no_mlflow)
        for budget in args.budgets
        for name, n, m in tasks
    ]
    # One process per task, so that the peak memory is the task's own.
    with Pool(args.processes, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(time_one, work, 1):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
