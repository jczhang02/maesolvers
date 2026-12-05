"""Regenerate awanou_splines.csv: the spline element method on Tables 1 to 7 of Awanou 2015.

Runs the paper's configurations (sources.md, Section 11) with
:class:`~maesolvers.fem.splines.SplineSpace` and the two iterations:

- Tables 1 and 2: the BFO iteration (24) and the natural iteration (22) on
  ``C^0`` quintics (the paper's Lagrange elements), T1, h = 1/2 to 1/16;
- Table 3: Newton's method for the vanishing moment problem (3), ``C^1``
  quintics, T2, eps = 1e-3 (h = 1/2 to 1/32) and eps = 1e-2 (to 1/64);
- Table 4: Newton's method (eps = 0) and the BFO iteration on ``C^1``
  cubics, T2, h = 1/2 to 1/64;
- Tables 5 and 6: Newton's method on ``C^1`` splines of degree 3 to 6, T35
  (the paper's Test 3) on Domain 1, h = 1 and 1/2;
- Table 7: the vanishing moment method for eps from 1e-1 to 0, ``C^1``
  quintics, T35, h = 1/2.

The 2D tables run on both diagonals of the squares (the printed negative
slope and the positive one of ``box_mesh``) with the boundary data ``fit``;
the 3D tables run with ``fit`` and with ``interpolant`` (awanou_splines.md,
Findings 1 and 3). Each row holds the iterations, why the iteration stopped,
the L2, H1 and H2 errors (H2 for ``C^1`` only), the largest residual of the
``C^1`` conditions, the time, and the paper's numbers. The rows are appended
to awanou_splines.partial.csv as the solves end, then sorted into
awanou_splines.csv.

Every solve is one MLflow run in maesolvers-awanou_splines-<problem> unless
--no-mlflow is given. Run it on a100server from the repository root::

    just remote-bg awanou-splines env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_awanou_splines.py
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, cast

import numpy as np

from maesolvers import (
    T1,
    T2,
    T35,
    SplineSpace,
    SubharmonicIteration,
    VanishingMomentNewton,
    tracking,
)

HERE = Path(__file__).parent

H2D = (2, 4, 8, 16, 32, 64)

# The paper's tables (sources.md, Section 11): per row (iterations, L2, H1, H2),
# None where the table prints nothing.
PAPER: dict[str, dict[int, tuple[Any, ...]]] = {
    "1": {
        2: (35, 1.3558e-5, 1.1212e-4, None),
        4: (36, 9.2704e-7, 5.5654e-6, None),
        8: (35, 5.8359e-8, 3.0329e-7, None),
        16: (35, 3.6861e-9, 1.8180e-8, None),
    },
    "2": {
        2: (14, 3.4383e-6, 8.8363e-5, None),
        4: (17, 1.1022e-7, 3.1305e-6, None),
        8: (18, 7.5096e-9, 1.0762e-7, None),
        16: (18, 4.9561e-10, 4.1682e-9, None),
    },
    "3 eps=1e-3": {
        2: (None, 7.6680e-3, 7.4491e-2, None),
        4: (None, 1.4536e-3, 3.9244e-2, None),
        8: (None, 9.8727e-3, 2.5112e-1, None),
        16: (None, 5.6819e-3, 2.4927e-1, None),
        32: (None, 1.9830e4, 1.1812e6, None),
    },
    "3 eps=1e-2": {
        2: (None, 7.8254e-3, 9.3184e-2, None),
        4: (None, 1.0646e-2, 9.5201e-2, None),
        8: (None, 1.1306e-2, 9.6154e-2, None),
        16: (None, 1.1500e-2, 9.1336e-2, None),
        32: (None, 1.1625e-2, 8.7785e-2, None),
        64: (None, 1.1681e-2, 8.5632e-2, None),
    },
    "4 Newton": {
        2: (6, 2.1954e-2, 1.6409e-1, None),
        4: (5, 3.6097e-3, 6.1405e-2, None),
        8: (6, 1.0685e-3, 4.0978e-2, None),
        16: (3, 5.0838e-3, 2.8048e-1, None),
        32: (2, 2.5797e3, 2.2688e5, None),
        64: (1, 1.8452e4, 3.5922e6, None),
    },
    "4 BFO": {
        2: (50, 2.3921e-1, 1.1900, None),
        4: (159, 1.2585e-1, 7.1292e-1, None),
        8: (151, 1.0341e-1, 6.4299e-1, None),
        16: (160, 9.6031e-2, 6.2088e-1, None),
        32: (199, 9.4551e-2, 6.2453e-1, None),
        64: (8, 1.6977e-2, 2.2925e-1, None),
    },
    "5": {
        3: (1, 1.2338e-2, 7.6984e-2, 4.4411e-1),
        4: (3, 1.6289e-3, 1.4719e-2, 1.3983e-1),
        5: (4, 1.5333e-3, 8.7312e-3, 6.0412e-2),
        6: (5, 1.2324e-4, 9.7171e-4, 1.0584e-2),
    },
    "6": {
        3: (1, 3.1739e-3, 2.3005e-2, 2.4496e-1),
        4: (7, 3.2786e-4, 3.5626e-3, 5.2079e-2),
        5: (5, 2.4027e-5, 3.9210e-4, 8.8868e-3),
        6: (6, 1.3821e-6, 2.2369e-5, 6.0918e-4),
    },
}
TABLE_7 = {
    1e-1: (6.6870e-2, 3.9292e-1, 2.8852),
    1e-2: (1.8832e-2, 1.3137e-1, 1.5882),
    1e-3: (2.4237e-3, 2.5273e-2, 5.3206e-1),
    1e-4: (2.5661e-4, 3.2633e-3, 7.9936e-2),
    1e-5: (3.1058e-5, 5.0367e-4, 1.2543e-2),
    1e-6: (2.3519e-5, 3.9165e-4, 8.9744e-3),
    1e-7: (2.3964e-5, 3.9193e-4, 8.8921e-3),
    1e-10: (2.4027e-5, 3.9210e-4, 8.8868e-3),
    0.0: (2.4027e-5, 3.9210e-4, 8.8868e-3),
}
PROBLEMS = {"T1": T1, "T2": T2, "T35": T35}
TOL = 1e-10
"""The iterations stop when no coefficient changes by more than this (the
paper states no stopping rule)."""
NEWTON_STEPS = 30
"""Most Newton steps: the paper's take at most 7 where they converge; a run
that has not converged in 30 oscillates (a step refactorises, so 100 steps on
the finest grids take hours)."""


def _exp_gradient(alpha: float):
    """The gradient and Hessian of ``exp(alpha |x|^2 / 2)``."""

    def gradient(x: np.ndarray) -> np.ndarray:
        return alpha * x * np.exp(0.5 * alpha * np.sum(x**2, axis=-1))[..., None]

    def hessian(x: np.ndarray) -> np.ndarray:
        u = np.exp(0.5 * alpha * np.sum(x**2, axis=-1))
        eye = np.eye(x.shape[-1])
        outer = x[..., :, None] * x[..., None, :]
        return alpha * (eye + alpha * outer) * u[..., None, None]

    return gradient, hessian


def _sphere_gradient(x: np.ndarray) -> np.ndarray:
    """The gradient of T2's ``-sqrt(2 - |x|^2)``."""
    return x / np.sqrt(2.0 - np.sum(x**2, axis=-1))[..., None]


DERIVATIVES = {
    "T1": _exp_gradient(1.0),
    "T2": (_sphere_gradient, None),
    "T35": _exp_gradient(2.0 / 3.0),
}

Task = tuple[str, str, int, int, int, str, str, float, bool]
"""Table, problem, n, degree, smoothness, diagonal, boundary, eps or a, log."""


def tasks(log: bool) -> list[Task]:
    """Every solve, the largest first."""
    out: list[Task] = []
    for diagonal in ("positive", "negative"):
        for n in (2, 4, 8, 16):
            out.append(("1", "T1", n, 5, 0, diagonal, "fit", 2.0, log))
            out.append(("2", "T1", n, 5, 0, diagonal, "fit", 0.0, log))
        for n in H2D:
            if n <= 32:
                out.append(("3 eps=1e-3", "T2", n, 5, 1, diagonal, "fit", 1e-3, log))
            out.append(("3 eps=1e-2", "T2", n, 5, 1, diagonal, "fit", 1e-2, log))
            out.append(("4 Newton", "T2", n, 3, 1, diagonal, "fit", 0.0, log))
            out.append(("4 BFO", "T2", n, 3, 1, diagonal, "fit", 2.0, log))
    for boundary in ("fit", "interpolant"):
        for table, n in (("5", 1), ("6", 2)):
            for degree in (3, 4, 5, 6):
                out.append((table, "T35", n, degree, 1, "positive", boundary, 0.0, log))
        for eps in TABLE_7:
            out.append(("7", "T35", 2, 5, 1, "positive", boundary, eps, log))
    out.sort(key=lambda t: -(t[2] ** (2 if t[1] != "T35" else 3)) * t[3] ** 2)
    return out


def _solver(task: Task):
    table, _, n, degree, smoothness, diagonal, boundary, parameter, _ = task
    space = SplineSpace(
        n=n,
        degree=degree,
        smoothness=smoothness,
        diagonal=cast(Any, diagonal),
        boundary=cast(Any, boundary),
    )
    if table in ("1", "4 BFO"):
        return SubharmonicIteration(scheme=space, a=parameter, tol=TOL, max_iter=5000)
    if table == "2":
        return SubharmonicIteration(scheme=space, tol=TOL, max_iter=5000)
    return VanishingMomentNewton(
        scheme=space, epsilon=parameter, tol=TOL, max_iter=NEWTON_STEPS
    )


def _paper(table: str, n: int, degree: int, parameter: float) -> tuple[Any, ...]:
    if table == "7":
        return (None, *TABLE_7[parameter])
    key = degree if table in ("5", "6") else n
    return PAPER[table].get(key, (None,) * 4)


def run(task: Task) -> dict[str, Any]:
    """One row of awanou_splines.csv."""
    table, name, n, degree, smoothness, diagonal, boundary, parameter, log = task
    problem = PROBLEMS[name]
    solver = _solver(task)
    start = time.perf_counter()
    if log:
        import mlflow

        run_name = (
            f"table {table} n={n} d={degree} r={smoothness} {diagonal} {boundary} "
            f"p={parameter:g}"
        )
        params = {
            "table": table,
            "n": n,
            "degree": degree,
            "smoothness": smoothness,
            "diagonal": diagonal,
            "boundary": boundary,
            "parameter": parameter,
            "tol": TOL,
        }
        with tracking.run(
            f"maesolvers-awanou_splines-{name}", params=params, run_name=run_name
        ):
            result = solver.solve(problem)
            row = _row(task, result, time.perf_counter() - start)
            mlflow.log_metrics(
                {
                    k: float(row[k])
                    for k in ("l2", "h1", "h2", "iterations", "smoothness_residual")
                    if row[k] != "" and np.isfinite(float(row[k]))
                }
            )
    else:
        result = solver.solve(problem)
        row = _row(task, result, time.perf_counter() - start)
    print(
        f"table {table} {name} n={n} d={degree} {diagonal} {boundary} p={parameter:g}: "
        f"its {row['iterations']} {row['stop']} L2 {row['l2']} (paper {row['paper_l2']})",
        flush=True,
    )
    return row


def _row(task: Task, result: Any, seconds: float) -> dict[str, Any]:
    table, name, n, degree, smoothness, diagonal, boundary, parameter, _ = task
    problem = PROBLEMS[name]
    gradient, hessian = DERIVATIVES[name]
    assert problem.exact is not None
    errors = result.u.errors(problem.exact, gradient, hessian if smoothness else None)
    paper = _paper(table, n, degree, parameter)
    return {
        "table": table,
        "problem": name,
        "n": n,
        "h": 1.0 / n,
        "degree": degree,
        "smoothness": smoothness,
        "diagonal": diagonal,
        "boundary": boundary,
        "parameter": parameter,
        "iterations": result.info["iterations"],
        "stop": result.info["stop"],
        "l2": f"{errors['l2']:.4e}",
        "h1": f"{errors['h1']:.4e}",
        "h2": f"{errors['h2']:.4e}" if "h2" in errors else "",
        "smoothness_residual": f"{result.info['smoothness_residual']:.1e}",
        "unconverged_solves": result.info["unconverged_solves"],
        "paper_iterations": "" if paper[0] is None else paper[0],
        "paper_l2": "" if paper[1] is None else f"{paper[1]:.4e}",
        "paper_h1": "" if paper[2] is None else f"{paper[2]:.4e}",
        "paper_h2": "" if paper[3] is None else f"{paper[3]:.4e}",
        "time_s": f"{seconds:.2f}",
    }


FIELDS = (
    "table",
    "problem",
    "n",
    "h",
    "degree",
    "smoothness",
    "diagonal",
    "boundary",
    "parameter",
    "iterations",
    "stop",
    "l2",
    "h1",
    "h2",
    "smoothness_residual",
    "unconverged_solves",
    "paper_iterations",
    "paper_l2",
    "paper_h1",
    "paper_h2",
    "time_s",
)
TABLES = ("1", "2", "3 eps=1e-3", "3 eps=1e-2", "4 Newton", "4 BFO", "5", "6", "7")


def main() -> None:
    """Parse the command line, run the solves, write awanou_splines.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=16, help="worker processes")
    args = parser.parse_args()
    partial = HERE / "awanou_splines.partial.csv"
    rows = []
    with partial.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        with Pool(args.processes) as pool:
            for row in pool.imap_unordered(run, tasks(not args.no_mlflow)):
                writer.writerow(row)
                fh.flush()
                rows.append(row)
    # Written only after every solve, so no run sees a dirty checkout.
    rows.sort(
        key=lambda r: (
            TABLES.index(r["table"]),
            r["boundary"],
            r["diagonal"],
            -r["parameter"],
            r["degree"],
            r["n"],
        )
    )
    with (HERE / "awanou_splines.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial.unlink()


if __name__ == "__main__":
    main()
