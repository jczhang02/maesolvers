"""Regenerate dean_glowinski.csv: the methods of Dean-Glowinski 2006 against its Tables 1 to 8.

E. J. Dean, R. Glowinski, Comput. Methods Appl. Mech. Engrg. 195 (2006)
1344-1386 (sources.md transcribes the tables; dean_glowinski.md compares).
Every row is one solve on the paper's uniform triangulation of the unit
square (``MixedP1(n)``, ``h = 1/n``), read after a number of steps:

- the augmented Lagrangian (``AugmentedLagrangian``, ``r = 1``): Tables 1 to
  4 on T1, T32 (``R = 2``), the sphere with ``R = sqrt 2 + 0.1``
  (``T32-R1.514``, a problem of this runner) and T3; and the fourth test of
  Section 6, which prints three residual norms and no table, on
  ``det D^2 u = 1``, ``u = 0`` on the square (``DG-fourth``, also a problem
  of this runner) and on T7, the same problem mapped onto ``[-1, 1]^2``;
- the least-squares splitting (``LeastSquaresSplitting``): Tables 5 to 8 on
  T1, T32, T3 and T33, for the printed ``tau`` and number of steps.

The paper starts every test from ``-laplace u = sqrt f`` (76), (128). Its
sphere and fourth tests have concave solutions, the negatives of the
catalogue's convex ones, and ``u -> -u`` maps its iterates onto ours from
``laplace u = +sqrt f``, ``start="convex"``; on T1, T3 and T33 its start is
``start="concave"``, and those rows run from both starts.

Rules: ``fixed`` reads after the printed number of steps (and, for the
fourth test, after each of ``FOURTH_STEPS``); ``tol`` stops on (93),
``||D^2_h psi - p||_h <= 10^-6``, as Remark 6.1 does at ``h = 1/32`` for
Tables 2 and 3; ``gap`` stops the least-squares splitting at the first
``||D^2_h psi - p||_h <= 10^-3`` (at most 1000 steps), the rule Table 7
appears to follow.

Each row holds the lumped norm (68)-(70) of the error over the interior
vertices (the paper's), the L^2 norm of the P1 function's error by
quadrature, the paper's second column ``||D^2_h psi - p||_h``, the residual
``||det D^2_h psi - f||_h``, the share of interior vertices where
``D^2_h psi`` is not positive semidefinite, the printed values and the
commit. Each solve is one MLflow run in ``maesolvers-dean_glowinski-<problem>``
with one metric step per read. Run it on a100server from the repository
root::

    just remote-bg dean-glowinski env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python benchmarks/run_dean_glowinski.py --processes 24

``--checks`` writes dean_glowinski_checks.csv instead, two checks of the
findings, each solve an MLflow run named ``check <label>``: the fourth test
on ``DG-fourth`` read at 2000 steps, with the subdomain norms over the open
and the closed squares; and the least-squares splitting on Tables 5, 7 and 8
from both starts under its own stopping rule (``rate``,
``||psi^{n+1} - psi^n||_h / tau <= 10^-6``, at most ``RATE_CAP`` steps).
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import (
    T1,
    T3,
    T7,
    T32,
    T33,
    AugmentedLagrangian,
    Box,
    Dirichlet,
    LeastSquaresSplitting,
    MixedP1,
    Problem,
    tracking,
)
from maesolvers.core.solver import IterativeSolver

HERE = Path(__file__).parent

_R = np.sqrt(2.0) + 0.1


def _sphere(x: np.ndarray) -> np.ndarray:
    return -np.sqrt(_R**2 - np.sum(x**2, axis=-1))


def _sphere_f(x: np.ndarray) -> np.ndarray:
    return _R**2 / (_R**2 - np.sum(x**2, axis=-1)) ** 2


SPHERE = Problem(
    "T32-R1.514",
    Box((0.0, 0.0), (1.0, 1.0)),
    _sphere_f,
    Dirichlet(_sphere),
    exact=_sphere,
    note="T32 with R = sqrt 2 + 0.1 (Dean-Glowinski 2006, Table 3): the convex "
    "-sqrt(R^2 - |x|^2). A problem of this runner.",
)


def _one(x: np.ndarray) -> np.ndarray:
    return np.ones(x.shape[:-1])


def _zero(x: np.ndarray) -> np.ndarray:
    return np.zeros(x.shape[:-1])


FOURTH = Problem(
    "DG-fourth",
    Box((0.0, 0.0), (1.0, 1.0)),
    _one,
    Dirichlet(_zero),
    note="det D^2 u = 1, u = 0 on the unit square, which has no classical "
    "solution (Dean-Glowinski 2006, problem (1), the fourth test of Section 6), "
    "convex here. The affine image of T7: u(y) = (u_T7(2 y - 1) - 1) / 4. A "
    "problem of this runner.",
)

PROBLEMS = {p.name: p for p in (T1, T3, T7, T32, T33, SPHERE, FOURTH)}

# Each table: (n, r or tau) -> (steps, ||psi - psi_h||_h, ||D^2_h psi_h - p_h||_h).
PAPER: dict[str, dict[tuple[int, float], tuple[int, float, float]]] = {
    "1": {  # T1, augmented Lagrangian, r = 1, "after 100 iterations"
        (32, 1.0): (100, 2.6e-5, 2.8e-5),
        (64, 1.0): (100, 6.7e-6, 4.1e-5),
        (128, 1.0): (100, 1.8e-6, 4.8e-5),
    },
    "2": {  # T32, R = 2: (93) at h = 1/32, its 78 steps at 1/64 and 1/128
        (32, 1.0): (78, 4.45e-6, 9.48e-7),
        (64, 1.0): (78, 1.14e-6, 1.35e-6),
        (128, 1.0): (78, 2.97e-7, 1.58e-6),
    },
    "3": {  # T32, R = sqrt 2 + 0.1: likewise, 117 steps
        (32, 1.0): (117, 2.20e-5, 9.68e-7),
        (64, 1.0): (117, 5.51e-6, 1.54e-6),
        (128, 1.0): (117, 1.37e-6, 2.04e-6),
    },
    "4": {  # T3, "after 160 iterations"
        (32, 1.0): (160, 5.56e-5, 9.91e-7),
        (64, 1.0): (160, 1.50e-5, 1.60e-6),
        (128, 1.0): (160, 3.94e-6, 2.02e-6),
    },
    "5": {  # T1, least squares
        (32, 0.01): (286, 0.5704e-2, 0.1217e-2),
        (32, 0.005): (540, 0.2705e-2, 0.2553e-2),
        (32, 0.0025): (1373, 0.3110e-2, 0.1917e-3),
        (64, 0.01): (357, 0.2720e-2, 0.1212e-2),
        (64, 0.005): (983, 0.7775e-3, 0.1059e-3),
        (64, 0.0025): (1272, 0.6096e-3, 0.9992e-4),
    },
    "6": {  # T32, R = 2, least squares
        (32, 0.5): (76, 0.5556e-5, 0.1535e-6),
        (32, 1.0): (54, 0.4993e-5, 0.6684e-7),
        (32, 2.0): (41, 0.4735e-5, 0.5820e-7),
        (32, 4.0): (36, 0.4531e-5, 0.5174e-7),
        (32, 16.0): (34, 0.4472e-5, 0.6276e-8),
        (64, 0.5): (82, 0.2243e-5, 0.7264e-7),
        (64, 1.0): (59, 0.1649e-5, 0.3679e-7),
        (64, 2.0): (44, 0.1379e-5, 0.4430e-7),
        (64, 4.0): (42, 0.1185e-5, 0.1099e-7),
        (64, 16.0): (39, 0.1109e-5, 0.9690e-8),
        (128, 0.5): (90, 0.1420e-5, 0.5980e-7),
        (128, 1.0): (51, 0.8171e-6, 0.7564e-6),
        (128, 2.0): (52, 0.5404e-6, 0.1580e-7),
        (128, 4.0): (49, 0.3582e-6, 0.1506e-7),
        (128, 16.0): (41, 0.2664e-6, 0.8856e-8),
    },
    "7": {  # T3, least squares
        (32, 0.05): (291, 0.8956e-2, 0.9965e-3),
        (32, 0.025): (306, 0.4862e-2, 0.9970e-3),
        (32, 0.0125): (570, 0.3064e-2, 0.9957e-3),
        (64, 0.05): (1000, 0.6048e-2, 0.2093e-2),
        (64, 0.025): (470, 0.2710e-2, 0.9939e-3),
        (64, 0.0125): (350, 0.1363e-2, 0.9981e-3),
    },
    "8": {  # T33, least squares
        (32, 0.02): (265, 0.3991e-2, 0.1857e-2),
        (32, 0.01): (368, 0.2527e-2, 0.3035e-2),
        (32, 0.005): (821, 0.2062e-2, 0.6453e-3),
        (64, 0.02): (337, 0.1720e-2, 0.2840e-2),
        (64, 0.01): (477, 0.5778e-3, 0.3399e-3),
        (64, 0.005): (1096, 0.3455e-3, 0.8880e-4),
    },
}

# The fourth test, h = 1/32, 1/64, 1/128: ||D^2_h psi - p||_h on Omega,
# Omega_1 = (1/8, 7/8)^2 and Omega_2 = (1/4, 3/4)^2 (Section 6, after Table 4).
FOURTH_PAPER = {
    32: (1.8e-2, 2.7e-4, 4.4e-5),
    64: (3.3e-2, 4.1e-4, 4.9e-5),
    128: (4.2e-2, 4.9e-4, 5.1e-5),
}
FOURTH_STEPS = (
    100,
    200,
    300,
    500,
    700,
    1000,
    1500,
    2000,
    2500,
    3000,
    4000,
    5000,
    7000,
    10000,
)
"""The step counts at which the fourth test is read; the paper prints none."""

TABLE_PROBLEMS = {
    "1": "T1",
    "2": "T32",
    "3": "T32-R1.514",
    "4": "T3",
    "5": "T1",
    "6": "T32",
    "7": "T3",
    "8": "T33",
}

TOL = 1e-6
"""(93), the augmented Lagrangian's stopping rule at h = 1/32 in Tables 2 and 3."""

GAP = 1e-3
"""The least-squares gap at which Table 7 appears to stop."""

CAP = 1000
"""The most steps of a ``tol`` or ``gap`` row; Table 7 stops at 1000 once."""

RATE_CAP = 20000
"""The most steps of a ``rate`` row of the checks."""

FIELDS = (
    "table",
    "method",
    "problem",
    "n",
    "parameter",
    "start",
    "rule",
    "steps",
    "paper_steps",
    "l2",
    "paper_l2",
    "l2_quadrature",
    "gap",
    "paper_gap",
    "gap_omega1",
    "paper_gap_omega1",
    "gap_omega2",
    "paper_gap_omega2",
    "residual",
    "nonconvex_fraction",
    "multiplier",
    "change",
    "max_error",
    "centre",
    "time",
    "commit",
)
"""The columns of dean_glowinski.csv."""

CHECK_FIELDS = (
    "table",
    "method",
    "problem",
    "n",
    "parameter",
    "start",
    "rule",
    "steps",
    "paper_steps",
    "l2",
    "paper_l2",
    "gap",
    "paper_gap",
    "gap_omega1",
    "gap_omega1_closed",
    "paper_gap_omega1",
    "gap_omega2",
    "gap_omega2_closed",
    "paper_gap_omega2",
    "residual",
    "nonconvex_fraction",
    "change",
    "rate",
    "centre",
    "time",
    "commit",
)
"""The columns of dean_glowinski_checks.csv."""


@dataclass(frozen=True)
class Case:
    """One solve, read after each of ``checkpoints`` steps (``rule="fixed"``) or where it stops."""

    table: str
    method: str  # "AL" or "LS"
    problem: str
    n: int
    parameter: float  # r or tau
    start: str
    rule: str = "fixed"  # "fixed", "tol", "gap" or "rate"
    checkpoints: tuple[int, ...] = ()
    check: bool = False


def cases() -> list[Case]:
    """Every solve of the receipt, the longest first."""
    out: list[Case] = []
    for table in ("1", "2", "3", "4"):
        problem = TABLE_PROBLEMS[table]
        # The paper's start is concave; on the spheres, mirrored, it is convex.
        starts = ("concave", "convex") if table in ("1", "4") else ("convex",)
        for (n, r), (steps, _, _) in PAPER[table].items():
            for start in starts:
                out.append(Case(table, "AL", problem, n, r, start, "fixed", (steps,)))
            if table in ("2", "3"):
                out.append(Case(table, "AL", problem, n, r, "convex", "tol"))
    for n in FOURTH_PAPER:
        for problem in ("DG-fourth", "T7"):
            out.append(
                Case("fourth", "AL", problem, n, 1.0, "convex", "fixed", FOURTH_STEPS)
            )
    for table in ("5", "6", "7", "8"):
        problem = TABLE_PROBLEMS[table]
        starts = ("convex",) if table == "6" else ("concave", "convex")
        for (n, tau), (steps, _, _) in PAPER[table].items():
            for start in starts:
                out.append(Case(table, "LS", problem, n, tau, start, "fixed", (steps,)))
            if table == "7":
                out.append(Case(table, "LS", problem, n, tau, "concave", "gap"))
    return sorted(out, key=_cost)


def checks() -> list[Case]:
    """Every solve of the checks, the longest first."""
    out = [
        Case("fourth", "AL", "DG-fourth", n, 1.0, "convex", "fixed", (2000,), True)
        for n in FOURTH_PAPER
    ]
    for table in ("5", "7", "8"):
        for n, tau in PAPER[table]:
            for start in ("concave", "convex"):
                out.append(
                    Case(
                        table,
                        "LS",
                        TABLE_PROBLEMS[table],
                        n,
                        tau,
                        start,
                        "rate",
                        (),
                        True,
                    )
                )
    return sorted(out, key=_cost)


def _cost(case: Case) -> int:
    cap = RATE_CAP if case.rule == "rate" else CAP
    return -case.n * case.n * max(case.checkpoints or (cap,))


def solver(case: Case) -> IterativeSolver:
    """The solver of one case: ``tol`` and ``max_iter`` from its rule.

    The ``gap`` rule is not the least-squares splitting's measure; :func:`run`
    checks it after each step.
    """
    if case.rule == "fixed":
        tol, max_iter = 0.0, max(case.checkpoints)
    elif case.rule == "rate":
        tol, max_iter = TOL, RATE_CAP
    else:
        tol, max_iter = (TOL if case.rule == "tol" else 0.0), CAP
    mixed = MixedP1(n=case.n)
    start: Any = case.start
    if case.method == "AL":
        return AugmentedLagrangian(
            mixed=mixed, r=case.parameter, max_iter=max_iter, tol=tol, start=start
        )
    return LeastSquaresSplitting(
        mixed=mixed, tau=case.parameter, max_iter=max_iter, tol=tol, start=start
    )


def l2_quadrature(
    grid: Any, u: np.ndarray, exact: Callable[[np.ndarray], np.ndarray]
) -> float:
    """The L^2 norm of the P1 function's error, by a degree-8 rule on each triangle."""
    import skfem

    basis = skfem.Basis(grid.basis.mesh, skfem.ElementTriP1(), intorder=8)
    dofs = np.zeros(basis.N)
    dofs[np.asarray(basis.nodal_dofs)[0]] = u

    @skfem.Functional
    def square(w: Any) -> Any:
        return (w["uh"] - exact(np.moveaxis(np.asarray(w.x), 0, -1))) ** 2

    return float(np.sqrt(square.assemble(basis, uh=basis.interpolate(dofs))))


def _inner_norm(
    grid: Any, values: np.ndarray, margin: float, box: Box, closed: bool = False
) -> float:
    """The lumped norm over the interior vertices ``margin`` of the side away from the boundary.

    ``closed`` counts the vertices on the inner square's sides too, with
    their full weights.
    """
    lo, hi = np.asarray(box.lo), np.asarray(box.hi)
    side = hi - lo
    x = grid.vertices[grid.interior]
    slack = (1e-9 if closed else -1e-9) * side
    inside = np.all(
        (x > lo + margin * side - slack) & (x < hi - margin * side + slack), axis=1
    )
    squares = np.sum(values[inside] ** 2, axis=(1, 2))
    return float(np.sqrt(np.sum(grid.weights[inside] * squares)))


def measure(case: Case, problem: Problem, grid: Any, state: Any) -> dict[str, float]:
    """The row's numbers for one iterate."""
    hessian = grid.hessian(state.u)
    gap = hessian - (state.p if case.method == "AL" else state.half)
    out = {
        "gap": grid.norm(gap),
        "residual": grid.norm(np.linalg.det(hessian) - grid.f),
        "nonconvex_fraction": float(np.mean(np.linalg.eigvalsh(hessian)[:, 0] < 0.0)),
    }
    if case.method == "AL":
        out["multiplier"] = grid.norm(state.multiplier)
    if problem.exact is not None:
        error = state.u - problem.exact(grid.vertices)
        out["l2"] = grid.norm(error[grid.interior])  # zero on the boundary
        out["l2_quadrature"] = l2_quadrature(grid, state.u, problem.exact)
        out["max_error"] = float(np.max(np.abs(error)))
    if case.table == "fourth":
        domain = problem.domain
        assert isinstance(domain, Box)
        # T7 has twice the side: its lumped norms of the same Hessians are
        # twice those on the unit square, and its u is 4 u + 1.
        scale = 0.5 if problem.name == "T7" else 1.0
        out["gap"] *= scale
        out["gap_omega1"] = scale * _inner_norm(grid, gap, 1 / 8, domain)
        out["gap_omega2"] = scale * _inner_norm(grid, gap, 1 / 4, domain)
        if case.check:
            for name, margin in (("gap_omega1", 1 / 8), ("gap_omega2", 1 / 4)):
                closed = _inner_norm(grid, gap, margin, domain, closed=True)
                out[f"{name}_closed"] = scale * closed
        centre = np.mean([domain.lo, domain.hi], axis=0)
        k = int(np.argmin(np.sum((grid.vertices - centre) ** 2, axis=1)))
        out["centre"] = float(state.u[k])
    return out


def run(case: Case) -> list[dict[str, Any]]:
    """Solve one case, log it to MLflow and return its rows, one per read."""
    import mlflow

    problem = PROBLEMS[case.problem]
    tags = tracking.git_tags()
    commit = tags["mlflow.source.git.commit"]
    if tags["git.dirty"] != "false":
        commit += "+dirty"
    method = solver(case)
    label = (
        f"{'check ' if case.check else ''}table={case.table} {case.method} n={case.n} "
        f"param={case.parameter:g} start={case.start} rule={case.rule}"
    )
    paper = PAPER.get(case.table, {}).get((case.n, case.parameter))
    rows: list[dict[str, Any]] = []
    with tracking.run(
        f"maesolvers-dean_glowinski-{problem.name}",
        {**tracking.flatten(method.hparams), "table": case.table, "rule": case.rule},
        run_name=label,
    ):
        began = time.perf_counter()
        context = method.setup(problem)
        grid = context.grid
        state = method.initial_guess(problem, context)
        reads = set(case.checkpoints)
        for steps in range(1, method.max_iter + 1):
            previous = state.u
            stepped = method.step(problem, context, state)
            assert stepped is not None
            state, value = stepped
            if case.rule == "gap":
                stop = grid.norm(grid.hessian(state.u) - state.half) <= GAP
            else:
                stop = method.converged(problem, context, value)
            if not (steps in reads or stop or steps == method.max_iter):
                continue
            numbers = measure(case, problem, grid, state)
            numbers["change"] = grid.norm((state.u - previous)[grid.interior])
            if case.method == "LS":
                numbers["rate"] = numbers["change"] / case.parameter
            row: dict[str, Any] = {
                "table": case.table,
                "method": case.method,
                "problem": problem.name,
                "n": case.n,
                "parameter": case.parameter,
                "start": case.start,
                "rule": case.rule,
                "steps": steps,
                "paper_steps": paper[0] if paper else None,
                "paper_l2": paper[1] if paper else None,
                "paper_gap": paper[2] if paper else None,
                "time": time.perf_counter() - began,
                "commit": commit,
                **numbers,
            }
            if case.table == "fourth":
                row["paper_gap"], row["paper_gap_omega1"], row["paper_gap_omega2"] = (
                    FOURTH_PAPER[case.n]
                )
            rows.append(row)
            mlflow.log_metrics(
                {k: v for k, v in numbers.items() if np.isfinite(v)}, step=steps
            )
            if stop:
                break
    print(
        label,
        " | ".join(
            f"steps {r['steps']} l2 {r.get('l2', float('nan')):.4e} gap {r['gap']:.4e}"
            for r in rows
        ),
        flush=True,
    )
    return rows


ORDER = ("1", "2", "3", "4", "fourth", "5", "6", "7", "8")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, run every case and write dean_glowinski.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument(
        "--checks", action="store_true", help="run the checks, not the tables"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="the CSV to write (dean_glowinski.csv, or dean_glowinski_checks.csv)",
    )
    args = parser.parse_args(argv)
    fields = CHECK_FIELDS if args.checks else FIELDS
    out = args.out or HERE / (
        "dean_glowinski_checks.csv" if args.checks else "dean_glowinski.csv"
    )
    todo = checks() if args.checks else cases()
    with ProcessPoolExecutor(args.processes, mp_context=get_context("spawn")) as pool:
        table = [row for rows in pool.map(run, todo) for row in rows]
    table.sort(
        key=lambda r: (
            ORDER.index(r["table"]),
            r["problem"],
            r["n"],
            -r["parameter"],
            r["start"],
            r["rule"],
            r["steps"],
        )
    )
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in table:
            writer.writerow({k: row.get(k) for k in fields})


if __name__ == "__main__":
    main()
