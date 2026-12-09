"""Compare the solves of FEC0IP's Newton systems: SuperLU and GMRES (issue #159).

``C0IP(newton_solver=...)`` solves each Newton step of ``MomentNewton``
directly, SuperLU in COLAMD order with partial pivoting (``direct``, the
default), or by GMRES preconditioned by SuperLU's factors in the minimum
degree order of ``A^T + A`` without pivoting (``gmres-lu``). Two
subcommands, each solve one MLflow run in maesolvers-c0ip-<problem>, with
the commit tagged by ``maesolvers.tracking.run``:

``step PROBLEM N``
    The first Newton step of ``FEC0IP(n=N)``: from the Poisson start, at
    the first ``eps`` of the papers' schedule (``1e-2`` in 2D, ``1e-1`` in
    3D), the step Finding 6 of ``benchmarks/c0ip.md`` timed. The system is
    assembled once and solved with each ``--solvers`` entry in turn, timed
    on its own, with the server's 1-minute load average at its start and
    end. ``direct`` and ``gmres-lu`` go through
    ``C0IP(n=N, newton_solver=...).solve_linear``, the call
    ``MomentNewton.newton_step`` makes; ``gmres-ilu`` is the incomplete LU
    the issue proposed, which the scheme does not offer: SciPy's ``spilu``
    in the same order without pivoting, drop tolerance ``1e-6`` and fill
    factor ``30``, or ``gmres-ilu:DROP:FILL`` for another drop tolerance and
    fill factor, under GMRES restarted every 100 steps, at most 300, to a
    relative residual of ``1e-10``, with no fallback. Each run, named
    ``diagnostic-newton-step-<solver>-n=<N>`` (``gmres-ilu-<DROP>-<FILL>``
    for a setting of its own), logs the ordering, the
    unknowns and nonzeros, the times of the set-up, the assembly, the
    factorisation and the whole solve, the relative residual, the largest
    difference from the first solver's solution relative to its largest
    entry, and for GMRES its steps.

``run PROBLEM N``
    A whole solve of ``MomentNewton(scheme=C0IP(n=N, newton_solver=...))``
    for each of ``direct`` and ``gmres-lu``, named
    ``diagnostic-newton-run-<solver>-n=<N>``: the steps of each stage, the
    stop, the time, the load, the max error of ``evaluate``, and for
    ``gmres-lu`` the most and the total GMRES steps of a Newton step and
    the systems that fell back on the direct solve.

``--no-mlflow`` prints only. Run it on a100server from the repository root,
one thread::

    just remote-bg c0ip-step-t2 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python benchmarks/run_c0ip_newton_solve.py step T2 361
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, spilu

from maesolvers import T1, T2, T3, T9, T28, tracking
from maesolvers.fem import C0IP, MomentNewton
from maesolvers.fem import c0ip as module
from maesolvers.metrics import evaluate

PROBLEMS = {p.name: p for p in (T1, T2, T3, T9, T28)}
ORDERINGS = {
    "direct": "COLAMD",
    "gmres-lu": "MMD_AT_PLUS_A",
    "gmres-ilu": "MMD_AT_PLUS_A",
}
ILU = {"drop_tol": 1e-6, "fill_factor": 30.0, "restart": 100, "steps": 300}
"""The incomplete LU of ``gmres-ilu`` and its GMRES (not offered by C0IP)."""


def ilu_setting(solver: str) -> dict[str, float]:
    """The incomplete LU of ``gmres-ilu`` or ``gmres-ilu:DROP:FILL``, with its GMRES."""
    _, *setting = solver.split(":")
    if not setting:
        return dict(ILU)
    drop, fill = (float(value) for value in setting)
    return {**ILU, "drop_tol": drop, "fill_factor": fill}


def solver_name(solver: str) -> str:
    """A solve of ``--solvers``: ``direct``, ``gmres-lu``, ``gmres-ilu[:DROP:FILL]``."""
    kind, *setting = solver.split(":")
    if kind not in ORDERINGS or (setting and kind != "gmres-ilu"):
        raise argparse.ArgumentTypeError(f"unknown solve {solver!r}")
    try:
        ilu = ilu_setting(solver)
    except ValueError:
        raise argparse.ArgumentTypeError(f"no DROP:FILL in {solver!r}") from None
    if ilu["drop_tol"] < 0 or ilu["fill_factor"] < 1:
        raise argparse.ArgumentTypeError(f"no drop tolerance or fill in {solver!r}")
    return solver


def run_label(solver: str) -> str:
    """The solve's part of an MLflow run name: ``gmres-ilu-1e-07-60`` for a setting."""
    kind, *setting = solver.split(":")
    if not setting:
        return kind
    ilu = ilu_setting(solver)
    return f"{kind}-{ilu['drop_tol']:g}-{ilu['fill_factor']:g}"


def system(problem: Any, n: int) -> tuple[Any, sp.csc_matrix, np.ndarray, dict]:
    """The grid, the Jacobian and right-hand side of the first step, and their times."""
    scheme = C0IP(n=n)
    iteration = MomentNewton(scheme=scheme)
    start = time.perf_counter()
    grid = scheme.discretize(problem)
    x = iteration.initial_guess(problem, grid)
    moment = scheme.moment(grid)
    setup = time.perf_counter() - start
    epsilon = iteration.schedule(problem)[0]
    start = time.perf_counter()
    rhs = -(scheme.residual(grid, x) + epsilon * (moment @ x))
    jacobian = sp.csc_matrix(scheme.jacobian(grid, x) + epsilon * moment)
    assembly = time.perf_counter() - start
    facts = {
        "unknowns": grid.size,
        "nonzeros": jacobian.nnz,
        "epsilon": epsilon,
        "setup_s": setup,
        "assembly_s": assembly,
    }
    return grid, jacobian, rhs, facts


@contextmanager
def timed_factors(times: list[float]) -> Generator[None, None, None]:
    """Time each call of the scheme's unpivoted factorisation into ``times``."""
    original = module._unpivoted_lu

    def factor(matrix: sp.csc_matrix) -> Any:
        start = time.perf_counter()
        out = original(matrix)
        times.append(time.perf_counter() - start)
        return out

    setattr(module, "_unpivoted_lu", factor)  # noqa: B010 (ty: a wrapper is not the function)
    try:
        yield
    finally:
        setattr(module, "_unpivoted_lu", original)  # noqa: B010


def incomplete(
    jacobian: sp.csc_matrix, rhs: np.ndarray, ilu: dict[str, float]
) -> tuple[np.ndarray, dict]:
    """``gmres-ilu``: GMRES with SciPy's incomplete LU ``ilu``, no fallback."""
    start = time.perf_counter()
    factors = spilu(
        jacobian,
        drop_tol=ilu["drop_tol"],
        fill_factor=ilu["fill_factor"],
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    factor_s = time.perf_counter() - start
    steps = 0

    def count(_: float) -> None:
        nonlocal steps
        steps += 1

    x, _ = gmres(
        jacobian,
        rhs,
        rtol=1e-10,
        atol=0.0,
        restart=int(ilu["restart"]),
        maxiter=int(ilu["steps"] // ilu["restart"]),
        M=LinearOperator(jacobian.shape, factors.solve),
        callback=count,
        callback_type="pr_norm",
    )
    out = {"factor_s": factor_s, "factor_nonzeros": factors.L.nnz + factors.U.nnz}
    return np.asarray(x), {**out, "gmres_steps": steps}


def solve(grid: Any, n: int, solver: str, jacobian: Any, rhs: np.ndarray) -> dict:
    """Solve the step's system with one solver; time it and record its load."""
    grid.newton_reports.clear()
    factors: list[float] = []
    load_start = os.getloadavg()[0]
    start = time.perf_counter()
    extra: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught, timed_factors(factors):
        warnings.simplefilter("always")
        if solver.startswith("gmres-ilu"):
            x, extra = incomplete(jacobian, rhs, ilu_setting(solver))
        else:
            scheme = C0IP(n=n, newton_solver=solver)  # ty: ignore[invalid-argument-type]
            x = scheme.solve_linear(grid, jacobian, rhs)
    out: dict[str, Any] = {
        "x": x,
        "solve_s": time.perf_counter() - start,
        "load_start": load_start,
        "load_end": os.getloadavg()[0],
        "residual": float(np.linalg.norm(rhs - jacobian @ x) / np.linalg.norm(rhs)),
        "warnings": [str(w.message) for w in caught],
        **extra,
    }
    if factors:
        out["factor_s"] = factors[0]
    if grid.newton_reports:
        (report,) = grid.newton_reports
        out["gmres_steps"] = report["iterations"]
        out["fell_back"] = float(report["direct"])
    return out


def params_of(problem: Any, n: int, solver: str) -> dict[str, Any]:
    """The MLflow parameters of one solve."""
    kind = solver.split(":")[0]
    params: dict[str, Any] = {
        "problem": problem.name,
        "n": n,
        "solver": kind,
        "ordering": ORDERINGS[kind],
        "pivoting": "partial" if kind == "direct" else "none",
        "threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }
    if solver == "gmres-lu":
        params.update(
            gmres_restart=module.GMRES_RESTART,
            gmres_steps=module.GMRES_STEPS,
            accept=module.ACCEPT,
            newton_rtol=C0IP().newton_rtol,
        )
    if kind == "gmres-ilu":
        params.update(
            {f"ilu_{key}": value for key, value in ilu_setting(solver).items()}
        )
    return params


def log(problem: Any, name: str, params: dict, metrics: dict, tags: dict) -> None:
    """One MLflow run in maesolvers-c0ip-<problem>."""
    import mlflow

    with tracking.run(f"maesolvers-c0ip-{problem.name}", params, run_name=name):
        mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)


def step(problem: Any, n: int, solvers: list[str], mlflow: bool) -> None:
    """The ``step`` subcommand."""
    grid, jacobian, rhs, facts = system(problem, n)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in facts.items()})
    first: np.ndarray | None = None
    for solver in solvers:
        out = solve(grid, n, solver, jacobian, rhs)
        x = out.pop("x")
        first = x if first is None else first
        out["difference"] = float(np.max(np.abs(x - first)) / np.max(np.abs(first)))
        caught = out.pop("warnings")
        params = {**params_of(problem, n, solver), "reference": solvers[0]}
        print(solver, params["ordering"], out, caught, flush=True)
        if mlflow:
            tags = {"warnings": " | ".join(caught)} if caught else {}
            name = f"diagnostic-newton-step-{run_label(solver)}-n={n}"
            log(problem, name, params, {**facts, **out}, tags)


def run(problem: Any, n: int, solvers: list[str], mlflow: bool) -> None:
    """The ``run`` subcommand."""
    for solver in solvers:
        scheme = C0IP(n=n, newton_solver=solver)  # ty: ignore[invalid-argument-type]
        load_start = os.getloadavg()[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = MomentNewton(scheme=scheme).solve(problem)
        info = result.info
        metrics: dict[str, float] = {
            "time_s": info["time"],
            "load_start": load_start,
            "load_end": os.getloadavg()[0],
            "iterations": info["iterations"],
            "converged": float(info["converged"]),
            "unknowns": info["unknowns"],
            "max": evaluate(result)["max"],
        }
        solves = info.get("newton_solves", ())
        if solves:
            steps = [s["iterations"] for s in solves]
            metrics.update(
                gmres_steps_max=max(steps),
                gmres_steps_total=sum(steps),
                fell_back=sum(s["direct"] for s in solves),
            )
        stages = [
            (s["epsilon"], s["iterations"], s["converged"]) for s in info["stages"]
        ]
        print(
            solver, info["stop"], stages, metrics, len(caught), "warnings", flush=True
        )
        if mlflow:
            tags = {"stages": str(stages), "stop": info["stop"]}
            if caught:
                tags["warnings"] = " | ".join(sorted({str(w.message) for w in caught}))
            name = f"diagnostic-newton-run-{solver}-n={n}"
            log(problem, name, params_of(problem, n, solver), metrics, tags)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("step", "run"))
    parser.add_argument("problem", choices=sorted(PROBLEMS))
    parser.add_argument("n", type=int)
    parser.add_argument(
        "--solvers",
        nargs="+",
        type=solver_name,
        default=["direct", "gmres-lu"],
        help="direct, gmres-lu, gmres-ilu or gmres-ilu:DROP:FILL (step only)",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args()
    if args.command == "run" and any(s.startswith("gmres-ilu") for s in args.solvers):
        parser.error("gmres-ilu is a step of its own, not a solve of C0IP")
    command = step if args.command == "step" else run
    command(PROBLEMS[args.problem], args.n, args.solvers, not args.no_mlflow)


if __name__ == "__main__":
    main()
