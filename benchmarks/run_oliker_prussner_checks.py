"""Rerun the Oliker-Prussner diagnostics that oliker_prussner.md and the method doc cite.

Each check first ran as a scratch script outside the repository, and the
docs cited only its log (issue #138). Here each runs through the public
parts and logs one MLflow run per configuration, named
``diagnostic-<check> ...``, in ``maesolvers-oliker_prussner-<problem>``:

``poisson-start`` (was ``op-check2b.log``)
    The preset ``OlikerPrussnerNewton`` on T1, T2, T20 and T8 at n = 32, 64
    and 128: Newton from the Poisson start, with the fallback where it
    stops; its rounds of Newton steps and of runs, the max error, the
    seconds.
``above`` (was ``op-check3.log``)
    T2 at n = 32 and 64: the unknowns where the Poisson start lies above its
    envelope, where its residual is largest, how many unknowns are strict;
    then plain ``Newton`` from it, at most 80 steps, with ``jacobian_floor``
    1e-3, 1e-2, 1e-1 and 1, one run each.
``fallback`` (was ``op-check5b.log``)
    The preset on T8, T1 and T2 at n = 256.
``flat-disk`` (was ``op-check6.log``)
    T20 at n = 32 and 64: 40 runs of local solves from the Poisson start;
    after each run, the unknowns that are not strict (all have a positive
    mass, since a node of mass 0 counts as strict), their distance from the
    centre of the disk where f = 0, their f, and their measure over their
    mass: metrics ``run_<name>`` at step m, and their extremes over the 40
    runs without the prefix.
``slivers`` (was ``op-degen6.log``)
    Faces of zero area in ``lower_hull`` of values flat up to noise of
    1e-13 on the lattices of n = 4, 6, 8, 12 and 16 cells of the unit
    square, seeds 0 to 199, three shapes: 3000 cases, one run in
    ``maesolvers-oliker_prussner-slivers``.
``crossing`` (oliker_prussner.md, Finding 8)
    For each of the paper's examples and both neighbour rules, the first
    run whose update falls below 5e-6, ours (Table 2's m) and ours scaled to
    the paper's last printed update of Table 1, which stands in for the
    paper's own curve; and the same run on the paper's curve extrapolated
    from its last two printed updates alone.

Every timed configuration logs the 1-minute load average at its start and
end (``load_start``, ``load_end``), the number ``uptime`` prints. Nothing
is written to the checkout. Run one check per call on a100server, from the
repository root, as the receipt's runs did (``--processes 3`` for
``poisson-start`` and ``fallback``)::

    just remote-bg w4-oliker-prussner-poisson-start env OMP_NUM_THREADS=1 \\
        MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python benchmarks/run_oliker_prussner_checks.py poisson-start --processes 3
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from multiprocessing import get_context
from typing import Any

import numpy as np
import scipy
from run_oliker_prussner import (
    EXAMPLES,
    RUNS,
    STOP,
    TABLE1,
    TABLE2,
    Adjacency,
    first_algorithm,
    scheme_for,
)

from maesolvers import (
    T1,
    T2,
    T8,
    T20,
    Box,
    Newton,
    OlikerPrussner,
    OlikerPrussnerNewton,
    Problem,
    tracking,
)
from maesolvers.classical.oliker_prussner import lattice_nodes, lower_hull
from maesolvers.metrics import evaluate

PROBLEMS: dict[str, Problem] = {"T1": T1, "T2": T2, "T20": T20, "T8": T8}

FLOORS = (1e-3, 1e-2, 1e-1, 1.0)
"""The ``jacobian_floor`` values of ``above``."""

FLAT_RUNS = 40
"""Runs of ``flat-disk``."""

DISK_CENTRE = np.array([0.5, 0.5])
"""The centre of T20's disk where ``f = 0``."""

SLIVER = 1e-10
"""A face has zero area when ``|det| <= SLIVER |e1| |e2|`` for two of its edges."""


def load() -> float:
    """Return the 1-minute load average, the first number ``uptime`` prints."""
    return os.getloadavg()[0]


def experiment(problem: str) -> str:
    """Return the MLflow experiment of a problem, ``maesolvers-oliker_prussner-<problem>``."""
    return f"maesolvers-oliker_prussner-{problem}"


def numeric(row: Mapping[str, Any]) -> dict[str, float]:
    """The numbers of a row, booleans as 0 or 1, for ``mlflow.log_metrics``."""
    return {k: float(v) for k, v in row.items() if isinstance(v, (int, float))}


def log_steps(steps: Mapping[str, Sequence[float]]) -> None:
    """Log per-step metrics to the active MLflow run, step 1 first, the finite ones."""
    import mlflow
    from mlflow.entities import Metric

    run = mlflow.active_run()
    assert run is not None
    stamp = int(time.time() * 1000)
    metrics = [
        Metric(key, float(value), stamp, step)
        for key, values in steps.items()
        for step, value in enumerate(values, start=1)
        if math.isfinite(value)
    ]
    for lo in range(0, len(metrics), 1000):
        mlflow.MlflowClient().log_batch(
            run.info.run_id, metrics=metrics[lo : lo + 1000]
        )


def preset(problem: str, n: int, check: str, logged: bool) -> dict[str, Any]:
    """Solve ``problem`` with ``OlikerPrussnerNewton(n=n)`` and report its rounds."""
    solver = OlikerPrussnerNewton(n=n)
    callbacks = [tracking.MLflowLogger()] if logged else []

    def solve() -> dict[str, Any]:
        start = load()
        tic = time.perf_counter()
        result = solver.solve(PROBLEMS[problem], callbacks=callbacks)
        seconds = time.perf_counter() - tic
        info = result.info
        row = {
            "check": check,
            "problem": problem,
            "n": n,
            "unknowns": int(info.get("unknowns", -1)),
            "converged": bool(info["converged"]),
            "newton_rounds": tuple(info["newton_rounds"]),
            "fallback_sweeps": tuple(info["fallback_sweeps"]),
            "max": float(evaluate(result)["max"]),
            "seconds": seconds,
            "load_start": start,
            "load_end": load(),
        }
        if logged:
            import mlflow

            mlflow.log_params(
                {
                    "check": check,
                    "newton_rounds": str(row["newton_rounds"]),
                    "fallback_sweeps": str(row["fallback_sweeps"]),
                }
            )
            metrics = {
                "seconds": seconds,
                "load_start": start,
                "load_end": row["load_end"],
                "unknowns": row["unknowns"],
            }
            metrics.update(
                {f"newton_round_{k}": v for k, v in enumerate(row["newton_rounds"], 1)}
            )
            metrics.update(
                {
                    f"fallback_runs_{k}": v
                    for k, v in enumerate(row["fallback_sweeps"], 1)
                }
            )
            mlflow.log_metrics(metrics)
        return row

    if not logged:
        return solve()
    with tracking.run(experiment(problem), run_name=f"diagnostic-{check} n={n}"):
        return solve()


def poisson_start(problem: str, n: int, logged: bool) -> dict[str, Any]:
    """``poisson-start``: the preset on one problem and lattice."""
    return preset(problem, n, "poisson-start", logged)


def fallback(problem: str, n: int, logged: bool) -> dict[str, Any]:
    """``fallback``: the preset on one problem at n = 256."""
    return preset(problem, n, "fallback", logged)


def newton_from_start(n: int, floor: float, logged: bool) -> dict[str, Any]:
    """Plain ``Newton`` on T2 from the Poisson start, with one ``jacobian_floor``."""
    solver = Newton(scheme=OlikerPrussner(n=n, jacobian_floor=floor), max_iter=80)
    callbacks = [tracking.MLflowLogger()] if logged else []

    def solve() -> dict[str, Any]:
        start = load()
        tic = time.perf_counter()
        result = solver.solve(T2, callbacks=callbacks)
        seconds = time.perf_counter() - tic
        row = {
            "check": "above",
            "problem": "T2",
            "n": n,
            "jacobian_floor": floor,
            "converged": bool(result.info["converged"]),
            "iterations": int(result.info["iterations"]),
            "max": float(evaluate(result)["max"]),
            "seconds": seconds,
            "load_start": start,
            "load_end": load(),
        }
        if logged:
            import mlflow

            mlflow.log_param("check", "above")
            mlflow.log_metrics(
                {"seconds": seconds, "load_start": start, "load_end": row["load_end"]}
            )
        return row

    if not logged:
        return solve()
    name = f"diagnostic-above n={n} jacobian_floor={floor:g}"
    with tracking.run(experiment("T2"), run_name=name):
        return solve()


def above(n: int, logged: bool) -> list[dict[str, Any]]:
    """``above``: where T2's Poisson start lies above its envelope, then Newton."""
    scheme = OlikerPrussner(n=n)
    grid = scheme.discretize(T2)
    start = Newton(scheme=scheme).initial_guess(T2, grid)
    up = scheme.envelope(grid, start) < start - 1e-14
    residual = scheme.residual(grid, start)
    worst = int(np.argmax(np.abs(residual)))
    where = grid.nodes[grid.unknown[up]]
    row: dict[str, Any] = {
        "check": "above",
        "problem": "T2",
        "n": n,
        "unknowns": len(start),
        "above": int(up.sum()),
        "above_x1_min": float(where[:, 0].min()) if up.any() else math.nan,
        "above_x2_min": float(where[:, 1].min()) if up.any() else math.nan,
        "residual_max": float(abs(residual[worst])),
        "residual_at_max": float(residual[worst]),
        "f_at_max": float(grid.f[worst]),
        "x1_at_max": float(grid.nodes[grid.unknown[worst], 0]),
        "x2_at_max": float(grid.nodes[grid.unknown[worst], 1]),
        "strict": int(np.sum(scheme.strict(grid, start))),
    }
    if logged:
        with tracking.run(
            experiment("T2"),
            params={"check": "above", "problem": "T2", "n": n},
            run_name=f"diagnostic-above n={n}",
        ):
            import mlflow

            mlflow.log_metrics(numeric(row))
    return [row] + [newton_from_start(n, floor, logged) for floor in FLOORS]


def flat_disk(n: int, logged: bool) -> dict[str, Any]:
    """``flat-disk``: the unknowns of T20 that runs from the Poisson start leave flat."""
    scheme = OlikerPrussner(n=n)
    grid = scheme.discretize(T20)
    v = Newton(scheme=scheme).initial_guess(T20, grid)
    radius = np.linalg.norm(grid.nodes[grid.unknown] - DISK_CENTRE, axis=1)
    steps: dict[str, list[float]] = {
        key: []
        for key in (
            "nonstrict",
            "radius_min",
            "radius_max",
            "f_min",
            "f_max",
            "measure_over_mass_max",
            "massless_with_measure",
        )
    }
    begin, tic = load(), time.perf_counter()
    for _ in range(FLAT_RUNS):
        v = scheme.sweep(grid, v)
        flat = ~scheme.strict(grid, v)
        measure = scheme.measure(grid, v)
        massless = grid.masses == 0.0
        steps["nonstrict"].append(int(flat.sum()))
        steps["massless_with_measure"].append(int(np.sum(massless & (measure > 0.0))))
        # inf and -inf, not logged, after a run that leaves every unknown strict
        ratio = measure[flat] / grid.masses[flat]
        for key, values in (
            ("radius", radius[flat]),
            ("f", grid.f[flat]),
            ("measure_over_mass", ratio),
        ):
            if key != "measure_over_mass":
                steps[f"{key}_min"].append(float(np.min(values, initial=np.inf)))
            steps[f"{key}_max"].append(float(np.max(values, initial=-np.inf)))
    seconds = time.perf_counter() - tic
    row = {
        "check": "flat-disk",
        "problem": "T20",
        "n": n,
        "unknowns": len(v),
        "runs": FLAT_RUNS,
        "nonstrict_min": min(steps["nonstrict"]),
        "nonstrict_max": max(steps["nonstrict"]),
        "radius_min": min(steps["radius_min"]),
        "radius_max": max(steps["radius_max"]),
        "f_min": min(steps["f_min"]),
        "f_max": max(steps["f_max"]),
        "measure_over_mass_max": max(steps["measure_over_mass_max"]),
        "massless_with_measure_max": max(steps["massless_with_measure"]),
        "seconds": seconds,
        "load_start": begin,
        "load_end": load(),
    }
    if logged:
        with tracking.run(
            experiment("T20"),
            params={"check": "flat-disk", "problem": "T20", "n": n, "runs": FLAT_RUNS},
            run_name=f"diagnostic-flat-disk n={n}",
        ):
            import mlflow

            mlflow.log_metrics(numeric(row))
            log_steps({f"run_{key}": values for key, values in steps.items()})
    print(f"flat-disk n={n} nonstrict per run {steps['nonstrict']}", flush=True)
    return row


def slivers(logged: bool) -> dict[str, Any]:
    """``slivers``: faces of zero area in the lower hull of nearly flat values."""
    sizes = (4, 6, 8, 12, 16)
    shapes: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "diag": lambda x: np.maximum(0.0, x[:, 0] + x[:, 1] - 1.0),
        "flat": lambda x: np.zeros(len(x)),
        "bowl-flat": lambda x: np.maximum(0.0, np.abs(x - 0.5).sum(axis=1) - 0.25),
    }
    square = Box((0.0, 0.0), (1.0, 1.0))
    hits = {(n, shape): 0 for n in sizes for shape in shapes}
    cases = 0
    for n in sizes:
        x, boundary = lattice_nodes(square, n)
        for seed in range(200):
            rng = np.random.default_rng(seed)
            for shape, base in shapes.items():
                z = base(x) + 1e-13 * rng.standard_normal(len(x))
                with np.errstate(all="ignore"):
                    hull = lower_hull(x, z, boundary)
                c = x[hull.triangles]
                e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
                det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                size = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
                cases += 1
                if np.any(np.abs(det) <= SLIVER * size):
                    hits[n, shape] += 1
                    if sum(hits.values()) <= 8:
                        print(f"n {n} seed {seed} {shape}", flush=True)
    row: dict[str, Any] = {
        "check": "slivers",
        "cases": cases,
        "hits": sum(hits.values()),
    }
    row.update({f"hits_n{n}_{shape}": k for (n, shape), k in hits.items()})
    if logged:
        with tracking.run(
            experiment("slivers"),
            params={"check": "slivers", "scipy": scipy.__version__, "noise": 1e-13},
            run_name="diagnostic-slivers",
        ):
            import mlflow

            mlflow.log_metrics(numeric(row))
    return row


def crossing(example: str, adjacency: Adjacency, logged: bool) -> dict[str, Any]:
    """``crossing``: when the update falls below STOP, ours, scaled and the paper's."""
    problem, _ = EXAMPLES[example]
    scheme, _ = scheme_for(example, adjacency, "exact")
    grid = scheme.discretize(problem)
    runs = [scheme.initial(grid), *first_algorithm(scheme, grid, RUNS)]
    updates = np.array([float(np.max(np.abs(b - a))) for a, b in pairwise(runs)])

    def first_below(values: np.ndarray) -> int:
        """The first run whose (scaled) update is below STOP, 0 if none is."""
        below = values < STOP
        return int(np.argmax(below)) + 1 if below.any() else 0

    printed = TABLE1[example]
    last, before = sorted(printed)[-1], sorted(printed)[-2]
    paper = printed[last][0]
    unit = 10.0 ** math.floor(math.log10(paper) - 1)  # the last printed digit
    scale = paper / updates[last - 1]
    rate = (printed[before][0] / paper) ** (1.0 / (last - before))
    row = {
        "check": "crossing",
        "example": example,
        "problem": problem.name,
        "adjacency": adjacency,
        "m": first_below(updates),
        "m_scaled": first_below(scale * updates),
        "m_scaled_low": first_below((paper - unit / 2) / updates[last - 1] * updates),
        "m_scaled_high": first_below((paper + unit / 2) / updates[last - 1] * updates),
        "m_extrapolated": last
        + math.floor(math.log(paper / STOP) / math.log(rate))
        + 1,
        "paper_m": TABLE2[example][0],
        "ratio_last": float(updates[last - 1] / paper),
        "last_printed": last,
    }
    if logged:
        with tracking.run(
            experiment(problem.name),
            params={
                "check": "crossing",
                "example": example,
                "adjacency": adjacency,
                "masses": "exact",
            },
            run_name=f"diagnostic-crossing {example} adjacency={adjacency}",
        ):
            import mlflow

            mlflow.log_metrics(numeric(row))
    return row


def configurations(check: str) -> list[tuple[Callable[..., Any], tuple[Any, ...]]]:
    """The calls of a check, one per configuration."""
    if check == "poisson-start":
        return [(poisson_start, (p, n)) for n in (32, 64, 128) for p in PROBLEMS]
    if check == "fallback":
        return [(fallback, (p, 256)) for p in ("T2", "T1", "T8")]
    if check == "above":
        return [(above, (n,)) for n in (32, 64)]
    if check == "flat-disk":
        return [(flat_disk, (n,)) for n in (32, 64)]
    if check == "slivers":
        return [(slivers, ())]
    adjacencies: tuple[Adjacency, ...] = ("edges", "triangulation")
    return [(crossing, (e, a)) for e in EXAMPLES for a in adjacencies]


def call(task: tuple[Callable[..., Any], tuple[Any, ...]], logged: bool) -> Any:
    """Run one configuration."""
    function, args = task
    return function(*args, logged)


def main() -> None:
    """Parse the command line and run one check, printing a line per configuration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "check",
        choices=(
            "poisson-start",
            "above",
            "fallback",
            "flat-disk",
            "slivers",
            "crossing",
        ),
    )
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args()
    logged = not args.no_mlflow
    tasks = configurations(args.check)
    print(f"{args.check}: {len(tasks)} configurations, load {load():.2f}", flush=True)
    if args.processes > 1:
        with ProcessPoolExecutor(
            args.processes, mp_context=get_context("spawn")
        ) as pool:
            outputs = list(pool.map(call, tasks, [logged] * len(tasks)))
    else:
        outputs = [call(task, logged) for task in tasks]
    for output in outputs:
        for row in output if isinstance(output, list) else [output]:
            print(row, flush=True)
    print(f"done, load {load():.2f}", flush=True)


if __name__ == "__main__":
    main()
