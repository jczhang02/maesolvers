"""Regenerate deep_ritz_splitting.csv: DeepRitzSplitting on T1 and T1b, seeds 0 to 9.

The reproduction of Caboussat-Leclercq-Peruso 2026, Table 2 (arXiv
2604.27731v2): the splitting with a Deep Ritz linear step on the first
exponential case, ``u = exp(alpha |x|^2 / 2)`` on the unit square, with
``alpha = 1`` (T1) and ``alpha = 4`` (T1b), without resampling (``cells =
0``, the table's "Deep Ritz") and with the adaptive resampling on ``S = 30,
60, 150`` Voronoi cells, each over ten seeds. The same seed gives every
setting the same collocation points and the same initial network.

Each row is one iterate of one run: the start (iteration 0) and the 25
splitting iterations, from the parameters the solve records after each
training (``Result.info["splitting"]``). The columns:

- ``epochs``: the epochs of the schedule to the end of the iterate's
  training, the start's included, the epoch axis of the paper's figures
  (226, 418, ..., 3500 on the preset's schedule);

- ``hessian_error``: ``||D^2 u_NN - D^2 u||_{L^2}``, the absolute error of
  the paper's figures ("H2 error"), and ``relative_hessian_error``, that
  divided by ``||D^2 u||_{L^2}``, the measure of Table 2; the network's
  Hessian by automatic differentiation and the exact one in closed form,
  both on the shared evaluation grid of ADR 0007 (the 201 x 201 grid of the
  square), the integrals by the trapezoidal rule there (``quadrature``),
  which gives ``||D^2 u||_{L^2}`` 3.156 for T1 and 226.2 for T1b, the
  values the paper's figures imply;
- ``l2_error``: ``||u_NN - u||_{L^2}``, the same way (the figures' "L2
  error");
- ``time``: seconds from the start of the training to the end of the
  iteration's training (``Result.info["splitting"][k]["time"]``), and
  ``loss``, ``steps``, ``stop`` of that training.

Table 2's "wall time" of a run is the time of the first iterate whose
relative Hessian error is below 5%, or, if none is, the time of the last
iterate (the cap); its success rate counts the runs that reached it. The
iterates are the only points where the error is measured, as in the
paper's figures.

Each run is one MLflow run in maesolvers-deep-ritz-splitting-<problem>,
named by the cells and the seed after the prefix --name, with the errors of
every iterate as metrics stepped by the iteration; --workers runs train at
a time, each in its own process with one CPU thread, on the device of
--accelerator (on a100server a GPU picked with CUDA_VISIBLE_DEVICES). Run it
on a100server from the repository root::

    python benchmarks/run_deep_ritz_splitting.py --workers 24
    python benchmarks/run_deep_ritz_splitting.py --problems T1 --cells 30 \\
        --seeds 0 --name smoke --out /tmp/smoke.csv

``--summary`` trains nothing and prints Table 2 from the receipt (or
--out): per problem and setting the success rate, its 90% Clopper-Pearson
interval, the mean wall time with the cap, the speed-up against
``cells = 0``, the mean epochs to the threshold (or the cap), and the
paper's row, with whether its rate lies in our interval and the two-sided
p-value of Fisher's exact test between its ten runs and ours.
``--poisson-start`` prints the Hessian error of the exact solution of the
Poisson start, a finite-difference reference (deep_ritz_splitting.md,
Finding 3).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
from scipy.stats import beta, fisher_exact

from maesolvers import T1, T8, DeepRitzSplitting, Problem, T1b, T2b, tracking
from maesolvers.core import f_of_x
from maesolvers.metrics import shared_grid
from maesolvers.neural.solver import Accelerator
from maesolvers.neural.splitting import (
    PAPER_EPOCHS,
    PAPER_REFINE_EPOCHS,
    SplittingSolver,
    _hessians,
    _tensor,
)

HERE = Path(__file__).parent
CSV = HERE / "deep_ritz_splitting.csv"

PROBLEMS: dict[str, Problem] = {"T1": T1, "T1b": T1b, "T2b": T2b, "T8": T8}
"""The paper's Dirichlet problems in the catalogue; Table 2 has T1 and T1b."""

AREA = {"T1": 1.0, "T1b": 1.0, "T2b": 1.0, "T8": np.pi}
"""The area of each problem's domain, for the L2 norms."""


def quadrature(problem: str, grid: np.ndarray) -> np.ndarray:
    """Weights of the L2 integrals on the shared grid, summing to the area.

    The trapezoidal rule on the grid of a square (half weight on an edge,
    a quarter at a corner); equal weights on the points of the disk of T8.
    """
    weights = np.ones(len(grid))
    if problem != "T8":
        for axis in range(grid.shape[1]):
            column = grid[:, axis]
            edge = np.isclose(column, column.min()) | np.isclose(column, column.max())
            weights[edge] *= 0.5
    return AREA[problem] * weights / weights.sum()


THRESHOLD = 0.05
"""Table 2's threshold of the relative Hessian error."""

CONFIDENCE = 0.90
"""Level of the Clopper-Pearson interval of a success rate (ADR 0002, statistical)."""

TABLE2: dict[tuple[str, int], tuple[int, float]] = {
    ("T1", 0): (10, 6.01),
    ("T1", 30): (10, 2.22),
    ("T1", 60): (10, 2.11),
    ("T1", 150): (10, 2.32),
    ("T1b", 0): (6, 9.21),
    ("T1b", 30): (10, 3.58),
    ("T1b", 60): (10, 3.94),
    ("T1b", 150): (9, 4.12),
}
"""Table 2 of arXiv 2604.27731v2: (successes in 10, mean wall time in minutes)."""

FIELDS = (
    "problem",
    "cells",
    "seed",
    "iteration",
    "epochs",
    "steps",
    "stop",
    "loss",
    "time",
    "l2_error",
    "hessian_error",
    "relative_hessian_error",
    "device",
)


SCHEDULE = ("iterations", "epochs", "refine_epochs", "boundary_weight")
"""Preset settings the command line can change; a change needs --out."""


class Options(TypedDict):
    """The values of :data:`SCHEDULE`, as keyword arguments of the preset."""

    iterations: int
    epochs: int | tuple[int, ...]
    refine_epochs: int | tuple[int, ...]
    boundary_weight: float


def schedule_options(
    iterations: int,
    epochs: list[int],
    refine_epochs: list[int],
    last_refine_epochs: int | None,
    boundary_weight: float = DeepRitzSplitting.boundary_weight,
) -> Options:
    """The settings of the command line; the schedule one value for every training, or one each.

    With ``last_refine_epochs``, the L-BFGS epochs fall linearly, rounded
    down, from the one ``refine_epochs`` in the start to it in the last
    iteration, the schedule of the diagnostics before the paper's (its
    ``short`` rows: ``--iterations 6 --epochs 40 --refine-epochs 20
    --last-refine-epochs 4``).
    """

    def value(values: list[int]) -> int | tuple[int, ...]:
        return values[0] if len(values) == 1 else tuple(values)

    refine = value(refine_epochs)
    if last_refine_epochs is not None:
        if not isinstance(refine, int):
            raise ValueError("--last-refine-epochs needs a single --refine-epochs")
        drop = refine - last_refine_epochs
        refine = tuple(refine - drop * k // iterations for k in range(iterations + 1))
    return Options(
        iterations=iterations,
        epochs=value(epochs),
        refine_epochs=refine,
        boundary_weight=boundary_weight,
    )


@dataclass(frozen=True, kw_only=True)
class LiveTarget(DeepRitzSplitting):
    """A diagnostic: each resampling projects the target from the network being trained.

    The preset projects ``P^n`` from the frozen ``u^n`` at the new points,
    as eq. (2.4) reads; here a resampling instead projects the Hessian of
    the network at that moment, at the new points, so every resampling is
    also a splitting step. The paper does not say which network its
    resampling projects; this tests whether the other reading explains
    the gap between its adaptive and uniform curves (Figure 4).
    """

    def _refresher(self, problem, stage, base, target, rng):
        resampler = self.resampler
        assert resampler is not None
        count = base.interior.shape[0]

        def refresh(model: Any, step: int):
            if not self._resamples(stage, step):
                return None

            def live(points: np.ndarray) -> np.ndarray:
                return self.projection(_hessians(model, points), problem.f(points))

            def indicator(points: np.ndarray) -> np.ndarray:
                misfit = _hessians(model, points) - target(points)
                return np.sum(misfit**2, axis=(-2, -1))

            points, weights = resampler.resample(problem.domain, count, indicator, rng)
            return dataclasses.replace(
                base,
                interior=_tensor(points),
                f=_tensor(problem.f(points)),
                hessian_target=_tensor(live(points)),
                weights=_tensor(weights),
            )

        return refresh


def preset(
    cells: int, seed: int, accelerator: Accelerator, options: Options, live: bool
) -> SplittingSolver:
    """The preset with the schedule options, or :class:`LiveTarget` with ``live``."""
    kind = LiveTarget if live else DeepRitzSplitting
    return kind(cells=cells, seed=seed, accelerator=accelerator, **options)


def exact_hessian(problem: str, x: np.ndarray) -> np.ndarray:
    """The Hessian of the problem's exact solution at the points, in closed form."""
    eye = np.broadcast_to(np.eye(2), (len(x), 2, 2))
    outer = x[:, :, None] * x[:, None, :]
    r2 = np.sum(x**2, axis=-1)[:, None, None]
    if problem in ("T1", "T1b"):  # alpha u (I + alpha x x^T)
        alpha = 1.0 if problem == "T1" else 4.0
        return alpha * np.exp(0.5 * alpha * r2) * (eye + alpha * outer)
    if problem == "T2b":  # u = -sqrt(s), s = R^2 - |x|^2: I / sqrt s + x x^T / s^1.5
        s = (np.sqrt(2.0) + 0.01) ** 2 - r2
        return eye / np.sqrt(s) + outer / s**1.5
    if problem == "T8":  # u = (|x|^2 - 1) / 2
        return np.array(eye)
    raise ValueError(f"no exact Hessian for {problem}")


def iterate_errors(
    problem: str, solver: SplittingSolver, parameters: list[list[float]]
) -> list[dict[str, float]]:
    """The errors of each recorded iterate on the shared grid."""
    import torch
    from torch.nn.utils import vector_to_parameters

    from maesolvers.neural import functional

    p = PROBLEMS[problem]
    exact = p.exact
    assert exact is not None
    module = solver.network.build(p, solver.collocation(p))
    grid = shared_grid(p.domain)
    x = torch.tensor(grid, dtype=torch.float64)
    hess_exact = exact_hessian(problem, grid)
    u_exact = exact(grid)
    weights = quadrature(problem, grid)
    norm = np.sqrt(np.sum(weights * np.sum(hess_exact**2, axis=(-2, -1))))
    rows = []
    for vector in parameters:
        vector_to_parameters(
            torch.tensor(vector, dtype=torch.float64), module.parameters()
        )
        hess = functional.hessian(module, x, create_graph=False).detach().numpy()
        with torch.no_grad():
            u = module(x).numpy()
        h2 = np.sqrt(np.sum(weights * np.sum((hess - hess_exact) ** 2, axis=(-2, -1))))
        rows.append(
            {
                "l2_error": float(np.sqrt(np.sum(weights * (u - u_exact) ** 2))),
                "hessian_error": float(h2),
                "relative_hessian_error": float(h2 / norm),
            }
        )
    return rows


def run_seed(
    problem: str,
    cells: int,
    seed: int,
    accelerator: Accelerator,
    name: str,
    options: Options,
    live: bool = False,
) -> list[dict]:
    """Train one run, log it to MLflow, return its rows, one per iterate."""
    import mlflow
    import torch

    torch.set_num_threads(1)
    solver = preset(cells, seed, accelerator, options, live)
    logger = tracking.MLflowLogger()
    experiment = f"maesolvers-deep-ritz-splitting-{problem}"
    with tracking.run(experiment, run_name=name.format(cells, seed)) as active:
        result = solver.solve(PROBLEMS[problem], callbacks=[logger])
        records = result.info["splitting"]
        errors = iterate_errors(problem, solver, [r["parameters"] for r in records])
        client, run_id = mlflow.MlflowClient(), active.info.run_id
        for record, error in zip(records, errors, strict=True):
            for key, value in error.items():
                client.log_metric(
                    run_id, f"iterate_{key}", value, step=record["iteration"]
                )
            for key in ("time", "epochs"):
                client.log_metric(
                    run_id, f"iterate_{key}", record[key], step=record["iteration"]
                )
        reached = [
            r["time"]
            for r, e in zip(records, errors, strict=True)
            if e["relative_hessian_error"] < THRESHOLD
        ]
        mlflow.log_metrics(
            {
                "success": float(bool(reached)),
                "wall_time": reached[0] if reached else records[-1]["time"],
                "final_relative_hessian_error": errors[-1]["relative_hessian_error"],
            }
        )
        mlflow.log_params(
            {"device": result.info["device"], "target": "live" if live else "frozen"}
        )
    return [
        {
            "problem": problem,
            "cells": cells,
            "seed": seed,
            "iteration": record["iteration"],
            "epochs": record["epochs"],
            "steps": record["steps"],
            "stop": record["stop"],
            "loss": "" if record["loss"] is None else record["loss"],
            "time": record["time"],
            **error,
            "device": result.info["device"],
        }
        for record, error in zip(records, errors, strict=True)
    ]


def write_rows(path: Path, rows: list[dict], mode: str) -> None:
    """Write rows to the receipt: ``"w"`` with the header, ``"a"`` appended."""
    with path.open(mode, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        if mode == "w":
            writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6e}" if isinstance(v, float) else v for k, v in row.items()}
            )


def clopper_pearson(successes: int, runs: int) -> tuple[float, float]:
    """The two-sided Clopper-Pearson interval of a success probability at CONFIDENCE."""
    tail = (1.0 - CONFIDENCE) / 2.0
    low = 0.0 if successes == 0 else beta.ppf(tail, successes, runs - successes + 1)
    high = (
        1.0
        if successes == runs
        else beta.ppf(1 - tail, successes + 1, runs - successes)
    )
    return float(low), float(high)


def outcomes(
    rows: list[dict[str, str]],
) -> dict[tuple[str, int], list[tuple[bool, float, int]]]:
    """Per (problem, cells): each run's success, wall time in minutes and epochs, by seed.

    The epochs are those of the schedule to the end of the first iterate
    below the threshold, or of the last iterate (the column ``epochs``).
    """
    runs: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["problem"], int(row["cells"]), int(row["seed"]))
        runs.setdefault(key, []).append(row)
    table: dict[tuple[str, int], list[tuple[bool, float, int]]] = {}
    for (problem, cells, _), iterates in sorted(runs.items()):
        iterates.sort(key=lambda r: int(r["iteration"]))
        reached = [
            r for r in iterates if float(r["relative_hessian_error"]) < THRESHOLD
        ]
        end = reached[0] if reached else iterates[-1]
        epochs = int(end["epochs"])
        table.setdefault((problem, cells), []).append(
            (bool(reached), float(end["time"]) / 60.0, epochs)
        )
    return table


CURVE = (0, 1, 2, 4, 8, 16, 25)
"""The iterates whose median error ``--summary`` prints, to read against Figures 4 and 8."""


def curves(
    rows: list[dict[str, str]],
) -> dict[tuple[str, int], dict[int, tuple[int, float, float]]]:
    """Per (problem, cells), by iterate: its epochs, the mean and the median error.

    The error is the relative Hessian error over the seeds; the paper's
    Figures 4 and 8 plot the mean over its ten runs.
    """
    errors: dict[tuple[str, int], dict[int, tuple[int, list[float]]]] = {}
    for row in rows:
        key = (row["problem"], int(row["cells"]))
        by = errors.setdefault(key, {})
        _, values = by.setdefault(int(row["iteration"]), (int(row["epochs"]), []))
        values.append(float(row["relative_hessian_error"]))
    return {
        key: {
            k: (e, float(np.mean(v)), float(np.median(v)))
            for k, (e, v) in sorted(by.items())
        }
        for key, by in sorted(errors.items())
    }


def summary(path: Path) -> None:
    """Print Table 2 from a receipt next to the paper's rows, then the median curves."""
    with path.open() as file:
        rows = list(csv.DictReader(file))
    table = outcomes(rows)
    devices = sorted({r["device"] for r in rows})
    print(f"devices: {', '.join(devices)}; threshold {THRESHOLD:.0%}")
    for (problem, cells), runs in table.items():
        successes = sum(ok for ok, _, _ in runs)
        mean = float(np.mean([w for _, w, _ in runs]))
        epochs = float(np.mean([e for _, _, e in runs]))
        base = table.get((problem, 0))
        speedup = (
            float(np.mean([w for _, w, _ in base])) / mean if base else float("nan")
        )
        low, high = clopper_pearson(successes, len(runs))
        line = (
            f"{problem} cells={cells}: {successes}/{len(runs)} "
            f"[{low:.2f}, {high:.2f}], wall {mean:.2f} min, speed-up {speedup:.2f}x, "
            f"epochs {epochs:.0f}"
        )
        if (problem, cells) in TABLE2:
            paper, minutes = TABLE2[(problem, cells)]
            inside = low <= paper / 10 <= high
            fisher = fisher_exact(
                [[successes, len(runs) - successes], [paper, 10 - paper]]
            ).pvalue
            line += (
                f"; paper {paper}/10 ({'inside' if inside else 'outside'}; "
                f"Fisher p {fisher:.2f}), {minutes:.2f} min"
            )
        print(line)
    for (problem, cells), curve in curves(rows).items():
        points = ", ".join(
            f"{k} (epoch {curve[k][0]}): {curve[k][1]:.4f} / {curve[k][2]:.4f}"
            for k in CURVE
            if k in curve
        )
        print(
            f"{problem} cells={cells} relative Hessian error by iterate, "
            f"mean / median: {points}"
        )


def poisson_start(n: int = 400) -> None:
    """Print the Hessian error of the exact Poisson start of T1 and T1b, by finite differences.

    The start of eq. (2.6), ``Delta u_0 = 2 sqrt f`` with ``u_0 = g``, solved
    by the 5-point Laplacian on the ``n x n`` grid of the square, its
    Hessian and the exact one by central differences at the interior
    nodes; the norms are root mean squares there, so the ratio is the
    relative Hessian error up to O(h^2). A reference for the trained starts
    (Finding 3), not a run.
    """
    import scipy.sparse as sparse
    from scipy.sparse.linalg import spsolve

    h = 1.0 / n
    x = np.linspace(0.0, 1.0, n + 1)
    grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    second = (
        sparse.diags(
            [np.ones(n - 2), -2.0 * np.ones(n - 1), np.ones(n - 2)], [-1, 0, 1]
        )
        / h**2
    )
    eye = sparse.identity(n - 1)
    laplacian = (sparse.kron(second, eye) + sparse.kron(eye, second)).tocsc()

    def hessian(w: np.ndarray) -> np.ndarray:
        wxx = (w[2:, 1:-1] - 2.0 * w[1:-1, 1:-1] + w[:-2, 1:-1]) / h**2
        wyy = (w[1:-1, 2:] - 2.0 * w[1:-1, 1:-1] + w[1:-1, :-2]) / h**2
        wxy = (w[2:, 2:] - w[2:, :-2] - w[:-2, 2:] + w[:-2, :-2]) / (4.0 * h**2)
        return np.stack([wxx, wxy, wxy, wyy], axis=-1)

    for name in ("T1", "T1b"):
        problem = PROBLEMS[name]
        exact = problem.exact
        assert exact is not None
        u = exact(grid.reshape(-1, 2)).reshape(n + 1, n + 1)
        rhs = 2.0 * np.sqrt(f_of_x(problem)(grid[1:-1, 1:-1].reshape(-1, 2)))
        rhs = rhs.reshape(n - 1, n - 1)
        rhs[0, :] -= u[0, 1:-1] / h**2
        rhs[-1, :] -= u[-1, 1:-1] / h**2
        rhs[:, 0] -= u[1:-1, 0] / h**2
        rhs[:, -1] -= u[1:-1, -1] / h**2
        start = u.copy()
        start[1:-1, 1:-1] = spsolve(laplacian, rhs.ravel()).reshape(n - 1, n - 1)
        error = np.sqrt(np.mean(np.sum((hessian(start) - hessian(u)) ** 2, axis=-1)))
        norm = np.sqrt(np.mean(np.sum(hessian(u) ** 2, axis=-1)))
        print(
            f"{name}: the exact Poisson start's Hessian error {error:.4g}, "
            f"relative {error / norm:.1%} (n = {n})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--problems", nargs="+", choices=sorted(PROBLEMS), default=["T1", "T1b"]
    )
    parser.add_argument("--cells", type=int, nargs="+", default=[0, 30, 60, 150])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--accelerator", default="cpu", choices=("cpu", "gpu"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--name", default="", help="prefix of the MLflow run names, e.g. 'smoke'"
    )
    parser.add_argument("--iterations", type=int, default=DeepRitzSplitting.iterations)
    parser.add_argument(
        "--epochs",
        type=int,
        nargs="+",
        default=list(PAPER_EPOCHS),
        help="epochs of every training, or of each (the start's first)",
    )
    parser.add_argument(
        "--refine-epochs",
        type=int,
        nargs="+",
        default=list(PAPER_REFINE_EPOCHS),
        help="L-BFGS epochs of every training, or of each",
    )
    parser.add_argument(
        "--last-refine-epochs",
        type=int,
        default=None,
        help="the L-BFGS epochs fall linearly from --refine-epochs to this",
    )
    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=DeepRitzSplitting.boundary_weight,
        help="C, the weight of the boundary penalty (Finding 3 tests larger ones)",
    )
    parser.add_argument(
        "--target",
        choices=("frozen", "live"),
        default="frozen",
        help="the network a resampling projects (live: LiveTarget, a diagnostic)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary", action="store_true", help="print Table 2 from the CSV"
    )
    mode.add_argument(
        "--poisson-start",
        action="store_true",
        help="print the Hessian error of the exact Poisson start (Finding 3)",
    )
    args = parser.parse_args()
    if args.summary:
        summary(args.out or CSV)
        return
    if args.poisson_start:
        poisson_start()
        return
    try:
        options = schedule_options(
            args.iterations,
            args.epochs,
            args.refine_epochs,
            args.last_refine_epochs,
            args.boundary_weight,
        )
    except ValueError as error:
        parser.error(str(error))
    changed = {k: v for k, v in options.items() if v != getattr(DeepRitzSplitting(), k)}
    live = args.target == "live"
    default = (
        args.problems == ["T1", "T1b"]
        and args.cells == [0, 30, 60, 150]
        and args.seeds == list(range(10))
        and not changed
        and not live
    )
    if not default and args.out is None:
        parser.error("the settings differ from the receipt's: give --out")
    label = " ".join(
        [
            f"{k}={'/'.join(map(str, v)) if isinstance(v, tuple) else v}"
            for k, v in changed.items()
        ]
        + (["target=live"] if live else [])
    )
    name = " ".join(filter(None, (args.name, "cells={} seed={}", label)))
    out = args.out or CSV
    accelerator = cast(Accelerator, args.accelerator)
    start = time.time()
    context = get_context("spawn")  # CUDA cannot be forked
    with out.open("w", newline="") as file:  # each run appends its rows as it ends
        csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n").writeheader()
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                run_seed, problem, cells, seed, accelerator, name, options, live
            )
            for problem in args.problems
            for cells in args.cells
            for seed in args.seeds
        ]
        for done, future in enumerate(as_completed(futures), 1):
            run = future.result()
            write_rows(out, run, "a")
            last = run[-1]
            reached = [
                r["time"] for r in run if r["relative_hessian_error"] < THRESHOLD
            ]
            print(
                f"[{done}/{len(futures)}] {last['problem']} cells={last['cells']} "
                f"seed={last['seed']}: final relative Hessian error "
                f"{last['relative_hessian_error']:.3e}, "
                f"{'reached' if reached else 'not reached'} at "
                f"{(reached[0] if reached else last['time']) / 60:.2f} min, "
                f"run {last['time'] / 60:.2f} min",
                flush=True,
            )
        rows = [row for f in futures for row in f.result()]
    write_rows(out, rows, "w")  # in the order of the tasks, every run's iterates
    summary(out)
    print(f"{len(futures)} runs in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
