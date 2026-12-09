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
Finding 3). ``--target live`` trains the preset with ``target="live"``, the
target of a resampling projected from the network being trained (Finding
2); it needs --out.

The diagnostics of the start (Finding 3) change one setting at a time:
``--adam-lr`` and ``--init-std`` set the preset's, ``--epochs`` and
``--refine-epochs`` the length of the Adam phase, ``--boundary-weight``
the weight ``C``; ``--scale c`` solves the problem of ``u / c`` instead,
``f / c^2`` and ``g / c``, which has the same relative Hessian error; and
``--points`` measures the same iterates also on other points than the
shared grid (``gauss``, a Gauss-Legendre rule, or ``collocation``, the
interior points the network trained on), one CSV per set after the first,
named after --out. Each run logs the 1-minute load average at its start
and end (``load_start``, ``load_end``) to MLflow.

``--pinn`` trains the paper's PINN baseline instead, ``DirichletICNN()``
at its defaults (Finding 4), with a callback that measures the relative
Hessian error of the network being trained every --every steps on the
same grid, and writes one row per seed to deep_ritz_splitting_pinn.csv (or
--out): the first step and time at which the error falls below 5%, the
measure at the end of the training counting as a last one, the time without
the callback's own; ``--pinn --summary`` prints its rows of Table 2.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict, cast

import numpy as np
from comparison import with_parts
from scipy.stats import beta, fisher_exact

from maesolvers import (
    T1,
    T8,
    Callback,
    DeepRitzSplitting,
    Dirichlet,
    DirichletICNN,
    Problem,
    T1b,
    T2b,
    tracking,
)
from maesolvers.core import f_of_x
from maesolvers.metrics import shared_grid
from maesolvers.neural import Collocation, Network
from maesolvers.neural.solver import Accelerator
from maesolvers.neural.splitting import (
    PAPER_EPOCHS,
    PAPER_REFINE_EPOCHS,
    SplittingSolver,
    Target,
)

if TYPE_CHECKING:
    import torch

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


SCHEDULE = (
    "iterations",
    "epochs",
    "refine_epochs",
    "boundary_weight",
    "adam_lr",
    "init_std",
)
"""Preset settings the command line can change; a change needs --out."""


class Options(TypedDict):
    """The values of :data:`SCHEDULE`, as keyword arguments of the preset."""

    iterations: int
    epochs: int | tuple[int, ...]
    refine_epochs: int | tuple[int, ...]
    boundary_weight: float
    adam_lr: float
    init_std: float


def schedule_options(
    iterations: int,
    epochs: list[int],
    refine_epochs: list[int],
    last_refine_epochs: int | None,
    boundary_weight: float = DeepRitzSplitting.boundary_weight,
    adam_lr: float = DeepRitzSplitting.adam_lr,
    init_std: float = DeepRitzSplitting.init_std,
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
        adam_lr=adam_lr,
        init_std=init_std,
    )


def preset(
    cells: int, seed: int, accelerator: Accelerator, options: Options, target: Target
) -> SplittingSolver:
    """The preset with the schedule options and the target of a resampling."""
    return DeepRitzSplitting(
        cells=cells, seed=seed, accelerator=accelerator, target=target, **options
    )


def scaled(problem: Problem, c: float) -> Problem:
    """The Dirichlet problem of ``u / c``: ``f / c^2`` and ``g / c``.

    ``det D^2 (u / c) = f / c^2``, so ``u / c`` solves it, and its relative
    Hessian error is that of the problem: a network's error against
    ``u / c`` is the error of ``c`` times it against ``u``. Every loss of
    the preset is homogeneous of degree 2 in ``u``, ``g`` and ``sqrt f``
    (the projection of eq. (2.4) scales with them), so only the network,
    its initial parameters and its optimizers see ``c`` (Finding 3). The
    name stays the problem's: the variant is the script's, not a
    catalogue problem.

    Parameters
    ----------
    problem
        A Dirichlet problem.
    c
        The divisor, positive; 1 returns ``problem`` itself.

    Returns
    -------
    Problem
    """
    if not c > 0.0:
        raise ValueError(f"the scale must be positive, got {c}")
    if c == 1.0:
        return problem
    boundary = problem.boundary
    if not isinstance(boundary, Dirichlet):
        raise TypeError(f"{problem.name} is not a Dirichlet problem")
    f, g, exact = f_of_x(problem), boundary.g, problem.exact

    def f_c(x: np.ndarray) -> np.ndarray:
        return f(x) / c**2

    def g_c(x: np.ndarray) -> np.ndarray:
        return g(x) / c

    def exact_c(x: np.ndarray) -> np.ndarray:
        assert exact is not None
        return exact(x) / c

    return Problem(
        problem.name,
        problem.domain,
        f_c,
        Dirichlet(g_c),
        exact=None if exact is None else exact_c,
        note=f"{problem.name} divided by {c:g}: f / c^2, g / c.",
    )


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


POINTS = ("grid", "gauss", "collocation")
"""Where the errors are measured: the shared grid, a Gauss-Legendre rule, the training points."""

GAUSS = 100
"""Gauss-Legendre points per side of the square, for ``--points gauss``."""


def measure_points(
    problem: str, points: str = "grid", collocation: Collocation | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The points where the errors are measured and their weights, summing to the area.

    ``"grid"``: the shared grid with :func:`quadrature`; ``"gauss"``: the
    tensor Gauss-Legendre rule of :data:`GAUSS` points per side of the box;
    ``"collocation"``: the interior collocation points of the solve, equal
    weights (a Monte Carlo rule).
    """
    domain = PROBLEMS[problem].domain
    if points == "grid":
        grid = shared_grid(domain)
        return grid, quadrature(problem, grid)
    if points == "gauss":
        if problem == "T8":
            raise ValueError("no Gauss-Legendre rule on the disk of T8")
        nodes, weights = np.polynomial.legendre.leggauss(GAUSS)
        box = domain.bbox
        axes, factors = [], []
        for lo, hi in zip(box.lo, box.hi, strict=True):
            axes.append(lo + 0.5 * (hi - lo) * (nodes + 1.0))
            factors.append(0.5 * (hi - lo) * weights)
        x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
        return x, np.outer(*factors).ravel()
    if points == "collocation":
        if collocation is None:
            raise ValueError("the collocation points need the solve's collocation")
        x = np.array(collocation.interior)
        return x, np.full(len(x), AREA[problem] / len(x))
    raise ValueError(f"points must be one of {POINTS}, got {points!r}")


@dataclass(frozen=True)
class Measure:
    """Points, their quadrature weights, and the exact solution and its Hessian there."""

    x: np.ndarray
    weights: np.ndarray
    u: np.ndarray
    hessian: np.ndarray


def measure(
    problem: str,
    points: str = "grid",
    scale: float = 1.0,
    collocation: Collocation | None = None,
) -> Measure:
    """The :class:`Measure` of a problem divided by ``scale`` (:func:`scaled`)."""
    x, weights = measure_points(problem, points, collocation)
    exact = PROBLEMS[problem].exact
    assert exact is not None
    return Measure(x, weights, exact(x) / scale, exact_hessian(problem, x) / scale)


def errors(module: torch.nn.Module, at: Measure) -> dict[str, float]:
    """The L2 error, the Hessian error and the relative Hessian error of a module."""
    import torch

    from maesolvers.neural import functional

    device = next(module.parameters()).device
    x = torch.tensor(at.x, dtype=torch.float64, device=device)
    hess = functional.hessian(module, x, create_graph=False).detach().cpu().numpy()
    with torch.no_grad():
        u = module(x).cpu().numpy()
    w = at.weights
    h2 = np.sqrt(np.sum(w * np.sum((hess - at.hessian) ** 2, axis=(-2, -1))))
    norm = np.sqrt(np.sum(w * np.sum(at.hessian**2, axis=(-2, -1))))
    return {
        "l2_error": float(np.sqrt(np.sum(w * (u - at.u) ** 2))),
        "hessian_error": float(h2),
        "relative_hessian_error": float(h2 / norm),
    }


def iterate_errors(
    problem: str,
    solver: SplittingSolver,
    parameters: list[list[float]],
    points: str = "grid",
    scale: float = 1.0,
) -> list[dict[str, float]]:
    """The errors of each recorded iterate, on the points of :func:`measure_points`."""
    import torch
    from torch.nn.utils import vector_to_parameters

    p = scaled(PROBLEMS[problem], scale)
    collocation = solver.collocation(p)
    module = solver.network.build(p, collocation)
    at = measure(problem, points, scale, collocation)
    rows = []
    for vector in parameters:
        vector_to_parameters(
            torch.tensor(vector, dtype=torch.float64), module.parameters()
        )
        rows.append(errors(module, at))
    return rows


def run_seed(
    problem: str,
    cells: int,
    seed: int,
    accelerator: Accelerator,
    name: str,
    options: Options,
    target: Target = "frozen",
    scale: float = 1.0,
    points: Sequence[str] = ("grid",),
) -> tuple[dict[str, list[dict]], tuple[float, float]]:
    """Train one run, log it to MLflow, return its rows by points and the load.

    The rows are one per iterate for each of ``points``; the load is the
    1-minute load average at the start of the run and at the end of its
    training.
    """
    import mlflow
    import torch

    torch.set_num_threads(1)
    load_start = os.getloadavg()[0]
    solver = preset(cells, seed, accelerator, options, target)
    logger = tracking.MLflowLogger()
    experiment = f"maesolvers-deep-ritz-splitting-{problem}"
    with tracking.run(experiment, run_name=name.format(cells, seed)) as active:
        result = solver.solve(scaled(PROBLEMS[problem], scale), callbacks=[logger])
        load_end = os.getloadavg()[0]
        records = result.info["splitting"]
        vectors = [r["parameters"] for r in records]
        measured = {
            where: iterate_errors(problem, solver, vectors, where, scale)
            for where in points
        }
        client, run_id = mlflow.MlflowClient(), active.info.run_id
        for where, rows in measured.items():
            suffix = "" if where == "grid" else f"_{where}"
            for record, error in zip(records, rows, strict=True):
                for key, value in error.items():
                    client.log_metric(
                        run_id,
                        f"iterate_{key}{suffix}",
                        value,
                        step=record["iteration"],
                    )
        for record in records:
            for key in ("time", "epochs"):
                client.log_metric(
                    run_id, f"iterate_{key}", record[key], step=record["iteration"]
                )
        first = measured[points[0]]
        reached = [
            r["time"]
            for r, e in zip(records, first, strict=True)
            if e["relative_hessian_error"] < THRESHOLD
        ]
        mlflow.log_metrics(
            {
                "success": float(bool(reached)),
                "wall_time": reached[0] if reached else records[-1]["time"],
                "final_relative_hessian_error": first[-1]["relative_hessian_error"],
                "load_start": load_start,
                "load_end": load_end,
            }
        )
        mlflow.log_params(
            {
                "device": result.info["device"],
                "target": target,
                "scale": scale,
                "points": " ".join(points),
            }
        )
    rows = {
        where: [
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
            for record, error in zip(records, by_iterate, strict=True)
        ]
        for where, by_iterate in measured.items()
    }
    return rows, (load_start, load_end)


def write_rows(
    path: Path, rows: list[dict], mode: str, fields: Sequence[str] = FIELDS
) -> None:
    """Write rows to the receipt: ``"w"`` with the header, ``"a"`` appended."""
    with path.open(mode, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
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


class Spread(NamedTuple):
    """The relative Hessian error of one iterate over the seeds, at its epochs."""

    epochs: int
    mean: float
    median: float
    low: float
    high: float


def curves(
    rows: list[dict[str, str]],
) -> dict[tuple[str, int], dict[int, Spread]]:
    """Per (problem, cells), by iterate: its epochs, the mean, median, min and max error.

    The error is the relative Hessian error over the seeds; the paper's
    Figures 4 and 8 plot the mean over its ten runs.
    """
    by_run: dict[tuple[str, int], dict[int, tuple[int, list[float]]]] = {}
    for row in rows:
        key = (row["problem"], int(row["cells"]))
        by = by_run.setdefault(key, {})
        _, values = by.setdefault(int(row["iteration"]), (int(row["epochs"]), []))
        values.append(float(row["relative_hessian_error"]))
    return {
        key: {
            k: Spread(
                e,
                float(np.mean(v)),
                float(np.median(v)),
                float(np.min(v)),
                float(np.max(v)),
            )
            for k, (e, v) in sorted(by.items())
        }
        for key, by in sorted(by_run.items())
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
            f"{k} (epoch {curve[k].epochs}): {curve[k].mean:.4f} / "
            f"{curve[k].median:.4f} [{curve[k].low:.4f}, {curve[k].high:.4f}]"
            for k in CURVE
            if k in curve
        )
        print(
            f"{problem} cells={cells} relative Hessian error by iterate, "
            f"mean / median [min, max]: {points}"
        )


PINN_CSV = HERE / "deep_ritz_splitting_pinn.csv"

PINN_TABLE2: dict[str, tuple[int, float]] = {"T1": (10, 1.61), "T1b": (2, 9.39)}
"""Table 2's PINN rows: (successes in 10, mean wall time in minutes)."""

PINN_EVERY = 25
"""Steps between two measures of the PINN's relative Hessian error (``--every``)."""

PINN_FIELDS = (
    "problem",
    "seed",
    "every",
    "reached",
    "steps_to_threshold",
    "time_to_threshold",
    "steps",
    "stop",
    "time",
    "loss",
    "relative_hessian_error",
    "min_relative_hessian_error",
    "device",
    "load_start",
    "load_end",
)

_BUILT: list[Any] = []
"""The modules :class:`Probed` built in this process, the last one in training."""


@dataclass(frozen=True, kw_only=True)
class Probed(Network):
    """A network part that remembers the module it builds, for :class:`HessianProbe`.

    Benchmark-only, as in run_c_pinn.py: the solver's callbacks see the
    step's metrics, not the module, and the probe needs the module during
    training.
    """

    network: Network

    def supports(self, problem: Problem) -> bool:
        """Whatever the wrapped network supports."""
        return self.network.supports(problem)

    def build(self, problem: Problem, collocation: Collocation) -> torch.nn.Module:
        """Build the wrapped network's module and remember it."""
        module = self.network.build(problem, collocation)
        _BUILT.append(module)
        return module


class HessianProbe(Callback):
    """The relative Hessian error of the network being trained, every ``every`` steps.

    It measures the module that :class:`Probed` built last, at the points
    of a :class:`Measure` (the shared grid of the splitting's errors), after
    every ``every``-th step and once more at the end of the solve, which
    :meth:`first_below` counts as a last probe. A time is the seconds since
    the solve started less the probes' own, so the probes cost the training
    nothing.

    Attributes
    ----------
    steps, times, errors : list
        One entry per probe: the steps done, the training seconds, the
        relative Hessian error.
    final : float
        The error at the end of the solve, NaN before.
    end : float
        The training seconds at the end of the solve, NaN before.
    """

    def __init__(self, at: Measure, every: int = PINN_EVERY) -> None:
        self.at = at
        self.every = every
        self.steps: list[int] = []
        self.times: list[float] = []
        self.errors: list[float] = []
        self.final = float("nan")
        self.end = float("nan")
        self._start = 0.0
        self._probing = 0.0

    def on_solve_start(self, solver: Any, problem: Problem) -> None:
        """Start the clock."""
        self._start = time.perf_counter()
        self._probing = 0.0

    def on_step_end(self, solver: Any, step: int, metrics: Mapping[str, float]) -> None:
        """Measure the module after every ``every``-th step."""
        if step % self.every:
            return
        begin = time.perf_counter()
        error = errors(_BUILT[-1], self.at)["relative_hessian_error"]
        self.steps.append(step)
        self.times.append(begin - self._start - self._probing)
        self.errors.append(error)
        self._probing += time.perf_counter() - begin

    def on_solve_end(self, solver: Any, result: Any) -> None:
        """Stop the clock and measure the trained module."""
        self.end = time.perf_counter() - self._start - self._probing
        self.final = errors(_BUILT[-1], self.at)["relative_hessian_error"]

    def first_below(self, threshold: float = THRESHOLD) -> int | None:
        """The index of the first probe whose error is below ``threshold``, None if none.

        The measure at the end of the solve, :attr:`final` at :attr:`end`,
        counts as a last probe, of index ``len(errors)``: a solve that stops
        off a multiple of ``every`` can first fall below there. A solve that
        stops on one measured the same network at its last probe, so there
        the final measure adds nothing. A non-finite error is never below.
        """
        errors = [*self.errors, self.final]
        return next((i for i, e in enumerate(errors) if e < threshold), None)


def pinn_row(
    problem: str,
    seed: int,
    every: int,
    probe: HessianProbe,
    info: Mapping[str, Any],
    load_start: float,
    load_end: float,
) -> dict[str, Any]:
    """The receipt's row of one PINN run, from its probe and ``Result.info``.

    Parameters
    ----------
    problem, seed, every
        The run's problem, seed and steps between two probes.
    probe
        The run's :class:`HessianProbe`, after the solve.
    info
        The solve's ``Result.info``: ``iterations``, ``stop``,
        ``loss_terms`` and ``device``.
    load_start, load_end
        The 1-minute load average before and after the solve.

    Returns
    -------
    dict
        The fields of :data:`PINN_FIELDS`: ``steps_to_threshold`` and
        ``time_to_threshold`` those of the first probe below
        :data:`THRESHOLD` (:meth:`HessianProbe.first_below`; the end of the
        solve, a last probe, at ``info["iterations"]`` steps and
        ``probe.end``), empty if none; ``steps`` and ``time`` those of the
        whole training, the cap; ``relative_hessian_error`` the measure at
        the end of the solve and ``min_relative_hessian_error`` the smallest
        finite probe taken every ``every`` steps.
    """
    first = probe.first_below(THRESHOLD)
    steps = [*probe.steps, info["iterations"]]  # the end of the solve, a last probe
    times = [*probe.times, probe.end]
    finite = [e for e in probe.errors if np.isfinite(e)]
    return {
        "problem": problem,
        "seed": seed,
        "every": every,
        "reached": int(first is not None),
        "steps_to_threshold": "" if first is None else steps[first],
        "time_to_threshold": "" if first is None else times[first],
        "steps": info["iterations"],
        "stop": info["stop"],
        "time": probe.end,
        "loss": info["loss_terms"]["loss"],
        "relative_hessian_error": probe.final,
        "min_relative_hessian_error": min(finite, default=float("nan")),
        "device": info["device"],
        "load_start": load_start,
        "load_end": load_end,
    }


def pinn_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    """The MLflow metrics of one PINN run, from its row (:func:`pinn_row`).

    ``wall_time`` is Table 2's: the training's time to the threshold, or
    the cap if the run never reached it.
    """
    reached = bool(row["reached"])
    return {
        "success": float(reached),
        "wall_time": float(row["time_to_threshold"] if reached else row["time"]),
        "final_relative_hessian_error": float(row["relative_hessian_error"]),
        "load_start": float(row["load_start"]),
        "load_end": float(row["load_end"]),
    }


def pinn_seed(problem: str, seed: int, every: int, name: str) -> dict[str, Any]:
    """Train ``DirichletICNN(seed=seed)`` with a :class:`HessianProbe`; log it, return its row.

    The row is :func:`pinn_row`'s and the run's metrics :func:`pinn_metrics`'.
    """
    import mlflow
    import torch
    from mlflow.entities import Metric

    torch.set_num_threads(1)
    load_start = os.getloadavg()[0]
    bare = DirichletICNN(seed=seed)
    solver = with_parts(bare, network=Probed(network=bare.network))
    probe = HessianProbe(measure(problem), every)
    logger = tracking.MLflowLogger()
    experiment = f"maesolvers-deep-ritz-splitting-{problem}"
    with tracking.run(experiment, run_name=name.format(seed)) as active:
        mlflow.set_tags({"preset": "DirichletICNN", "benchmark": "deep_ritz_splitting"})
        result = solver.solve(PROBLEMS[problem], callbacks=[probe, logger])
        load_end = os.getloadavg()[0]
        now = int(time.time() * 1000)
        curve = [
            Metric(key, float(value), now, step)
            for key, values in (
                ("relative_hessian_error", probe.errors),
                ("train_time", probe.times),
            )
            for step, value in zip(probe.steps, values, strict=True)
        ]
        mlflow.MlflowClient().log_batch(active.info.run_id, metrics=curve)
        row = pinn_row(
            problem,
            seed,
            every,
            probe,
            result.info,
            load_start=load_start,
            load_end=load_end,
        )
        mlflow.log_metrics(pinn_metrics(row))
        mlflow.log_params({"every": every})
    return row


def pinn_summary(path: Path) -> None:
    """Print the PINN rows of Table 2 from a receipt next to the paper's."""
    with path.open() as file:
        rows = list(csv.DictReader(file))
    for problem in sorted({r["problem"] for r in rows}):
        runs = [r for r in rows if r["problem"] == problem]
        reached = [r for r in runs if r["reached"] == "1"]
        successes = len(reached)
        wall = [
            float(r["time_to_threshold"] if r["reached"] == "1" else r["time"]) / 60
            for r in runs
        ]
        steps = [int(r["steps_to_threshold"]) for r in reached]
        low, high = clopper_pearson(successes, len(runs))
        loads = [float(r[k]) for r in runs for k in ("load_start", "load_end")]
        line = (
            f"{problem} PINN: {successes}/{len(runs)} [{low:.2f}, {high:.2f}], "
            f"wall {np.mean(wall):.2f} min (load {min(loads):.0f} to "
            f"{max(loads):.0f}), steps to {THRESHOLD:.0%} "
            + (f"{np.mean(steps):.0f} (mean of the successes)" if steps else "none")
        )
        if problem in PINN_TABLE2:
            paper, minutes = PINN_TABLE2[problem]
            inside = low <= paper / 10 <= high
            fisher = fisher_exact(
                [[successes, len(runs) - successes], [paper, 10 - paper]]
            ).pvalue
            line += (
                f"; paper {paper}/10 ({'inside' if inside else 'outside'}; "
                f"Fisher p {fisher:.2f}), {minutes:.2f} min"
            )
        print(line)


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


def outputs(out: Path, points: Sequence[str]) -> dict[str, Path]:
    """The CSV of each point set: ``out`` for the first, ``<stem>-<points>`` for the others."""
    return {
        where: out if k == 0 else out.with_name(f"{out.stem}-{where}{out.suffix}")
        for k, where in enumerate(points)
    }


def pinn_main(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """``--pinn``: train DirichletICNN over the problems and seeds, or summarise its receipt."""
    if args.summary:
        pinn_summary(args.out or PINN_CSV)
        return
    default = (
        args.problems == ["T1", "T1b"]
        and args.seeds == list(range(10))
        and args.every == PINN_EVERY
    )
    if not default and args.out is None:
        parser.error("the settings differ from the receipt's: give --out")
    label = "" if args.every == PINN_EVERY else f"every={args.every}"
    name = " ".join(filter(None, (args.name, "pinn seed={}", label)))
    out = args.out or PINN_CSV
    start = time.time()
    context = get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = [
            pool.submit(pinn_seed, problem, seed, args.every, name)
            for problem in args.problems
            for seed in args.seeds
        ]
        for done, future in enumerate(as_completed(futures), 1):
            row = future.result()
            reached = (
                f"below {THRESHOLD:.0%} at step {row['steps_to_threshold']}, "
                f"{row['time_to_threshold'] / 60:.2f} min"
                if row["reached"]
                else f"not below {THRESHOLD:.0%}"
            )
            print(
                f"[{done}/{len(futures)}] {row['problem']} PINN seed={row['seed']}: "
                f"{reached}; final relative Hessian error "
                f"{row['relative_hessian_error']:.3e} after {row['steps']} steps "
                f"({row['stop']}), {row['time'] / 60:.2f} min; load "
                f"{row['load_start']:.0f} to {row['load_end']:.0f}",
                flush=True,
            )
        rows = [f.result() for f in futures]
    write_rows(out, rows, "w", PINN_FIELDS)
    pinn_summary(out)
    print(f"{len(futures)} runs in {time.time() - start:.0f} s")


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
        "--adam-lr",
        type=float,
        default=DeepRitzSplitting.adam_lr,
        help="the learning rate of Adam (Finding 3)",
    )
    parser.add_argument(
        "--init-std",
        type=float,
        default=DeepRitzSplitting.init_std,
        help="the standard deviation of the initial parameters (Finding 3)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="solve the problem of u / c, with f / c^2 and g / c (Finding 3)",
    )
    parser.add_argument(
        "--points",
        nargs="+",
        choices=POINTS,
        default=["grid"],
        help="where the errors are measured; one CSV per set, named after --out",
    )
    parser.add_argument(
        "--target",
        choices=("frozen", "live"),
        default="frozen",
        help="the preset's target: the network a resampling projects (Finding 2)",
    )
    parser.add_argument(
        "--pinn",
        action="store_true",
        help="train DirichletICNN, the paper's PINN baseline, instead (Finding 4)",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=PINN_EVERY,
        help="with --pinn, the steps between two measures of the error",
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
    if args.pinn:
        pinn_main(parser, args)
        return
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
            args.adam_lr,
            args.init_std,
        )
    except ValueError as error:
        parser.error(str(error))
    if not args.scale > 0.0:
        parser.error(f"--scale must be positive, got {args.scale}")
    changed = {k: v for k, v in options.items() if v != getattr(DeepRitzSplitting(), k)}
    target = cast(Target, args.target)
    default = (
        args.problems == ["T1", "T1b"]
        and args.cells == [0, 30, 60, 150]
        and args.seeds == list(range(10))
        and not changed
        and target == "frozen"
        and args.scale == 1.0
        and args.points == ["grid"]
    )
    if not default and args.out is None:
        parser.error("the settings differ from the receipt's: give --out")
    label = " ".join(
        [
            f"{k}={'/'.join(map(str, v)) if isinstance(v, tuple) else v}"
            for k, v in changed.items()
        ]
        + ([f"target={target}"] if target != "frozen" else [])
        + ([f"scale={args.scale:g}"] if args.scale != 1.0 else [])
        + ([f"points={'/'.join(args.points)}"] if args.points != ["grid"] else [])
    )
    name = " ".join(filter(None, (args.name, "cells={} seed={}", label)))
    outs = outputs(args.out or CSV, args.points)
    accelerator = cast(Accelerator, args.accelerator)
    start = time.time()
    context = get_context("spawn")  # CUDA cannot be forked
    for path in outs.values():  # each run appends its rows as it ends
        write_rows(path, [], "w")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                run_seed,
                problem,
                cells,
                seed,
                accelerator,
                name,
                options,
                target,
                args.scale,
                args.points,
            )
            for problem in args.problems
            for cells in args.cells
            for seed in args.seeds
        ]
        for done, future in enumerate(as_completed(futures), 1):
            by_points, (load_start, load_end) = future.result()
            for where, path in outs.items():
                write_rows(path, by_points[where], "a")
            run = by_points[args.points[0]]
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
                f"run {last['time'] / 60:.2f} min; load {load_start:.0f} to "
                f"{load_end:.0f}",
                flush=True,
            )
        results = [f.result()[0] for f in futures]
    for where, path in outs.items():  # in the order of the tasks, every iterate
        write_rows(path, [row for run in results for row in run[where]], "w")
    summary(outs[args.points[0]])
    print(f"{len(futures)} runs in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
