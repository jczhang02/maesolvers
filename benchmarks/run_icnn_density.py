"""Regenerate icnn_density.csv: TransportICNN with a target density against g = 1.

A check of the target density of ADR 0009 (#98), not a reproduction: test
problem 1 of #97 has no source paper and no T id yet. It maps the unit
square onto itself with the target density ``g(y) = exp(|y|^2 / 2)`` and
the solution ``u = |x|^2 / 2 - cos(pi x1) cos(pi x2) / (5 pi^2)``, so
``f = det D^2 u g(grad u)`` (the same problem as tests/density.py, which
the tests import; a script run from the repository root does not see
tests/). Two arms, each with the preset's defaults and the same seed:

- ``density``: ``TransportICNN`` on the problem, ``HausdorffLoss`` with
  ``g(grad u)`` in its residual, ``grad g`` by central differences;
- ``uniform``: the same four parts, step budget, tolerance and seed composed
  as a ``NeuralSolver`` on the same ``f`` with the uniform target density,
  what a solver that ignored the density would solve. The masses differ
  (the integral of ``f`` is about 1.43, the square's area 1), so the
  preset's ``check`` refuses it; the composed solver does not check.

The same seed and the same domain and target give both arms the same
collocation points (the fingerprint column) and the same initial network,
so the density is the only change. Each row holds the gradient-map error
(``gradient_map_error`` of central differences of ``result.u`` against the
exact ``grad u``) at the interior collocation points (``train_*``) and on
the shared evaluation grid (``test_*``), ``evaluate``'s error of ``u`` up to
a constant and non-convex fraction, the loss terms and how the training
ended. Each arm is one MLflow run in maesolvers-icnn-density1. Run it on
a100server from the repository root::

    CUDA_VISIBLE_DEVICES=0 python benchmarks/run_icnn_density.py
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from maesolvers import Box, Problem, Transport, TransportICNN, tracking
from maesolvers.metrics import evaluate, gradient_fd, gradient_map_error, shared_grid
from maesolvers.neural import NeuralSolver
from maesolvers.neural.solver import Accelerator

HERE = Path(__file__).parent
CSV = HERE / "icnn_density.csv"
EXPERIMENT = "maesolvers-icnn-density1"
ARMS = ("density", "uniform")
SQUARE = Box((0.0, 0.0), (1.0, 1.0))

FIELDS = (
    "arm",
    "seed",
    "train_rms",
    "train_max",
    "test_rms",
    "test_max",
    "grid_max",
    "nonconvex_fraction",
    "loss",
    "equation",
    "into",
    "onto",
    "iterations",
    "stop",
    "fingerprint",
    "time",
    "device",
)


def exact(x: np.ndarray) -> np.ndarray:
    """The solution ``|x|^2 / 2 - cos(pi x1) cos(pi x2) / (5 pi^2)``."""
    x = np.asarray(x, dtype=float)
    wave = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1])
    return 0.5 * np.sum(x**2, axis=-1) - wave / (5.0 * np.pi**2)


def exact_gradient(x: np.ndarray) -> np.ndarray:
    """The transport map ``grad u``."""
    x = np.asarray(x, dtype=float)
    s1, c1 = np.sin(np.pi * x[..., 0]), np.cos(np.pi * x[..., 0])
    s2, c2 = np.sin(np.pi * x[..., 1]), np.cos(np.pi * x[..., 1])
    return np.stack(
        [x[..., 0] + s1 * c2 / (5.0 * np.pi), x[..., 1] + c1 * s2 / (5.0 * np.pi)],
        axis=-1,
    )


def density(y: np.ndarray) -> np.ndarray:
    """The target density ``g(y) = exp(|y|^2 / 2)``."""
    return np.exp(0.5 * np.sum(np.asarray(y, dtype=float) ** 2, axis=-1))


def source(x: np.ndarray) -> np.ndarray:
    """The source density ``f = det D^2 u g(grad u)``."""
    x = np.asarray(x, dtype=float)
    c = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1]) / 5.0
    s = np.sin(np.pi * x[..., 0]) * np.sin(np.pi * x[..., 1]) / 5.0
    return ((1.0 + c) ** 2 - s**2) * density(exact_gradient(x))


PROBLEMS = {
    "density": Problem(
        "density1",
        SQUARE,
        source,
        Transport(SQUARE, density=density),
        exact=exact,
        note="#97, problem 1: the unit square onto itself, g(y) = exp(|y|^2 / 2).",
    ),
    "uniform": Problem(
        "density1-uniform",
        SQUARE,
        source,
        Transport(SQUARE),
        exact=exact,
        note="#97, problem 1 with g = 1: out of mass balance, no solution.",
    ),
}


def solver(arm: str, seed: int, accelerator: Accelerator) -> NeuralSolver:
    """The preset, or under ``uniform`` its parts composed without its mass check."""
    preset = TransportICNN(seed=seed, accelerator=accelerator)
    if arm == "density":
        return preset
    return NeuralSolver(
        network=preset.network,
        loss=preset.loss,
        sampler=preset.sampler,
        optimizer=preset.optimizer,
        max_steps=preset.max_steps,
        tol=preset.tol,
        seed=preset.seed,
        accelerator=preset.accelerator,
    )


def run_arm(arm: str, seed: int, accelerator: Accelerator) -> dict:
    """Train one arm, log it to MLflow, return its row."""
    import mlflow
    import torch

    torch.set_num_threads(1)
    problem = PROBLEMS[arm]
    solving = solver(arm, seed, accelerator)
    logger = tracking.MLflowLogger()
    with tracking.run(EXPERIMENT, run_name=f"{arm} seed={seed}"):
        result = solving.solve(problem, callbacks=[logger])
        errors = {}
        for where, points in (
            ("train", solving.collocation(problem).interior),
            ("test", shared_grid(problem.domain)),
        ):
            measured = gradient_map_error(
                gradient_fd(result.u, points), exact_gradient(points)
            )
            errors[f"{where}_rms"] = measured["gradient_rms"]
            errors[f"{where}_max"] = measured["gradient_max"]
        mlflow.log_params({"arm": arm, "device": result.info["device"]})
        mlflow.log_metrics(errors)
    metrics = logger.evaluation or evaluate(result)
    info = result.info
    return {
        "arm": arm,
        "seed": seed,
        **errors,
        "grid_max": metrics["max"],
        "nonconvex_fraction": metrics["nonconvex_fraction"],
        **{
            key: info["loss_terms"][key] for key in ("loss", "equation", "into", "onto")
        },
        "iterations": info["iterations"],
        "stop": info["stop"],
        "fingerprint": info["collocation"]["fingerprint"],
        "time": info["time"],
        "device": info["device"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--accelerator", choices=("cpu", "gpu", "auto"), default="gpu")
    parser.add_argument("--out", type=Path, default=CSV)
    args = parser.parse_args()
    start = time.time()
    context = get_context("spawn")  # CUDA cannot be forked
    with ProcessPoolExecutor(len(ARMS), mp_context=context) as pool:
        futures = [
            pool.submit(run_arm, arm, args.seed, args.accelerator) for arm in ARMS
        ]
        rows = [f.result() for f in futures]
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6e}" if isinstance(v, float) else v for k, v in row.items()}
            )
    for row in rows:
        print(
            f"{row['arm']}: train_rms {row['train_rms']:.3e}, "
            f"test_rms {row['test_rms']:.3e}, test_max {row['test_max']:.3e}, "
            f"loss {row['loss']:.3e}, stop {row['stop']} after {row['iterations']}"
        )
    print(f"wrote {args.out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
