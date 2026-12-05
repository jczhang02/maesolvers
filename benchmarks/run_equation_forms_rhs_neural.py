"""Regenerate equation_forms_rhs_neural.csv: PenaltyLoss presets on F(x, u, grad u) (#100).

A check of the right-hand side of ADR 0009 in the neural solvers, not a
reproduction: test problems 2 and 3 of #97 have no source paper and no T id
yet. Each arm trains one preset with its defaults, on the GPU, on one of

- ``rhs2``: test problem 2 at ``R = 2``, ``F = (1 + |p|^2)^2 / R^2`` on the
  unit square, ``F_p`` given;
- ``rhs3``: test problem 3, ``F = (-u)^(-4)`` on the disk of radius 0.5,
  ``F_u`` given;
- ``rhs2-fx`` and ``rhs3-fx``: the same solutions written with ``f(x)``,
  ``R^2 (R^2 - |x|^2)^(-2)``, so that the right-hand side's form is the only
  change between an arm and its ``-fx`` twin (the same seed gives the same
  collocation points and initial network);

and the presets ``PenaltyMLP`` and ``DirichletICNN`` on all four, and
``DirichletICNN`` with ``init_std = 0.3`` (``DirichletICNN-std0.3``) on
``rhs2`` and its twin, since the default ``init_std = 1`` starts with
``|grad u|`` of order ``5 x 10^4``, where test problem 2's ``F`` grows like
``|p|^4``. Each row
holds ``evaluate``'s errors on the shared grid, the loss terms and how the
training ended. Each arm is one MLflow run named ``<preset> seed=<seed>`` in
maesolvers-<preset>-<problem>. Run it on a100server from the repository
root, with one BLAS thread per process (``torch.set_num_threads`` does not
limit numpy's and SciPy's)::

    CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python benchmarks/run_equation_forms_rhs_neural.py
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from maesolvers import (
    RHS,
    Box,
    Dirichlet,
    DirichletICNN,
    Disk,
    NeuralSolver,
    PenaltyMLP,
    Problem,
    tracking,
)
from maesolvers.metrics import evaluate
from maesolvers.neural.solver import Accelerator

HERE = Path(__file__).parent
CSV = HERE / "equation_forms_rhs_neural.csv"
SQUARE = Box((0.0, 0.0), (1.0, 1.0))
CAP_DISK = Disk((0.0, 0.0), 0.5)
PRESETS = ("PenaltyMLP", "DirichletICNN", "DirichletICNN-std0.3")
ARMS = [
    *(
        (preset, key)
        for preset in PRESETS[:2]
        for key in ("rhs2", "rhs2-fx", "rhs3", "rhs3-fx")
    ),
    ("DirichletICNN-std0.3", "rhs2"),
    ("DirichletICNN-std0.3", "rhs2-fx"),
]
"""The (preset, problem) pairs, each trained once per seed."""

FIELDS = (
    "preset",
    "problem",
    "rhs",
    "seed",
    "max",
    "rms",
    "nonconvex_fraction",
    "eigmin",
    "loss",
    "equation",
    "iterations",
    "stop",
    "time",
    "device",
)


def sphere(radius: float):
    """``u = -sqrt(R^2 - |x|^2)``, Gaussian curvature ``1 / R^2``."""

    def u(x: np.ndarray) -> np.ndarray:
        return -np.sqrt(radius**2 - np.sum(np.asarray(x, dtype=float) ** 2, axis=-1))

    return u


def sphere_determinant(radius: float):
    """``det D^2 u = R^2 (R^2 - |x|^2)^(-2)``, the right-hand side as ``f(x)``."""

    def f(x: np.ndarray) -> np.ndarray:
        return (
            radius**2 / (radius**2 - np.sum(np.asarray(x, dtype=float) ** 2, -1)) ** 2
        )

    return f


def _square(p: np.ndarray) -> np.ndarray:
    return 1.0 + np.sum(p**2, axis=-1)


CURVATURE = RHS(
    lambda x, u, p: _square(p) ** 2 / 4.0,
    depends={"gradient"},
    derivative_p=lambda x, u, p: _square(p)[..., None] * p,
)
"""Test problem 2 at ``R = 2``: ``F = (1 + |p|^2)^2 / 4``, ``F_p = (1 + |p|^2) p``."""

CAP = RHS(
    lambda x, u, p: (-u) ** -4.0,
    depends={"u"},
    derivative_u=lambda x, u, p: 4.0 * (-u) ** -5.0,
)
"""Test problem 3: ``F = (-u)^(-4)``."""


def problem(name: str, domain, f, radius: float) -> Problem:
    """A Dirichlet problem whose solution is the sphere of ``radius``."""
    exact = sphere(radius)
    return Problem(name, domain, f, Dirichlet(exact), exact=exact)


PROBLEMS = {
    "rhs2": problem("rhs2", SQUARE, CURVATURE, 2.0),
    "rhs2-fx": problem("rhs2-fx", SQUARE, sphere_determinant(2.0), 2.0),
    "rhs3": problem("rhs3", CAP_DISK, CAP, 1.0),
    "rhs3-fx": problem("rhs3-fx", CAP_DISK, sphere_determinant(1.0), 1.0),
}


def preset(
    name: str, seed: int, accelerator: Accelerator, max_steps: int | None
) -> NeuralSolver:
    """The preset with its defaults, or ``DirichletICNN`` with ``init_std = 0.3``."""
    budget = {} if max_steps is None else {"max_steps": max_steps}
    if name == "PenaltyMLP":
        return PenaltyMLP(seed=seed, accelerator=accelerator, **budget)
    if name == "DirichletICNN":
        return DirichletICNN(seed=seed, accelerator=accelerator, **budget)
    return DirichletICNN(seed=seed, accelerator=accelerator, init_std=0.3, **budget)


def run_arm(
    name: str,
    key: str,
    seed: int,
    accelerator: Accelerator,
    max_steps: int | None,
    log: bool,
) -> dict:
    """Train one arm, log it to MLflow if ``log``, return its row."""
    import torch

    torch.set_num_threads(1)
    case = PROBLEMS[key]
    solving = preset(name, seed, accelerator, max_steps)
    if log:
        experiment = f"maesolvers-{type(solving).__name__.lower()}-{key}"
        logger = tracking.MLflowLogger()
        with tracking.run(experiment, run_name=f"{name} seed={seed}"):
            result = solving.solve(case, callbacks=[logger])
        metrics = logger.evaluation or evaluate(result)
    else:
        result = solving.solve(case)
        metrics = evaluate(result)
    info = result.info
    return {
        "preset": name,
        "problem": key,
        "rhs": "F(x, u, grad u)" if isinstance(case.f, RHS) else "f(x)",
        "seed": seed,
        "max": metrics["max"],
        "rms": metrics["rms"],
        "nonconvex_fraction": metrics["nonconvex_fraction"],
        "eigmin": metrics["eigmin"],
        "loss": info["loss_terms"]["loss"],
        "equation": info["loss_terms"]["equation"],
        "iterations": info["iterations"],
        "stop": info["stop"],
        "time": info["time"],
        "device": info["device"],
    }


def main() -> None:
    """Train every arm in parallel processes and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--accelerator", choices=("cpu", "gpu", "auto"), default="gpu")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=None, help="for a smoke run")
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--out", type=Path, default=CSV)
    args = parser.parse_args()
    arms = [(name, key, seed) for seed in args.seeds for name, key in ARMS]
    start = time.time()
    context = get_context("spawn")  # CUDA cannot be forked
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = {
            pool.submit(
                run_arm, *arm, args.accelerator, args.max_steps, not args.no_mlflow
            ): arm
            for arm in arms
        }
        for future, (name, key, seed) in futures.items():
            try:
                rows.append(future.result())
            except Exception as error:  # one failed arm keeps the others' rows
                print(f"{name} {key} seed {seed} failed: {error!r}", flush=True)
                rows.append(
                    {
                        "preset": name,
                        "problem": key,
                        "seed": seed,
                        "stop": f"error: {type(error).__name__}",
                    }
                )
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6e}" if isinstance(v, float) else v for k, v in row.items()}
            )
    for row in rows:
        if "max" not in row:
            continue
        print(
            f"{row['preset']} {row['problem']} seed {row['seed']}: max {row['max']:.3e}, "
            f"loss {row['loss']:.3e}, stop {row['stop']} after {row['iterations']}, "
            f"{row['time']:.0f} s on {row['device']}",
            flush=True,
        )
    print(f"wrote {args.out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
