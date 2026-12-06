"""Regenerate bfo2014_table4.csv and bfo2014_density.csv: FDTransport with a target density.

Table 4 of Benamou, Froese and Oberman, J. Comput. Phys. 260 (2014), Section
6.4, maps Gaussian densities on ``[-1, 1]^2`` both ways: the source ``rho_X``,
``2 + exp(-0.5 |x - c|^2 / 0.2^2) / 0.2^2`` with ``c`` the corner of the
quadrant of ``x``, onto the target ``rho_Y``, the same Gaussian at the centre,
and back. It has no exact solution; it prints, against ``N_X``, the distance
``max_x |grad u(grad u*(x)) - x|`` between the forward map ``grad u`` and the
inverse of the inverse map ``grad u*``, and the Newton iterations and CPU
times of both solves. ``rho_X`` is written through ``1 - |x_i|``, the distance
to the nearest corner along each axis, which is the paper's formula in every
quadrant and extends it to a positive density on all of ``R^2``, as a target
density must be (ADR 0009); both densities come with their exact gradients.

The distance, fixed before any run:

- the grid has ``n`` cells per side, ``h = 2 / n``; the paper's ``N_X``
  counts nodes (Section 5.2.1), so ``n = N - 1`` (``bfo2014.md``, Finding 1),
  and ``n = N`` is the variant ``cells``;
- ``x`` runs over the interior nodes, off the boundary ring (``distance_max``,
  ``distance_rms``), as the gradient errors of Tables 1 to 3 do, and over every
  node (``distance_max_ring``);
- ``grad u*(x)`` is the centred difference of the inverse solve's node values
  at ``x`` (the paper's Section 3.1), one-sided on the ring;
- ``grad u`` at the point ``y = grad u*(x)``, which is not a node, is the
  bilinear interpolation of the forward solve's nodal gradient (centred
  inside, one-sided on the ring) at ``y`` clipped to the square;
  ``clipped`` counts the points ``y`` outside it.

Each row of bfo2014_table4.csv is one pair of solves, ``preset`` (FDTransport)
or ``poisson_start`` (Newton on the same filtered scheme from the Poisson
start ``laplace u = k sqrt(f / g(y_0))``, the paper's iteration), with the
iterations and times of both and the distance.

bfo2014_density.csv is the check of #99 on test problem 1 of #97, which has
no source paper and no T id (the same problem as tests/density.py): the unit
square onto itself with ``g(y) = exp(|y|^2 / 2)`` and ``u = |x|^2 / 2 -
cos(pi x1) cos(pi x2) / (5 pi^2)``, so ``f = det D^2 u g(grad u)``, solved by
FDTransport(n) with ``grad g`` exact (``exact``) and by central differences
(``central``); each row holds the max and RMS gradient-map error at the
interior nodes (as T16's rows of bfo2014.csv) and ``evaluate``'s max error of
``u``, whose orders bfo2014.md compares with T16's.

Every pair of Table 4 is one MLflow run in maesolvers-bfo2014-table4 with
the forward and the inverse solve as nested runs, and every solve of test
problem 1 one run in maesolvers-bfo2014-density1, unless --no-mlflow is
given; the tasks run in --processes worker processes, one thread each. Run
it on a100server from the repository root::

    just remote-bg bfo2014-density env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        MKL_NUM_THREADS=1 python benchmarks/run_bfo2014_density.py --processes 16
"""

from __future__ import annotations

import argparse
import csv
import time
from contextlib import nullcontext
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from maesolvers import Box, FDTransport, Newton, Problem, Solver, Transport, tracking
from maesolvers.core.result import Result
from maesolvers.metrics import evaluate, gradient_fd, gradient_map_error

HERE = Path(__file__).parent
GRIDS = (32, 64, 128, 256, 512)
"""N_X of Table 4."""
DENSITY_GRIDS = (32, 64, 128, 256, 512)
"""n of the check on test problem 1."""
SQUARE = Box((-1.0, -1.0), (1.0, 1.0))
SIGMA = 0.2
"""The standard deviation of the paper's Gaussians."""

# Published, as printed (Table 4, checked against the page image of p. 121):
# N: (max distance, iterations forward, inverse, CPU seconds forward, inverse)
TABLE4 = {
    32: ("0.2337", 4, 5, 0.2, 0.2),
    64: ("0.1252", 5, 6, 0.4, 0.8),
    128: ("0.0649", 5, 6, 1.9, 3.4),
    256: ("0.0329", 8, 8, 15.7, 20.8),
    512: ("0.0165", 9, 10, 91.3, 128.4),
}


def _gaussian(r2: np.ndarray) -> np.ndarray:
    """``2 + exp(-0.5 r2 / 0.2^2) / 0.2^2``, the paper's density at squared distance r2."""
    return 2.0 + np.exp(-0.5 * r2 / SIGMA**2) / SIGMA**2


def rho_y(y: np.ndarray) -> np.ndarray:
    """The paper's target density, a Gaussian at the centre of the square."""
    return _gaussian(np.sum(np.asarray(y, dtype=float) ** 2, axis=-1))


def rho_y_gradient(y: np.ndarray) -> np.ndarray:
    """``grad rho_Y(y) = -(y / 0.2^2) (rho_Y(y) - 2)``."""
    y = np.asarray(y, dtype=float)
    return -(y / SIGMA**2) * (rho_y(y) - 2.0)[..., None]


def rho_x(x: np.ndarray) -> np.ndarray:
    """The paper's source density, a Gaussian at the corner of each quadrant.

    ``|x - c|^2 = sum_i (1 - |x_i|)^2`` for the corner ``c = (sign x1, sign
    x2)``: the paper's formula in each quadrant, continuous across the axes
    and positive on all of ``R^2``.
    """
    x = np.asarray(x, dtype=float)
    return _gaussian(np.sum((1.0 - np.abs(x)) ** 2, axis=-1))


def rho_x_gradient(x: np.ndarray) -> np.ndarray:
    """``grad rho_X``; zero across the axes, where the two sides' slopes cancel."""
    x = np.asarray(x, dtype=float)
    pull = np.sign(x) * (1.0 - np.abs(x)) / SIGMA**2
    return pull * (rho_x(x) - 2.0)[..., None]


FORWARD = Problem(
    "table4-forward",
    SQUARE,
    rho_x,
    Transport(SQUARE, density=rho_y, density_gradient=rho_y_gradient),
    note="BFO 2014, Section 6.4: four corner Gaussians onto a centred one.",
)
INVERSE = Problem(
    "table4-inverse",
    SQUARE,
    rho_y,
    Transport(SQUARE, density=rho_x, density_gradient=rho_x_gradient),
    note="BFO 2014, Section 6.4: the centred Gaussian onto four corner ones.",
)

# Test problem 1 of #97 (tests/density.py, which a script does not see)
UNIT = Box((0.0, 0.0), (1.0, 1.0))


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


def density_gradient(y: np.ndarray) -> np.ndarray:
    """``grad g(y) = y g(y)``."""
    y = np.asarray(y, dtype=float)
    return y * density(y)[..., None]


def source(x: np.ndarray) -> np.ndarray:
    """The source density ``f = det D^2 u g(grad u)``."""
    x = np.asarray(x, dtype=float)
    c = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1]) / 5.0
    s = np.sin(np.pi * x[..., 0]) * np.sin(np.pi * x[..., 1]) / 5.0
    return ((1.0 + c) ** 2 - s**2) * density(exact_gradient(x))


DENSITY1 = {
    gradient: Problem(
        "density1",
        UNIT,
        source,
        Transport(
            UNIT,
            density=density,
            density_gradient=density_gradient if gradient == "exact" else None,
        ),
        exact=exact,
        note="#97, problem 1: the unit square onto itself, g(y) = exp(|y|^2 / 2).",
    )
    for gradient in ("exact", "central")
}


def table4_solver(variant: str, n: int) -> Solver:
    """The preset, or Newton on its filtered scheme from the Poisson start."""
    preset = FDTransport(n=n)
    if variant == "poisson_start":
        return Newton(scheme=preset.scheme, max_iter=preset.max_iter, tol=preset.tol)
    return preset


def nodal_gradient(result: Result, n: int) -> np.ndarray:
    """Shape ``(n + 1, n + 1, 2)``: centred differences inside, one-sided on the ring."""
    h = result.info["h"][0]
    values = np.asarray(result.values).reshape(n + 1, n + 1)
    return np.stack(np.gradient(values, h, edge_order=1), axis=-1)


def distances(forward: Result, inverse: Result, n: int) -> dict[str, float]:
    """``|grad u(grad u*(x)) - x|`` at the nodes, the measure of Table 4."""
    axis = np.linspace(-1.0, 1.0, n + 1)
    nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    forward_gradient = nodal_gradient(forward, n)
    maps = [
        RegularGridInterpolator((axis, axis), forward_gradient[..., k])
        for k in range(2)
    ]
    y = nodal_gradient(inverse, n)  # grad u*(x) at every node
    outside = np.any(np.abs(y) > 1.0, axis=-1)
    inside = np.clip(y, -1.0, 1.0)
    back = np.stack([m(inside.reshape(-1, 2)) for m in maps], axis=-1)
    gap = np.linalg.norm(back.reshape(nodes.shape) - nodes, axis=-1)
    interior = gap[1:-1, 1:-1]
    return {
        "distance_max": float(np.max(interior)),
        "distance_rms": float(np.sqrt(np.mean(interior**2))),
        "distance_max_ring": float(np.max(gap)),
        "clipped": int(np.sum(outside[1:-1, 1:-1])),
        "clipped_ring": int(np.sum(outside)),
    }


def _solve(solver: Solver, problem: Problem, log: bool, name: str) -> Result:
    """Solve, as a nested MLflow run when ``log``."""
    if not log:
        return solver.solve(problem)
    experiment = "maesolvers-bfo2014-table4"
    with tracking.run(experiment, run_name=name, nested=True):
        return solver.solve(problem, callbacks=[tracking.MLflowLogger()])


def table4(task: tuple[str, str, int, bool]) -> dict[str, Any]:
    """One row of bfo2014_table4.csv: a forward and an inverse solve."""
    variant, convention, N, log = task
    n = N - 1 if convention == "nodes" else N
    solver = table4_solver(variant, n)
    run_name = f"N={N} n={n} {variant}"
    start = time.time()
    with (
        tracking.run("maesolvers-bfo2014-table4", run_name=run_name)
        if log
        else (nullcontext())
    ):
        forward = _solve(solver, FORWARD, log, f"{run_name} forward")
        inverse = _solve(solver, INVERSE, log, f"{run_name} inverse")
        measured = distances(forward, inverse, n)
        if log:
            import mlflow

            mlflow.log_metrics(measured)
    wall = time.time() - start
    published, its_f, its_i, cpu_f, cpu_i = TABLE4[N]
    row: dict[str, Any] = {
        "variant": variant,
        "convention": convention,
        "N": N,
        "n": n,
        "published_distance": published,
        **measured,
    }
    for which, result, its, cpu in (
        ("forward", forward, its_f, cpu_f),
        ("inverse", inverse, its_i, cpu_i),
    ):
        info = result.info
        row |= {
            f"published_iterations_{which}": its,
            f"iterations_{which}": info["iterations"],
            f"start_iterations_{which}": info.get("start_iterations", ""),
            f"start_converged_{which}": info.get("start_converged", ""),
            f"converged_{which}": info["converged"],
            f"residual_max_{which}": info["residual_max"],
            f"u_anchor_{which}": info["u_anchor"],
            f"monotone_fraction_{which}": info["monotone_fraction"],
            f"published_time_{which}": cpu,
            f"time_{which}": info["time"],
        }
    row["wall"] = wall
    print(f"{run_name}: max distance {measured['distance_max']:.4f}", flush=True)
    return row


def density1(task: tuple[str, int, bool]) -> dict[str, Any]:
    """One row of bfo2014_density.csv: FDTransport(n) on test problem 1."""
    gradient, n, log = task
    problem = DENSITY1[gradient]
    solver = FDTransport(n=n)
    run_name = f"n={n} gradient={gradient}"
    experiment = "maesolvers-bfo2014-density1"
    with tracking.run(experiment, run_name=run_name) if log else nullcontext():
        callbacks = [tracking.MLflowLogger()] if log else []
        result = solver.solve(problem, callbacks=callbacks)
        assert result.nodes is not None and result.interior is not None
        points = result.nodes[result.interior]
        errors = gradient_map_error(
            gradient_fd(result.u, points, step=result.info["h"][0]),
            exact_gradient(points),
        )
        if log:
            import mlflow

            mlflow.log_metrics(errors)
    measured = evaluate(result)
    info = result.info
    print(f"density1 {run_name}: max {errors['gradient_max']:.4e}", flush=True)
    return {
        "gradient": gradient,
        "n": n,
        "gradient_max": errors["gradient_max"],
        "gradient_rms": errors["gradient_rms"],
        "u_max": measured["max"],
        "u_rms": measured["rms"],
        "iterations": info["iterations"],
        "start_iterations": info["start_iterations"],
        "start_converged": info["start_converged"],
        "converged": info["converged"],
        "residual_max": info["residual_max"],
        "u_anchor": info["u_anchor"],
        "monotone_fraction": info["monotone_fraction"],
        "time": info["time"],
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def main() -> None:
    """Parse the command line, run the solves, write the CSVs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=16, help="worker processes")
    parser.add_argument("--grids", type=int, nargs="+", default=list(GRIDS))
    parser.add_argument(
        "--density-grids", type=int, nargs="+", default=list(DENSITY_GRIDS)
    )
    parser.add_argument("--table4-out", type=Path, default=HERE / "bfo2014_table4.csv")
    parser.add_argument(
        "--density-out", type=Path, default=HERE / "bfo2014_density.csv"
    )
    args = parser.parse_args()
    log = not args.no_mlflow
    pairs = [
        (variant, convention, N, log)
        for N in sorted(args.grids, reverse=True)
        for convention in ("nodes", "cells")
        for variant in ("preset", "poisson_start")
    ]
    solves = [
        (gradient, n, log)
        for n in sorted(args.density_grids, reverse=True)
        for gradient in ("exact", "central")
    ]
    with Pool(args.processes) as pool:
        found = pool.map_async(table4, pairs, 1)
        checked = pool.map_async(density1, solves, 1)
        rows, density_rows = found.get(), checked.get()
    order = {"preset": 0, "poisson_start": 1, "nodes": 0, "cells": 1}
    rows.sort(key=lambda r: (order[r["variant"]], order[r["convention"]], r["N"]))
    density_rows.sort(key=lambda r: (r["gradient"] != "exact", r["n"]))
    _write(args.table4_out, rows)
    _write(args.density_out, density_rows)


if __name__ == "__main__":
    main()
