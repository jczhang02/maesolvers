"""Diagnostics of the curved disk mesh for fem_poisson.md (issue #112).

Two checks of isoparametric P2 on ``domain_mesh(disk, n, curved=True)``,
each row an MLflow run named diagnostic-<mesh>-n=<n>:

- ``quadratic``: the quadratic smoke test of ``tests/test_fem.py``,
  ``u = |x|^2 + (0.3, -0.6) . x + 0.1`` on the disk of centre ``(0.2, -0.1)``
  and radius ``0.7`` with ``g = u`` and ``laplace u = 4``, solved by
  `maesolvers.fem.poisson` on the straight and the curved mesh and measured
  by `evaluate` (experiment maesolvers-fem-poisson-quadratic). P2 holds the
  quadratic on straight-edged cells, but not on curved ones, where it is a
  quartic of the reference coordinates (fem_poisson.md, Finding 2).
- ``slivers``: on the unit disk at the receipt's ``n``, the points of the
  shared grid that lie outside the curved mesh, and how far each boundary
  edge's parabola lies inside the circle, against ``R (pi / (6 m))^4 / 32``
  (experiment maesolvers-fem-slivers-expdisk; fem_poisson.md, Finding 3).

Run it on a100server from the repository root::

    just remote env OMP_NUM_THREADS=1 python benchmarks/check_fem_curved.py
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np

from maesolvers import Dirichlet, Disk, Problem, Result, tracking
from maesolvers.fem import domain_mesh, lagrange_basis, poisson, solution
from maesolvers.fem.functions import _INSIDE, _CurvedLocator
from maesolvers.metrics import evaluate, shared_grid

OFF_DISK = Disk((0.2, -0.1), 0.7)
UNIT_DISK = Disk((0.0, 0.0), 1.0)
SLOPE = np.array([0.3, -0.6])


def _quadratic(x: np.ndarray) -> np.ndarray:
    """``|x|^2 + slope . x + 0.1``, whose Laplacian is 4."""
    return np.sum(x**2, axis=-1) + x @ SLOPE + 0.1


QUADRATIC = Problem(
    "quadratic",
    OFF_DISK,
    lambda x: np.full(np.shape(x)[:-1], 4.0),
    Dirichlet(_quadratic),
    exact=_quadratic,
    note="The quadratic smoke test of tests/test_fem.py on its off-centre disk.",
)


def quadratic(n: int, curved: bool) -> dict[str, float]:
    """``evaluate`` of P2's Poisson solve of the quadratic on one mesh."""
    basis = lagrange_basis(domain_mesh(OFF_DISK, n, curved=curved), 2)
    dofs = poisson(basis, lambda x: np.full(x.shape[:-1], 4.0), _quadratic)
    s = solution(basis, dofs)
    result = Result(
        QUADRATIC,
        s.u,
        hessian=s.hessian,
        nodes=s.nodes,
        values=s.values,
        node_hessian=s.node_hessian,
        interior=s.interior,
        info={"unknowns": s.unknowns},
    )
    m = evaluate(result)
    keys = ("max", "rms", "max_grid", "rms_grid", "eigmin", "nonconvex_fraction")
    return {k: float(m[k]) for k in keys}


def slivers(n: int) -> dict[str, float]:
    """Points of the unit disk's shared grid outside the curved mesh, and its gap."""
    mesh = domain_mesh(UNIT_DISK, n, curved=True)
    locator = _CurvedLocator(mesh)
    grid = shared_grid(UNIT_DISK)
    cells = locator.find(grid)
    score = locator._score(grid, cells[:, None])[:, 0]
    # Each boundary edge's parabola, sampled finely; its node is local 3, 4 or 5.
    vertices = np.asarray(mesh.p).T
    outer = np.asarray(mesh.boundary_facets())
    a, b = np.asarray(mesh.facets)[:, outer]
    node = vertices[mesh.t.max() + 1 + outer]
    t = np.linspace(0.0, 1.0, 1001)[:, None, None]
    curve = (
        (1 - t) * (1 - 2 * t) * vertices[a]
        + t * (2 * t - 1) * vertices[b]
        + 4 * t * (1 - t) * node
    )
    gap = UNIT_DISK.radius - np.linalg.norm(curve, axis=-1)
    rings = -(-n // 2)
    return {
        "grid_points": float(len(grid)),
        "outside": float(np.sum(score < -_INSIDE)),
        "smallest_score": float(np.min(score)),
        "gap_max": float(np.max(gap)),
        "gap_min": float(np.min(gap)),
        "gap_estimate": float(UNIT_DISK.radius * (np.pi / (6 * rings)) ** 4 / 32),
    }


def main() -> None:
    """Run both checks, print each row and log it to MLflow."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args()
    threads = os.environ.get("OMP_NUM_THREADS", "unset")
    rows: list[tuple[str, dict[str, Any], dict[str, float]]] = []
    for curved in (False, True):
        mesh = "curved" if curved else "straight"
        for n in (4, 8, 16, 32, 64):
            params: dict[str, Any] = {
                "problem": "quadratic",
                "n": n,
                "degree": 2,
                "mesh": mesh,
            }
            rows.append(
                ("maesolvers-fem-poisson-quadratic", params, quadratic(n, curved))
            )
            print(rows[-1], flush=True)
    for n in (8, 16, 32, 64, 128, 256):
        params = {"problem": "expdisk", "n": n, "mesh": "curved"}
        rows.append(("maesolvers-fem-slivers-expdisk", params, slivers(n)))
        print(rows[-1], flush=True)
    if args.no_mlflow:
        return
    import mlflow

    for experiment, params, metrics in rows:
        name = f"diagnostic-{params['mesh']}-n={params['n']}"
        with tracking.run(
            experiment, {**params, "omp_num_threads": threads}, run_name=name
        ):
            mlflow.log_metrics(metrics)


if __name__ == "__main__":
    main()
