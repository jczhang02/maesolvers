"""Check Finding 3 of fem_poisson.md: the error past the unit disk's inscribed polygon.

For P1 and P2 on ``domain_mesh(unit disk, n)``, the expdisk solve of
run_fem_poisson.py, it counts the points of the shared grid outside the
inscribed polygon, by an orientation test against the mesh's boundary
edges that does not use the cell search of maesolvers.fem; it prints and
logs the largest error at those points (``max_outside``), the largest at
the others (``max_inside``) and ``max_grid`` over the whole grid, beside
the receipt's ``max_grid`` from fem_poisson.csv, with which it must agree.

Each row is one MLflow run in maesolvers-fem-slivers-expdisk, named
degree=<k>-n=<n>. Moved into the repository from the data directory
(``logs/fem-infra-r6-slivers.py``, issue #121), unchanged in what it
computes. Run it on a100server from the repository root::

    just remote-bg fem-slivers env OMP_NUM_THREADS=8 python benchmarks/check_fem_slivers.py
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np
from run_fem_poisson import EXPDISK, PLANE, _exp_laplacian

import maesolvers.fem
from maesolvers import Dirichlet, tracking
from maesolvers.fem import domain_mesh, lagrange_basis, poisson, solution
from maesolvers.metrics import shared_grid

HERE = Path(__file__).parent


def outside_polygon(ring: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point lies outside a convex polygon.

    Parameters
    ----------
    ring
        Shape ``(m, 2)``: the polygon's vertices, counterclockwise.
    points
        Shape ``(k, 2)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(k,)``, True where a point lies to the right of an edge by
        more than ``1e-14`` in the cross product.
    """
    outside = np.zeros(len(points), dtype=bool)
    for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        cross = (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (
            points[:, 0] - a[0]
        )
        outside |= cross < -1e-14
    return outside


def main() -> None:
    """Solve, measure and log each row; print it beside the receipt's ``max_grid``."""
    import mlflow

    git = ("git", "rev-parse", "HEAD"), ("git", "status", "--short")
    commit, status = (subprocess.run(c, capture_output=True, text=True) for c in git)
    print("commit", commit.stdout.strip(), "status", repr(status.stdout))
    print("maesolvers.fem from", maesolvers.fem.__file__, flush=True)
    with (HERE / "fem_poisson.csv").open(newline="") as fh:
        receipt = {
            (int(r["degree"]), int(r["n"])): float(r["max_grid"])
            for r in csv.DictReader(fh)
            if r["problem"] == "expdisk"
            and r["solver"] == "direct"
            and r["mesh"] == "straight"
        }
    assert EXPDISK.exact is not None
    assert isinstance(EXPDISK.boundary, Dirichlet)
    grid = shared_grid(EXPDISK.domain)
    print("shared grid points", len(grid))
    for degree in (1, 2):
        for n in PLANE:
            mesh = domain_mesh(EXPDISK.domain, n)
            ring = np.asarray(mesh.p)[:, mesh.boundary_nodes()].T
            ring = ring[np.argsort(np.arctan2(ring[:, 1], ring[:, 0]))]
            outside = outside_polygon(ring, grid)
            basis = lagrange_basis(mesh, degree)
            dofs = poisson(basis, _exp_laplacian, EXPDISK.boundary.g, solver="direct")
            err = np.abs(solution(basis, dofs).u(grid) - EXPDISK.exact(grid))
            row = {
                "outside": float(outside.sum()),
                "max_grid": float(err.max()),
                "max_inside": float(err[~outside].max()),
            }
            if outside.any():
                row["max_outside"] = float(err[outside].max())
            print(
                f"degree {degree}, n {n}, boundary vertices {len(ring)}, "
                f"outside {int(outside.sum())}, "
                f"max_outside {row.get('max_outside', float('nan')):.4g}, "
                f"max_inside {row['max_inside']:.4g}, max_grid {row['max_grid']:.6g}, "
                f"receipt max_grid {receipt[degree, n]:.6g}, "
                f"equal {row['max_grid'] == receipt[degree, n]}",
                flush=True,
            )
            params = {"problem": "expdisk", "degree": degree, "n": n}
            with tracking.run(
                "maesolvers-fem-slivers-expdisk",
                params,
                run_name=f"degree={degree}-n={n}",
            ) as active:
                mlflow.log_metrics(row)
                print("  mlflow run", active.info.run_id, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
