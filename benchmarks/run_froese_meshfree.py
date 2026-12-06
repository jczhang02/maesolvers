"""Regenerate froese_meshfree.csv: Table 1 of Froese 2017 with FDMeshfree (issue #44).

B. D. Froese, "Convergent approximation of non-continuous surfaces of
prescribed Gaussian curvature", arXiv 1601.06315v4, Table 1: the errors of
its meshfree monotone scheme on the three examples of Section 6.4, on the
half of the unit disc where ``x > 0``, at ``h = 2^-3`` to ``2^-7``;
sources.md transcribes it and froese_meshfree.md compares. The examples:

- ``T59``: ``u = |-x sin(pi/10) + y cos(pi/10)|``, curvature 0;
- ``T60``: the unit hemisphere ``u = -sqrt(1 - x^2 - y^2)``, curvature 1;
- ``noncontinuous``: T60's equation and solution with the data
  ``g = -sqrt(1 - x^2 - y^2) + x/4``, which the solution does not attain
  (Section 6.4.3); it has no survey id, so it is built here.

Each row solves one example with ``FDMeshfree(n=2^k)`` and measures the
error at the points of the cloud: ``linf``, the largest ``|u - u_h|`` over
all of them (zero at the boundary points on T59 and T60), ``linf_grid``
over the grid points alone, and ``l1``, ``h^2`` times the sum of
``|u - u_h|`` over the grid points, our reading of the paper's undefined
``L^1`` norm. ``variant`` ``default`` is the scheme's defaults, the
reading committed in froese_meshfree.md before any of these runs, on which
the level is judged; the other variants change one parameter each, as a
sensitivity, not as the result:

- ``text-count``: ``boundary_density=4/3``, so that the boundary has about
  ``4 / h^(3/2)`` points in all, the count of the paper's text, instead of
  the count of its Figure 3;
- ``clearance-quarter``: ``clearance=0.25``, the grid points down to
  ``h/4`` from the boundary instead of ``h/2``;
- ``frames-plus-one``: one frame more than ``ceil(h^(-1/4))``.

Each row is one MLflow run in ``maesolvers-froese_meshfree-<example>``,
named ``<variant>-k=<k>``, with Newton's residual at every step, unless
``--no-mlflow`` is given. The CSV grows row by row, so write it outside
the checkout, as below, or the later runs see a dirty one. Run it on
a100server from the repository root::

    just remote-bg froese-table1 env OMP_NUM_THREADS=4 python \\
        benchmarks/run_froese_meshfree.py \\
        --out /jczhang02/maesolvers-data/data/froese_meshfree/table1.csv

``--variants`` and ``--sizes`` pick part of the table.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import T59, T60, Dirichlet, FDMeshfree, Problem, tracking
from maesolvers.classical.meshfree import frame_count

HERE = Path(__file__).resolve().parent


def _noncontinuous_data(x: np.ndarray) -> np.ndarray:
    """The data of Section 6.4.3: the hemisphere plus ``x / 4``."""
    x = np.asarray(x, dtype=float)
    hemisphere = -np.sqrt(np.maximum(1.0 - np.sum(x**2, axis=-1), 0.0))
    return hemisphere + x[..., 0] / 4.0


NONCONTINUOUS = Problem(
    "noncontinuous",
    T60.domain,
    T60.f,
    Dirichlet(_noncontinuous_data),
    exact=T60.exact,
    note="Froese 2017, Section 6.4.3: T60 with the data u + x/4, not attained.",
)

EXAMPLES: dict[str, Problem] = {
    "T59": T59,
    "T60": T60,
    "noncontinuous": NONCONTINUOUS,
}

PUBLISHED_LINF: dict[str, tuple[float, ...]] = {
    "T59": (9.45e-2, 9.27e-2, 6.48e-2, 6.41e-2, 3.18e-2),
    "T60": (1.94e-1, 1.61e-1, 1.28e-1, 1.09e-1, 8.80e-2),
    "noncontinuous": (3.55e-1, 3.33e-1, 3.05e-1, 2.90e-1, 2.74e-1),
}
"""Table 1, ``||u - u_h||_inf`` at ``h = 2^-3`` to ``2^-7``."""

PUBLISHED_L1: dict[str, tuple[float, ...]] = {
    "noncontinuous": (2.12e-1, 1.83e-1, 1.60e-1, 1.33e-1, 9.53e-2),
}
"""Table 1, ``||u - u_h||_1`` of the non-continuous example."""

SIZES = (3, 4, 5, 6, 7)

VARIANTS: dict[str, Callable[[int], dict[str, Any]]] = {
    "default": lambda k: {},
    "text-count": lambda k: {"boundary_density": 4.0 / 3.0},
    "clearance-quarter": lambda k: {"clearance": 0.25},
    "frames-plus-one": lambda k: {"frames": frame_count(2.0**-k) + 1},
}


def row(name: str, k: int, variant: str, log: bool) -> dict[str, Any]:
    """Solve one example at ``h = 2^-k`` and return its CSV row."""
    problem = EXAMPLES[name]
    n = 2**k
    h = 1.0 / n
    solver = FDMeshfree(n=n, **VARIANTS[variant](k))
    start = time.perf_counter()
    result = solver.solve(problem)
    elapsed = time.perf_counter() - start
    nodes, values = result.nodes, result.values
    interior = result.interior
    assert nodes is not None and values is not None and interior is not None
    assert problem.exact is not None
    errors = np.abs(values - problem.exact(nodes))
    info = result.info
    index = SIZES.index(k)
    published = PUBLISHED_LINF[name][index]
    published_l1 = PUBLISHED_L1[name][index] if name in PUBLISHED_L1 else None
    linf = float(np.max(errors))
    l1 = float(h * h * np.sum(errors[interior]))
    out: dict[str, Any] = {
        "example": name,
        "variant": variant,
        "k": k,
        "h": h,
        "frames": info["frames"],
        "radius": f"{info['radius']:.6e}",
        "grid_points": int(np.count_nonzero(interior)),
        "boundary_points": info["boundary_points"],
        "dropped": info["dropped"],
        "linf": f"{linf:.6e}",
        "linf_grid": f"{float(np.max(errors[interior])):.6e}",
        "l1": f"{l1:.6e}",
        "published_linf": published,
        "ratio_linf": f"{linf / published:.4f}",
        "published_l1": "" if published_l1 is None else published_l1,
        "ratio_l1": "" if published_l1 is None else f"{l1 / published_l1:.4f}",
        "converged": info["converged"],
        "iterations": info["iterations"],
        "residual_max": f"{info['residual_max']:.3e}",
        "time": f"{elapsed:.2f}",
    }
    if log:
        import mlflow

        with tracking.run(
            f"maesolvers-froese_meshfree-{name}",
            params={
                **tracking.flatten(solver.hparams),
                "example": name,
                "variant": variant,
                "h": h,
            },
            run_name=f"{variant}-k={k}",
        ):
            for step, residual in enumerate(info["history"], start=1):
                mlflow.log_metric("residual", residual, step=step)
            mlflow.log_metrics(
                {
                    key: float(out[key])
                    for key in (
                        "linf",
                        "linf_grid",
                        "l1",
                        "ratio_linf",
                        "iterations",
                        "residual_max",
                        "time",
                        "grid_points",
                        "boundary_points",
                        "dropped",
                        "frames",
                    )
                }
                | {"converged": float(info["converged"])}
            )
    print(
        f"{variant} {name} k={k}: linf {linf:.4e} (paper {published:.2e}, "
        f"ratio {linf / published:.3f}) l1 {l1:.4e} it {info['iterations']} "
        f"converged {info['converged']} time {elapsed:.1f}s",
        flush=True,
    )
    return out


def main() -> None:
    """Parse the command line and run the rows, appending each to the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "froese_meshfree.csv")
    parser.add_argument(
        "--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS)
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = not args.out.exists()
    with args.out.open("a", newline="") as fh:
        writer: csv.DictWriter[str] | None = None
        for variant in args.variants:
            for name in EXAMPLES:
                for k in args.sizes:
                    values = row(name, k, variant, not args.no_mlflow)
                    if writer is None:
                        writer = csv.DictWriter(fh, fieldnames=list(values))
                        if header:
                            writer.writeheader()
                    writer.writerow(values)
                    fh.flush()


if __name__ == "__main__":
    main()
