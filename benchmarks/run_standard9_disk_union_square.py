"""Probe FDNewton and FDPoisson on T39 and T40, the problems on DiskUnionSquare (#74).

No paper runs the standard 9-point scheme on these two problems of
Feng-Jensen 2017 (feng_jensen2017.md), so there is no table to reproduce:
the probe records which discrete root each iteration reaches, for the
findings of docs/methods/standard9.md ("T39 and T40 on DiskUnionSquare").

Each solve runs a preset at its defaults with n cells per side of the
bounding box [-1, 1]^2 (h = 2/n), n in SIZES, and is one MLflow run named
``diagnostic-n=<n>`` in ``maesolvers-<preset in lower case>-<problem>``,
with the metrics of ``evaluate`` and every step's measure (MLflowLogger),
and besides them: ``residual_max`` and ``min_step`` from ``Result.info``;
``above`` and ``below``, the largest amounts by which the node values lie
above and below the exact solution; ``eigmax``, the largest eigenvalue of
the node Hessian at the unknowns; ``nonconvex_1e-6``, the share of the
unknowns whose smallest eigenvalue is below -1e-6 (on T40 the exact Hessian
is zero off the kink, so ``evaluate``'s ``nonconvex_fraction``, the share
below 0, counts rounding), and ``nonconvex_radius``, the largest ``|x|`` of
these unknowns (0 if there is none); and ``load_start`` and ``load_end``, the
1-minute load average when the solve starts and ends. One line per solve is
printed. The solves run in --processes worker processes, the largest grids
first. Nothing is written into the checkout, so no run sees it dirty.
--presets, --problems and --sizes pick a subset; --max-iter overrides the
presets' step budget, and its runs are named
``diagnostic-n=<n>-max_iter=<m>`` (docs/methods/standard9.md, Finding 2).
Run it on a100server from the repository root::

    just remote-bg w4-disk-union-square-probe env OMP_NUM_THREADS=1 \\
        MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python benchmarks/run_standard9_disk_union_square.py --processes 7
    just remote-bg w4-disk-union-square-budget env OMP_NUM_THREADS=1 \\
        MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python benchmarks/run_standard9_disk_union_square.py --presets FDPoisson \\
        --problems T40 --sizes 64 128 --max-iter 200000 --processes 2
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import mlflow
import numpy as np

from maesolvers import T39, T40, FDNewton, FDPoisson, Problem, tracking

SIZES = (8, 16, 32, 64, 128, 256)
"""Cells per side of the grid over [-1, 1]^2."""

PROBLEMS: dict[str, Problem] = {"T39": T39, "T40": T40}
PRESETS = {"FDNewton": FDNewton, "FDPoisson": FDPoisson}
STRICT = 1e-6
"""An eigenvalue below -STRICT counts as negative in ``nonconvex_1e-6``."""


def probe(case: tuple[str, str, int, int | None]) -> str:
    """Solve one case in its own MLflow run; return the printed line."""
    preset, name, n, max_iter = case
    budget = {} if max_iter is None else {"max_iter": max_iter}
    solver, problem = PRESETS[preset](n=n, **budget), PROBLEMS[name]
    logger = tracking.MLflowLogger()
    experiment = f"maesolvers-{preset.lower()}-{name}"
    run_name = f"diagnostic-n={n}" + (
        "" if max_iter is None else f"-max_iter={max_iter}"
    )
    with tracking.run(experiment, run_name=run_name):
        load_start = os.getloadavg()[0]
        result = solver.solve(problem, callbacks=[logger])
        load_end = os.getloadavg()[0]
        m = logger.evaluation
        nodes, values, interior = result.nodes, result.values, result.interior
        hessian, exact = result.node_hessian, problem.exact
        assert m is not None  # set when the solve ends
        assert nodes is not None and values is not None and interior is not None
        assert hessian is not None and exact is not None
        error = values - exact(nodes)
        eig = np.linalg.eigvalsh(hessian[interior])
        negative = eig[:, 0] < -STRICT
        radius = np.linalg.norm(nodes[interior][negative], axis=-1)
        extra = {
            "residual_max": result.info["residual_max"],
            "min_step": result.info["min_step"],
            "above": float(np.max(error)),
            "below": float(np.max(-error)),
            "eigmax": float(np.max(eig[:, 1])),
            "nonconvex_1e-6": float(np.mean(negative)),
            "nonconvex_radius": float(np.max(radius, initial=0.0)),
            "load_start": load_start,
            "load_end": load_end,
        }
        mlflow.log_metrics(extra)
    worst = nodes[np.argmax(np.abs(error))]
    return (
        f"{preset} {name} {run_name}: converged {result.info['converged']}, "
        f"{m['iterations']} steps, max {m['max']:.4g} at ({worst[0]:.3f}, "
        f"{worst[1]:.3f}), above {extra['above']:.4g}, below {extra['below']:.4g}, "
        f"eigmin {m['eigmin']:.4g}, eigmax {extra['eigmax']:.4g}, "
        f"nonconvex_fraction {m['nonconvex_fraction']:.4g}, "
        f"nonconvex_1e-6 {extra['nonconvex_1e-6']:.4g} within |x| <= "
        f"{extra['nonconvex_radius']:.3f}, "
        f"residual_max {extra['residual_max']:.3g}, time {m['time']:.2f} s, "
        f"load {load_start:.1f} to {load_end:.1f}"
    )


def main() -> None:
    """Parse the command line and run every case."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=8, help="worker processes")
    parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=None)
    parser.add_argument("--problems", nargs="+", choices=list(PROBLEMS), default=None)
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--max-iter", type=int, default=None, help="step budget")
    args = parser.parse_args()
    cases = [
        (preset, name, n, args.max_iter)
        for n in sorted(args.sizes, reverse=True)
        for name in args.problems or PROBLEMS
        for preset in args.presets or PRESETS
    ]
    with Pool(args.processes) as pool:
        for line in pool.imap_unordered(probe, cases):
            print(line, flush=True)


if __name__ == "__main__":
    main()
