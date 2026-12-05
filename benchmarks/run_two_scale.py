"""Regenerate two_scale.csv: FETwoScale on the tests of Nochetto-Ntogkas-Zhang 2019.

Runs FETwoScale, the P1 two-scale scheme under the paper's semi-smooth
Newton method, on the three tests of the paper's Section 6.2 at its
h = 2^-5 to 2^-8 (n = 32 to 256 cells per side, h = 1/n, ADR 0001), with the
coarse scale delta and the angle step theta of each table (sources.md,
Section 11):

- Table 1 (top), the smooth Hessian, T1: delta = h^(1/2) and
  theta = (pi/2) (sqrt(2) h)^(1/2), FETwoScale's defaults;
- Table 1 (bottom), the discontinuous Hessian, T20:
  delta = 6.45 h_7 (h / h_7)^(4/5), h_7 = 2^-7, the rate the paper states
  through the radius of its Figure 2, and theta = (sqrt(2) h)^(2/5);
- Table 2, the unbounded f, T2: as T1.

T1 and T20 also run at h = 2^-9 (n = 512), the last row of the T_{eps,m}
column of Nochetto-Ntogkas, SIAM J. Sci. Comput. 41 (2019), Table 1, which
repeats Math. Comp. Table 1 at h = 2^-6 to 2^-8; the same rules give delta
and theta there, since that paper prints no P for T_{eps,m}.

Each row at h = 2^-5 to 2^-8 asserts that the number of points the paper
prints, P = 4 (D - 1) for the D frames of the angle step, is the table's.
With --variants it also writes variants of the constants (two_scale.md),
each row marked by its ``setting``: T20 with delta = h^(4/5), the literal
"delta = h^alpha" of Section 6.2, alone and with theta = h^(2/5); with
delta = 2.44 h^(4/5) and 2.44 h, the two readings of the SISC paper's
"delta_m = 2.44 h"; with the radius of Figure 2 at 6.40 h_7 to 6.50 h_7,
across and just past the spread of its measured ends (6.42 h_7 to
6.47 h_7), the measured spread also at h = 2^-9; and at 7 h_7, the text's
"delta / h ~ 7"; T1 with delta = theta = h^(1/2), the literal statement;
T1 and T2 with delta = (sqrt(2) h)^(1/2), the rate of the triangles'
diameter.

Every solve is one MLflow run in maesolvers-two_scale-<problem> unless
--no-mlflow is given. The solves run in --processes worker processes
(default 12), so set one thread each. Run it on a100server from the
repository root::

    just remote-bg two-scale env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_two_scale.py --variants
"""

from __future__ import annotations

import argparse
import csv
import math
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from maesolvers import T1, T2, T20, FETwoScale, Problem, tracking
from maesolvers.metrics import evaluate

HERE = Path(__file__).parent
NS = (32, 64, 128, 256)
"""The paper's h = 2^-5 to 2^-8, as cells per side."""

N_SISC = 512
"""h = 2^-9, the last row of the SISC paper's Table 1, as cells per side."""

PROBLEMS: dict[str, Problem] = {"T1": T1, "T20": T20, "T2": T2}
TABLE = {"T1": "1 (top)", "T20": "1 (bottom)", "T2": "2"}
"""The Math. Comp. table of a problem; the rows at h = 2^-9 are SISC's."""

# The paper's tables (sources.md, Section 11): per n, the number of points P,
# the L-infinity error and the Newton steps; at n = 512 the T_{eps,m} column
# of the SISC paper's Table 1, which prints neither P nor Newton steps for it.
PAPER: dict[str, dict[int, tuple[int | None, float, int | None]]] = {
    "T1": {
        32: (16, 5.4e-3, 8),
        64: (24, 2.8e-3, 7),
        128: (36, 1.5e-3, 7),
        256: (52, 7.8e-4, 8),
        512: (None, 6.4e-4, None),
    },
    "T20": {
        32: (20, 4.0e-3, 10),
        64: (28, 1.9e-3, 9),
        128: (36, 9.0e-4, 9),
        256: (48, 5.7e-4, 9),
        512: (None, 3.83e-4, None),
    },
    "T2": {
        32: (16, 8.3e-3, 8),
        64: (24, 5.0e-3, 15),
        128: (36, 3.3e-3, 18),
        256: (52, 2.0e-3, 50),
    },
}

H7 = 2.0**-7
FIGURE_RADIUS = 6.45
"""The radius of the stencil ends of the paper's Figure 2 (T20, h = 2^-7), in h,
measured from the figure's pixels (sources.md, Section 11)."""


def scales(problem: str, setting: str, n: int) -> tuple[float, float]:
    """Return ``(delta, theta)`` of a row."""
    h = 1.0 / n
    if problem == "T20":
        theta = (math.sqrt(2.0) * h) ** 0.4
        if setting == "paper":
            return FIGURE_RADIUS * H7 * (h / H7) ** 0.8, theta
        if setting == "delta=h^(4/5)":
            return h**0.8, theta
        if setting == "delta=h^(4/5) theta=h^(2/5)":
            return h**0.8, h**0.4
        if setting == "delta=2.44h^(4/5)":
            return 2.44 * h**0.8, theta
        if setting == "delta=2.44h":
            return 2.44 * h, theta
        if setting.startswith("radius="):
            return float(setting[len("radius=") :]) * H7 * (h / H7) ** 0.8, theta
    else:
        theta = 0.5 * math.pi * math.sqrt(math.sqrt(2.0) * h)
        if setting == "paper":
            return math.sqrt(h), theta
        if setting == "delta=(sqrt2 h)^(1/2)":
            return math.sqrt(math.sqrt(2.0) * h), theta
        if problem == "T1" and setting == "delta=theta=h^(1/2)":
            return math.sqrt(h), math.sqrt(h)
    raise ValueError(f"no setting {setting!r} for {problem}")


SETTINGS = {
    "T1": ("paper", "delta=(sqrt2 h)^(1/2)", "delta=theta=h^(1/2)"),
    "T20": (
        "paper",
        "delta=h^(4/5)",
        "delta=h^(4/5) theta=h^(2/5)",
        "delta=2.44h^(4/5)",
        "delta=2.44h",
        "radius=6.40",
        "radius=6.42",
        "radius=6.44",
        "radius=6.46",
        "radius=6.47",
        "radius=6.50",
        "radius=7.00",
    ),
    "T2": ("paper", "delta=(sqrt2 h)^(1/2)"),
}

SISC_SETTINGS = {
    "T1": ("paper",),
    "T20": (
        "paper",
        "delta=2.44h^(4/5)",
        "radius=6.42",
        "radius=6.44",
        "radius=6.46",
        "radius=6.47",
    ),
}
"""The settings run at h = 2^-9 too: the main rows, and with --variants the
SISC paper's constant and the spread of Figure 2's radius."""


FIELDS = (
    "problem",
    "table",
    "setting",
    "n",
    "h",
    "delta",
    "delta_over_h",
    "theta",
    "frames",
    "points",
    "points_paper",
    "paper_points",
    "max_err_nodes",
    "paper_error",
    "ratio",
    "max_err_grid",
    "rms_err_nodes",
    "iterations",
    "paper_newton",
    "converged",
    "residual_max",
    "min_reach",
    "time_s",
)

Task = tuple[str, str, int, bool]
"""(problem, setting, n, log to MLflow)."""


def run(task: Task) -> dict[str, Any]:
    """One row of two_scale.csv: FETwoScale on a problem at ``n``."""
    name, setting, n, log = task
    delta, theta = scales(name, setting, n)
    solver = FETwoScale(n=n, delta=delta, theta=theta)
    if log:
        logger = tracking.MLflowLogger()
        run_name = f"n={n} setting={setting}"
        with tracking.run(f"maesolvers-two_scale-{name}", run_name=run_name):
            result = solver.solve(PROBLEMS[name], callbacks=[logger])
        assert logger.evaluation is not None  # set when the solve ends
        m = {**logger.evaluation, **result.info}
    else:
        result = solver.solve(PROBLEMS[name])
        m = {**evaluate(result), **result.info}
    points, error, newton = PAPER[name][n]
    points_paper = 4 * (m["frames"] - 1)
    if setting == "paper" and points is not None and points_paper != points:
        raise AssertionError(f"{name} n={n}: P = {points_paper}, the paper's {points}")
    print(
        f"{name} n={n} {setting}: max {m['max']:.4g} (paper {error:.2g}) "
        f"its {m['iterations']} converged {m['converged']} P {points_paper}",
        flush=True,
    )
    return {
        "problem": name,
        "table": f"SISC {TABLE[name]}" if n == N_SISC else TABLE[name],
        "setting": setting,
        "n": n,
        "h": 1.0 / n,
        "delta": f"{delta:.6g}",
        "delta_over_h": f"{delta * n:.4g}",
        "theta": f"{theta:.6g}",
        "frames": m["frames"],
        "points": m["points"],
        "points_paper": points_paper,
        "paper_points": "" if points is None else points,
        "max_err_nodes": f"{m['max']:.6e}",
        "paper_error": error,
        "ratio": f"{m['max'] / error:.4g}",
        "max_err_grid": f"{m['max_grid']:.6e}",
        "rms_err_nodes": f"{m['rms']:.6e}",
        "iterations": m["iterations"],
        "paper_newton": "" if newton is None else newton,
        "converged": m["converged"],
        "residual_max": f"{m['residual_max']:.3e}",
        "min_reach": f"{m['min_reach']:.4g}",
        "time_s": f"{m['time']:.2f}",
    }


def main() -> None:
    """Parse the command line, run the solves and write two_scale.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=12, help="worker processes")
    parser.add_argument(
        "--variants",
        action="store_true",
        help="also the variants of the unprinted constants",
    )
    parser.add_argument("--out", type=Path, default=HERE / "two_scale.csv")
    args = parser.parse_args()
    log = not args.no_mlflow
    tasks: list[Task] = [
        (name, setting, n, log)
        for name in PROBLEMS
        for setting in SETTINGS[name][: None if args.variants else 1]
        for n in NS
    ] + [
        (name, setting, N_SISC, log)
        for name, settings in SISC_SETTINGS.items()
        for setting in settings[: None if args.variants else 1]
    ]
    tasks.sort(key=lambda task: -task[2])  # the largest grids first
    with Pool(args.processes) as pool:
        rows = pool.map(run, tasks, 1)
    order = {name: i for i, name in enumerate(PROBLEMS)}
    rows.sort(
        key=lambda r: (
            order[r["problem"]],
            SETTINGS[r["problem"]].index(r["setting"]),
            r["n"],
        )
    )
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
