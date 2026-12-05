"""Regenerate equation_forms_rhs.csv: FDNewton on right-hand sides F(x, u, grad u) (#100).

No paper prints a table for the standard 9-point scheme with a right-hand
side in ``u`` or ``grad u``, so the receipt holds observed orders and a
comparison, not a reproduction (equation_forms_rhs.md). One row per solve of
``FDNewton(n)`` at the sizes ``SIZES``:

- the problems with ``f(x)`` that the issue names for the orders: T1 on the
  box, T8 and T1's exact solution on the disk inscribed in T1's square
  (``t1_exact_on_disk``, as in run_shortley_weller.py), and T2;
- test problems 2 and 3 of #97 (tests/rhs.py builds the same problems):
  ``rhs2``, ``F = (1 + |p|^2)^2 / R^2`` on the unit square at ``R = 2``;
  ``rhs2-T2``, the same at ``R = sqrt 2``, T2's solution; ``rhs3``,
  ``F = (-u)^(-4)`` on the disk of radius 0.5; and
  ``F = (1 + |p|^2) / u^2``, in both, on the square at ``R = 2``
  (``rhs-mixed-square``) and on that disk at ``R = 1`` (``rhs-mixed-disk``);
- ``rhs2-central`` and ``rhs3-central``: test problems 2 and 3 without
  their derivatives, so that Newton's Jacobian takes ``F_u`` and ``F_p`` by
  central differences.

Each solve is one MLflow run named n=<n> in maesolvers-fdnewton-<problem>
unless --no-mlflow is given. The file is written after the last solve, so no
run sees a dirty checkout. Run it on a100server from the repository root::

    just remote-bg rhs-fdnewton env OMP_NUM_THREADS=16 python benchmarks/run_equation_forms_rhs.py
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from maesolvers import (
    RHS,
    T1,
    T2,
    T8,
    Box,
    Dirichlet,
    Disk,
    FDNewton,
    Problem,
    Result,
    tracking,
)
from maesolvers.metrics import evaluate

HERE = Path(__file__).parent
SIZES = (16, 32, 64, 128, 256, 512)
"""Cells per side of the grid over the bounding box."""

SQUARE = Box((0.0, 0.0), (1.0, 1.0))
CAP_DISK = Disk((0.0, 0.0), 0.5)


def sphere(radius: float):
    """``u = -sqrt(R^2 - |x|^2)``, Gaussian curvature ``1 / R^2``."""

    def u(x: np.ndarray) -> np.ndarray:
        return -np.sqrt(radius**2 - np.sum(np.asarray(x, dtype=float) ** 2, axis=-1))

    return u


def _square(p: np.ndarray) -> np.ndarray:
    return 1.0 + np.sum(p**2, axis=-1)


def curvature(radius: float, derivatives: bool = True) -> RHS:
    """Test problem 2: ``F = (1 + |p|^2)^2 / R^2``."""
    return RHS(
        lambda x, u, p: _square(p) ** 2 / radius**2,
        depends={"gradient"},
        derivative_p=(
            (lambda x, u, p: 4.0 * _square(p)[..., None] * p / radius**2)
            if derivatives
            else None
        ),
    )


def cap(derivatives: bool = True) -> RHS:
    """Test problem 3: ``F = (-u)^(-4)``."""
    return RHS(
        lambda x, u, p: (-u) ** -4.0,
        depends={"u"},
        derivative_u=(lambda x, u, p: 4.0 * (-u) ** -5.0) if derivatives else None,
    )


def mixed() -> RHS:
    """``F = (1 + |p|^2) / u^2``, the sphere's ``det D^2 u`` at any radius."""
    return RHS(
        lambda x, u, p: _square(p) / u**2,
        depends={"u", "gradient"},
        derivative_u=lambda x, u, p: -2.0 * _square(p) / u**3,
        derivative_p=lambda x, u, p: 2.0 * p / (u**2)[..., None],
    )


def problem(name: str, domain, f, radius: float, note: str) -> Problem:
    """A Dirichlet problem whose solution is the sphere of ``radius``."""
    exact = sphere(radius)
    return Problem(name, domain, f, Dirichlet(exact), exact=exact, note=note)


assert T1.exact is not None
T1_ON_DISK = Problem(
    "t1_exact_on_disk",
    Disk((0.5, 0.5), 0.5),
    T1.f,
    Dirichlet(T1.exact),
    exact=T1.exact,
    note="T1's exact solution on the disk inscribed in its square.",
)

PROBLEMS: list[tuple[Problem, str]] = [
    (T1, "f(x)"),
    (T1_ON_DISK, "f(x)"),
    (T8, "f(x)"),
    (T2, "f(x)"),
    (problem("rhs2", SQUARE, curvature(2.0), 2.0, "#97 problem 2, R = 2"), "given"),
    (
        problem(
            "rhs2-T2",
            SQUARE,
            curvature(np.sqrt(2.0)),
            np.sqrt(2.0),
            "#97 problem 2, R = sqrt 2: T2's solution",
        ),
        "given",
    ),
    (problem("rhs3", CAP_DISK, cap(), 1.0, "#97 problem 3"), "given"),
    (problem("rhs-mixed-square", SQUARE, mixed(), 2.0, "F in u and p, R = 2"), "given"),
    (problem("rhs-mixed-disk", CAP_DISK, mixed(), 1.0, "F in u and p, R = 1"), "given"),
    (
        problem(
            "rhs2-central",
            SQUARE,
            curvature(2.0, derivatives=False),
            2.0,
            "#97 problem 2, R = 2, F_p by central differences",
        ),
        "central",
    ),
    (
        problem(
            "rhs3-central",
            CAP_DISK,
            cap(derivatives=False),
            1.0,
            "#97 problem 3, F_u by central differences",
        ),
        "central",
    ),
]


def solve(
    solver: FDNewton, case: Problem, log: bool
) -> tuple[Result, dict[str, float]]:
    """Solve, log to MLflow if ``log``, and evaluate once."""
    if not log:
        result = solver.solve(case)
        return result, evaluate(result)
    logger = tracking.MLflowLogger()
    with tracking.run(f"maesolvers-fdnewton-{case.name}", run_name=f"n={solver.n}"):
        result = solver.solve(case, callbacks=[logger])
    assert logger.evaluation is not None  # set when the solve ends
    return result, logger.evaluation


def rows(log: bool, sizes: tuple[int, ...]) -> Iterator[dict[str, object]]:
    """One row of equation_forms_rhs.csv per solve."""
    for case, derivatives in PROBLEMS:
        for n in sizes:
            result, m = solve(FDNewton(n=n), case, log)
            assert result.interior is not None
            print(
                f"FDNewton {case.name} n={n}: max {m['max']:.4g}, "
                f"{m['iterations']} steps, converged {result.info['converged']}",
                flush=True,
            )
            yield {
                "problem": case.name,
                "rhs": "F(x, u, grad u)" if isinstance(case.f, RHS) else "f(x)",
                "derivatives": "" if derivatives == "f(x)" else derivatives,
                "n": n,
                "hx": result.info["h"][0],
                "unknowns": m["unknowns"],
                "min_step": result.info["min_step"],
                "iterations": m["iterations"],
                "converged": result.info["converged"],
                "max_err_nodes": m["max"],
                "rms_err_nodes": m["rms"],
                "max_err_grid": m["max_grid"],
                "nonconvex_fraction": m["nonconvex_fraction"],
                "eigmin": m["eigmin"],
                "residual_max": result.info["residual_max"],
                "time_s": f"{m['time']:.2f}",
            }


def main() -> None:
    """Parse the command line and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=SIZES, help="cells per side"
    )
    parser.add_argument(
        "--out", type=Path, default=HERE / "equation_forms_rhs.csv", help="the CSV"
    )
    args = parser.parse_args()
    # Write only after every solve, so no run sees a dirty checkout.
    table = list(rows(not args.no_mlflow, tuple(args.sizes)))
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
