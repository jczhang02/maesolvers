"""Regenerate c0ip.csv: the C0 interior penalty method on the papers' own tables (issue #37).

Brenner-Gudi-Neilan-Sung 2011 (2D, Tables 1 to 3) and Brenner-Neilan 2012
(3D, Tables 1, 2 and 5); sources.md transcribes them and c0ip.md compares.
Each row solves one problem with `FEC0IP(n=n, degree=k)` at the papers'
penalty and vanishing moment schedule (the preset's defaults) and measures
the error of the finite-element function against the exact solution, in
the papers' norms, by quadrature on the cells:

- ``l2``, ``h1`` and ``linf``: ``||u - u_h||_L2``, ``|u - u_h|_H1`` and the
  largest ``|u - u_h|`` at the quadrature points and the nodes;
- ``h2``: the broken H2 seminorm of the 2D paper's footnote, the sum over
  the multi-indices, mixed derivatives once; ``h2_frobenius``: the
  ``||D_h^2(u - u_h)||_L2`` of the 3D paper, the Frobenius norm, mixed
  derivatives twice;
- each at the quadrature order ``2k + 8`` in 2D and 9, scikit-fem's
  highest, in 3D; ``h2_low`` repeats ``h2`` at the scheme's own order
  ``2k + 2``, since T3's and T28's Hessian errors sit in the cells at the
  singular corner.

The paper's ``h`` is the row's ``h``; the mesh has ``n = 1/h`` cells per side
of the unit square or cube (ADR 0001) and ``n = 2/h`` on the unit disk,
whose bounding box has side 2. A row that did not converge keeps its
errors, which then measure the last iterate.

``--table`` picks one table, ``--degree`` and ``--sizes`` part of it, so the
tables run in parallel sessions; ``--penalty`` overrides the papers'
``sigma``, ``--start quadratic`` takes the papers' first iterate and
``--start exact`` the interpolant of the exact solution, then Newton's
method at ``eps = 0`` alone, for diagnostic runs, which are named apart from
the receipts. ``--start interpolant`` solves nothing: its rows measure the
interpolant of the exact solution on the same mesh, in the same norms, the
yardstick for the mesh (c0ip.md). ``--mesh curved`` takes the disk's curved
cells (``FEC0IP(curved=True)``, issue #157) for its straight-edged ones; on a
box the mesh is the same either way.
Each row is one MLflow run in maesolvers-c0ip-<problem>, named
<table>-k=<k>-n=<n>, with ``-curved`` for the curved cells, unless
--no-mlflow is given. The CSV grows row by row, so write it outside the
checkout, as below, or the later runs see a dirty one. Its columns
``load_start`` and ``load_end`` hold the server's 1-minute load average when
a row's run starts and ends, and ``mesh`` is ``straight`` or ``curved``. Run
it on a100server from the repository root::

    just remote-bg c0ip-t3 env OMP_NUM_THREADS=4 python benchmarks/run_c0ip.py \\
        --table 2d-table3 --out /jczhang02/maesolvers-data/data/c0ip/2d-table3.csv

``--merge`` concatenates such CSVs into c0ip.csv, in the order given, but
that a row of a later CSV follows the last row before it of the same table
and start, so that the curved rows of a table follow its straight ones; a
column that a CSV lacks, such as the load and the mesh of the rows from
before them, is left empty, and ``mesh`` is ``straight`` there.
"""

from __future__ import annotations

import argparse
import csv
import numbers
import os
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

from maesolvers import T1, T3, T8, T9, T23, T26, T28, Disk, Problem, T26b, tracking
from maesolvers.fem import FEC0IP

HERE = Path(__file__).parent

Derivatives = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""Maps points ``(..., d)`` to the gradient ``(..., d)`` and Hessian ``(..., d, d)``."""


def _t26(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """T26 and T26b: ``u = 20 exp(x^6/6 + y)``."""
    x1, x2 = x[..., 0], x[..., 1]
    u = 20.0 * np.exp(x1**6 / 6.0 + x2)
    grad = np.stack([u * x1**5, u], axis=-1)
    hess = np.stack(
        [
            np.stack([u * (x1**10 + 5.0 * x1**4), u * x1**5], axis=-1),
            np.stack([u * x1**5, u], axis=-1),
        ],
        axis=-2,
    )
    return grad, hess


def _exp(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """T9: ``u = exp(|x|^2/2)``, gradient ``u x``, Hessian ``u (I + x x^T)``."""
    u = np.exp(0.5 * np.sum(x**2, axis=-1))[..., None]
    eye = np.eye(x.shape[-1])
    return u * x, u[..., None] * (eye + x[..., :, None] * x[..., None, :])


def _radial(c: float, p: float) -> Derivatives:
    """``u = c r^p``: gradient ``c p r^(p-2) x``, Hessian ``c p r^(p-2) (I + (p-2) x x^T/r^2)``."""

    def derivatives(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r2 = np.sum(x**2, axis=-1)[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = c * p * r2 ** (p / 2 - 1)
            outer = x[..., :, None] * x[..., None, :] / r2[..., None]
        eye = np.eye(x.shape[-1])
        return scale * x, scale[..., None] * (eye + (p - 2) * outer)

    return derivatives


def _quadratic(problem: Problem) -> Derivatives:
    """A quadratic ``u``'s derivatives, read off ``u`` at ``0``, ``e_i`` and ``e_i + e_j``."""
    u = problem.exact
    assert u is not None
    d = problem.dim
    eye = np.eye(d)
    zero = u(np.zeros(d))
    m = np.array(
        [
            [u(eye[i] + eye[j]) - u(eye[i]) - u(eye[j]) + zero for j in range(d)]
            for i in range(d)
        ]
    )
    b = np.array([(u(eye[i]) - u(-eye[i])) / 2 for i in range(d)])

    def derivatives(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x @ m.T + b, np.broadcast_to(m, (*x.shape[:-1], d, d))

    return derivatives


@dataclass(frozen=True, kw_only=True)
class FromExact(FEC0IP):
    """`FEC0IP` started from the interpolant of the exact solution: a diagnostic.

    It finds the discrete solution of the scheme near the exact one, when
    Newton's method converges from there, apart from the question of the
    start (c0ip.md, Finding 2).
    """

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """Return the interpolant of the exact solution."""
        assert problem.exact is not None
        return self.scheme.interpolate(context, problem.exact)


TWO_D = (8, 16, 32, 64, 128, 256)
TABLES: dict[str, tuple[Problem, Derivatives, dict[int, tuple[int, ...]]]] = {
    "2d-table1": (T26, _t26, {2: TWO_D, 3: TWO_D, 4: TWO_D[:-1]}),
    "2d-table2": (T26b, _t26, {2: TWO_D[:-1], 3: TWO_D[:-1]}),
    "2d-table3": (T3, _radial(2.0 * np.sqrt(2.0) / 3.0, 1.5), {2: TWO_D[:-1]}),
    "3d-table1": (T9, _exp, {2: (4, 8, 12, 16, 20)}),
    "3d-table5": (T28, _radial(1.0 / 3.0, 1.5), {2: (2, 4, 8, 12, 16, 20)}),
    "start-t1": (T1, _exp, {2: (8, 16, 32)}),
    "start-t23": (T23, _quadratic(T23), {2: (8, 16, 32)}),
    "diagnostic-t8": (T8, _quadratic(T8), {2: (4, 8, 16, 32), 3: (4, 8, 16, 32)}),
}
"""Each table's problem, the derivatives of its exact solution and its ``1/h`` by degree.

The papers' tables, two of ours for the first iterate (c0ip.md, Finding 1):
T1 and the quadratic T23 from either start, and one for the geometric error
of the straight cells on a disk (c0ip.md, Finding 5): T8, whose data
``g = 0`` on the circle is not its solution continued inside, run with
``--mesh straight`` and ``--mesh curved``.
"""


def errors(
    discretization: Any, x: np.ndarray, problem: Problem, derivatives: Derivatives
) -> dict[str, float]:
    """The papers' norms of ``u - u_h``, by quadrature on the cells.

    Parameters
    ----------
    discretization
        The :class:`~maesolvers.fem.penalty.Discretization` of the run.
    x
        The degrees of freedom of ``u_h``.
    problem
        The problem, with its exact solution.
    derivatives
        The gradient and Hessian of the exact solution.

    Returns
    -------
    dict
        ``l2``, ``h1``, ``h2``, ``h2_frobenius``, ``linf`` and ``h2_low``.
    """
    import skfem

    assert problem.exact is not None
    basis = discretization.basis
    k = discretization.degree
    out: dict[str, float] = {}
    high = (
        2 * k + 8 if basis.mesh.dim() == 2 else 9
    )  # scikit-fem's best on a tetrahedron
    for order, suffix in ((high, ""), (2 * k + 2, "_low")):
        quadrature = skfem.Basis(basis.mesh, basis.elem, intorder=order)
        uh: Any = quadrature.interpolate(x)  # a DiscreteField with hess
        points = np.moveaxis(np.asarray(quadrature.global_coordinates()), 0, -1)
        grad, hess = derivatives(points)
        e0 = np.asarray(uh) - problem.exact(points)
        e1 = np.moveaxis(np.asarray(uh.grad), 0, -1) - grad
        e2 = np.moveaxis(np.moveaxis(np.asarray(uh.hess), 0, -1), 0, -1) - hess
        dx = np.asarray(quadrature.dx)
        diagonal = np.sum(np.diagonal(e2, axis1=-2, axis2=-1) ** 2, axis=-1)
        frobenius = np.sum(e2**2, axis=(-2, -1))
        multi_index = diagonal + 0.5 * (frobenius - diagonal)  # mixed ones once
        if suffix:
            out["h2_low"] = float(np.sqrt(np.sum(multi_index * dx)))
            continue
        nodes = np.asarray(basis.doflocs).T
        at_nodes = np.abs(x - problem.exact(nodes))
        out["l2"] = float(np.sqrt(np.sum(e0**2 * dx)))
        out["h1"] = float(np.sqrt(np.sum(np.sum(e1**2, axis=-1) * dx)))
        out["h2"] = float(np.sqrt(np.sum(multi_index * dx)))
        out["h2_frobenius"] = float(np.sqrt(np.sum(frobenius * dx)))
        out["linf"] = float(max(np.max(np.abs(e0)), np.max(at_nodes)))
    return out


def rows(
    table: str,
    degrees: tuple[int, ...] | None,
    sizes: tuple[int, ...] | None,
    penalty: float | None,
    start: Literal["poisson", "quadratic", "exact", "interpolant"],
    log: bool,
    mesh: Literal["straight", "curved"] = "straight",
) -> Iterator[dict[str, int | float | str]]:
    """One row of c0ip.csv per degree and ``1/h`` of the table."""
    problem, derivatives, by_degree = TABLES[table]
    scale = 2 if isinstance(problem.domain, Disk) else 1
    curved = mesh == "curved"
    for degree, inverse_h in by_degree.items():
        if degrees is not None and degree not in degrees:
            continue
        for big_n in inverse_h:
            if sizes is not None and big_n not in sizes:
                continue
            n = scale * big_n
            if start in ("poisson", "quadratic"):
                solver = FEC0IP(
                    n=n, degree=degree, penalty=penalty, start=start, curved=curved
                )
            else:
                solver = FromExact(
                    n=n, degree=degree, penalty=penalty, epsilons=(0.0,), curved=curved
                )
            load_start = os.getloadavg()[0]
            begin = time.perf_counter()
            grid = solver.setup(problem)
            setup = time.perf_counter() - begin
            if start == "interpolant":
                assert problem.exact is not None
                state = solver.scheme.interpolate(grid, problem.exact)
                stages, iterations, converged, stop = [], 0, False, "interpolant"
            else:
                trace = solver.run(problem, grid, ())
                state, stages = trace.state, trace.info["stages"]
                iterations, converged = trace.iterations, trace.converged
                stop = trace.info["stop"]
            solve = time.perf_counter() - begin - setup
            row: dict[str, int | float | str] = {
                "table": table,
                "problem": problem.name,
                "dim": problem.dim,
                "degree": degree,
                "h": str(Fraction(1, big_n)),
                "n": n,
                "penalty": grid.penalty,
                "start": start,
                "cells": grid.basis.mesh.t.shape[1],
                "dofs": grid.size,
                "stages": "/".join(str(s["iterations"]) for s in stages),
                "iterations": iterations,
                "converged": int(converged),
                "stop": stop,
                **errors(grid, state, problem, derivatives),
                "setup_s": setup,
                "solve_s": solve,
                "load_start": load_start,
                "load_end": os.getloadavg()[0],
                "mesh": mesh,
            }
            print(
                ", ".join(
                    f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                    for k, v in row.items()
                ),
                flush=True,
            )
            if log:
                _log(problem, table, row, penalty is not None, start != "poisson")
            yield row


def metrics(row: Mapping[str, Any], logged: Collection[str]) -> dict[str, float]:
    """The columns of a row that are numbers, as MLflow metrics, but those of ``logged``.

    Every Python or numpy real number is a metric (a bool as 0 or 1);
    ``logged`` names the columns logged otherwise, as params or tags, and any
    other column that is not a real number raises, so that no column, such as
    a numpy integer, is dropped without a word (#120, #183).

    Raises
    ------
    TypeError
        For a column that is neither a real number nor one of ``logged``.
    """
    out: dict[str, float] = {}
    for key, value in row.items():
        if key in logged:
            continue
        if not isinstance(value, numbers.Real):
            raise TypeError(f"column {key} = {value!r} is neither a number nor logged")
        out[key] = float(value)
    return out


def _log(
    problem: Problem,
    table: str,
    row: dict[str, int | float | str],
    penalty: bool,
    start: bool,
) -> None:
    """Log one row as an MLflow run, its name marking a penalty or start of our own."""
    import mlflow

    keys = ("table", "problem", "dim", "degree", "h", "n", "penalty", "start", "mesh")
    params = {k: row[k] for k in keys}
    name = f"{table}-k={row['degree']}-n={row['n']}"
    if row["mesh"] == "curved":
        name += "-curved"
    if penalty:
        name += f"-sigma={row['penalty']:g}"
    if start:
        name += f"-start={row['start']}"
    experiment = f"maesolvers-c0ip-{problem.name}"
    with tracking.run(experiment, params, run_name=name):
        mlflow.log_metrics(metrics(row, {*params, "stages", "stop"}))
        mlflow.set_tags({"stages": str(row["stages"]), "stop": str(row["stop"])})


def merge(sources: list[Path], out: Path) -> None:
    """Concatenate CSVs, the curved rows of a table after its straight ones.

    The rows of the first CSV keep their order; a row of a later one follows
    the last row before it of the same table and start, or ends the table.
    The columns are those of every CSV, in the order they first appear; a
    row without one leaves it empty, but for ``mesh``, which is ``straight``
    in the rows from before the column.
    """
    table: list[dict[str, str]] = []
    columns: list[str] = []
    for number, source in enumerate(sources):
        with source.open(newline="") as fh:
            reader = csv.DictReader(fh)
            columns += [c for c in reader.fieldnames or () if c not in columns]
            for row in reader:
                if number == 0:
                    table.append(row)
                    continue
                same = [
                    i
                    for i, r in enumerate(table)
                    if (r["table"], r["start"]) == (row["table"], row["start"])
                ]
                table.insert(same[-1] + 1 if same else len(table), row)
    for row in table:
        row.setdefault("mesh", "straight")
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(table)


def _integers(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def main() -> None:
    """Parse the command line and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", choices=sorted(TABLES))
    parser.add_argument("--degree", type=_integers, help="degrees, comma-separated")
    parser.add_argument(
        "--sizes", type=_integers, help="the papers' 1/h, comma-separated"
    )
    parser.add_argument("--penalty", type=float, help="a diagnostic sigma")
    parser.add_argument(
        "--start",
        choices=("poisson", "quadratic", "exact", "interpolant"),
        default="poisson",
        help="first iterate; exact: the interpolant of u, then Newton at eps = 0; "
        "interpolant: no solve, the interpolant's errors",
    )
    parser.add_argument(
        "--mesh",
        choices=("straight", "curved"),
        default="straight",
        help="the disk's cells: straight-edged, or curved along the circle",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--merge", type=Path, nargs="+", help="CSVs to concatenate")
    parser.add_argument(
        "--out", type=Path, default=HERE / "c0ip.csv", help="the CSV to write"
    )
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, args.out)
        return
    if args.table is None:
        parser.error("--table is needed without --merge")
    table = rows(
        args.table,
        args.degree,
        args.sizes,
        args.penalty,
        args.start,
        not args.no_mlflow,
        args.mesh,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer: csv.DictWriter | None = None
        for row in table:  # row by row, so a run stopped early keeps its rows
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            fh.flush()


if __name__ == "__main__":
    main()
