"""Regenerate feng_neilan.csv: the vanishing moment method of Feng-Neilan 2011 (issue #36).

The method solves ``-eps laplace^2 u + det D^2 u = f`` with ``u = g`` and
``laplace u = eps`` on the boundary, in its Galerkin form on Argyris
elements, by Newton's method with continuation in ``eps``
(`maesolvers.FEVanishingMoment`). The paper's three tables, on the unit
square with ``h = 1/n`` (ADR 0001; feng_neilan.md maps the paper's ``h``):

``table1``
    T1 (Test 1a) and T25 (Test 1b) at ``n = 111`` (the paper's
    ``h = 0.009``): one row per level of the paper's ``eps`` schedule,
    ``0.75`` down to ``5e-4``, then ``eps = 0``, all from one
    continuation. The error is ``u0 - u_h^eps``, against the solution of
    ``det D^2 u = f``. For T25 the levels ``1e-4``, ``1e-5``, ``1e-6`` and
    ``0`` are also solved from the ``5e-4`` level, path ``tail``: a
    diagnostic, not the paper's schedule.
``table2``
    Tests 2a (``u = 20 x^6 + y^6``) and 2b (``u = x sin x + y sin y``) at
    ``eps = 0.001``, whose ``f`` and boundary ``laplace u = phi`` are
    manufactured so that ``u`` solves the regularised problem; ``n`` from
    the paper's ``h``. The error is ``u^eps - u_h^eps``.
``table3``
    T1 with ``h = sqrt(eps)``, ``n = round(eps^(-1/2))``: the maximum error
    against ``u0``.
``diagnostics``
    Table 1's ``eps = 0`` from other starts than the ``5e-4`` level
    (feng_neilan.md, Finding 3): Newton at ``eps = 0`` from the L2
    projection of ``u0`` (path ``projection``), and for T1 the levels of
    ``TAIL`` after a continuation to ``5e-4`` (path ``tail``), which
    ``table1`` runs for T25.
``element``
    Not the paper's: the L2 projection of a quintic onto our Argyris
    elements and onto scikit-fem's ``ElementTriArgyris``, which builds its
    basis from global monomials (feng_neilan.md, Finding 1); one row per
    element and ``n``, to its own CSV.

Each row holds the L2 error, the H1 and H2 errors (full norms, and the
seminorms ``|.|_1`` and ``|.|_2``), integrated on the solution's mesh with a
quadrature of degree ``QUADRATURE`` against the exact derivatives; the
maximum error over the vertices and over those quadrature points; the
Newton steps of the level and its wall time.

Each row is one MLflow run in ``maesolvers-fevanishingmoment-<problem>``,
named ``<table>-<path>-n=<n>-eps=<eps>``, unless ``--no-mlflow`` is given.
The rows go to ``--out`` as they come, so write it outside the checkout
(the a100server data dir), where it cannot make the checkout dirty; copy it
to ``benchmarks/feng_neilan.csv`` afterwards. Run it on a100server from the
repository root, one table per session::

    just remote-bg fn-table1-T1 env OMP_NUM_THREADS=1 python \\
        benchmarks/run_feng_neilan.py table1 --problem T1 --out <csv>
"""

from __future__ import annotations

import argparse
import csv
import math
import numbers
import os
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from maesolvers import T1, T25, Box, Dirichlet, Problem, tracking
from maesolvers.fem.moment import PAPER_SCHEDULE, FEVanishingMoment, Level

UNIT_SQUARE = Box((0.0, 0.0), (1.0, 1.0))
QUADRATURE = 16
"""The degree of the error quadrature, above the scheme's 11."""
TABLE1_N = 111
"""The paper's ``h = 0.009`` is ``1/111.1``."""
TAIL = (1e-4, 1e-5, 1e-6, 0.0)
"""The diagnostic levels below the paper's last ``eps``, ``5e-4``."""
TABLE2_EPSILON = 1e-3
TABLE2_N = (12, 20, 33, 42, 62, 78)
"""``1/h`` for the paper's ``h`` of Table 2, rounded (62.5 to 62, as Python's
``round`` does); feng_neilan.md discusses the two that are not ``1/N``."""
TABLE3_EPSILON = (5e-2, 2.5e-2, 1.25e-2, 5e-3, 2.5e-3, 1.25e-3, 5e-4, 2.5e-4)

Derivatives = tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]
"""The value, the gradient and the Hessian, at points ``(..., 2)``."""


def _diagonal(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Hessians ``diag(xx, yy)``, shape ``(..., 2, 2)``."""
    out = np.zeros((*xx.shape, 2, 2))
    out[..., 0, 0] = xx
    out[..., 1, 1] = yy
    return out


def _exp(x: np.ndarray) -> np.ndarray:
    return np.exp(0.5 * np.sum(x**2, axis=-1))


T1_EXACT: Derivatives = (
    _exp,
    lambda x: x * _exp(x)[..., None],
    lambda x: (
        (np.eye(2) + x[..., :, None] * x[..., None, :]) * _exp(x)[..., None, None]
    ),
)
T25_EXACT: Derivatives = (
    lambda x: x[..., 0] ** 4 + x[..., 1] ** 2,
    lambda x: np.stack([4 * x[..., 0] ** 3, 2 * x[..., 1]], axis=-1),
    lambda x: _diagonal(12 * x[..., 0] ** 2, np.full(x.shape[:-1], 2.0)),
)
TEST2A_EXACT: Derivatives = (
    lambda x: 20 * x[..., 0] ** 6 + x[..., 1] ** 6,
    lambda x: np.stack([120 * x[..., 0] ** 5, 6 * x[..., 1] ** 5], axis=-1),
    lambda x: _diagonal(600 * x[..., 0] ** 4, 30 * x[..., 1] ** 4),
)


def _xsinx(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``t sin t`` and its first and second derivatives."""
    return t * np.sin(t), np.sin(t) + t * np.cos(t), 2 * np.cos(t) - t * np.sin(t)


TEST2B_EXACT: Derivatives = (
    lambda x: _xsinx(x[..., 0])[0] + _xsinx(x[..., 1])[0],
    lambda x: np.stack([_xsinx(x[..., 0])[1], _xsinx(x[..., 1])[1]], axis=-1),
    lambda x: _diagonal(_xsinx(x[..., 0])[2], _xsinx(x[..., 1])[2]),
)


def _test2a(epsilon: float) -> tuple[Problem, Callable[[np.ndarray], np.ndarray]]:
    """Test 2a and its boundary ``phi``: ``f = 18000 x^4 y^4 - eps (7200 x^2 + 360 y^2)``."""

    def f(x: np.ndarray) -> np.ndarray:
        x0, x1 = x[..., 0], x[..., 1]
        return 18000 * x0**4 * x1**4 - epsilon * (7200 * x0**2 + 360 * x1**2)

    def phi(x: np.ndarray) -> np.ndarray:
        return 600 * x[..., 0] ** 4 + 30 * x[..., 1] ** 4

    u = TEST2A_EXACT[0]
    return Problem("test2a", UNIT_SQUARE, f, Dirichlet(u), exact=u), phi


def _test2b(epsilon: float) -> tuple[Problem, Callable[[np.ndarray], np.ndarray]]:
    """Test 2b and its boundary ``phi = u_xx + u_yy``."""

    def f(x: np.ndarray) -> np.ndarray:
        (_, _, a), (_, _, b) = _xsinx(x[..., 0]), _xsinx(x[..., 1])
        bilaplacian = sum(t * np.sin(t) - 4 * np.cos(t) for t in (x[..., 0], x[..., 1]))
        return a * b - epsilon * bilaplacian

    def phi(x: np.ndarray) -> np.ndarray:
        return _xsinx(x[..., 0])[2] + _xsinx(x[..., 1])[2]

    u = TEST2B_EXACT[0]
    return Problem("test2b", UNIT_SQUARE, f, Dirichlet(u), exact=u), phi


TABLE1: dict[str, tuple[Problem, Derivatives]] = {
    "T1": (T1, T1_EXACT),
    "T25": (T25, T25_EXACT),
}
TABLE2: dict[str, tuple[Callable[[float], Any], Derivatives]] = {
    "test2a": (_test2a, TEST2A_EXACT),
    "test2b": (_test2b, TEST2B_EXACT),
}


def errors(basis: Any, dofs: np.ndarray, exact: Derivatives) -> dict[str, float]:
    """The errors of the Argyris function ``dofs`` against ``exact``.

    Integrated on a basis of degree :data:`QUADRATURE` on the same mesh and
    element; the maximum is over the vertices and those quadrature points.
    """
    import skfem

    fine = skfem.CellBasis(basis.mesh, basis.elem, intorder=QUADRATURE)
    field = fine.interpolate(dofs)
    assert isinstance(field, skfem.DiscreteField)  # one component
    x = np.moveaxis(np.asarray(fine.global_coordinates().value), 0, -1)
    value = exact[0](x) - np.asarray(field.value)
    grad = exact[1](x) - np.moveaxis(np.asarray(field.grad), 0, -1)
    hess = exact[2](x) - np.moveaxis(np.asarray(field.hess), (0, 1), (-2, -1))
    dx = np.asarray(fine.dx)
    l2 = math.sqrt(np.sum(dx * value**2))
    h1 = math.sqrt(np.sum(dx * np.sum(grad**2, axis=-1)))
    h2 = math.sqrt(np.sum(dx * np.sum(hess**2, axis=(-2, -1))))
    vertices = np.asarray(basis.mesh.p).T
    at_vertices = np.max(np.abs(dofs[basis.nodal_dofs[0]] - exact[0](vertices)))
    return {
        "l2": l2,
        "h1": math.sqrt(l2**2 + h1**2),
        "h2": math.sqrt(l2**2 + h1**2 + h2**2),
        "h1_semi": h1,
        "h2_semi": h2,
        "linf": max(float(np.max(np.abs(value))), float(at_vertices)),
        "linf_vertices": float(at_vertices),
    }


def _levels(
    solver: FEVanishingMoment, problem: Problem, grid: Any
) -> Iterator[tuple[float, Any, float]]:
    """The solver's levels, each with its wall time."""
    start = time.perf_counter()
    for epsilon, trace in solver.levels(problem, grid):
        now = time.perf_counter()
        yield epsilon, trace, now - start
        start = time.perf_counter()


def _row(
    table: str,
    path: str,
    problem: str,
    n: int,
    epsilon: float,
    trace: Any,
    seconds: float,
    measured: dict[str, float],
) -> dict[str, Any]:
    return {
        "table": table,
        "path": path,
        "problem": problem,
        "n": n,
        "h": 1.0 / n,
        "epsilon": epsilon,
        "iterations": trace.iterations,
        "converged": trace.converged,
        **measured,
        "time": seconds,
    }


def table1(name: str) -> Iterator[dict[str, Any]]:
    """Table 1 on ``name``: every level of the paper's schedule, then the tail."""
    problem, exact = TABLE1[name]
    solver = FEVanishingMoment(n=TABLE1_N, epsilon=0.0)
    grid = solver.setup(problem)
    last_positive = None
    for epsilon, trace, seconds in _levels(solver, problem, grid):
        dofs = grid.dofs(trace.state)
        measured = errors(grid.basis, dofs, exact)
        yield _row("table1", "paper", name, TABLE1_N, epsilon, trace, seconds, measured)
        if epsilon == PAPER_SCHEDULE[-1] and trace.converged:
            last_positive = trace.state
    if name != "T25" or last_positive is None:
        return
    iterate = last_positive
    for epsilon in TAIL:
        start = time.perf_counter()
        trace = solver.run_from(problem, Level(grid, epsilon), [], iterate)
        seconds = time.perf_counter() - start
        measured = errors(grid.basis, grid.dofs(trace.state), exact)
        yield _row("table1", "tail", name, TABLE1_N, epsilon, trace, seconds, measured)
        if not trace.converged:
            return
        iterate = trace.state


def _projection(grid: Any, exact: Derivatives) -> np.ndarray:
    """The scaled unknowns of the L2 projection of ``exact``'s value on the grid's space."""
    import scipy.sparse as sp
    import skfem
    from scipy.sparse.linalg import spsolve

    from maesolvers.fem.argyris import dof_scale, load

    @skfem.BilinearForm
    def mass(u: Any, v: Any, w: Any) -> Any:
        return u * v

    basis = grid.basis
    d = dof_scale(basis, grid.h)
    matrix = sp.diags_array(d) @ sp.csr_array(mass.assemble(basis))
    matrix = sp.csc_array(matrix @ sp.diags_array(d))
    dofs = d * spsolve(matrix, d * load(basis, exact[0]))
    return dofs[grid.free] / grid.scale


def diagnostics(name: str) -> Iterator[dict[str, Any]]:
    """Table 1's ``eps = 0`` on ``name`` from the projection of ``u0``, and T1's tail."""
    problem, exact = TABLE1[name]
    solver = FEVanishingMoment(n=TABLE1_N, epsilon=0.0)
    grid = solver.setup(problem)
    start = time.perf_counter()
    trace = solver.run_from(problem, Level(grid, 0.0), [], _projection(grid, exact))
    seconds = time.perf_counter() - start
    measured = errors(grid.basis, grid.dofs(trace.state), exact)
    yield _row("table1", "projection", name, TABLE1_N, 0.0, trace, seconds, measured)
    if name != "T1":
        return
    # The grid carries its target eps, so the continuation to 5e-4 needs its own.
    solver = FEVanishingMoment(n=TABLE1_N, epsilon=PAPER_SCHEDULE[-1])
    grid = solver.setup(problem)
    *_, (epsilon, trace, _) = _levels(solver, problem, grid)
    if epsilon != PAPER_SCHEDULE[-1] or not trace.converged:
        return
    iterate = trace.state
    for epsilon in TAIL:
        start = time.perf_counter()
        trace = solver.run_from(problem, Level(grid, epsilon), [], iterate)
        seconds = time.perf_counter() - start
        measured = errors(grid.basis, grid.dofs(trace.state), exact)
        yield _row("table1", "tail", name, TABLE1_N, epsilon, trace, seconds, measured)
        if not trace.converged:
            return
        iterate = trace.state


def table2_one(name: str, n: int) -> list[dict[str, Any]]:
    """Table 2 on test ``name`` at ``n``: the level ``eps = 0.001``."""
    build, exact = TABLE2[name]
    problem, phi = build(TABLE2_EPSILON)
    solver = FEVanishingMoment(n=n, epsilon=TABLE2_EPSILON)
    grid = solver.scheme.discretize(problem, laplacian=phi)
    total = 0.0
    for epsilon, trace, seconds in _levels(solver, problem, grid):
        total += seconds
        if epsilon == TABLE2_EPSILON or not trace.converged:
            measured = errors(grid.basis, grid.dofs(trace.state), exact)
            return [_row("table2", "paper", name, n, epsilon, trace, total, measured)]
    raise AssertionError("the target is always a level")


def table3_one(epsilon: float) -> list[dict[str, Any]]:
    """Table 3: T1 at ``eps`` with ``h = sqrt(eps)``."""
    n = round(epsilon**-0.5)
    solver = FEVanishingMoment(n=n, epsilon=epsilon)
    grid = solver.setup(T1)
    total = 0.0
    for level, trace, seconds in _levels(solver, T1, grid):
        total += seconds
        if level == epsilon or not trace.converged:
            measured = errors(grid.basis, grid.dofs(trace.state), T1_EXACT)
            return [_row("table3", "paper", "T1", n, level, trace, total, measured)]
    raise AssertionError("the target is always a level")


QUINTIC_N = (8, 16, 24, 32, 48, 64)


def _quintic(x: np.ndarray) -> np.ndarray:
    return x[..., 0] ** 5 - 2 * x[..., 0] ** 2 * x[..., 1] ** 3 + x[..., 1] + 0.5


QUINTIC: Derivatives = (
    _quintic,
    lambda x: np.stack(
        [
            5 * x[..., 0] ** 4 - 4 * x[..., 0] * x[..., 1] ** 3,
            1 - 6 * x[..., 0] ** 2 * x[..., 1] ** 2,
        ],
        axis=-1,
    ),
    lambda x: np.stack(
        [
            np.stack(
                [
                    20 * x[..., 0] ** 3 - 4 * x[..., 1] ** 3,
                    -12 * x[..., 0] * x[..., 1] ** 2,
                ],
                axis=-1,
            ),
            np.stack(
                [-12 * x[..., 0] * x[..., 1] ** 2, -12 * x[..., 0] ** 2 * x[..., 1]],
                axis=-1,
            ),
        ],
        axis=-2,
    ),
)


def element_rows() -> Iterator[dict[str, Any]]:
    """The L2 projection of :data:`QUINTIC` on each element and ``n``.

    The mass matrix is solved in the equilibrated unknowns of the scheme
    (:func:`~maesolvers.fem.argyris.dof_scale`), so only the basis differs.
    """
    import scipy.sparse as sp
    import skfem
    from scipy.sparse.linalg import spsolve

    from maesolvers.fem import argyris_basis, box_mesh
    from maesolvers.fem.argyris import dof_scale, load

    @skfem.BilinearForm
    def mass(u: Any, v: Any, w: Any) -> Any:
        return u * v

    for n in QUINTIC_N:
        mesh = box_mesh(UNIT_SQUARE, n)
        stock = skfem.Basis(mesh, skfem.ElementTriArgyris(), intorder=11)
        for name, basis in (("local", argyris_basis(mesh)), ("scikit-fem", stock)):
            start = time.perf_counter()
            d = dof_scale(basis, 1.0 / n)
            matrix = sp.diags_array(d) @ sp.csr_array(mass.assemble(basis))
            matrix = sp.csc_array(matrix @ sp.diags_array(d))
            dofs = d * spsolve(matrix, d * load(basis, QUINTIC[0]))
            seconds = time.perf_counter() - start
            measured = errors(basis, dofs, QUINTIC)
            yield {
                "table": "element",
                "path": name,
                "problem": "quintic",
                "n": n,
                "h": 1.0 / n,
                "epsilon": 0.0,
                "iterations": 0,
                "converged": True,
                **measured,
                "time": seconds,
            }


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


def _log(row: dict[str, Any]) -> None:
    """Log one row as an MLflow run."""
    import mlflow

    params = {k: row[k] for k in ("table", "path", "problem", "n", "epsilon")}
    name = f"{row['table']}-{row['path']}-n={row['n']}-eps={row['epsilon']:g}"
    experiment = f"maesolvers-fevanishingmoment-{row['problem']}"
    with tracking.run(experiment, params, run_name=name):
        mlflow.log_metrics(metrics(row, params))


def _logged(
    call: Callable[..., list[dict[str, Any]]], log: bool, *args: Any
) -> list[dict[str, Any]]:
    """``call(*args)``, its rows logged first."""
    rows = call(*args)
    for row in rows if log else ():
        _log(row)
    return rows


def _rows(args: argparse.Namespace) -> Iterator[dict[str, Any]]:
    """The rows of the table ``args`` names, logged, as they come."""
    log = not args.no_mlflow
    if args.table in ("table1", "diagnostics", "element"):
        if args.table == "element":
            rows = element_rows()
        else:
            rows = (table1 if args.table == "table1" else diagnostics)(args.problem)
        for row in rows:
            if log:
                _log(row)
            yield row
        return
    jobs: list[tuple[Any, ...]] = (
        [(table2_one, name, n) for name in TABLE2 for n in TABLE2_N]
        if args.table == "table2"
        else [(table3_one, epsilon) for epsilon in TABLE3_EPSILON]
    )
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_logged, job[0], log, *job[1:]) for job in jobs]
        for future in as_completed(futures):
            yield from future.result()


def main() -> None:
    """Parse the command line and append the table's rows to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "table", choices=("table1", "table2", "table3", "diagnostics", "element")
    )
    parser.add_argument(
        "--problem", choices=tuple(TABLE1), help="for table1 and diagnostics"
    )
    parser.add_argument("--workers", type=int, default=1, help="for tables 2 and 3")
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--out", type=Path, required=True, help="the CSV to append to")
    args = parser.parse_args()
    if args.table in ("table1", "diagnostics") and args.problem is None:
        parser.error(f"{args.table} needs --problem")
    new = not args.out.exists()
    with args.out.open("a", newline="") as fh:
        writer: csv.DictWriter[str] | None = None
        for row in _rows(args):
            print(
                ", ".join(
                    f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                    for k, v in row.items()
                ),
                flush=True,
            )
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())


if __name__ == "__main__":
    main()
