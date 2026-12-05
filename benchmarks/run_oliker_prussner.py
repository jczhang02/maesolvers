"""Regenerate oliker_prussner_table1.csv and _table2.csv: Oliker-Prussner 1988, Appendix B.

Examples 1 to 4 of the paper: u = x^2 + y^2 (T34) and u = tan(x^2 + y^2)
(T34b) on the regular hexagon, on the 13 nodes of its Fig. 1 (Examples 1
and 2, OlikerPrussner(n=4, layout="rings")) and the 25 of its Fig. 2
(Examples 3 and 4, n=8). Every run goes through the public parts: the scheme
with the masses of the exact nodal values (subgradient_measure of u at the
nodes, the reading under which the exact nodal values solve the discrete
problem; oliker_prussner.md, Finding 2), started from the scheme's
``initial`` unknowns, the convex envelope of the boundary data.

Table 1 rows: the runs of the first algorithm (the scheme's ``sweep``) up to
m = 200, every fifth in the CSV and every one in MLflow, each with
|z_m - z_(m-1)| and |z_m - u| at the interior nodes, max norm, for the
neighbours of Section 2.4 (adjacency "edges", the default) and of a
triangulation ("triangulation", a diagnostic), and, on T34b, for the
masses f(x_i) |V_i| of the scheme's default ("f"; on T34 they equal the
exact masses). Table 2 rows: the second algorithm, runs until every node is
a strict corner (the scheme's ``strict``; the paper's p), then plain Newton
steps v - J^(-1) r with the Jacobian of Lemma 4.1 (``jacobian_floor=0``)
until a step changes no value by 5e-6 or more, the paper's rule for its
Table 1 (our K); and m, the first run of the first algorithm with
|z_m - z_(m-1)| < 5e-6. Next to every value, the paper's (sources.md,
Section 11).

Every configuration is one MLflow run in maesolvers-oliker_prussner-<problem>
(the run's metrics per run of the algorithm, step m) unless --no-mlflow is
given. It takes a few seconds; run it on a100server from the repository
root::

    just remote-bg op-tables python benchmarks/run_oliker_prussner.py
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from maesolvers import T34, OlikerPrussner, Problem, T34b, tracking
from maesolvers.classical.oliker_prussner import subgradient_measure

HERE = Path(__file__).resolve().parent

EXAMPLES: dict[str, tuple[Problem, int]] = {
    "Ex1": (T34, 4),
    "Ex2": (T34b, 4),
    "Ex3": (T34, 8),
    "Ex4": (T34b, 8),
}
"""The paper's examples: the problem and ``n`` of the ring nodes (13 or 25)."""

TABLE1: dict[str, dict[int, tuple[float, float]]] = {
    "Ex1": {
        5: (5.3e-2, 1.1e-1),
        10: (7.4e-3, 1.6e-2),
        15: (1.1e-3, 2.4e-3),
        20: (1.6e-4, 3.5e-4),
        25: (2.4e-5, 5.2e-5),
    },
    "Ex2": {
        5: (8.3e-2, 1.7e-1),
        10: (1.1e-2, 2.3e-2),
        15: (1.6e-3, 3.3e-3),
        20: (2.2e-4, 4.7e-4),
        25: (3.2e-5, 6.8e-5),
    },
    "Ex3": {
        10: (2.7e-2, 1.8e-1),
        20: (6.6e-3, 5.2e-2),
        30: (2.0e-3, 1.6e-2),
        40: (6.0e-4, 4.8e-3),
        50: (1.9e-4, 1.5e-3),
    },
    "Ex4": {
        10: (2.9e-2, 1.6e-1),
        20: (5.4e-3, 3.2e-2),
        30: (1.2e-3, 7.2e-3),
        40: (2.6e-4, 1.6e-3),
        50: (5.9e-5, 3.7e-4),
    },
}
"""Table 1: run m -> (|z_m - z_(m-1)|, |z_m - u|), max norm, as printed."""

TABLE2: dict[str, tuple[int, int, int, float, float]] = {
    "Ex1": (31, 2, 5, 1.9e-1, 3.8e-1),
    "Ex2": (31, 3, 5, 2.2e-1, 3.7e-1),
    "Ex3": (82, 5, 7, 6.4e-2, 3.8e-1),
    "Ex4": (68, 8, 5, 4.5e-2, 2.3e-1),
}
"""Table 2: (m, p, K, |z_p - z_(p-1)|, |z_p - u|), as printed."""

STOP = 5e-6
"""The paper's stopping rule: successive values differ by less than this."""

RUNS = 200
"""Runs of the first algorithm in each Table 1 configuration."""

NEWTON_STEPS = 50
"""Most Newton steps in a Table 2 configuration."""

Adjacency = Literal["edges", "triangulation"]


def scheme_for(
    example: str, adjacency: Adjacency, masses: str, floor: float = 0.0
) -> tuple[OlikerPrussner, np.ndarray]:
    """The example's scheme with the masses named, and the exact nodal values."""
    problem, n = EXAMPLES[example]
    assert problem.exact is not None
    nodes, boundary = OlikerPrussner(n=n, layout="rings").nodes(problem)
    exact = problem.exact(nodes)
    given = None
    if masses == "exact":
        given = tuple(
            float(m) for m in subgradient_measure(nodes, exact, boundary)[~boundary]
        )
    scheme = OlikerPrussner(
        n=n, layout="rings", masses=given, adjacency=adjacency, jacobian_floor=floor
    )
    return scheme, exact[~boundary]


def table1(
    example: str, adjacency: Adjacency, masses: str, log: bool
) -> list[dict[str, Any]]:
    """The runs of the first algorithm from the envelope of the boundary data."""
    problem, _ = EXAMPLES[example]
    scheme, exact = scheme_for(example, adjacency, masses)
    grid = scheme.discretize(problem)
    v = scheme.initial(grid)
    rows = []
    history: list[tuple[float, float]] = []
    for _ in range(RUNS):
        new = scheme.sweep(grid, v)
        update = float(np.max(np.abs(new - v)))
        v = new
        history.append((update, float(np.max(np.abs(v - exact)))))
    for m, (update, error) in enumerate(history, start=1):
        if m % 5:
            continue
        paper = (
            TABLE1[example].get(m, (None, None)) if masses == "exact" else (None, None)
        )
        rows.append(
            {
                "example": example,
                "problem": problem.name,
                "nodes": len(grid.nodes),
                "adjacency": adjacency,
                "masses": masses,
                "m": m,
                "update": f"{update:.6e}",
                "error": f"{error:.6e}",
                "paper_update": "" if paper[0] is None else paper[0],
                "paper_error": "" if paper[1] is None else paper[1],
            }
        )
    if log:
        import mlflow

        with tracking.run(
            f"maesolvers-oliker_prussner-{problem.name}",
            params={
                "example": example,
                "adjacency": adjacency,
                "masses": masses,
                "nodes": len(grid.nodes),
                "algorithm": "first",
            },
            run_name=f"table1 {example} adjacency={adjacency} masses={masses}",
        ):
            for m, (update, error) in enumerate(history, start=1):
                mlflow.log_metrics({"update": update, "error": error}, step=m)
    print(
        f"table1 {example} {adjacency} {masses}: m=5 {history[4]} final {history[-1]}",
        flush=True,
    )
    return rows


def table2(example: str, adjacency: Adjacency, log: bool) -> dict[str, Any]:
    """The second algorithm: runs until every node is strict, then plain Newton."""
    problem, _ = EXAMPLES[example]
    scheme, exact = scheme_for(example, adjacency, "exact")
    grid = scheme.discretize(problem)
    # m: first run of the first algorithm whose update is below STOP
    v = scheme.initial(grid)
    m = 0
    while True:
        new = scheme.sweep(grid, v)
        m += 1
        done = float(np.max(np.abs(new - v))) < STOP
        v = new
        if done or m >= 10 * RUNS:
            break
    # p: runs until every node is a strict corner
    v = scheme.initial(grid)
    p, update = 0, float("nan")
    while not np.all(scheme.strict(grid, v)) and p < RUNS:
        new = scheme.sweep(grid, v)
        update = float(np.max(np.abs(new - v)))
        v = new
        p += 1
    error_p = float(np.max(np.abs(v - exact)))
    # K: plain Newton steps until a step changes no value by STOP or more
    steps: list[tuple[float, float, float]] = []
    converged = False
    for _ in range(NEWTON_STEPS):
        r = scheme.residual(grid, v)
        step = -np.asarray(_solve(scheme.jacobian(grid, v), r))
        v = v + step
        size = float(np.max(np.abs(step)))
        steps.append((size, float(np.max(np.abs(v - exact))), float(np.max(np.abs(r)))))
        if not np.isfinite(size):
            break
        if size < STOP:
            converged = True
            break
    paper = TABLE2[example]
    row = {
        "example": example,
        "problem": problem.name,
        "nodes": len(grid.nodes),
        "adjacency": adjacency,
        "m": m,
        "paper_m": paper[0],
        "p": p,
        "paper_p": paper[1],
        "K": len(steps),
        "paper_K": paper[2],
        "newton_converged": converged,
        "update_p": f"{update:.6e}",
        "paper_update_p": paper[3],
        "error_p": f"{error_p:.6e}",
        "paper_error_p": paper[4],
        "error_final": f"{steps[-1][1]:.6e}" if steps else "",
        "newton_steps": " ".join(f"{s[0]:.2e}" for s in steps),
    }
    if log:
        import mlflow

        with tracking.run(
            f"maesolvers-oliker_prussner-{problem.name}",
            params={
                "example": example,
                "adjacency": adjacency,
                "masses": "exact",
                "nodes": len(grid.nodes),
                "algorithm": "second",
            },
            run_name=f"table2 {example} adjacency={adjacency}",
        ):
            mlflow.log_metrics(
                {
                    "m": m,
                    "p": p,
                    "K": len(steps),
                    "update_p": update,
                    "error_p": error_p,
                }
            )
            for k, (size, error, residual) in enumerate(steps, start=1):
                mlflow.log_metrics(
                    {
                        "newton_step": size,
                        "newton_error": error,
                        "newton_residual": residual,
                    },
                    step=k,
                )
    print(f"table2 {example} {adjacency}: {row}", flush=True)
    return row


def _solve(jacobian: Any, r: np.ndarray) -> np.ndarray:
    """Solve ``J x = r``, nan where ``J`` is singular (the paper's first failure)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            return np.asarray(spsolve(jacobian, r))
        except MatrixRankWarning:
            return np.full(len(r), np.nan)


def main() -> None:
    """Parse the command line, run the four examples, write the two CSVs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args()
    log = not args.no_mlflow
    rows1: list[dict[str, Any]] = []
    rows2: list[dict[str, Any]] = []
    for example, (problem, _) in EXAMPLES.items():
        adjacencies: tuple[Adjacency, ...] = ("edges", "triangulation")
        for adjacency in adjacencies:
            rows1 += table1(example, adjacency, "exact", log)
            rows2.append(table2(example, adjacency, log))
        if problem.name == "T34b":
            rows1 += table1(example, "edges", "f", log)
    write(HERE / "oliker_prussner_table1.csv", rows1)
    write(HERE / "oliker_prussner_table2.csv", rows2)


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as CSV, the header from the first row."""
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
