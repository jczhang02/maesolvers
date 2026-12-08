"""Regenerate two_scale_filtered.csv: the accurate and filtered two-scale operators.

Runs the accurate operator T_{eps,a} (``Newton`` on ``TwoScaleAccurate``) and
the filtered scheme T_{eps,f} (``FETwoScaleFiltered``) of Nochetto-Ntogkas,
SIAM J. Sci. Comput. 41 (2019), on the tests of its Tables 1 to 4, at
h = 2^-5 to 2^-9 (n = 32 to 512 cells per side, h = 1/n, ADR 0001) on T1
and T20 and h = 2^-5 to 2^-8 on T2, with the constants fixed before the
first run (sources.md, section 12; two_scale.md):

- the monotone operator T_{eps,m} as in run_two_scale.py: delta_m = h^(1/2)
  and theta_m = (pi/2) (sqrt(2) h)^(1/2) on T1 and T2,
  delta_m = 6.45 h_7 (h / h_7)^(4/5) and theta_m = (sqrt(2) h)^(2/5) on T20;
- the accurate operator: on T1 and T2 delta_a = h^(1/2), Remark 5.9, and
  theta_a = 3.5 h^(2/3), which gives the P = 8 (D - 1) of Table 1 (top); on
  T20 the rules of T_{eps,m} at the size 2 h of the quadratic elements' mesh,
  delta_a = 6.45 h_7 (2 h / h_7)^(4/5) and theta_a = (2 sqrt(2) h)^(2/5),
  which give the P of Table 1 (bottom);
- the filter: tau = 6 e^2 h and the symmetric F_sigma on T1 (Table 2),
  tau = 0.62 h^(2/5) and the nonsymmetric F~_sigma on T20 (Table 3),
  tau = 13 e^2 h^(2/5) and F_sigma on T2 (Table 4), sigma = 1e-4.

The start is the paper's (Sections 4.3 and 4.5): on T1 and T20 the P1
Galerkin solution of laplace u = sqrt(2 f) on the coarsest mesh, h = 2^-5,
and on each finer mesh the previous mesh's solution, the quadratic function
u^2, at the new vertices; on T2 laplace u = sqrt(2 f) at every h. So the
rows of one ladder (problem, operator, setting) run in order, in one worker.

Each row at h = 2^-6 to 2^-9 of T1 and T20 asserts that the number of points
P = 8 (D - 1) of the accurate operator is Table 1's, and each row of the
main setting at h = 2^-5 to 2^-8 that the monotone operator's P = 4 (D - 1)
is the Math. Comp. paper's. With --variants it also runs: the library's
start, laplace u = 2 sqrt(f) at every h, which is FETwoScaleFiltered's, and
laplace u = sqrt(2 f) at every h on T1 and T20, Table 4's start;
delta_a = (2 h)^(1/2) on T1 and T2, and delta_a = delta_m and h^(1/2) on
T20; theta_a = 2.667 h^0.62 on T1 and T2, which keeps Table 1's P and gives
D = 6 frames at h = 2^-5 where the main rule gives 5.

Every solve is one MLflow run in maesolvers-two_scale_filtered-<problem>,
with the parameters setting and first_iterate besides the solver's,
unless --no-mlflow is given. The ladders run in --processes worker
processes (default 12), so set one thread each. Run it on a100server from
the repository root::

    just remote-bg two-scale-filtered env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python benchmarks/run_two_scale_filtered.py --variants \
        --out /jczhang02/maesolvers-data/data/feat-two-scale-filtered.csv

With --diagnostic it writes no CSV and runs instead a diagnostic of
two_scale.md, each solve an MLflow run named ``diagnostic-<name> ...`` in
maesolvers-two_scale_filtered-<problem>:

- ``linf``: the accurate operator on T2 with Table 4's constants and start
  at h = 2^-5 to 2^-8, its max error sampled at spacing h/4 over the square
  and h/64 over the corner box [1 - 8 h, 1]^2, where f is infinite at
  (1, 1) and the error peaks between the vertices, a lower bound of the
  L-infinity error that the paper prints;
- ``damping``: the Newton of FETwoScaleFiltered from laplace u = 2 sqrt(f)
  with the table's constants, on T1 at h = 2^-7 and T2 at h = 2^-5, where
  it stops short of its tolerance, with its step halved until the max
  residual decreases (Newton's) and until the l2 norm of the residual
  vector does, a stand-in for the L2 norm on which the papers damp the
  step (Finding 9).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
from multiprocessing import Pool
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from scipy.sparse.linalg import spsolve

from maesolvers import (
    T1,
    T2,
    T20,
    FETwoScaleFiltered,
    Newton,
    Problem,
    TwoScaleAccurate,
    tracking,
)
from maesolvers.classical.iterations import _BACKTRACKS, _SUFFICIENT_DECREASE
from maesolvers.core.result import Field, Result
from maesolvers.metrics import evaluate

HERE = Path(__file__).parent
NS = {"T1": (32, 64, 128, 256, 512), "T20": (32, 64, 128, 256, 512)}
NS["T2"] = (32, 64, 128, 256)
"""The paper's h = 2^-5 to 2^-9 (Tables 1 to 3) and 2^-5 to 2^-8 (Table 4)."""

PROBLEMS: dict[str, Problem] = {"T1": T1, "T20": T20, "T2": T2}
TABLES = {
    ("T1", "accurate"): "1 (top), 2",
    ("T1", "filtered"): "2",
    ("T20", "accurate"): "1 (bottom), 3",
    ("T20", "filtered"): "3",
    ("T2", "accurate"): "4",
    ("T2", "filtered"): "4",
}
"""The SISC tables that print a column of each problem and operator."""

# The paper's tables (sources.md, section 12): per n, the L-infinity error, the
# Newton steps and, for the filtered scheme, the active set; P for the accurate
# operator from Table 1 (h = 2^-6 to 2^-9). None where the paper prints none.
ACCURATE: dict[str, dict[int, tuple[float, int | None, int | None]]] = {
    "T1": {
        32: (5.16e-4, None, None),
        64: (1.91e-4, 6, 56),
        128: (8.60e-5, 5, 88),
        256: (4.17e-5, 5, 144),
        512: (2.42e-5, 7, 224),
    },
    "T20": {
        32: (5.67e-4, None, None),
        64: (2.48e-4, 9, 40),
        128: (1.51e-4, 12, 56),
        256: (8.34e-5, 14, 72),
        512: (5.31e-5, 20, 96),
    },
    "T2": {
        32: (6.4e-2, 20, None),
        64: (4.6e-2, 13, None),
        128: (3.3e-2, 33, None),
        256: (2.3e-2, 75, None),
    },
}
FILTERED: dict[str, dict[int, tuple[float, int, int]]] = {
    "T1": {
        32: (1.01e-3, 6, 17),
        64: (3.16e-4, 6, 57),
        128: (1.20e-4, 6, 214),
        256: (5.00e-5, 7, 918),
        512: (1.99e-5, 8, 5035),
    },
    "T20": {
        32: (5.50e-4, 5, 22),
        64: (2.48e-4, 8, 8),
        128: (1.40e-4, 12, 248),
        256: (7.58e-5, 14, 1904),
        512: (4.89e-5, 16, 10825),
    },
    "T2": {
        32: (4.5e-3, 13, 6),
        64: (2.9e-3, 36, 19),
        128: (3.1e-3, 49, 89),
        256: (1.9e-3, 51, 336),
    },
}
MONOTONE_P = {"T1": (16, 24, 36, 52), "T20": (20, 28, 36, 48), "T2": (16, 24, 36, 52)}
"""The Math. Comp. paper's P = 4 (D - 1) of T_{eps,m} at h = 2^-5 to 2^-8."""

H7 = 2.0**-7
FIGURE_RADIUS = 6.45
"""T20's delta_m at h = 2^-7, in h, from the Math. Comp. paper's Figure 2."""

SIGMA = 1e-4


def monotone_scales(problem: str, n: int) -> tuple[float, float]:
    """``(delta_m, theta_m)``: the main setting of run_two_scale.py."""
    h = 1.0 / n
    if problem == "T20":
        return FIGURE_RADIUS * H7 * (h / H7) ** 0.8, (math.sqrt(2.0) * h) ** 0.4
    return math.sqrt(h), 0.5 * math.pi * math.sqrt(math.sqrt(2.0) * h)


def accurate_scales(problem: str, setting: str, n: int) -> tuple[float, float]:
    """``(delta_a, theta_a)`` of a row."""
    h = 1.0 / n
    if problem == "T20":
        theta = (2.0 * math.sqrt(2.0) * h) ** 0.4  # theta_m at 2 h
        if setting in MAIN_CONSTANTS:
            return FIGURE_RADIUS * H7 * (2.0 * h / H7) ** 0.8, theta  # delta_m at 2 h
        if setting == "delta_a=delta_m":
            return monotone_scales(problem, n)[0], theta
        if setting == "delta_a=h^(1/2)":
            return math.sqrt(h), theta
    else:
        theta = 3.5 * h ** (2.0 / 3.0)
        if setting in MAIN_CONSTANTS:
            return math.sqrt(h), theta
        if setting == "delta_a=(2h)^(1/2)":
            return math.sqrt(2.0 * h), theta
        if setting == "theta_a=2.667h^0.62":
            return math.sqrt(h), 2.667 * h**0.62
    raise ValueError(f"no setting {setting!r} for {problem}")


def filter_scale(problem: str, n: int) -> float:
    """``tau`` of the problem's table."""
    h = 1.0 / n
    return {
        "T1": 6.0 * math.e**2 * h,
        "T20": 0.62 * h**0.4,
        "T2": 13.0 * math.e**2 * h**0.4,
    }[problem]


MAIN_CONSTANTS = ("paper", "start=2sqrt(f)", "start=sqrt(2f)")
"""The settings that change only the start."""

SETTINGS = {
    "T1": (
        "paper",
        "start=2sqrt(f)",
        "start=sqrt(2f)",
        "delta_a=(2h)^(1/2)",
        "theta_a=2.667h^0.62",
    ),
    "T20": (
        "paper",
        "start=2sqrt(f)",
        "start=sqrt(2f)",
        "delta_a=delta_m",
        "delta_a=h^(1/2)",
    ),
    "T2": ("paper", "start=2sqrt(f)", "delta_a=(2h)^(1/2)", "theta_a=2.667h^0.62"),
}
ONLY_COARSEST = ("theta_a=2.667h^0.62",)
"""Settings that differ from the main one only at h = 2^-5."""

FIELDS = (
    "problem",
    "table",
    "operator",
    "setting",
    "start",
    "n",
    "h",
    "delta_m",
    "theta_m",
    "frames_m",
    "delta_a",
    "delta_a_over_h",
    "theta_a",
    "frames_a",
    "points_a",
    "P_a",
    "paper_P",
    "tau",
    "symmetric",
    "max_err_nodes",
    "paper_error",
    "ratio",
    "max_err_grid",
    "max_err_half",
    "rms_err_nodes",
    "iterations",
    "paper_newton",
    "converged",
    "residual_max",
    "active",
    "paper_active",
    "band",
    "time_s",
)

Ladder = tuple[str, str, str, bool]
"""(problem, operator, setting, log to MLflow): the rows of one start chain."""


def paper_start(scheme: Any, context: Any, previous: Field | None) -> np.ndarray:
    """The paper's first iterate: ``previous`` at the unknowns, else Galerkin.

    Without ``previous`` the P1 Galerkin solution of ``laplace u = sqrt(2 f)``
    (Section 4.5 for the start, the right-hand side from the two-scale paper);
    with it, the previous mesh's quadratic function at the vertices of this
    mesh (Section 4.5).
    """
    if previous is None:
        return scheme.solve_laplace(context, np.sqrt(2.0 * scheme.rhs(context)))
    grid = getattr(context, "accurate", context)  # the filtered scheme's grid
    return np.asarray(previous(grid.nodes[grid.interior]), dtype=float)


@dataclasses.dataclass(frozen=True, kw_only=True)
class FilteredFrom(FETwoScaleFiltered):
    """``FETwoScaleFiltered`` from :func:`paper_start`, ``previous`` set by :func:`started`."""

    previous: Field | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """The paper's first iterate."""
        return paper_start(self.scheme, context, self.previous)


@dataclasses.dataclass(frozen=True, kw_only=True)
class AccurateFrom(Newton):
    """``Newton`` on ``TwoScaleAccurate`` from :func:`paper_start`, as ``FilteredFrom``."""

    previous: Field | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def initial_guess(self, problem: Problem, context: Any) -> np.ndarray:
        """The paper's first iterate."""
        return paper_start(self.scheme, context, self.previous)


S = TypeVar("S", FilteredFrom, AccurateFrom)


def started(solver: S, previous: Field | None) -> S:
    """``solver`` with the previous mesh's solution as its start, None for Galerkin."""
    object.__setattr__(solver, "previous", previous)  # a frozen, non-init field
    return solver


def solver_of(problem: str, operator: str, setting: str, n: int) -> Any:
    """The solver of a row, from the paper's start unless the setting is the library's."""
    delta_a, theta_a = accurate_scales(problem, setting, n)
    library = setting == "start=2sqrt(f)"
    if operator == "accurate":
        scheme = TwoScaleAccurate(n=n, delta=delta_a, theta=theta_a)
        return (Newton if library else AccurateFrom)(scheme=scheme, max_iter=200)
    delta, theta = monotone_scales(problem, n)
    return (FETwoScaleFiltered if library else FilteredFrom)(
        n=n,
        delta=delta,
        theta=theta,
        delta_a=delta_a,
        theta_a=theta_a,
        tau=filter_scale(problem, n),
        sigma=SIGMA,
        symmetric=problem != "T20",
    )


def run_ladder(ladder: Ladder) -> list[dict[str, Any]]:
    """The rows of one ladder in order of n, each finer one from the previous one."""
    name, operator, setting, log = ladder
    problem = PROBLEMS[name]
    ns = ladder_ns(name, setting)
    previous: tuple[int, Field] | None = None
    rows = []
    for n in ns:
        solver = solver_of(name, operator, setting, n)
        if setting == "start=2sqrt(f)":
            start = "laplace 2 sqrt(f)"  # Newton's own first iterate
        elif name == "T2" or previous is None or setting == "start=sqrt(2f)":
            start = "laplace sqrt(2 f)"
            solver = started(solver, None)
        else:
            start = f"previous n={previous[0]}"
            solver = started(solver, previous[1])
        if log:
            logger = tracking.MLflowLogger()
            run_name = f"n={n} operator={operator} setting={setting}"
            with tracking.run(
                f"maesolvers-two_scale_filtered-{name}",
                {"first_iterate": start, "setting": setting},
                run_name=run_name,
            ):
                result = solver.solve(problem, callbacks=[logger])
            assert logger.evaluation is not None  # set when the solve ends
            m = {**logger.evaluation, **result.info}
        else:
            result = solver.solve(problem)
            m = {**evaluate(result), **result.info}
        previous = (n, result.u)
        m["max_half"] = half_grid_error(problem, result.u, n)
        rows.append(row(name, operator, setting, start, n, m))
    return rows


def half_grid_error(problem: Problem, u: Field, n: int) -> float:
    """``max |u - u_eps|`` on the vertices of the mesh of ``2 n`` cells per side.

    The SISC paper measures the accurate operator's error over the domain,
    the quadratic function between the vertices too (Section 3.1); these
    points, four per edge of a quadratic element, approximate that maximum.
    """
    t = np.linspace(0.0, 1.0, 2 * n + 1)
    x = np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)
    assert problem.exact is not None
    return float(np.max(np.abs(np.asarray(u(x)) - problem.exact(x))))


def frames(theta: float) -> int:
    """``D``, the frames ``theta`` apart in a quarter turn, as ``two_scale_directions`` counts."""
    return math.ceil(0.5 * math.pi / theta - 1e-9)


def ladder_ns(name: str, setting: str) -> tuple[int, ...]:
    """The cells per side of a ladder's rows."""
    if setting in ONLY_COARSEST:
        return NS[name][:1]
    if setting not in MAIN_CONSTANTS:
        return NS[name][:4]  # the variants stop at h = 2^-8
    return NS[name]


def check_points(name: str, setting: str, n: int) -> None:
    """Raise, before any solve, unless the row's P are the paper's where it prints them.

    The accurate operator's P = 8 (D_a - 1) against Table 1 at h = 2^-6 to
    2^-9 (T1 and T20), and in the main setting the monotone operator's
    P = 4 (D_m - 1) against the Math. Comp. paper's at h = 2^-5 to 2^-8.
    """
    points = ACCURATE[name][n][2]
    p_a = 8 * (frames(accurate_scales(name, setting, n)[1]) - 1)
    if points is not None and p_a != points:
        raise AssertionError(f"{name} n={n} {setting}: P_a = {p_a}, not {points}")
    if setting == "paper" and n in NS[name][:4]:
        p_m = 4 * (frames(monotone_scales(name, n)[1]) - 1)
        expected = MONOTONE_P[name][NS[name].index(n)]
        if p_m != expected:
            raise AssertionError(f"{name} n={n}: P_m = {p_m}, not {expected}")


def row(
    name: str, operator: str, setting: str, start: str, n: int, m: dict[str, Any]
) -> dict[str, Any]:
    """One row of the CSV."""
    delta_m, theta_m = monotone_scales(name, n)
    delta_a, theta_a = accurate_scales(name, setting, n)
    frames_a, frames_m = frames(theta_a), frames(theta_m)
    points = ACCURATE[name][n][2]
    if operator == "accurate":
        error, newton, _ = ACCURATE[name][n]
        active = None
        assert m["frames"] == frames_a
    else:
        error, newton, active = FILTERED[name][n]
        assert (m["frames_a"], m["frames_m"]) == (frames_a, frames_m)
    print(
        f"{name} {operator} n={n} {setting} [{start}]: max {m['max']:.4g} "
        f"(paper {error:.3g}) its {m['iterations']} converged {m['converged']} "
        f"active {m.get('active', '')} (paper {active})",
        flush=True,
    )
    return {
        "problem": name,
        "table": TABLES[name, operator],
        "operator": operator,
        "setting": setting,
        "start": start,
        "n": n,
        "h": 1.0 / n,
        "delta_m": f"{delta_m:.6g}" if operator == "filtered" else "",
        "theta_m": f"{theta_m:.6g}" if operator == "filtered" else "",
        "frames_m": frames_m if operator == "filtered" else "",
        "delta_a": f"{delta_a:.6g}",
        "delta_a_over_h": f"{delta_a * n:.4g}",
        "theta_a": f"{theta_a:.6g}",
        "frames_a": frames_a,
        "points_a": 8 * frames_a,
        "P_a": 8 * (frames_a - 1),
        "paper_P": "" if points is None else points,
        "tau": f"{m['tau']:.6g}" if operator == "filtered" else "",
        "symmetric": m.get("symmetric", ""),
        "max_err_nodes": f"{m['max']:.6e}",
        "paper_error": error,
        "ratio": f"{m['max'] / error:.4g}",
        "max_err_grid": f"{m['max_grid']:.6e}",
        "max_err_half": f"{m['max_half']:.6e}",
        "rms_err_nodes": f"{m['rms']:.6e}",
        "iterations": m["iterations"],
        "paper_newton": "" if newton is None else newton,
        "converged": m["converged"],
        "residual_max": f"{m['residual_max']:.3e}",
        "active": m.get("active", ""),
        "paper_active": "" if active is None else active,
        "band": m.get("band", ""),
        "time_s": f"{m['time']:.2f}",
    }


def write(rows: list[dict[str, Any]], out: Path) -> None:
    """Write the rows, sorted by problem, operator, setting and n."""
    order = {name: i for i, name in enumerate(PROBLEMS)}
    rows = sorted(
        rows,
        key=lambda r: (
            order[r["problem"]],
            r["operator"] != "accurate",
            SETTINGS[r["problem"]].index(r["setting"]),
            r["n"],
        ),
    )
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# Diagnostics ---------------------------------------------------------------

DENSE_PER_CELL = 4
"""Samples per cell side of the dense sampling over the square: spacing h / 4."""

CORNER_CELLS = 8
"""Cells per side of the corner box [1 - 8 h, 1]^2 of the dense sampling."""

CORNER_PER_CELL = 64
"""Samples per cell side in the corner box: spacing h / 64."""

DAMPING = (("T1", 128), ("T2", 32))
"""The rows of the damping diagnostic, where FETwoScaleFiltered stops short."""


def _lattice(t: np.ndarray) -> np.ndarray:
    """The points ``(t_i, t_j)``, one per row."""
    return np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)


def dense_points(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The dense sampling at ``n`` cells per side: the square, and the corner box at (1, 1)."""
    h = 1.0 / n
    square = _lattice(np.linspace(0.0, 1.0, DENSE_PER_CELL * n + 1))
    corner = _lattice(
        np.linspace(1.0 - CORNER_CELLS * h, 1.0, CORNER_CELLS * CORNER_PER_CELL + 1)
    )
    return square, corner


def dense_error(problem: Problem, u: Field, n: int) -> dict[str, float]:
    """``max |u - u_eps|`` over :func:`dense_points`, a lower bound of the L-infinity error.

    Returns the max over the square (``max_square``), over the corner box
    (``max_corner``), over both (``max_dense``) and the point ``(x, y)`` where
    the last is attained.
    """
    assert problem.exact is not None
    out = {"max_dense": -1.0}
    for name, x in zip(("square", "corner"), dense_points(n), strict=True):
        error = np.abs(np.asarray(u(x)) - problem.exact(x))
        i = int(np.argmax(error))
        out[f"max_{name}"] = float(error[i])
        if error[i] > out["max_dense"]:
            out.update(max_dense=float(error[i]), x=float(x[i, 0]), y=float(x[i, 1]))
    return out


@dataclasses.dataclass(frozen=True, kw_only=True)
class L2Newton(Newton):
    """``Newton`` with the step halved until the l2 norm of the residual decreases.

    The papers take the step length that makes the L2 norm of the residual
    decrease (Math. Comp. Section 6.1, sources.md section 11), without saying
    how they compute that norm; this takes the l2 norm of the residual vector
    as a stand-in, where :class:`Newton` takes the max norm. The halving, the
    sufficient decrease and the stopping rule, on the max residual, are
    Newton's: only the norm of the line search changes.
    """

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """One Newton step halved until the l2 residual decreases, with its max residual.

        None when no step length decreases it, as for :meth:`Newton.step`.
        """
        r = self._scheme.residual(context, iterate)
        norm = float(np.max(np.abs(r)))
        if self.converged(problem, context, norm):
            return iterate, norm
        jacobian = self._scheme.jacobian(context, iterate)
        solve_linear = getattr(self.scheme, "solve_linear", None)
        if solve_linear is None:
            direction = spsolve(jacobian, -r)
        else:
            direction = solve_linear(context, jacobian, -r)
        base = float(np.linalg.norm(r))
        t = 1.0
        for _ in range(_BACKTRACKS):
            candidate = iterate + t * direction
            trial = self._scheme.residual(context, candidate)
            if np.linalg.norm(trial) < (1.0 - _SUFFICIENT_DECREASE * t) * base:
                return candidate, float(np.max(np.abs(trial)))
            t *= 0.5
        return None


def damped(name: str, n: int, damping: str) -> Newton:
    """``FETwoScaleFiltered``'s Newton with the table's constants, damped on ``max`` or ``l2``."""
    preset = solver_of(name, "filtered", "start=2sqrt(f)", n)
    newton = {"max": Newton, "l2": L2Newton}[damping]
    return newton(scheme=preset.scheme, max_iter=preset.max_iter, tol=preset.tol)


Diagnostic = tuple[str, str, int, str, bool]
"""(diagnostic, problem, n, damping or "", log to MLflow)."""


def run_diagnostic(task: Diagnostic) -> dict[str, Any]:
    """One solve of a diagnostic, with its measures."""
    kind, name, n, damping, log = task
    problem = PROBLEMS[name]
    if kind == "linf":
        solver: Newton = started(solver_of(name, "accurate", "paper", n), None)
        params = {"first_iterate": "laplace sqrt(2 f)", "setting": "paper"}
        run_name = f"diagnostic-linf n={n} operator=accurate setting=paper"
    else:
        solver = damped(name, n, damping)
        params = {"first_iterate": "laplace 2 sqrt(f)", "damping": damping}
        run_name = f"diagnostic-damping n={n} operator=filtered damping={damping}"

    def measure(result: Result) -> dict[str, float]:
        if kind != "linf":
            return {}
        return {
            **dense_error(problem, result.u, n),
            "max_half": half_grid_error(problem, result.u, n),
        }

    if log:
        import mlflow

        logger = tracking.MLflowLogger()
        experiment = f"maesolvers-two_scale_filtered-{name}"
        with tracking.run(
            experiment, {"diagnostic": kind, **params}, run_name=run_name
        ):
            result = solver.solve(problem, callbacks=[logger])
            extra = measure(result)
            if extra:
                mlflow.log_metrics(
                    {f"diagnostic_{key}": value for key, value in extra.items()}
                )
        assert logger.evaluation is not None  # set when the solve ends
        m = {**logger.evaluation, **result.info, **extra}
    else:
        result = solver.solve(problem)
        m = {**evaluate(result), **result.info, **measure(result)}
    line = (
        f"{run_name} {name}: converged {m['converged']} its {m['iterations']} "
        f"residual_max {m['residual_max']:.4e} max {m['max']:.6e} "
        f"max_grid {m['max_grid']:.6e}"
    )
    if kind == "linf":
        paper = ACCURATE[name][n][0]
        line += (
            f" max_half {m['max_half']:.6e} square(h/4) {m['max_square']:.6e} "
            f"corner(h/64) {m['max_corner']:.6e} at ({m['x']:.8g}, {m['y']:.8g}) "
            f"paper {paper:.2g} ratio {m['max_dense'] / paper:.4f}"
        )
    else:
        line += f" active {m['active']} band {m['band']}"
    print(line, flush=True)
    return m


def diagnostics(kind: str, log: bool) -> list[Diagnostic]:
    """The solves of a diagnostic."""
    if kind == "linf":
        return [(kind, "T2", n, "", log) for n in NS["T2"]]
    return [
        (kind, name, n, damping, log)
        for name, n in DAMPING
        for damping in ("max", "l2")
    ]


def main() -> None:
    """Parse the command line, run the ladders and write two_scale_filtered.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    parser.add_argument("--processes", type=int, default=12, help="worker processes")
    parser.add_argument("--variants", action="store_true", help="also the variants")
    parser.add_argument("--problems", nargs="+", default=list(PROBLEMS))
    parser.add_argument(
        "--diagnostic",
        choices=("linf", "damping"),
        help="only run this diagnostic, no CSV (two_scale.md)",
    )
    parser.add_argument("--out", type=Path, default=HERE / "two_scale_filtered.csv")
    args = parser.parse_args()
    log = not args.no_mlflow
    if args.diagnostic is not None:
        tasks = diagnostics(args.diagnostic, log)
        with Pool(min(args.processes, len(tasks))) as pool:
            pool.map(run_diagnostic, tasks, 1)
        return
    ladders: list[Ladder] = [
        (name, operator, setting, log)
        for name in args.problems
        for setting in SETTINGS[name][: None if args.variants else 1]
        for operator in ("filtered", "accurate")
    ]
    for name, _, setting, _ in ladders:
        for n in ladder_ns(name, setting):
            check_points(name, setting, n)
    ladders.sort(key=lambda ladder: -len(ladder_ns(ladder[0], ladder[2])))
    rows: list[dict[str, Any]] = []
    with Pool(args.processes) as pool:
        for done in pool.imap_unordered(run_ladder, ladders, 1):
            rows.extend(done)
            write(rows, args.out)  # what has finished, should a later ladder fail
    print(f"wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
