"""Published numbers the solvers must match.

Source: Froese-Oberman, J. Comput. Phys. 230 (2011), Table 3, column
"Standard" (same values in Froese-Oberman, SIAM J. Numer. Anal. 49 (2011),
Table 3, column "Standard F.D."). Max error at the grid nodes on an N x N
grid with h = 1 / N; see benchmarks/standard_fd.md for the convention.

Benamou-Froese-Oberman, J. Comput. Phys. 260 (2014), Table 1: max error of
the gradient map on T16. The paper states its N as nodes per side, "the
spatial step size dx coming from the number of grid points N_X along each
dimension" (Section 5.2.1, p. 117), so h = 1/(N - 1); FDTransport prints the
column at every N there, which confirms it (benchmarks/bfo2014.md, Finding 1).
N = 32 and 64 are pinned.

Benamou-Froese-Oberman, ESAIM: M2AN 44 (2010), Table 7, column "(M1), (M2)":
u_min of T7 on [-1, 1]^2, where N counts nodes per side, so N = 21 is n = 20
cells and the origin is a node (benchmarks/standard_fd.md, Finding 3).
FDPoisson matches it at every printed N (benchmarks/t7_bfo2010.csv); the first
three are pinned here. FDNewton does not (a non-convex root from N = 41), so
it is not pinned. T7 is also the one pinned problem on a box whose side is not
1 and whose lower corner is not the origin.
"""

import dataclasses
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Literal
from unittest import mock

import numpy as np
import pytest
from centred import C2_CENTRED
from scipy.sparse.linalg import spsolve

from maesolvers import (
    CATALOGUE,
    T1,
    T2,
    T3,
    T7,
    T9,
    T16,
    T20,
    T32,
    T33,
    T34,
    T59,
    T60,
    AugmentedLagrangian,
    Box,
    Dirichlet,
    FDFiltered,
    FDHybrid,
    FDMeshfree,
    FDMixed,
    FDMonotone,
    FDMultigrid,
    FDNewton,
    FDPoisson,
    FDTransport,
    FETwoScale,
    FEVanishingMoment,
    HalfDisk,
    LeastSquaresSplitting,
    MixedP1,
    Newton,
    OlikerPrussner,
    Problem,
    T20c,
    T34b,
)
from maesolvers.classical.oliker_prussner import local_solves, subgradient_measure
from maesolvers.metrics import evaluate, gradient_fd, gradient_map_error

PUBLISHED_T1 = {31: 7.14e-5, 63: 1.73e-5}
PUBLISHED_T2 = {31: 17.15e-3, 63: 12.53e-3}
PUBLISHED_T7 = {20: 0.2892, 40: 0.2734, 60: 0.2682}  # key: n = N - 1 cells


@pytest.mark.parametrize("n,expected", sorted(PUBLISHED_T1.items()))
@pytest.mark.parametrize("solver", [FDNewton, FDPoisson])
def test_smooth_example_matches_froese_oberman(solver, n, expected):
    err = evaluate(solver(n=n).solve(T1))["max"]
    assert err == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("n,expected", sorted(PUBLISHED_T2.items()))
def test_blowup_example_matches_froese_oberman_with_poisson_iteration(n, expected):
    err = evaluate(FDPoisson(n=n).solve(T2))["max"]
    assert err == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("n,expected", sorted(PUBLISHED_T7.items()))
def test_t7_minimum_matches_benamou_froese_oberman_with_poisson_iteration(n, expected):
    # Table 7 prints four decimals; n = 60 gives 0.268153, so compare rounded.
    assert round(evaluate(FDPoisson(n=n).solve(T7))["u_origin"], 4) == expected


# Froese-Oberman, SIAM J. Numer. Anal. 49 (2011), Table 3, columns "9 Point",
# "17 Point", "33 Point": max error at the nodes of the monotone scheme, h = 1/N.
# Matched to the printed digits on T2 at every printed N and on T1 from N = 127
# on (benchmarks/monotone17.md); the cheap ones are pinned here.
SINUM_T2 = {  # N: (9, 17, 33 points), in units of 1e-3
    31: (1.7, 1.7, 1.7),
    63: (0.9, 0.6, 0.6),
}
SINUM_T1_127 = {9: 15.9, 17: 4.6, 33: 1.8}  # units of 1e-4


@pytest.mark.parametrize("n", sorted(SINUM_T2))
@pytest.mark.parametrize("column", range(3))
def test_monotone_blowup_example_matches_the_sinum_table(n, column):
    stencil = (9, 17, 33)[column]
    err = evaluate(FDMonotone(n=n, stencil=stencil).solve(T2))["max"]
    assert round(err / 1e-3, 1) == SINUM_T2[n][column]


@pytest.mark.parametrize("stencil", sorted(SINUM_T1_127))
def test_monotone_smooth_example_matches_the_sinum_table_at_127(stencil):
    err = evaluate(FDMonotone(n=127, stencil=stencil).solve(T1))["max"]
    assert round(err / 1e-4, 1) == SINUM_T1_127[stencil]


# Froese-Oberman, J. Comput. Phys. 230 (2011), Table 3, column "Monotone"
# (17 points). Ours agrees to the printed digits on T1 from N = 181 on and on
# T2 from N = 89 on (benchmarks/monotone17.md); the coarser N are order of
# magnitude only and not pinned.
JCP_T1_181 = 44.65  # units of 1e-5
JCP_T2 = {89: 0.37, 127: 0.35}  # units of 1e-3


def test_monotone_smooth_example_matches_the_jcp_table_at_181():
    err = evaluate(FDMonotone(n=181).solve(T1))["max"]
    assert round(err / 1e-5, 2) == JCP_T1_181


@pytest.mark.parametrize("n,expected", sorted(JCP_T2.items()))
def test_monotone_blowup_example_matches_the_jcp_table(n, expected):
    err = evaluate(FDMonotone(n=n).solve(T2))["max"]
    assert round(err / 1e-3, 2) == expected


# Froese-Oberman, J. Comput. Phys. 230 (2011), Table 3, column "Hybrid" (17
# points). Ours (FDHybrid, h = 1/N) agrees to the printed digits on T2 from
# N = 127 on, and at every N with h = 1/(N - 1) (benchmarks/hybrid.md,
# Finding 2); T1, T20 and the cone are a mismatch and not pinned.
JCP_HYBRID_T2 = {127: 0.20, 181: 0.12}  # units of 1e-3


@pytest.mark.parametrize("n,expected", sorted(JCP_HYBRID_T2.items()))
def test_hybrid_blowup_example_matches_the_jcp_table(n, expected):
    err = evaluate(FDHybrid(n=n).solve(T2))["max"]
    assert round(err / 1e-3, 2) == expected


# Froese-Oberman, SIAM J. Numer. Anal. 51 (2013), Tables 4.1 and 4.2. Their N
# counts nodes per side, so n = N - 1 cells (benchmarks/filtered.md, Finding 1),
# and their C^2 example is T1 centred at (1/2, 1/2), which the catalogue lacks.
# Only converged solves in exact columns (ADR 0002) are pinned. On T2
# FDFiltered's damped Newton stalls; with the paper's undamped iteration
# (p. 438) the 9-point filtered column of Table 4.1 is exact (Finding 4), so it
# is pinned with a test-local copy of run_filtered.UndampedNewton.


# (N, stencil): units of 1e-5. The 17-point cells are Table 4.2's filtered
# column, which is exact. N = 63: 1.06; Table 4.1 prints 1.04 there for every
# stencil, read as a misprint (Finding 2), so its three filtered columns are
# graded order of magnitude and 9 and 33 points are not pinned at N = 63. They
# are pinned at N = 31: the filter keeps the standard scheme at every node
# (monotone_fraction 0), so each stencil solves the standard scheme of the exact
# Table 4.2 column, 4.54, and the pins check that 9 and 33 points do too.
FO2013_FILTERED_C2 = {(31, 9): 4.54, (31, 17): 4.54, (31, 33): 4.54, (63, 17): 1.06}
FO2013_STANDARD = {  # Table 4.2, column "Standard": (problem, N, units, value)
    "C2": (C2_CENTRED, 31, 1e-5, 4.54),
    "T20": (T20, 31, 1e-4, 3.78),
    "T2-31": (T2, 31, 1e-3, 17.38),
    "T2-63": (T2, 63, 1e-3, 12.62),
}
FO2013_MONOTONE: dict[
    str, tuple[Problem, int, Literal[9, 17, 19, 33], float, float]
] = {  # Table 4.1, columns "Monotone": (problem, N, stencil, units, value)
    "C2-17": (C2_CENTRED, 31, 17, 1e-5, 9.12),
    "C2-17-63": (C2_CENTRED, 63, 17, 1e-5, 3.42),
    "T2-9": (T2, 63, 9, 1e-3, 0.86),
    "T2-17": (T2, 63, 17, 1e-3, 0.59),
    "T2-33": (T2, 63, 33, 1e-3, 0.59),
}


@pytest.mark.parametrize(("N", "stencil"), sorted(FO2013_FILTERED_C2))
def test_filtered_smooth_example_matches_froese_oberman_2013(N, stencil):
    result = FDFiltered(n=N - 1, stencil=stencil).solve(C2_CENTRED)
    assert result.info["converged"]
    expected = FO2013_FILTERED_C2[N, stencil]
    assert round(evaluate(result)["max"] / 1e-5, 2) == expected


@pytest.mark.parametrize("case", sorted(FO2013_STANDARD))
def test_standard_column_of_froese_oberman_2013_has_n_minus_one_cells(case):
    problem, N, units, expected = FO2013_STANDARD[case]
    err = evaluate(FDPoisson(n=N - 1).solve(problem))["max"]
    assert round(err / units, 2) == expected


@pytest.mark.parametrize("case", sorted(FO2013_MONOTONE))
def test_monotone_columns_of_froese_oberman_2013(case):
    problem, N, stencil, units, expected = FO2013_MONOTONE[case]
    err = evaluate(FDMonotone(n=N - 1, stencil=stencil).solve(problem))["max"]
    assert round(err / units, 2) == expected


@dataclasses.dataclass(frozen=True, kw_only=True)
class UndampedNewton(Newton):
    """The full Newton step, as run_filtered.UndampedNewton (FO 2013, p. 438)."""

    def step(
        self, problem: Problem, context: Any, iterate: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        r = self._scheme.residual(context, iterate)
        norm = float(np.max(np.abs(r)))
        if self.converged(problem, context, norm):
            return iterate, norm
        candidate = iterate + spsolve(self._scheme.jacobian(context, iterate), -r)
        new_norm = float(np.max(np.abs(self._scheme.residual(context, candidate))))
        return (candidate, new_norm) if math.isfinite(new_norm) else None


# Table 4.1, T2, 9-point filtered column, units of 1e-3: exact with the undamped
# iteration (74 and 173 steps). The 17- and 33-point columns are a mismatch (no
# convergence from N = 127) and are not pinned; at N = 31 and 63 they would not
# discriminate anyway, since there every filtered solve and the 17- and 33-point
# monotone scheme give the same error. At N = 63 the 9-point monotone scheme
# gives 0.86, so this pin tells the filtered scheme from it.
FO2013_FILTERED_T2_9 = {31: 1.74, 63: 0.59}


@pytest.mark.parametrize(("N", "expected"), sorted(FO2013_FILTERED_T2_9.items()))
def test_filtered_t2_matches_froese_oberman_2013_with_their_undamped_newton(
    N, expected
):
    scheme = FDFiltered(n=N - 1, stencil=9).scheme
    result = UndampedNewton(scheme=scheme, max_iter=600).solve(T2)
    assert result.info["converged"]
    assert round(evaluate(result)["max"] / 1e-3, 2) == expected


BFO2014_T16 = {32: 0.0220, 64: 0.0110}  # Table 1, max error; key: N nodes per side


@pytest.mark.parametrize(("N", "expected"), sorted(BFO2014_T16.items()))
def test_transport_scheme_matches_bfo_2014_table_1(N, expected):
    result = FDTransport(n=N - 1).solve(T16)
    assert result.info["converged"]
    assert result.nodes is not None and result.interior is not None
    assert T16.exact is not None
    points, h = result.nodes[result.interior], result.info["h"][0]
    error = gradient_map_error(
        gradient_fd(result.u, points, step=h), gradient_fd(T16.exact, points)
    )
    assert round(error["gradient_max"], 4) == expected


# Froese-Oberman, SIAM J. Numer. Anal. 49 (2011), Table 4: max error of the
# 19-point scheme in 3D, with h = 1/N (ADR 0001). T9 is order of magnitude
# (benchmarks/monotone19.md) and agrees to the printed digits at N = 21 and 31;
# N = 31 takes a minute, so only N = 21 is pinned. The cells that agree with
# h = 1/(N - 1) are not pinned: the paper used one convention, and which one
# its N follows stays open (Finding 1).
SINUM_TABLE4_EXACT = [  # (problem, n cells, printed max error in units of 1e-4)
    (T9, 21, 127),
]


@pytest.mark.parametrize(("problem", "n", "expected"), SINUM_TABLE4_EXACT)
def test_the_19_point_scheme_matches_sinum_table_4(problem, n, expected):
    result = FDMonotone(n=n, stencil=19).solve(problem)
    assert result.info["converged"]
    assert round(evaluate(result)["max"] / 1e-4) == expected


def _load_runner(name: str = "run_monotone19"):
    """A runner of benchmarks/: run_monotone19 for its test-local problem C1_3D,
    run_multigrid for the paper's stand-alone Gauss-Seidel solver."""
    path = Path(__file__).parent.parent / "benchmarks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # its dataclasses look their module up in sys.modules
    with mock.patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


def test_the_3d_c1_example_solves_det_d2u_equals_f():
    """Example (15) of the paper: f is the determinant of u's Hessian off the ball."""
    c1 = _load_runner().C1_3D
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 1, (200, 3))
    r = np.linalg.norm(x - 0.5, axis=1)
    x = x[np.abs(r - 0.2) > 0.02]
    e, step = np.eye(3), 1e-4
    hessian = np.empty((len(x), 3, 3))
    for i in range(3):
        for j in range(3):
            hessian[:, i, j] = (
                c1.exact(x + step * (e[i] + e[j]))
                - c1.exact(x + step * (e[i] - e[j]))
                - c1.exact(x - step * (e[i] - e[j]))
                + c1.exact(x - step * (e[i] + e[j]))
            ) / (4 * step**2)
    np.testing.assert_allclose(np.linalg.det(hessian), c1.f(x), atol=1e-6)
    r = np.linalg.norm(x - 0.5, axis=1)
    np.testing.assert_allclose(c1.f(x), np.where(r > 0.2, 1 - 0.4 / r + 0.04 / r**2, 0))
    assert c1.dim == 3 and c1.name not in CATALOGUE


# Liu-Froese-Oberman-Xiao, Int. J. Comput. Math. 94 (2017), Tables 3, 5, 6 and
# 7, columns "Gauss-Seidel": the paper's stand-alone nonlinear Gauss-Seidel
# solver, lexicographic sweeps of StandardBox.relax from 1.01 u at the unknowns
# until the residual's L2 norm is 1e-6 of the start's (gauss_seidel in
# benchmarks/run_multigrid.py, which writes the receipt). Matched to the
# printed digits at every printed N, with the same number of sweeps at N = 8
# and 16 (benchmarks/multigrid.md); N = 8 is pinned here, and N = 16 on T9
# (some 5 s each).
LIU_GAUSS_SEIDEL = {  # problem: {N: (error as printed, sweeps)}
    "T9": {8: (1.2e-3, 72), 16: (3.0e-4, 270)},
    "T46": {8: (1.7e-2, 82)},
    "T28": {8: (4.0e-4, 86)},
    "T22": {8: (1.4e-3, 75)},
}


@pytest.mark.parametrize(
    "name,n", [(name, n) for name, rows in LIU_GAUSS_SEIDEL.items() for n in rows]
)
def test_gauss_seidel_matches_the_liu_et_al_tables(name, n):
    printed, published_sweeps = LIU_GAUSS_SEIDEL[name][n]
    run = _load_runner("run_multigrid").gauss_seidel(
        CATALOGUE[name], n, max_sweeps=2 * published_sweeps
    )
    assert run["gs_relres"] <= 1e-6, f"no convergence in {run['gs_iterations']} sweeps"
    assert float(f"{run['gs_error']:.1e}") == printed
    assert run["gs_iterations"] == published_sweeps


# The same paper, Table 1 (red-black), FMG-FAS through the preset FDMultigrid:
# cells that agree with the published error to the printed digits inside an
# order-of-magnitude table (benchmarks/multigrid.md, Tables 1 and 2). The
# paper's "Iter" is the first cycle whose relative residual is at most 1e-6,
# against our reference of the residual (Finding 2); T2's 2 cycles at N = 256
# and 1 at 512 pin that reference with the method.
LIU_FMG = [  # (problem, N, error as printed, the paper's Iter)
    (T1, 256, 1.1e-6, 1),
    (T2, 256, 6.4e-3, 2),
    (T2, 512, 4.5e-3, 1),
]


@pytest.mark.parametrize(("problem", "n", "printed", "cycles"), LIU_FMG)
def test_multigrid_matches_the_liu_et_al_table_1(problem, n, printed, cycles):
    solver = FDMultigrid(n=n, ordering="red-black", max_iter=cycles, tol=1e-30)
    result = solver.solve(problem)
    history = result.info["history"]
    assert len(history) == cycles and history[-1] <= 1e-6
    assert all(relres > 1e-6 for relres in history[:-1])
    assert float(f"{evaluate(result)['max']:.1e}") == printed


# Chen-Wan-Lin, J. Sci. Comput. 76 (2018), Tables 1 to 3, "proposed mixed
# stencil scheme": the discrete L2 norm sqrt(h^2 sum e^2) and the max norm at
# the nodes, h = 1/N on the unit square (benchmarks/chen_wan_lin2018.md,
# Finding 1). Exact at every printed N on T1, on T2 up to N = 128 (Finding 5),
# and in 6 of 10 values on T20c (Finding 4); the cheap ones are pinned. Table 2
# needs the paper's rule for the wide-stencil search (Finding 2), the preset's
# default.
T1_SQUARE = Problem(
    "T1-square", Box((-1.0, -1.0), (1.0, 1.0)), T1.f, T1.boundary, exact=T1.exact
)
CWL2018_MIXED = {  # (problem, N): (L2, Linf) as printed, (mantissa, power)
    ("T1-square", 32): (("1.201", -3), ("9.598", -4)),
    ("T1-square", 64): (("3.009", -4), ("2.404", -4)),
    ("T2", 32): (("6.450", -5), ("2.359", -4)),
    ("T2", 64): (("1.628", -5), ("8.211", -5)),
    ("T20c", 32): (("1.270", -4), ("4.298", -4)),
    # L2 at N = 64 is 4.271e-5 against 4.273e-5 (Finding 4): not pinned
    ("T20c", 64): (None, ("1.520", -4)),
}


@pytest.mark.parametrize("case", sorted(CWL2018_MIXED))
def test_mixed_scheme_matches_chen_wan_lin_2018(case):
    name, N = case
    problem = {"T1-square": T1_SQUARE, "T2": T2, "T20c": T20c}[name]
    result = FDMixed(n=N).solve(problem)
    assert result.values is not None and result.nodes is not None
    assert problem.exact is not None
    error = result.values - problem.exact(result.nodes)
    h = result.info["h"][0]
    ours = (np.sqrt(h * h * np.sum(error**2)), np.max(np.abs(error)))
    for value, published in zip(ours, CWL2018_MIXED[case], strict=True):
        if published is not None:
            mantissa, power = published
            assert f"{value / 10.0**power:.3f}" == mantissa


# Dean-Glowinski, Comput. Methods Appl. Mech. Engrg. 195 (2006), Tables 1 to 5,
# 7 and 8 at h = 1/32: the lumped norm (70) over the interior vertices of the
# error and of D^2_h psi - p, on the uniform triangulation of Fig. 2. The
# paper starts from -laplace psi = sqrt f: on the convex T1, T3 and T33 that
# is start="concave"; its sphere is concave, so on T32 it is start="convex".
# Table 2's error and Tables 7 and 8's second column miss the printed digits
# by 1% or less, and Table 6 is a mismatch: findings in
# benchmarks/dean_glowinski.md, not pinned.
_DG_RADIUS2 = (np.sqrt(2.0) + 0.1) ** 2


def _dg_sphere(x):
    return -np.sqrt(_DG_RADIUS2 - np.sum(x**2, axis=-1))


DG2006_SPHERE = Problem(
    "T32-R1.514",
    Box((0.0, 0.0), (1.0, 1.0)),
    lambda x: _DG_RADIUS2 / (_DG_RADIUS2 - np.sum(x**2, axis=-1)) ** 2,
    Dirichlet(_dg_sphere),
    exact=_dg_sphere,
)
DG2006 = {  # (table, problem, r or tau, start, rule): (steps, error, gap) as printed
    ("1", "T1", 1.0, "concave", 100): (100, "2.6e-05", "2.8e-05"),
    ("2", "T32", 1.0, "convex", "tol"): (78, None, "9.48e-07"),
    ("3", "T32-R1.514", 1.0, "convex", "tol"): (117, "2.20e-05", "9.68e-07"),
    ("4", "T3", 1.0, "concave", 160): (160, "5.56e-05", "9.91e-07"),
    ("5", "T1", 0.01, "concave", 286): (286, "5.704e-03", "1.217e-03"),
    ("7", "T3", 0.025, "concave", 306): (306, "4.862e-03", None),
    ("8", "T33", 0.02, "concave", 265): (265, "3.991e-03", None),
}


def _printed(value, printed):
    """Whether ``value`` rounds to the printed ``printed``, such as ``"2.6e-05"``."""
    digits = len(printed.split("e")[0]) - 2
    return f"{value:.{digits}e}" == printed


@pytest.mark.fem
@pytest.mark.parametrize("case", sorted(DG2006), ids=lambda case: f"table-{case[0]}")
def test_dean_glowinski_2006_tables_at_h_1_32(case):
    pytest.importorskip("skfem")
    table, name, parameter, start, rule = case
    problem = {"T1": T1, "T3": T3, "T32": T32, "T33": T33}.get(name, DG2006_SPHERE)
    if rule == "tol":
        tol, max_iter = 1e-6, 1000  # (93), Remark 6.1
    else:
        tol, max_iter = 0.0, rule
    common: dict[str, Any] = {
        "mixed": MixedP1(n=32),
        "tol": tol,
        "max_iter": max_iter,
        "start": start,
    }
    if table in ("1", "2", "3", "4"):
        solver = AugmentedLagrangian(r=parameter, **common)
    else:
        solver = LeastSquaresSplitting(tau=parameter, **common)
    result = solver.solve(problem)
    steps, error, gap = DG2006[case]
    assert result.info["iterations"] == steps
    assert problem.exact is not None and result.values is not None
    assert result.nodes is not None and result.interior is not None
    difference = (result.values - problem.exact(result.nodes))[result.interior]
    lumped = np.sqrt(np.sum((1 / 32) ** 2 * difference**2))  # A_k / 3 = h^2
    if error is not None:
        assert _printed(lumped, error), lumped
    if gap is not None:
        assert _printed(result.info["gap"], gap), result.info["gap"]


# Nochetto-Ntogkas-Zhang, Math. Comp. 88 (2019), Table 1 (bottom), the
# discontinuous Hessian T20: the L-infinity error at the vertices of the P1
# mesh with h = 1/N, with the coarse scale delta of the paper's Figure 2 and
# the angle step (sqrt(2) h)^(2/5) that gives its number of points
# (benchmarks/two_scale.md). The table is graded order of magnitude, and by
# JC's ruling in #140 exact at delta = 6.45 h_7 (h / h_7)^(4/5), the radius
# read off Figure 2, where these pins are measured; at the delta / h ~ 7 the
# text states it is a mismatch, its first observed order 1.34 against the
# paper's 1.07 (Finding 2, radius=7.00). Every printed N agrees to the printed
# digits only at 6.45 h_7, not across the spread 6.42 h_7 to 6.47 h_7 measured
# from the figure; N = 32 and 64 agree across that spread, so they are pinned.
# Needs the fem extra.
NNZ2019_T20 = {32: 4.0e-3, 64: 1.9e-3}


@pytest.mark.fem
@pytest.mark.parametrize("n,printed", sorted(NNZ2019_T20.items()))
def test_two_scale_degenerate_example_matches_nochetto_ntogkas_zhang(n, printed):
    pytest.importorskip("skfem")
    h, h7 = 1.0 / n, 2.0**-7
    delta = 6.45 * h7 * (h / h7) ** 0.8
    theta = (math.sqrt(2.0) * h) ** 0.4
    result = FETwoScale(n=n, delta=delta, theta=theta).solve(T20)
    assert result.info["converged"]
    assert result.info["points"] - 4 == {32: 20, 64: 28}[n]  # the paper's P
    assert float(f"{evaluate(result)['max']:.1e}") == printed


# Feng-Neilan, J. Sci. Comput. 47 (2011), Table 1, Test 1a: FEVanishingMoment's
# L2, H1 and H2 errors on T1 (full norms, integrated as run_feng_neilan.errors
# does) agree to the printed digits at every eps > 0 (benchmarks/feng_neilan.md).
# At the paper's h = 0.009 (n = 111, 111109 unknowns) one level of the
# continuation takes over two minutes on one thread, so only the first, eps =
# 0.75 from the Poisson start, is pinned, and behind the slow marker: CI skips
# it, `pytest --slow -k feng_neilan` runs it, and `just remote-pins` runs every
# slow pin on a100server. The eps = 0 row (a mismatch), Test 1b (order of
# magnitude) and Table 2 (a mismatch) are not pinned. The H1 value sits next to
# its rounding edge: ours is 0.528560, only 6e-5 above 0.5285, below which it
# would print 5.28e-01. A legitimate change to the error integration of
# run_feng_neilan.errors could flip it; judge such a failure against Finding 4
# of benchmarks/feng_neilan.md (the paper does not state its quadrature), not
# as a regression of the solver.
FN2011_TEST1A = {0.75: ("1.09e-01", "5.29e-01", "3.40e+00")}  # L2, H1, H2


@pytest.mark.fem
@pytest.mark.slow
@pytest.mark.parametrize("epsilon", sorted(FN2011_TEST1A))
def test_vanishing_moment_matches_feng_neilan_table_1_test_1a(epsilon):
    pytest.importorskip("skfem")
    runner = _load_runner("run_feng_neilan")
    solver = FEVanishingMoment(n=runner.TABLE1_N, epsilon=epsilon)
    grid = solver.setup(T1)
    ((level, trace),) = solver.levels(T1, grid)  # no schedule level above 0.75
    assert level == epsilon and trace.converged
    measured = runner.errors(grid.basis, grid.dofs(trace.state), runner.T1_EXACT)
    for norm, printed in zip(("l2", "h1", "h2"), FN2011_TEST1A[epsilon], strict=True):
        assert _printed(measured[norm], printed), (norm, measured[norm])


# Feng-Neilan (2011), Table 3: the max error on T1 with h = sqrt(eps), order of
# magnitude from its second row on (benchmarks/feng_neilan.md; the first row
# is a mismatch, Finding 6). evaluate's max is over the vertices, the column
# "at the vertices" there; at n = round(eps^(-1/2)) = 9 it and the max over the
# quadrature points both round to the printed value, and the run takes seconds.
FN2011_TABLE3 = {0.0125: (9, 2.49e-2)}  # eps: (n, printed max error)


@pytest.mark.fem
@pytest.mark.parametrize("epsilon", sorted(FN2011_TABLE3))
def test_vanishing_moment_matches_feng_neilan_table_3(epsilon):
    pytest.importorskip("skfem")
    n, printed = FN2011_TABLE3[epsilon]
    result = FEVanishingMoment(n=n, epsilon=epsilon).solve(T1)
    assert result.info["converged"] and result.info["stop"] == "converged"
    assert float(f"{evaluate(result)['max']:.2e}") == printed


# Oliker-Prussner, Numer. Math. 54 (1988), Table 2, column m: the runs of the
# first algorithm until successive values differ by less than 5e-6, from the
# envelope of the boundary data, on the 25 nodes of Fig. 2 (Examples 3 and 4),
# with the masses of the exact nodal values and the neighbours of Section 2.4
# (benchmarks/oliker_prussner.md, Finding 2). They agree to the printed digits;
# Examples 1 and 2 (29 and 30 against 31) and Table 1 are order of magnitude and
# not pinned. On Example 4 the agreement is two offsets of one run that cancel,
# and on Example 3 it may be (Finding 8).
OLIKER_PRUSSNER_TABLE2_M = [(T34, 82), (T34b, 68)]


@pytest.mark.parametrize(("problem", "expected"), OLIKER_PRUSSNER_TABLE2_M)
def test_the_first_algorithm_matches_oliker_prussner_table_2_m(problem, expected):
    nodes, boundary = OlikerPrussner(n=8, layout="rings").nodes(problem)
    assert len(nodes) == 25 and problem.exact is not None
    masses = subgradient_measure(nodes, problem.exact(nodes), boundary)
    scheme = OlikerPrussner(n=8, layout="rings", masses=tuple(masses[~boundary]))
    grid = scheme.discretize(problem)
    z = grid.full(scheme.initial(grid))
    updates: list[float] = []
    while not updates or (updates[-1] >= 5e-6 and len(updates) < 200):
        new = local_solves(nodes, z, boundary, masses)
        updates.append(float(np.max(np.abs(new - z))))
        z = new
    assert len(updates) == expected


# Froese, arXiv 1601.06315v4 (2017), Table 1: the meshfree scheme through the
# preset FDMeshfree on the half disk, h = 1/n, at the cells that agree with the
# printed digits inside an order-of-magnitude table (benchmarks/froese_meshfree.md).
# The max error is over the cloud, the L1 error h^2 times the sum over the grid
# points (Finding 3). The non-continuous example has T60's equation and solution
# with the data g = u + x / 4.
def _froese_noncontinuous_data(x):
    return -np.sqrt(np.maximum(1.0 - np.sum(x**2, axis=-1), 0.0)) + x[..., 0] / 4.0


FROESE_NONCONTINUOUS = Problem(
    "non-continuous",
    HalfDisk(),
    T60.f,
    Dirichlet(_froese_noncontinuous_data),
    exact=T60.exact,
)
FROESE2017_TABLE1 = [  # (problem, n, norm, error as printed)
    (T59, 8, "max", 9.45e-2),
    (T60, 16, "max", 1.61e-1),
    (FROESE_NONCONTINUOUS, 8, "max", 3.55e-1),
    (FROESE_NONCONTINUOUS, 16, "max", 3.33e-1),
    (FROESE_NONCONTINUOUS, 8, "l1", 2.12e-1),
    (FROESE_NONCONTINUOUS, 16, "l1", 1.83e-1),
]


@pytest.mark.parametrize(("problem", "n", "norm", "printed"), FROESE2017_TABLE1)
def test_the_meshfree_scheme_matches_froese_table_1(problem, n, norm, printed):
    result = FDMeshfree(n=n).solve(problem)
    assert result.info["converged"] and result.info["frames"] == 2
    exact = problem.exact
    assert exact is not None
    errors = np.abs(np.asarray(result.values) - exact(np.asarray(result.nodes)))
    if norm == "max":
        error = float(np.max(errors))
    else:
        error = float(np.sum(errors[np.asarray(result.interior)])) / n**2
    assert float(f"{error:.2e}") == printed
