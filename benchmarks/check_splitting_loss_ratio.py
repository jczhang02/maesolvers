"""The interior term of the Deep Ritz splitting's loss against its boundary term, T1 and T1b.

``deep_ritz_splitting.md``, Finding 3 ("Why C, and the start problem"): for
a network whose Hessian and boundary values are off by the same fraction of
the exact ones, the loss's interior term is that fraction squared times
``||D^2 u||^2`` and its boundary term ``C`` times it times the mean of
``g^2`` on the boundary, so their ratio is ``C^-1`` times
``||D^2 u||^2 / mean g^2``, which does not change when ``u`` is divided by a
constant. This computes both norms of the exact solution
``u = exp(alpha |x|^2 / 2)`` on the unit square, ``alpha = 1`` (T1) and
``4`` (T1b), by Gauss-Legendre with 200 points per side, the Hessian
``alpha u (I + alpha x x^T)`` in closed form, and checks the closed forms
against the catalogue's ``exact``, ``f`` and boundary data.

It first ran as a scratch script in the data directory
(``w4b-splitting-runs-ratio``, issue #110), which computed the same
quantities without the checks. Each problem is one MLflow run named
``diagnostic-loss-ratio`` in ``maesolvers-deep-ritz-splitting-<problem>``;
the T1b run also holds its ratio over T1's and the boundary weight at which
T1b's ratio equals T1's at ``C = 100``. Nothing is written to the checkout.
Run it on a100server from the repository root::

    just remote env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python benchmarks/check_splitting_loss_ratio.py
"""

from __future__ import annotations

import argparse

import numpy as np
from numpy.polynomial.legendre import leggauss

from maesolvers import RHS, T1, Dirichlet, Problem, T1b, tracking

ALPHAS: dict[str, tuple[Problem, float]] = {"T1": (T1, 1.0), "T1b": (T1b, 4.0)}
POINTS = 200
PRESET_WEIGHT = 100.0
"""The boundary weight ``C`` of the preset ``DeepRitzSplitting``."""


def norms(problem: Problem, alpha: float) -> dict[str, float]:
    """``||D^2 u||^2``, ``||u||^2``, the mean of ``g^2`` on the boundary and their ratio.

    Also the largest relative differences of the closed forms from the
    catalogue's ``exact`` and ``f`` at the quadrature points and from its
    boundary data on the four sides.
    """
    t, w = leggauss(POINTS)
    t, w = 0.5 * (t + 1), 0.5 * w
    x, y = np.meshgrid(t, t, indexing="ij")
    weights = np.outer(w, w)
    u = np.exp(0.5 * alpha * (x**2 + y**2))
    hxx = alpha * u * (1 + alpha * x**2)
    hyy = alpha * u * (1 + alpha * y**2)
    hxy = alpha * u * alpha * x * y
    hessian2 = float(np.sum(weights * (hxx**2 + hyy**2 + 2 * hxy**2)))
    # The four sides: g(t, 0) = g(0, t) = exp(alpha t^2 / 2), and on the two
    # sides at 1 that times exp(alpha / 2).
    side = np.exp(0.5 * alpha * t**2)
    g2 = float(
        0.5 * (np.sum(w * side**2) + np.sum(w * (side * np.exp(0.5 * alpha)) ** 2))
    )
    u2 = float(np.sum(weights * u**2))

    points = np.stack([x, y], axis=-1)
    assert problem.exact is not None and isinstance(problem.boundary, Dirichlet)
    assert not isinstance(problem.f, RHS)
    exact = problem.exact(points)
    f = np.asarray(problem.f(points))
    zero, one = np.zeros_like(t), np.ones_like(t)
    sides = [
        (np.stack([t, zero], axis=-1), side),
        (np.stack([zero, t], axis=-1), side),
        (np.stack([t, one], axis=-1), side * np.exp(0.5 * alpha)),
        (np.stack([one, t], axis=-1), side * np.exp(0.5 * alpha)),
    ]
    boundary = max(
        float(np.max(np.abs(problem.boundary.g(p) - g) / g)) for p, g in sides
    )
    return {
        "hessian2": hessian2,
        "hessian_norm": float(np.sqrt(hessian2)),
        "u2": u2,
        "g2": g2,
        "ratio": hessian2 / g2,
        "exact_difference": float(np.max(np.abs(exact - u) / u)),
        "f_difference": float(np.max(np.abs(hxx * hyy - hxy**2 - f) / f)),
        "boundary_difference": boundary,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args(argv)
    rows = {name: norms(problem, alpha) for name, (problem, alpha) in ALPHAS.items()}
    rows["T1b"]["ratio_over_t1"] = rows["T1b"]["ratio"] / rows["T1"]["ratio"]
    rows["T1b"]["weight_matching_t1"] = PRESET_WEIGHT * rows["T1b"]["ratio_over_t1"]
    for name, row in rows.items():
        print(
            f"{name}: ||D^2 u||^2 = {row['hessian2']:.4g} (norm "
            f"{row['hessian_norm']:.4g}), ||u||^2 = {row['u2']:.4g}, mean of g^2 on "
            f"the boundary = {row['g2']:.4g}, ratio ||D^2 u||^2 / mean g^2 = "
            f"{row['ratio']:.4g}",
            flush=True,
        )
        print(
            f"{name}: closed forms against the catalogue, largest relative "
            f"difference: u {row['exact_difference']:.2e}, f "
            f"{row['f_difference']:.2e}, g {row['boundary_difference']:.2e}",
            flush=True,
        )
    t1b = rows["T1b"]
    print(
        f"T1b over T1: {t1b['ratio_over_t1']:.4g}; T1b's ratio over C equals T1's at "
        f"C = {PRESET_WEIGHT:g} for C = {t1b['weight_matching_t1']:.4g}",
        flush=True,
    )
    if args.no_mlflow:
        return
    import mlflow

    for name, row in rows.items():
        with tracking.run(
            f"maesolvers-deep-ritz-splitting-{name}",
            {"alpha": ALPHAS[name][1], "points": POINTS},
            run_name="diagnostic-loss-ratio",
            tags={"diagnostic": "loss-ratio", "issue": "110"},
        ):
            mlflow.log_metrics(row)


if __name__ == "__main__":
    main()
