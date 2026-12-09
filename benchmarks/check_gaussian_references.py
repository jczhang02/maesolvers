"""Reference checks of the Gaussian transports T14, T15a and T15b (#110, #160).

The checks that ``benchmarks/sources.md`` (section 20), the catalogue and its
tests cite for the normalising constants and the separable exact solutions of
T14, T15a and T15b. Each first ran as a scratch script in the data directory
(``w4-catalogue-gaussians-reference``, ``w4b-gaussian-exact-reference`` and
``w4b-gaussian-exact-quadrature``, issue #110); here they compute the same
quantities and log one MLflow run per problem and check, named
``diagnostic-<check>``, in ``maesolvers-catalogue-<problem>``:

``constants`` (was ``w4-catalogue-gaussians-reference``)
    mpmath at 30 digits, independent of maesolvers. The normalising
    constants ``c1`` (the source of T14 and T15a, and T15a's target about
    ``(0.75, 0.25)``) and ``c2`` (the source of T15b) by ``mpmath.quad``
    over the unit square, against their closed forms through erf; then, at
    four points, the separable potential of T14 and T15b through the closed
    forms of ``F`` and ``phi`` (``det D^2 u = f`` and ``grad u = (F1, F2)``
    by ``mpmath.diff``) and T15a's map ``G^-1(F)`` through erfinv
    (``det D(grad u) = f / g(grad u)``), and the map at the ends of each
    axis. Metrics: the relative differences and residuals, and the largest
    distance of the ends from ``(0, 1)``; params: the constants to 25
    significant digits.
``exact`` (was ``w4b-gaussian-exact-reference``)
    mpmath at 30 digits, independent of maesolvers, every quantity from its
    definition: ``F`` by quadrature of the factor, ``G^-1`` by root finding
    on ``G``, the potential by quadrature of the map from 1/2, ``D^2 u`` by
    differentiation of the map. At six points: the map, ``u - u(1/2, 1/2)``
    and the diagonal of the Hessian (metrics ``grad1_p<i>``, ``grad2_p<i>``,
    ``u_p<i>``, ``hessian11_p<i>``, ``hessian22_p<i>``, and each line to 15
    significant digits in the artifact ``reference.txt``), the largest
    relative residual ``det D^2 u g(grad u) - f`` and the ends of each axis.
``quadrature`` (was ``w4b-gaussian-exact-quadrature``)
    The catalogue's exact solutions against the values of ``exact``: for
    T14 and T15b their closed forms (run ``diagnostic-closed-form``); for
    T15a the Gauss-Legendre rule of its potential at ``N`` = 8 to 64 points
    (metrics stepped by ``N``), against those values and, on 2001 points of
    ``[-1e-4, 1 + 1e-4]`` on each axis, against the rule of 96 points, and
    the ends of the interval where T15a's map is defined. The gradient by
    central differences of step ``1e-6``, the Hessian of step ``1e-4``.

``quadrature`` takes its reference from ``exact``, which it runs first if
it is not among the checks asked for. mpmath comes with torch's sympy, so
the script needs the ``neural`` extra, as the server's environment has it.
Nothing is written to the checkout. Run it on a100server from the
repository root, one thread::

    just remote env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python benchmarks/check_gaussian_references.py
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from typing import Any

import mpmath as mp
import numpy as np

CHECKS = ("constants", "exact", "quadrature")
PROBLEMS = ("T14", "T15a", "T15b")

mp.mp.dps = 30
Q = mp.mpf
HALF = Q(1) / 2
SQRT2 = mp.sqrt(2)
V1 = Q("0.25")
VYY = Q(1) / 64


# constants: closed forms against mpmath.quad, as w4-catalogue-gaussians-reference.py


def _factor(t: Any, a: Any, v: Any) -> Any:
    return mp.exp(-((t - a) ** 2) / (2 * v))


def _relative(value: Any, closed: Any) -> Any:
    return abs(value - closed) / abs(closed)


def _cdf(t: Any, modes: Sequence[tuple[Any, Any]]) -> Any:
    num = sum(
        mp.erf((t - a) / mp.sqrt(2 * v)) + mp.erf(a / mp.sqrt(2 * v)) for a, v in modes
    )
    den = sum(
        mp.erf((1 - a) / mp.sqrt(2 * v)) + mp.erf(a / mp.sqrt(2 * v)) for a, v in modes
    )
    return num / den


def _potential(t: Any, modes: Sequence[tuple[Any, Any]]) -> Any:
    """Phi with Phi' = cdf: through (t - a) erf((t - a)/s) + s exp(-((t - a)/s)^2) / sqrt(pi)."""
    num = 0
    for a, v in modes:
        s = mp.sqrt(2 * v)
        num += (t - a) * mp.erf((t - a) / s) + s * mp.exp(
            -(((t - a) / s) ** 2)
        ) / mp.sqrt(mp.pi)
        num += t * mp.erf(a / s)
    den = sum(
        mp.erf((1 - a) / mp.sqrt(2 * v)) + mp.erf(a / mp.sqrt(2 * v)) for a, v in modes
    )
    return num / den


def _inverse_cdf(q: Any, a: Any, v: Any) -> Any:
    s = mp.sqrt(2 * v)
    den = mp.erf((1 - a) / s) + mp.erf(a / s)
    return a + s * mp.erfinv(q * den - mp.erf(a / s))


CONSTANT_POINTS = [
    (Q("0.3"), Q("0.7")),
    (Q("0.05"), Q("0.9")),
    (Q("0.55"), Q("0.5")),
    (Q("0.9"), Q("0.15")),
]


def constants() -> dict[str, tuple[dict[str, float], dict[str, str], list[str]]]:
    """The check ``constants``: by problem, its metrics, params and printed lines."""
    c1 = 1 / mp.quad(
        lambda x, y: _factor(x, Q("0.25"), V1) * _factor(y, Q("0.75"), V1),
        [0, 1],
        [0, 1],
    )
    cg = 1 / mp.quad(
        lambda x, y: _factor(x, Q("0.75"), V1) * _factor(y, Q("0.25"), V1),
        [0, 1],
        [0, 1],
    )
    c2 = 1 / mp.quad(
        lambda x, y: (
            _factor(x, Q("0.5"), V1)
            * (_factor(y, Q("0.2"), VYY) + _factor(y, Q("0.8"), VYY))
        ),
        [0, 1],
        [0, Q("0.2"), Q("0.5"), Q("0.8"), 1],
    )
    c1_closed = 8 / (mp.pi * (mp.erf(3 / (2 * SQRT2)) + mp.erf(1 / (2 * SQRT2))) ** 2)
    c2_closed = 8 / (
        mp.pi
        * mp.erf(1 / SQRT2)
        * (mp.erf(Q("3.2") * SQRT2) + mp.erf(Q("0.8") * SQRT2))
    )

    def constant(label: str, value: Any, closed: Any) -> tuple[dict, dict, list[str]]:
        relative = _relative(value, closed)
        lines = [
            f"{label}: quad {mp.nstr(value, 25)}",
            f"{label}: closed form {mp.nstr(closed, 25)}  relative difference "
            f"{mp.nstr(relative, 3)}",
            f"{label}: 12 significant digits {mp.nstr(value, 12)}",
        ]
        key = label.split()[0]
        return (
            {f"{key}_relative_difference": float(relative)},
            {f"{key}_quad": mp.nstr(value, 25), f"{key}_closed": mp.nstr(closed, 25)},
            lines,
        )

    def t14_f(x1: Any, x2: Any) -> Any:
        return c1_closed * _factor(x1, Q("0.25"), V1) * _factor(x2, Q("0.75"), V1)

    def t15b_f(x1: Any, x2: Any) -> Any:
        return (
            c2_closed
            * _factor(x1, Q("0.5"), V1)
            * (_factor(x2, Q("0.2"), VYY) + _factor(x2, Q("0.8"), VYY))
        )

    def t15a_g(y1: Any, y2: Any) -> Any:
        return c1_closed * _factor(y1, Q("0.75"), V1) * _factor(y2, Q("0.25"), V1)

    out: dict[str, tuple[dict[str, float], dict[str, str], list[str]]] = {}
    for name, label, value in (("T14", "c1", c1), ("T15b", "c2", c2)):
        out[name] = constant(label, value, c1_closed if label == "c1" else c2_closed)
    source = constant("c1", c1, c1_closed)
    target = constant("cg of T15a's target (about (0.75, 0.25))", cg, c1_closed)
    out["T15a"] = (
        {**source[0], **target[0]},
        {**source[1], **target[1]},
        source[2] + target[2],
    )

    separable = {
        "T14": ([(Q("0.25"), V1)], [(Q("0.75"), V1)], t14_f),
        "T15b": ([(Q("0.5"), V1)], [(Q("0.2"), VYY), (Q("0.8"), VYY)], t15b_f),
    }
    for name, (m1, m2, f) in separable.items():

        def u(x1: Any, x2: Any, m1: Any = m1, m2: Any = m2) -> Any:
            return _potential(x1, m1) + _potential(x2, m2)

        worst = Q(0)
        for x1, x2 in CONSTANT_POINTS:
            h11 = mp.diff(u, (x1, x2), (2, 0))
            h22 = mp.diff(u, (x1, x2), (0, 2))
            h12 = mp.diff(u, (x1, x2), (1, 1))
            det = h11 * h22 - h12**2
            worst = max(worst, abs(det - f(x1, x2)) / f(x1, x2))
            grad = (mp.diff(u, (x1, x2), (1, 0)), mp.diff(u, (x1, x2), (0, 1)))
            worst = max(worst, abs(grad[0] - _cdf(x1, m1)), abs(grad[1] - _cdf(x2, m2)))
        ends = [_cdf(Q(0), m1), _cdf(Q(1), m1) - 1, _cdf(Q(0), m2), _cdf(Q(1), m2) - 1]
        metrics, _, lines = out[name]
        metrics.update(
            separable_residual=float(worst), ends=float(max(abs(e) for e in ends))
        )
        lines += [
            f"{name}: separable u, largest relative |det D^2 u - f| and "
            f"|grad u - (F1, F2)| at {len(CONSTANT_POINTS)} points {mp.nstr(worst, 3)}",
            f"{name}: grad u at the ends of each axis minus (0, 1) "
            f"{[mp.nstr(e, 3) for e in ends]}",
        ]

    def t15a_map(x1: Any, x2: Any) -> tuple[Any, Any]:
        return (
            _inverse_cdf(_cdf(x1, [(Q("0.25"), V1)]), Q("0.75"), V1),
            _inverse_cdf(_cdf(x2, [(Q("0.75"), V1)]), Q("0.25"), V1),
        )

    worst = Q(0)
    for x1, x2 in CONSTANT_POINTS:
        d1 = mp.diff(lambda t, x2=x2: t15a_map(t, x2)[0], x1)
        d2 = mp.diff(lambda t, x1=x1: t15a_map(x1, t)[1], x2)
        y1, y2 = t15a_map(x1, x2)
        worst = max(worst, abs(d1 * d2 - t14_f(x1, x2) / t15a_g(y1, y2)) / (d1 * d2))
    low, high = t15a_map(Q(0), Q(0)), t15a_map(Q(1), Q(1))
    ends = [low[0], high[0] - 1, low[1], high[1] - 1]
    metrics, _, lines = out["T15a"]
    metrics.update(map_residual=float(worst), ends=float(max(abs(e) for e in ends)))
    lines += [
        "T15a: separable map, largest relative |det D(grad u) - f / g(grad u)| at "
        f"{len(CONSTANT_POINTS)} points {mp.nstr(worst, 3)}",
        f"T15a: grad u at the ends of each axis minus (0, 1) "
        f"{[mp.nstr(e, 3) for e in ends]}",
    ]
    return out


# exact: every quantity from its definition, as w4b-gaussian-exact-reference.py


def _modes_factor(modes: Sequence[tuple[Any, Any]]) -> Callable[[Any], Any]:
    """The unnormalised factor sum_a exp(-(t - a)^2 / (2 v)) of the modes (a, v)."""
    return lambda t: sum(mp.exp(-((t - a) ** 2) / (2 * v)) for a, v in modes)


class Axis:
    """One axis: the source factor and the target factor (None: uniform)."""

    def __init__(
        self,
        source: Sequence[tuple[Any, Any]],
        target: Sequence[tuple[Any, Any]] | None,
    ) -> None:
        self.p = _modes_factor(source)
        self.mass_p = mp.quad(self.p, [0, Q("0.2"), HALF, Q("0.8"), 1])
        self.q = None if target is None else _modes_factor(target)
        self.mass_q = None if self.q is None else mp.quad(self.q, [0, HALF, 1])

    def F(self, t: Any) -> Any:
        return mp.quad(self.p, [0, t]) / self.mass_p

    def G(self, y: Any) -> Any:
        if self.q is None:
            return y
        return mp.quad(self.q, [0, y]) / self.mass_q

    def T(self, t: Any) -> Any:
        level = self.F(t)
        if self.q is None:
            return level
        return mp.findroot(lambda y: self.G(y) - level, t)

    def phi(self, t: Any) -> Any:
        return mp.quad(self.T, [HALF, t])

    def density(self, t: Any) -> Any:
        return self.p(t) / self.mass_p

    def target(self, y: Any) -> Any:
        if self.q is None:
            return 1
        return self.q(y) / self.mass_q


AXES = {
    "T14": (
        lambda: Axis([(Q("0.25"), V1)], None),
        lambda: Axis([(Q("0.75"), V1)], None),
    ),
    "T15a": (
        lambda: Axis([(Q("0.25"), V1)], [(Q("0.75"), V1)]),
        lambda: Axis([(Q("0.75"), V1)], [(Q("0.25"), V1)]),
    ),
    "T15b": (
        lambda: Axis([(HALF, V1)], None),
        lambda: Axis([(Q("0.2"), VYY), (Q("0.8"), VYY)], None),
    ),
}
EXACT_POINTS = [
    (Q("0.3"), Q("0.7")),
    (Q("0.05"), Q("0.9")),
    (Q("0.55"), Q("0.5")),
    (Q("0.9"), Q("0.15")),
    (Q(0), Q(1)),
    (Q(1), Q(0)),
]

Reference = list[tuple[tuple[float, float], float, tuple[float, float]]]
"""At each point of EXACT_POINTS: ``grad u``, ``u - u(1/2, 1/2)``, ``diag D^2 u``."""


def _show(x: Any) -> str:
    return mp.nstr(x, 15)


def exact() -> dict[str, tuple[dict[str, float], list[str], Reference]]:
    """The check ``exact``: by problem, its metrics, printed lines and reference."""
    out: dict[str, tuple[dict[str, float], list[str], Reference]] = {}
    for name, (first, second) in AXES.items():
        a1, a2 = first(), second()
        base = a1.phi(HALF) + a2.phi(HALF)
        worst = Q(0)
        metrics: dict[str, float] = {}
        lines: list[str] = []
        reference: Reference = []
        for i, (x1, x2) in enumerate(EXACT_POINTS):
            y1, y2 = a1.T(x1), a2.T(x2)
            h11, h22 = mp.diff(a1.T, x1), mp.diff(a2.T, x2)
            u = a1.phi(x1) + a2.phi(x2) - base
            f = a1.density(x1) * a2.density(x2)
            g = a1.target(y1) * a2.target(y2)
            worst = max(worst, abs(h11 * h22 * g - f) / f)
            values = {
                "grad1": y1,
                "grad2": y2,
                "u": u,
                "hessian11": h11,
                "hessian22": h22,
            }
            metrics.update({f"{k}_p{i}": float(v) for k, v in values.items()})
            reference.append(
                ((float(y1), float(y2)), float(u), (float(h11), float(h22)))
            )
            lines.append(
                f"{name} x=({_show(x1)}, {_show(x2)}): grad u = ({_show(y1)}, "
                f"{_show(y2)}), u - u(1/2, 1/2) = {_show(u)}, D^2 u = "
                f"diag({_show(h11)}, {_show(h22)})"
            )
        ends = [a1.T(Q(0)), a1.T(Q(1)) - 1, a2.T(Q(0)), a2.T(Q(1)) - 1]
        metrics.update(residual=float(worst), ends=float(max(abs(e) for e in ends)))
        lines += [
            f"{name}: largest relative |det D^2 u g(grad u) - f| {mp.nstr(worst, 3)}",
            f"{name}: grad u at the ends of each axis minus (0, 1) "
            f"{[mp.nstr(e, 3) for e in ends]}",
        ]
        out[name] = (metrics, lines, reference)
    return out


# quadrature: the catalogue against exact, as w4b-gaussian-exact-quadrature.py

QUADRATURE_POINTS = (8, 12, 16, 20, 24, 28, 32, 48, 64)
FINEST = 96


def _gradient(u: Callable, p: np.ndarray, h: float = 1e-6) -> np.ndarray:
    e = h * np.eye(2)
    return np.stack([(u(p + ei) - u(p - ei)) / (2 * h) for ei in e], axis=-1)


def _hessian_diagonal(u: Callable, p: np.ndarray, h: float = 1e-4) -> np.ndarray:
    e = h * np.eye(2)
    return np.stack([(u(p + ei) - 2 * u(p) + u(p - ei)) / h**2 for ei in e], axis=-1)


def _errors(u: Callable, reference: Reference) -> dict[str, float]:
    """Largest errors of ``u - u(1/2, 1/2)``, its gradient and Hessian diagonal."""
    points = np.array([[float(x1), float(x2)] for x1, x2 in EXACT_POINTS])
    grad = np.array([r[0] for r in reference])
    diff = np.array([r[1] for r in reference])
    hessian = np.array([r[2] for r in reference])
    du = u(points) - u(np.array([0.5, 0.5]))
    return {
        "max_u": float(np.max(np.abs(du - diff))),
        "max_gradient": float(np.max(np.abs(_gradient(u, points) - grad))),
        "max_relative_hessian": float(
            np.max(np.abs(_hessian_diagonal(u, points) - hessian) / hessian)
        ),
    }


def quadrature(
    references: dict[str, Reference],
) -> dict[str, tuple[dict[str, float], dict[int, dict[str, float]], list[str]]]:
    """The check ``quadrature``: by problem, metrics, metrics by ``N`` and lines."""
    from scipy.special import erfinv

    import maesolvers.catalogue as catalogue

    def exact_of(name: str) -> Callable[[np.ndarray], np.ndarray]:
        u = catalogue.CATALOGUE[name].exact
        assert u is not None
        return u

    out: dict[str, tuple[dict[str, float], dict[int, dict[str, float]], list[str]]] = {}
    for name in ("T14", "T15b"):
        e = _errors(exact_of(name), references[name])
        line = (
            f"{name} closed form: max |du - ref| {e['max_u']:.2e}, max |grad - ref| "
            f"{e['max_gradient']:.2e}, max rel |hess - ref| "
            f"{e['max_relative_hessian']:.2e}"
        )
        out[name] = (e, {}, [line])

    t = np.linspace(-1e-4, 1 + 1e-4, 2001)
    (s1, g1), (s2, g2) = catalogue._T15A_AXES
    kept = catalogue._LEGENDRE
    try:
        catalogue._LEGENDRE = np.polynomial.legendre.leggauss(FINEST)
        fine = (
            catalogue._t15a_potential(t, s1, g1),
            catalogue._t15a_potential(t, s2, g2),
        )
        by_points: dict[int, dict[str, float]] = {}
        lines = []
        for n in QUADRATURE_POINTS:
            catalogue._LEGENDRE = np.polynomial.legendre.leggauss(n)
            e = _errors(exact_of("T15a"), references["T15a"])
            e["max_from_96"] = float(
                max(
                    np.max(np.abs(catalogue._t15a_potential(t, s1, g1) - fine[0])),
                    np.max(np.abs(catalogue._t15a_potential(t, s2, g2) - fine[1])),
                )
            )
            by_points[n] = e
            lines.append(
                f"T15a N={n:2d}: max |du - ref| {e['max_u']:.2e}, max |grad - ref| "
                f"{e['max_gradient']:.2e}, max rel |hess - ref| "
                f"{e['max_relative_hessian']:.2e}, max |phi_N - phi_96| on "
                f"[-1e-4, 1 + 1e-4] {e['max_from_96']:.2e}"
            )
    finally:
        catalogue._LEGENDRE = kept
    s = math.sqrt(0.5)
    lower = 0.25 + s * float(erfinv(math.erf(0.75 / s) - math.erf(0.25 / s) - 1.0))
    lines.append(
        f"T15a: the map of axis 1 is defined for x1 > {lower:.6f}, of axis 2 for "
        f"x2 < {1 - lower:.6f}"
    )
    beyond = exact_of("T15a")(np.array([[-0.11, 0.5], [0.5, 1.11], [-0.09, 1.09]]))
    lines.append(f"T15a at x1 = -0.11, x2 = 1.11, and inside: {beyond}")
    metrics = {
        "points": float(catalogue._T15A_QUADRATURE_POINTS),
        "map_lower_end": lower,
        "nan_beyond": float(np.sum(np.isnan(beyond[:2]))),
    }
    out["T15a"] = (metrics, by_points, lines)
    return out


def _log(
    problem: str,
    check: str,
    metrics: dict[str, float],
    params: dict[str, str] | None = None,
    steps: dict[int, dict[str, float]] | None = None,
    text: str | None = None,
) -> None:
    """One MLflow run ``diagnostic-<check>`` in ``maesolvers-catalogue-<problem>``."""
    import mlflow

    from maesolvers import tracking

    with tracking.run(
        f"maesolvers-catalogue-{problem}",
        {"check": check, "mpmath_dps": mp.mp.dps, **(params or {})},
        run_name=f"diagnostic-{check}",
        tags={"diagnostic": check, "issue": "110"},
    ):
        mlflow.log_metrics(metrics)
        for step, values in (steps or {}).items():
            mlflow.log_metrics(values, step=step)
        if text is not None:
            mlflow.log_text(text, "reference.txt")


def _check(name: str) -> str:
    """``name`` if it is one of :data:`CHECKS`.

    Checked here rather than by ``choices``: before Python 3.12, argparse
    checks the empty list of ``nargs="*"`` against ``choices`` and refuses a
    command line without checks.
    """
    if name not in CHECKS:
        raise argparse.ArgumentTypeError(
            f"invalid choice: {name!r} (choose from {', '.join(CHECKS)})"
        )
    return name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "checks",
        nargs="*",
        type=_check,
        metavar="check",
        help=f"the checks to run, of {', '.join(CHECKS)}; by default all",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="do not log runs")
    args = parser.parse_args(argv)
    checks = args.checks or list(CHECKS)
    log = not args.no_mlflow
    references: dict[str, Reference] = {}
    if "constants" in checks:
        for name, (metrics, params, lines) in constants().items():
            print("\n".join(lines), flush=True)
            if log:
                _log(name, "constants", metrics, params, text="\n".join(lines) + "\n")
    if "exact" in checks or "quadrature" in checks:
        for name, (metrics, lines, reference) in exact().items():
            references[name] = reference
            if "exact" in checks:
                print("\n".join(lines), flush=True)
                if log:
                    _log(name, "exact", metrics, text="\n".join(lines) + "\n")
    if "quadrature" in checks:
        for name, (metrics, steps, lines) in quadrature(references).items():
            print("\n".join(lines), flush=True)
            check = "quadrature" if name == "T15a" else "closed-form"
            if log:
                _log(name, check, metrics, steps=steps, text="\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
