"""The catalogue: every problem maesolvers defines, keyed by its T id (ADR 0007).

The ids are those of the research programme's literature survey and of the
shared test-set specification (``docs/test-set.md`` in
jczhang02/monge-ampere-equations), which fixes the definitions and point
values of the shared test set :data:`SHARED_TEST_SET`. The other problems are
in the catalogue only, defined as the survey and the source paper print them.
An id once used is never reused; the P1 to P5 of 0.0.x are retired (P4 is T1,
P5 is T2, P1 is T8 with ``g = 0``, P3 is T12, P2 left the catalogue).

Every Dirichlet problem with an exact solution takes its boundary data from
that solution. A right-hand side that blows up at a point of the closed
domain (T2, T3, T3c, T22, T28) returns ``inf`` there. Every field checks that its points
have shape ``(..., d)`` and raises ``ValueError`` otherwise.

T60 is the one problem whose ``f`` is an :class:`~maesolvers.core.problem.RHS`,
a function of ``grad u`` (ADR 0009); only a solver that declares the form
``rhs_gradient`` solves it. T15a is the one transport problem with a target
density, so only a solver that declares the form ``target_density`` solves it.

T14, T15a and T15b, the Gaussian transports of the neural papers of
Caboussat and Peruso, have exact solutions their papers do not print: every
density is a product of one-dimensional factors, so the optimal map is
separable, each component the monotone rearrangement of a factor of the source
onto the target's (#160; ``benchmarks/sources.md``, section 20). The
solutions of T14 and T15b are in closed form through erf; T15a's map is in
closed form through erfinv, its potential a Gauss-Legendre quadrature of the
map, defined where the map is, for ``x1 > -0.100374`` and ``x2 < 1.100374``
(NaN beyond).

T21 of the specification (the cone ``|x - x0|``, whose ``f`` is a Dirac mass at
``x0``) is not in the catalogue: ``Problem.f`` is a function and cannot hold a
measure.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from scipy.special import erf, erfinv

from maesolvers.core._params import points
from maesolvers.core.boundary import Dirichlet, Transport
from maesolvers.core.domains import (
    Box,
    ConvexPolygon,
    CutQuarterDisk,
    Disk,
    DiskUnionSquare,
    Domain,
    Ellipse,
    Ellipsoid,
    Field,
    HalfDisk,
)
from maesolvers.core.problem import RHS, Problem

__all__ = [
    "CATALOGUE",
    "SHARED_TEST_SET",
    "T1",
    "T2",
    "T3",
    "T4",
    "T5",
    "T6",
    "T7",
    "T8",
    "T9",
    "T10",
    "T12",
    "T14",
    "T16",
    "T20",
    "T22",
    "T23",
    "T24",
    "T25",
    "T26",
    "T27",
    "T28",
    "T32",
    "T33",
    "T34",
    "T35",
    "T39",
    "T40",
    "T46",
    "T59",
    "T60",
    "T1b",
    "T2b",
    "T3b",
    "T3c",
    "T15a",
    "T15b",
    "T20c",
    "T26b",
    "T34b",
]

# Pure numerical kernels on float points of shape (..., d), values of shape (...).
# `_field` checks the shape before a kernel sees the points.


def _r2(x: np.ndarray, center: float | tuple[float, ...] = 0.0) -> np.ndarray:
    """Squared distance of each point from ``center``."""
    return np.sum((x - center) ** 2, axis=-1)


def _field(dim: int, kernel: Field) -> Field:
    """``kernel`` behind a check that its points have shape ``(..., dim)``."""

    @functools.wraps(kernel)
    def field(x: np.ndarray) -> np.ndarray:
        return kernel(points(x, dim))

    return field


def _const(value: float, dim: int) -> Field:
    return _field(dim, lambda x: np.full(x.shape[:-1], float(value)))


def _unit_box(dim: int) -> Box:
    return Box((0.0,) * dim, (1.0,) * dim)


def _dirichlet(name: str, domain: Domain, f: Field, u: Field, note: str) -> Problem:
    """Build the problem with exact solution ``u`` and its trace as Dirichlet data."""
    u = _field(domain.dim, u)
    return Problem(
        name, domain, _field(domain.dim, f), Dirichlet(u), exact=u, note=note
    )


def _exp_solution(name: str, dim: int, note: str) -> Problem:
    """``u = exp(|x|^2/2)`` on ``(0, 1)^d``: ``f = (1 + |x|^2) exp(d |x|^2/2)``."""

    def u(x: np.ndarray) -> np.ndarray:
        return np.exp(0.5 * _r2(x))

    def f(x: np.ndarray) -> np.ndarray:
        r2 = _r2(x)
        return (1.0 + r2) * np.exp(0.5 * dim * r2)

    return _dirichlet(name, _unit_box(dim), f, u, note)


def _sphere_solution(
    name: str, dim: int, note: str, radius2: float | None = None
) -> Problem:
    """``u = -sqrt(R^2 - |x|^2)`` on ``(0, 1)^d``: ``f = R^2 (R^2 - |x|^2)^(-(d+2)/2)``.

    The lower hemisphere of radius ``R``; by default ``R^2 = d``, through the
    corner ``(1, ..., 1)``, where its gradient blows up and ``f`` is
    infinite.
    """
    r2 = float(dim) if radius2 is None else radius2

    def u(x: np.ndarray) -> np.ndarray:
        return -np.sqrt(r2 - _r2(x))

    def f(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return r2 * (r2 - _r2(x)) ** (-0.5 * (dim + 2))

    return _dirichlet(name, _unit_box(dim), f, u, note)


def _exp_alpha_solution(name: str, alpha: float, note: str) -> Problem:
    """``u = exp(alpha |x|^2/2)`` on ``(0, 1)^2``.

    ``f = alpha^2 (1 + alpha |x|^2) exp(alpha |x|^2)``: the Hessian
    ``alpha u (I + alpha x x^T)`` has the eigenvalues ``alpha u`` and
    ``alpha u (1 + alpha |x|^2)``.
    """

    def u(x: np.ndarray) -> np.ndarray:
        return np.exp(0.5 * alpha * _r2(x))

    def f(x: np.ndarray) -> np.ndarray:
        r2 = _r2(x)
        return alpha**2 * (1.0 + alpha * r2) * np.exp(alpha * r2)

    return _dirichlet(name, _unit_box(2), f, u, note)


# T3: f blows up at the corner (0, 0) but is integrable.


def _t3_exact(x: np.ndarray) -> np.ndarray:
    return 2.0 * np.sqrt(2.0) / 3.0 * _r2(x) ** 0.75


def _t3_f(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return _r2(x) ** -0.5


# T3b, T3c: u = |x|^(2 alpha) in 2D.


def _power_solution(name: str, domain: Domain, alpha: float, note: str) -> Problem:
    """``u = |x|^(2 alpha)`` in 2D: ``f = 4 alpha^2 (2 alpha - 1) |x|^(4 alpha - 4)``.

    For the radial ``u(r) = r^(2 alpha)``, ``det D^2 u = u'' u' / r``, the
    product of ``2 alpha (2 alpha - 1) r^(2 alpha - 2)`` and
    ``2 alpha r^(2 alpha - 2)``; ``f`` is infinite at the origin for
    ``alpha < 1``.
    """

    def u(x: np.ndarray) -> np.ndarray:
        return _r2(x) ** alpha

    def f(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return 4.0 * alpha**2 * (2.0 * alpha - 1.0) * _r2(x) ** (2.0 * alpha - 2.0)

    return _dirichlet(name, domain, f, u, note)


# T4, T5: f constant outside a disk, 0 inside.


def _flat_disk(
    name: str,
    domain: Box,
    *,
    center: tuple[float, float],
    radius: float,
    density: float,
    height: float,
    note: str,
) -> Problem:
    """``f = density`` outside the disk ``|x - center| <= radius``, 0 inside.

    The C^1 radial Alexandrov solution: ``u = height`` on the disk and, with
    ``a = radius``, ``r = |x - center|``, ``s = sqrt(r^2 - a^2)``,
    ``u = height + sqrt(density)/2 (r s - a^2 ln((r + s)/a))`` beyond, so
    ``u' = sqrt(density) s``, which vanishes on the circle, and
    ``det D^2 u = u'' u' / r = density``. The gradient maps the disk to the
    point 0, so ``f`` carries no singular part.
    """
    a2 = radius**2

    def u(x: np.ndarray) -> np.ndarray:
        r2 = _r2(x, center)
        r, s = np.sqrt(r2), np.sqrt(np.maximum(r2 - a2, 0.0))
        # On the disk s = 0 and r + s <= radius, so both terms vanish.
        log = np.log(np.maximum(r + s, radius) / radius)
        return height + 0.5 * np.sqrt(density) * (r * s - a2 * log)

    def f(x: np.ndarray) -> np.ndarray:
        return np.where(_r2(x, center) > a2, density, 0.0)

    return _dirichlet(name, domain, f, u, note)


# T6: u = 7/10 exp(a) + x^2 - 1/2 with a = (x - 1/2)^2/2 + y^2.


def _t6_exponential(x: np.ndarray) -> np.ndarray:
    return 0.7 * np.exp(0.5 * (x[..., 0] - 0.5) ** 2 + x[..., 1] ** 2)


def _t6_exact(x: np.ndarray) -> np.ndarray:
    return _t6_exponential(x) + x[..., 0] ** 2 - 0.5


def _t6_f(x: np.ndarray) -> np.ndarray:
    # With E = 7/10 exp(a), s = x - 1/2: u_xx = E (s^2 + 1) + 2,
    # u_yy = E (4 y^2 + 2), u_xy = 2 E s y, so
    # det = E^2 (2 s^2 + 4 y^2 + 2) + 4 E (2 y^2 + 1).
    e, s, y = _t6_exponential(x), x[..., 0] - 0.5, x[..., 1]
    return e**2 * (2.0 * s**2 + 4.0 * y**2 + 2.0) + 4.0 * e * (2.0 * y**2 + 1.0)


# T8: unit disk, f = 1, g = 0; the concave (1 - |x|^2)/2 also solves it.


def _t8_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * (_r2(x) - 1.0)


# T12: unit disk onto an ellipse of the same area pi.


def _t12_exact(x: np.ndarray) -> np.ndarray:
    return x[..., 0] ** 2 + 3.5 * x[..., 0] + 0.25 * x[..., 1] ** 2


# T14, T15a, T15b: Gaussian densities on the unit square (Caboussat-Peruso 2025,
# Sections 4.4 to 4.6; Caboussat-Leclercq-Peruso 2026, eqs. (7.1) and (7.2)),
# each a sum of products of one-dimensional factors, so its mass on the
# square is a sum of products of the masses _gaussian_mass gives through erf.


def _gaussian_mass(center: float, variance: float) -> float:
    """Integral of ``exp(-(t - center)^2 / (2 variance))`` over ``[0, 1]``."""
    scale = math.sqrt(2.0 * variance)
    erfs = math.erf((1.0 - center) / scale) + math.erf(center / scale)
    return 0.5 * math.sqrt(math.pi) * scale * erfs


def _gaussian(
    x: np.ndarray, center: tuple[float, float], variance: tuple[float, float]
) -> np.ndarray:
    """``exp(-sum_k (x_k - center_k)^2 / (2 variance_k))``, not normalised."""
    return np.exp(-0.5 * np.sum((x - center) ** 2 / np.asarray(variance), axis=-1))


# T14 and T15a: sigma^2 = 0.25 about (0.25, 0.75); T15a's target density the
# same about (0.75, 0.25), with the same constant by the symmetry t -> 1 - t.
_T14_CENTER = (0.25, 0.75)
_T15A_TARGET_CENTER = (0.75, 0.25)
_T14_VARIANCE = (0.25, 0.25)
_T14_C = 1.0 / (_gaussian_mass(0.25, 0.25) * _gaussian_mass(0.75, 0.25))

# T15b: sigma_xx^2 = 0.25, sigma_yy^2 = 0.015625 = 1/64, modes at x2 = 0.2, 0.8.
_T15B_VARIANCE = (0.25, 0.015625)
_T15B_C = 1.0 / (
    _gaussian_mass(0.5, 0.25)
    * (_gaussian_mass(0.2, 0.015625) + _gaussian_mass(0.8, 0.015625))
)


def _t14_f(x: np.ndarray) -> np.ndarray:
    return _T14_C * _gaussian(x, _T14_CENTER, _T14_VARIANCE)


def _t15a_g(y: np.ndarray) -> np.ndarray:
    # The Gaussian continued past the square, positive everywhere.
    return _T14_C * _gaussian(y, _T15A_TARGET_CENTER, _T14_VARIANCE)


def _t15a_grad_g(y: np.ndarray) -> np.ndarray:
    shift = (y - _T15A_TARGET_CENTER) / np.asarray(_T14_VARIANCE)
    return -_t15a_g(y)[..., None] * shift


def _t15b_f(x: np.ndarray) -> np.ndarray:
    lower = _gaussian(x, (0.5, 0.2), _T15B_VARIANCE)
    upper = _gaussian(x, (0.5, 0.8), _T15B_VARIANCE)
    return _T15B_C * (lower + upper)


# Their exact solutions (#160; benchmarks/sources.md, section 20). Every
# density, source and target, is a product of one-dimensional factors on
# [0, 1], each a sum of Gaussian modes of one variance (the two modes of
# T15b share their x1 factor), and so is the uniform density. Between product
# densities the optimal map is separable: grad u(x) = (T1(x1), T2(x2)) with
# T_i = G_i^-1 o F_i, F_i and G_i the distribution functions of the source's
# and the target's factor, the gradient of the convex u = phi1(x1) + phi2(x2)
# with phi_i' = T_i, so optimal by Brenier's theorem; D^2 u is the diagonal
# of T_i' = p_i / q_i(T_i), p_i and q_i the factors as unit densities. Onto
# the uniform density (T14, T15b) T_i = F_i, and phi_i is in closed form
# through erf (_Factor.potential); T15a's T_i is in closed form through erfinv
# (_Factor.quantile) and phi_i is its integral by Gauss-Legendre.


@dataclasses.dataclass(frozen=True)
class _Factor:
    """``sum_a exp(-(t - a)^2 / s^2)`` over ``centers``, ``s = sqrt(2 variance)``.

    A factor of a density as a unit density on ``[0, 1]``: its mass there is
    ``sqrt(pi) s D / 2`` with ``D = sum_a erf((1 - a) / s) + erf(a / s)``.
    """

    centers: tuple[float, ...]
    variance: float

    @property
    def scale(self) -> float:
        return math.sqrt(2.0 * self.variance)

    @property
    def erf_mass(self) -> float:
        """``D``, the mass on ``[0, 1]`` over ``sqrt(pi) s / 2``."""
        s = self.scale
        return sum(math.erf((1.0 - a) / s) + math.erf(a / s) for a in self.centers)

    def cdf(self, t: np.ndarray) -> np.ndarray:
        """Return ``F(t) = sum_a (erf((t - a) / s) + erf(a / s)) / D``, 0 at ``t = 0``."""
        s = self.scale
        total = np.zeros(np.shape(t))
        for a in self.centers:
            total += erf((t - a) / s) + math.erf(a / s)
        return total / self.erf_mass

    def potential(self, t: np.ndarray) -> np.ndarray:
        """Return an antiderivative of :meth:`cdf`, in closed form.

        ``sum_a ((t - a) erf((t - a) / s) + s exp(-(t - a)^2 / s^2) / sqrt(pi)
        + t erf(a / s)) / D``: the derivative of the first two terms is
        ``erf((t - a) / s)``, their other parts cancelling.
        """
        s = self.scale
        total = np.zeros(np.shape(t))
        for a in self.centers:
            z = (t - a) / s
            total += (t - a) * erf(z) + s * np.exp(-(z**2)) / math.sqrt(math.pi)
            total += t * math.erf(a / s)
        return total / self.erf_mass

    def quantile(self, q: np.ndarray) -> np.ndarray:
        """Return the inverse of :meth:`cdf` for a factor of one centre ``b``.

        ``G^-1(q) = b + s erfinv(q D - erf(b / s))``, defined where
        ``|q D - erf(b / s)| < 1``, a little past ``[0, 1]``.
        """
        (b,) = self.centers
        s = self.scale
        return b + s * erfinv(q * self.erf_mass - math.erf(b / s))


def _separable_potential(x: np.ndarray, factors: tuple[_Factor, _Factor]) -> np.ndarray:
    """``u = phi1(x1) + phi2(x2)`` onto the uniform density, ``phi_i' = F_i``."""
    return factors[0].potential(x[..., 0]) + factors[1].potential(x[..., 1])


_T14_FACTORS = (_Factor((0.25,), 0.25), _Factor((0.75,), 0.25))
_T15B_FACTORS = (_Factor((0.5,), 0.25), _Factor((0.2, 0.8), 0.015625))
# T15a: on each axis T14's factor onto the target's, its centre at 1 minus the
# source's.
_T15A_AXES = (
    (_T14_FACTORS[0], _Factor((0.75,), 0.25)),
    (_T14_FACTORS[1], _Factor((0.25,), 0.25)),
)
# The points of the Gauss-Legendre rule of T15a's potential, with a margin:
# from 20 points on it is within 3e-16 of the potential of 96 points and of
# mpmath at 30 digits (benchmarks/check_gaussian_references.py, the MLflow run
# diagnostic-quadrature in maesolvers-catalogue-T15a).
_T15A_QUADRATURE_POINTS = 32
_LEGENDRE = np.polynomial.legendre.leggauss(_T15A_QUADRATURE_POINTS)


def _t14_exact(x: np.ndarray) -> np.ndarray:
    return _separable_potential(x, _T14_FACTORS)


def _t15a_potential(t: np.ndarray, source: _Factor, target: _Factor) -> np.ndarray:
    """``int_{1/2}^t G^-1(F(r)) dr`` by Gauss-Legendre.

    The map ``G^-1(F(r))`` is defined, and analytic, for ``r`` above
    ``-0.100374`` on the first axis and below ``1.100374`` on the second,
    where the argument of erfinv reaches ``-1`` and ``1``, and so is the
    potential; beyond, where the map is NaN, the potential is NaN too, which
    the rule alone would not give, as its points stop short of ``t``.
    """
    t = np.asarray(t, dtype=float)
    nodes, weights = _LEGENDRE
    half = 0.5 * (t - 0.5)
    r = 0.5 + half[..., None] * (1.0 + nodes)
    potential = half * (target.quantile(source.cdf(r)) @ weights)
    return np.where(np.isnan(target.quantile(source.cdf(t))), np.nan, potential)


def _t15a_exact(x: np.ndarray) -> np.ndarray:
    (source1, target1), (source2, target2) = _T15A_AXES
    first = _t15a_potential(x[..., 0], source1, target1)
    return first + _t15a_potential(x[..., 1], source2, target2)


def _t15b_exact(x: np.ndarray) -> np.ndarray:
    return _separable_potential(x, _T15B_FACTORS)


# T16: Benamou-Froese-Oberman 2014, Section 6.1. With
# q(z) = (-z^2/(8 pi) + 1/(256 pi^3) + 1/(32 pi)) cos(8 pi z)
#        + z sin(8 pi z) / (32 pi^2),
# u = |x|^2/2 + 4 q(x1) q(x2) has the printed gradient
# (x1 + 4 q'(x1) q(x2), x2 + 4 q(x1) q'(x2)).

_K = 8.0 * np.pi


def _q(z: np.ndarray) -> np.ndarray:
    a = -(z**2) / (8.0 * np.pi) + 1.0 / (256.0 * np.pi**3) + 1.0 / (32.0 * np.pi)
    return a * np.cos(_K * z) + z * np.sin(_K * z) / (32.0 * np.pi**2)


def _dq(z: np.ndarray) -> np.ndarray:
    # The cosine terms cancel: q'(z) = (z^2 - 1/4) sin(8 pi z), zero at +-1/2,
    # so the gradient maps each side of the square into itself.
    return (z**2 - 0.25) * np.sin(_K * z)


def _ddq(z: np.ndarray) -> np.ndarray:
    return 2.0 * z * np.sin(_K * z) + _K * (z**2 - 0.25) * np.cos(_K * z)


def _t16_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * _r2(x) + 4.0 * _q(x[..., 0]) * _q(x[..., 1])


def _t16_f(x: np.ndarray) -> np.ndarray:
    q1, q2 = _q(x[..., 0]), _q(x[..., 1])
    d1, d2 = _dq(x[..., 0]), _dq(x[..., 1])
    dd1, dd2 = _ddq(x[..., 0]), _ddq(x[..., 1])
    return (
        1.0 + 4.0 * (dd1 * q2 + q1 * dd2) + 16.0 * (q1 * q2 * dd1 * dd2 - d1**2 * d2**2)
    )


# T20: f = (1 - 0.2/|x - x0|)^+, zero on the disk |x - x0| <= 0.2.

_T20_CENTER = (0.5, 0.5)


def _t20_exact(x: np.ndarray) -> np.ndarray:
    r = np.sqrt(_r2(x, _T20_CENTER))
    return 0.5 * np.maximum(r - 0.2, 0.0) ** 2


def _t20_f(x: np.ndarray) -> np.ndarray:
    r = np.sqrt(_r2(x, _T20_CENTER))
    return 1.0 - 0.2 / np.maximum(r, 0.2)


# T20c: f = (1 - 0.1/|x|)^+ on (-0.5, 0.5)^2, zero on the disk |x| <= 0.1.


def _t20c_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.maximum(np.sqrt(_r2(x)) - 0.1, 0.0) ** 2


def _t20c_f(x: np.ndarray) -> np.ndarray:
    return 1.0 - 0.1 / np.maximum(np.sqrt(_r2(x)), 0.1)


# T23: the anisotropic quadratic u = <x, M x>/2 with M = M(kappa, theta) of
# Benamou-Collino-Mirebeau 2016, eq. (1.12): eigenvalue 1/kappa along
# e_theta = (cos theta, sin theta) and kappa along its normal, so det M = 1.

_T23_KAPPA = 10.0
_T23_THETA = np.pi / 3.0


def _t23_matrix() -> np.ndarray:
    along = np.array([np.cos(_T23_THETA), np.sin(_T23_THETA)])
    normal = np.array([-along[1], along[0]])
    return np.outer(along, along) / _T23_KAPPA + _T23_KAPPA * np.outer(normal, normal)


_T23_M = _t23_matrix()


def _t23_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.einsum("...i,ij,...j->...", x, _T23_M, x)


def _t23_f(x: np.ndarray) -> np.ndarray:
    return np.ones(x.shape[:-1])  # det M = (1/kappa) kappa


# T24: the smoothed cone u = sqrt(delta^2 + |x - x0|^2), delta = 0.1: u is
# radial with u'' = delta^2 / s^3 and u'/r = 1/s, s = sqrt(delta^2 + r^2), so
# det D^2 u = delta^2 / s^4.

_T24_DELTA = 0.1


def _t24_exact(x: np.ndarray) -> np.ndarray:
    return np.sqrt(_T24_DELTA**2 + _r2(x, (0.5, 0.5)))


def _t24_f(x: np.ndarray) -> np.ndarray:
    return _T24_DELTA**2 / (_T24_DELTA**2 + _r2(x, (0.5, 0.5))) ** 2


# T25: u = x^4 + y^2, a quartic, so in the Argyris space; f = 24 x^2 vanishes on x = 0.


def _t25_exact(x: np.ndarray) -> np.ndarray:
    return x[..., 0] ** 4 + x[..., 1] ** 2


def _t25_f(x: np.ndarray) -> np.ndarray:
    return 24.0 * x[..., 0] ** 2


# T26, T26b: u = 20 exp(x^6/6 + y), so with phi = x^6/6 + y, D^2 u =
# u (grad phi grad phi^T + D^2 phi), grad phi = (x^5, 1), D^2 phi = diag(5 x^4, 0),
# and det D^2 u = u^2 5 x^4 = 2000 x^4 exp(x^6/3 + 2 y), which vanishes on x = 0.


def _t26_exact(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.exp(x[..., 0] ** 6 / 6.0 + x[..., 1])


def _t26_f(x: np.ndarray) -> np.ndarray:
    return 2000.0 * x[..., 0] ** 4 * np.exp(x[..., 0] ** 6 / 3.0 + 2.0 * x[..., 1])


# T27: u = exp(phi), phi = x^6/6 + (y^2 + z^2)/2 on the ellipsoid
# x^2 + 4 y^2 + 4 z^2 < 1. With D = D^2 phi = diag(5 x^4, 1, 1) and
# v = grad phi = (x^5, y, z), det D^2 u = exp(3 phi) det(D + v v^T)
# = exp(3 phi) (det D + v^T adj(D) v) = exp(3 phi) (x^10 + 5 x^4 (1 + y^2 + z^2)).


def _t27_phi(x: np.ndarray) -> np.ndarray:
    return x[..., 0] ** 6 / 6.0 + 0.5 * (x[..., 1] ** 2 + x[..., 2] ** 2)


def _t27_exact(x: np.ndarray) -> np.ndarray:
    return np.exp(_t27_phi(x))


def _t27_f(x: np.ndarray) -> np.ndarray:
    x1, rest = x[..., 0], x[..., 1] ** 2 + x[..., 2] ** 2
    return np.exp(3.0 * _t27_phi(x)) * (x1**10 + 5.0 * x1**4 * (1.0 + rest))


# T28: T3 in 3D, f = |x|^(-3/2) / 16 blows up at the corner 0 but is integrable.


def _t28_exact(x: np.ndarray) -> np.ndarray:
    return _r2(x) ** 0.75 / 3.0


def _t28_f(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return _r2(x) ** -0.75 / 16.0


# T34, T34b: Oliker-Prussner 1988, Appendix B, on the regular hexagon with its
# corners on the unit circle at the angles k pi / 3.

_HEXAGON = ConvexPolygon(
    tuple(
        (float(np.cos(k * np.pi / 3.0)), float(np.sin(k * np.pi / 3.0)))
        for k in range(6)
    )
)


def _t34_exact(x: np.ndarray) -> np.ndarray:
    return _r2(x)


def _t34b_exact(x: np.ndarray) -> np.ndarray:
    return np.tan(_r2(x))


def _t34b_f(x: np.ndarray) -> np.ndarray:
    # u = tan s, s = r^2: u_r / r = 2 sec^2 s and u_rr = 2 sec^2 s (1 + 4 s tan s).
    s = _r2(x)
    secant2 = 1.0 / np.cos(s) ** 2
    return 4.0 * secant2**2 * (1.0 + 4.0 * s * np.tan(s))


# T35: Awanou 2015, Test 3, u = exp(|x|^2 / 3) on (0, 1)^3. The Hessian
# u (2/3 I + 4/9 x x^T) has the eigenvalues 2/3 u (twice) and 2/3 u (1 + 2/3 |x|^2),
# so f = (8/81) (3 + 2 |x|^2) u^3.


def _t35_exact(x: np.ndarray) -> np.ndarray:
    return np.exp(_r2(x) / 3.0)


def _t35_f(x: np.ndarray) -> np.ndarray:
    r2 = _r2(x)
    return 8.0 / 81.0 * (3.0 + 2.0 * r2) * np.exp(r2)


# T39, T40: Feng-Jensen 2017, Section 8, on the union of the unit disk and
# the unit square.


def _t39_exact(x: np.ndarray) -> np.ndarray:
    return _r2(x) ** 2


def _t39_f(x: np.ndarray) -> np.ndarray:
    # u = r^4: u_rr = 12 r^2 and u_r / r = 4 r^2, so det D^2 u = 48 r^4.
    return 48.0 * _r2(x) ** 2


def _t40_exact(x: np.ndarray) -> np.ndarray:
    return np.abs(x[..., 0])


# T46: u = |x|^2/2 - sum_k sin x_k on (0, pi)^3, so D^2 u = diag(1 + sin x_k).


def _t46_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * _r2(x) - np.sum(np.sin(x), axis=-1)


def _t46_f(x: np.ndarray) -> np.ndarray:
    return np.prod(1.0 + np.sin(x), axis=-1)


# T59, T60: Froese 2017 (arXiv 1601.06315), Section 6.4, on the half disk
# x > 0, |x| < 1: surfaces of prescribed Gaussian curvature kappa,
# det D^2 u = kappa (1 + |grad u|^2)^((d + 2)/2), here with d = 2.


def _t59_exact(x: np.ndarray) -> np.ndarray:
    angle = np.pi / 10.0
    return np.abs(-x[..., 0] * np.sin(angle) + x[..., 1] * np.cos(angle))


def _t60_exact(x: np.ndarray) -> np.ndarray:
    # The lower unit hemisphere; 1 - |x|^2 is clipped at 0, so that a point
    # on the arc that rounds outside gives 0 rather than NaN.
    return -np.sqrt(np.maximum(1.0 - _r2(x), 0.0))


def _t60_f(x: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
    # Curvature kappa = 1 in 2D: (1 + |p|^2)^((2 + 2) / 2).
    return (1.0 + np.sum(p**2, axis=-1)) ** 2


def _t60_f_p(x: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
    return 4.0 * (1.0 + np.sum(p**2, axis=-1))[..., None] * p


# The problems, in id order.

T1 = _exp_solution(
    "T1",
    2,
    "Smooth solution exp(|x|^2/2) on (0, 1)^2, the standard example of the "
    "literature (Froese-Oberman 2011, Table 3).",
)

T1b = _exp_alpha_solution(
    "T1b",
    4.0,
    "T1 with sharper gradients: u = exp(2 |x|^2), the case alpha = 4 of "
    "exp(alpha |x|^2 / 2) on (0, 1)^2, f = 16 (1 + 4 |x|^2) exp(4 |x|^2) "
    "(Caboussat-Leclercq-Peruso 2026, Section 6.1, Table 2). Row S2 of the "
    "shared test-set specification, which gives it the survey id T1b; not in "
    "SHARED_TEST_SET.",
)

T2 = _sphere_solution(
    "T2",
    2,
    "u = -sqrt(2 - |x|^2): the gradient blows up at the corner (1, 1), where f "
    "is infinite and not integrable (Froese-Oberman 2011, Table 3).",
)

T2b = _sphere_solution(
    "T2b",
    2,
    "T2 regularised: u = -sqrt(R^2 - |x|^2) with R = sqrt 2 + 0.01, smooth on "
    "the closed square but with a steep gradient near the corner (1, 1), "
    "f = R^2 (R^2 - |x|^2)^(-2) (Caboussat-Leclercq-Peruso 2026, Section 6.2). "
    "From the survey; the shared test-set specification does not define it yet.",
    radius2=(np.sqrt(2.0) + 0.01) ** 2,
)

T3 = _dirichlet(
    "T3",
    _unit_box(2),
    _t3_f,
    _t3_exact,
    "u = (2 sqrt 2 / 3) |x|^(3/2): f = 1/|x| blows up at the corner (0, 0) "
    "but is integrable (Benamou-Froese-Oberman 2010, Table 3).",
)

T3b = _power_solution(
    "T3b",
    Disk((0.0, 0.0), 1.0),
    5.0 / 3.0,
    "u = |x|^(10/3) on the unit disk, f = (700/27) |x|^(8/3), which vanishes "
    "at the origin, where D^2 u does too (Hu-Jin-Li 2025, Example 4.2 with "
    "alpha = 5/3, Table 4.3). The paper prints f = 4 alpha^2 (2 alpha - 1) "
    "(x^2 + y^2)^(2 alpha - 1), and the survey copies it; that is not "
    "det D^2 u, whose exponent is 2 alpha - 2, so f here is derived from u "
    "(see benchmarks/kan.md). The paper prints the domain as "
    "{x^2 + y^2 = 1}, the circle. From the survey; the shared test-set "
    "specification does not define it yet.",
)

T3c = _power_solution(
    "T3c",
    ConvexPolygon(
        ((1.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    ),
    0.75,
    "u = |x|^(3/2), f = (9/8)/|x|, which blows up at the origin, an interior "
    "point, on the hexagon -1 < x, y < 1, -1 < x + y < 1 (Hu-Jin-Li 2025, "
    "Example 4.2 with alpha = 3/4, Table 4.4): T3's u up to the factor "
    "2 sqrt 2 / 3, on another domain. The paper and the survey print "
    "f = (9/8) (x^2 + y^2)^(1/2), with the exponent 2 alpha - 1; f here is "
    "det D^2 u, as for T3b. From the survey; the shared test-set "
    "specification does not define it yet.",
)

T4 = _flat_disk(
    "T4",
    _unit_box(2),
    center=(0.5, 0.5),
    radius=0.4,
    density=1.0,
    height=0.08,
    note="Discontinuous f: 1 outside the disk |x - (0.5, 0.5)| <= 0.4, 0 inside "
    "(Benamou-Froese-Oberman 2010, Section 5.2; the papers print the threshold "
    "as 0.16^2 or 0.15^2). The exact solution is the C^1 Alexandrov solution, "
    "0.08 on the disk, and g is its trace. The paper's "
    "max(|x - (0.5, 0.5)|^2 / 2, 0.08) does not solve the problem: its "
    "gradient jumps on the circle, which adds a singular measure of mass "
    "0.16 pi to f (see benchmarks/sources.md).",
)

T5 = _flat_disk(
    "T5",
    Box((0.0, 0.0), (1.5, 1.5)),
    center=(0.0, 0.0),
    radius=1.0,
    density=4.0,
    height=0.0,
    note="Discontinuous f: 0 for |x| <= 1, 4 beyond, with the C^1 Alexandrov "
    "solution u = 0 inside and r sqrt(r^2 - 1) - ln(r + sqrt(r^2 - 1)) "
    "outside (Nystrom-Vestberg 2023, Example 4.5, on (0, 1.5)^2; "
    "Hu et al. 2026 use (0, 1)^2).",
)

T6 = _dirichlet(
    "T6",
    CutQuarterDisk(),
    _t6_f,
    _t6_exact,
    "Asymmetric domain and solution: u = 0.7 exp((x - 1/2)^2/2 + y^2) "
    "+ x^2 - 1/2 on the quarter disk cut by y > x - 1/2 "
    "(Nystrom-Vestberg 2023, Example 4.6, Table 1).",
)

T7 = Problem(
    "T7",
    Box((-1.0, -1.0), (1.0, 1.0)),
    _const(1.0, 2),
    Dirichlet(_const(1.0, 2)),
    observables={"u_origin": lambda u: float(u(np.zeros(2)))},
    note=(
        "f = 1, g = 1 on [-1, 1]^2: no exact solution, no classical solution "
        "at the corners. Reported as u_origin, u(0, 0), which is also the "
        "minimum of the exact u (Benamou-Froese-Oberman 2010, Section 5.3, "
        "Table 7). That table prints the nodal minimum; compare at even n, "
        "where the origin is a grid node (n = N - 1 in its convention)."
    ),
)

T8 = Problem(
    "T8",
    Disk((0.0, 0.0), 1.0),
    _const(1.0, 2),
    Dirichlet(_const(0.0, 2)),
    exact=_field(2, _t8_exact),
    note=(
        "Branch selection on the unit disk: the concave (1 - |x|^2)/2 also "
        "satisfies det D^2 u = 1, u = 0 on the circle (Caboussat et al. 2026, "
        "Section 6.3)."
    ),
)

T9 = _exp_solution("T9", 3, "T1 in 3D: exp(|x|^2/2) on (0, 1)^3.")

T10 = _exp_solution("T10", 4, "T1 in 4D: exp(|x|^2/2) on (0, 1)^4.")

T12 = Problem(
    "T12",
    Disk((0.0, 0.0), 1.0),
    _const(1.0, 2),
    Transport(Ellipse((3.5, 0.0), (2.0, 0.5))),
    exact=_field(2, _t12_exact),
    note=(
        "Second boundary value problem with a linear optimal map: uniform "
        "densities on the unit disk and on the ellipse centred at (3.5, 0) "
        "with semi-axes (2, 0.5), both of area pi (Caboussat-Peruso 2025)."
    ),
)

_UNIT_SQUARE = _unit_box(2)

T14 = Problem(
    "T14",
    _UNIT_SQUARE,
    _field(2, _t14_f),
    Transport(_UNIT_SQUARE),
    exact=_field(2, _t14_exact),
    note=(
        "Second boundary value problem from a Gaussian source density on (0, 1)^2 "
        "to the uniform density on the same square: "
        "f = c1 exp(-|x - x1|^2 / (2 sigma^2)), x1 = (0.25, 0.75), "
        "sigma^2 = 0.25, with c1 in closed form through erf so that f has unit "
        "mass (Caboussat-Peruso 2025, Section 4.4, eq. (4.1); "
        "Caboussat-Leclercq-Peruso 2026, eq. (7.1); figures only). The papers "
        "truncate f to the square, which here is the domain. The exact solution, "
        "which the papers do not print, is separable: grad u = (F1(x1), F2(x2)), "
        "F_i the distribution functions of the factors of f, and u in closed "
        "form through erf. From the survey; the shared test-set specification "
        "does not define it yet."
    ),
)

T15a = Problem(
    "T15a",
    _UNIT_SQUARE,
    _field(2, _t14_f),
    Transport(
        _UNIT_SQUARE,
        density=_field(2, _t15a_g),
        density_gradient=_field(2, _t15a_grad_g),
    ),
    exact=_field(2, _t15a_exact),
    note=(
        "T14's Gaussian source density onto a Gaussian target density on the "
        "same square, g = c1 exp(-|y - y1|^2 / (2 sigma^2)), y1 = (0.75, 0.25), "
        "sigma^2 = 0.25, unit mass on the square (Caboussat-Peruso 2025, "
        "Section 4.5; figures only). The paper truncates g to the square; here "
        "g is the Gaussian continued past it, positive everywhere as a target "
        "density must be, which changes the problem only where grad u leaves "
        "the square. The equation form target_density (ADR 0009). The paper "
        "says there is no analytical solution; the exact solution is separable, "
        "grad u = (G1^-1(F1(x1)), G2^-1(F2(x2))), F_i and G_i the distribution "
        "functions of the factors of f and g, in closed form through erfinv, "
        "and u its integral by Gauss-Legendre quadrature, defined for "
        "x1 > -0.1004 and x2 < 1.1004. From the survey; the shared test-set "
        "specification does not define it yet."
    ),
)

T15b = Problem(
    "T15b",
    _UNIT_SQUARE,
    _field(2, _t15b_f),
    Transport(_UNIT_SQUARE),
    exact=_field(2, _t15b_exact),
    note=(
        "An anisotropic bimodal Gaussian source density on (0, 1)^2 to the "
        "uniform density on the same square: f = c2 (exp(-(x1 - 0.5)^2 / "
        "(2 sigma_xx^2) - (x2 - 0.2)^2 / (2 sigma_yy^2)) + the same with 0.8 "
        "for 0.2), sigma_xx^2 = 0.25, sigma_yy^2 = 0.015625, with c2 in closed "
        "form through erf so that f has unit mass (Caboussat-Peruso 2025, "
        "Section 4.6, eq. (4.2); Caboussat-Leclercq-Peruso 2026, eq. (7.2); "
        "figures only). The exact solution, which the 2025 paper calls unknown, is "
        "separable: grad u = (F1(x1), F2(x2)), F_i the distribution functions "
        "of the factors of f, and u in closed form through erf. From the "
        "survey; the shared test-set specification does not define it yet."
    ),
)

T16 = Problem(
    "T16",
    Box((-0.5, -0.5), (0.5, 0.5)),
    _field(2, _t16_f),
    Transport(Box((-0.5, -0.5), (0.5, 0.5))),
    exact=_field(2, _t16_exact),
    note=(
        "Second boundary value problem from the square onto itself with an "
        "oscillating source density built from q(z) "
        "(Benamou-Froese-Oberman 2014, Section 6.1, Table 1)."
    ),
)

T20 = _dirichlet(
    "T20",
    _unit_box(2),
    _t20_f,
    _t20_exact,
    "C^1 solution, f = 0 on the disk |x - (0.5, 0.5)| < 0.2: a degenerate "
    "right-hand side (Froese-Oberman 2011).",
)

T20c = _dirichlet(
    "T20c",
    Box((-0.5, -0.5), (0.5, 0.5)),
    _t20c_f,
    _t20c_exact,
    "T20 with radius 0.1 about the origin on (-0.5, 0.5)^2: C^1 solution, f = 0 "
    "on the disk |x| < 0.1 (Chen-Wan-Lin 2018, Example 3). Defined by the "
    "survey, not yet by the shared specification; the survey prints the "
    "domain [-1, 1]^2, the paper (-0.5, 0.5)^2, which this follows.",
)

T22 = _sphere_solution(
    "T22",
    3,
    "T2 in 3D: u = -sqrt(3 - |x|^2) on (0, 1)^3, gradient blow-up at the "
    "corner (1, 1, 1) (Froese-Oberman 2011, Table 4).",
)

T23 = _dirichlet(
    "T23",
    _unit_box(2),
    _t23_f,
    _t23_exact,
    "Anisotropic quadratic u = <x, M x>/2 on (0, 1)^2, f = det M = 1, with "
    "M = M(kappa, theta) = e e^T / kappa + kappa e' e'^T, e = (cos theta, "
    "sin theta), e' its normal, kappa = 10, theta = pi/3: condition number "
    "kappa^2 = 100 (Benamou-Collino-Mirebeau 2016, eq. (1.12) and Section 4, "
    "the quadratic test). From the survey, whose 'condition number 10' is the "
    "paper's kappa; the shared test-set specification does not define it yet.",
)

T24 = _dirichlet(
    "T24",
    _unit_box(2),
    _t24_f,
    _t24_exact,
    "Smoothed cone u = sqrt(delta^2 + |x - x0|^2), delta = 0.1, x0 = (1/2, 1/2), "
    "f = delta^2 / (delta^2 + |x - x0|^2)^2 on (0, 1)^2: smooth, with a Hessian "
    "peaked at x0 and nearly of rank one at the boundary "
    "(Benamou-Collino-Mirebeau 2016, Section 4, the smoothed cone). From the "
    "survey, which also files the 3D version of Mirebeau 2015 under this id; "
    "the shared test-set specification does not define it yet.",
)

T25 = _dirichlet(
    "T25",
    _unit_box(2),
    _t25_f,
    _t25_exact,
    "u = x^4 + y^2 on (0, 1)^2, f = 24 x^2, which vanishes on the side x = 0, "
    "where u_xx = 0 (Feng-Neilan 2011, Tests 1b and 3a). A polynomial of "
    "degree 4, so in the space of the Argyris elements. From the survey; the "
    "shared test-set specification does not define it yet.",
)

T26 = _dirichlet(
    "T26",
    _unit_box(2),
    _t26_f,
    _t26_exact,
    "u = 20 exp(x1^6/6 + x2) on (0, 1)^2, f = 2000 x1^4 exp(x1^6/3 + 2 x2), "
    "smooth, with f = 0 and u_x1x1 = 0 on the side x1 = 0 "
    "(Brenner-Gudi-Neilan-Sung 2011, Example 1, Table 1). From the survey, "
    "which prints exp(x1^6/6 + x2^2); the paper's exponent, which this "
    "follows, is x1^6/6 + x2. The shared test-set specification does not "
    "define it yet.",
)

T26b = _dirichlet(
    "T26b",
    Disk((0.0, 0.0), 1.0),
    _t26_f,
    _t26_exact,
    "T26's u = 20 exp(x1^6/6 + x2) on the unit disk, where f = 0 on the "
    "diameter x1 = 0 (Brenner-Gudi-Neilan-Sung 2011, Example 2, Table 2). "
    "From the survey, with the paper's exponent as for T26; the shared "
    "test-set specification does not define it yet.",
)

T27 = _dirichlet(
    "T27",
    Ellipsoid((0.0, 0.0, 0.0), (1.0, 0.5, 0.5)),
    _t27_f,
    _t27_exact,
    "u = exp(x^6/6 + (y^2 + z^2)/2) on the ellipsoid x^2 + 4 y^2 + 4 z^2 < 1, "
    "f = exp(x^6/2 + 3 (y^2 + z^2)/2) (x^10 + 5 x^4 (1 + y^2 + z^2)), which "
    "vanishes on the plane x = 0 (Brenner-Neilan 2012, Example 2, Table 4). "
    "From the survey; the shared test-set specification does not define it "
    "yet.",
)

T28 = _dirichlet(
    "T28",
    _unit_box(3),
    _t28_f,
    _t28_exact,
    "T3 in 3D: u = |x|^(3/2) / 3, f = |x|^(-3/2) / 16 blows up at the corner "
    "(0, 0, 0) but is integrable (Brenner-Neilan 2012, Example 3; Liu et al. "
    "2017, Example 4.6). Not in the shared test-set specification yet: the id "
    "and the definition are the survey's.",
)

T32 = _sphere_solution(
    "T32",
    2,
    "u = -sqrt(R^2 - |x|^2) with R = 2 on (0, 1)^2, f = R^2 (R^2 - |x|^2)^(-2): "
    "T2 made smooth, a larger radius keeping the sphere's rim away from the "
    "corner (1, 1) (Dean-Glowinski 2006, Tables 2 and 6, which compute the "
    "concave +sqrt(R^2 - |x|^2), and also R = sqrt 2 + 0.1 in Table 3). The "
    "survey's T32 is the family of radii; this is its R = 2. From the survey; "
    "the shared test-set specification does not define it yet.",
    radius2=4.0,
)

T33 = _power_solution(
    "T33",
    _unit_box(2),
    5.0 / 6.0,
    "u = |x|^(5/3), f = (50/27) |x|^(-2/3), which blows up at the corner (0, 0) "
    "but less than T3's, so u is in W^(2,p) for p < 6 (Dean-Glowinski 2006, "
    "Table 8, the fourth least-squares test). From the survey; the shared "
    "test-set specification does not define it yet.",
)

T34 = _dirichlet(
    "T34",
    _HEXAGON,
    _const(4.0, 2),
    _t34_exact,
    "u = x^2 + y^2, f = 4, on the regular hexagon with its corners on the unit "
    "circle at the angles k pi / 3 (Oliker-Prussner 1988, Appendix B, Examples "
    "1 and 3, on the hexagonal meshes of its Figs. 1 and 2). Not in the shared "
    "test-set specification yet: the id is the survey's, which gives T34 "
    "both this u and tan(x^2 + y^2), here T34b.",
)

T34b = _dirichlet(
    "T34b",
    _HEXAGON,
    _t34b_f,
    _t34b_exact,
    "u = tan(x^2 + y^2), f = 4 sec^4(r^2) (1 + 4 r^2 tan r^2), r^2 = x^2 + y^2, "
    "on the hexagon of T34 (Oliker-Prussner 1988, Appendix B, Examples 2 "
    "and 4). The second solution the survey files under T34; not in the "
    "shared test-set specification yet.",
)

T35 = _dirichlet(
    "T35",
    _unit_box(3),
    _t35_f,
    _t35_exact,
    "Smooth 3D solution u = exp(|x|^2 / 3) on (0, 1)^3, f = (8/81) (3 + 2 |x|^2) "
    "exp(|x|^2), the exponent a third where T9's is a half (Awanou 2015, Test 3). "
    "Not in the shared test-set specification yet: the id and the definition are "
    "the survey's.",
)

T39 = _dirichlet(
    "T39",
    DiskUnionSquare(),
    _t39_f,
    _t39_exact,
    "u = |x|^4, f = 48 |x|^4, vanishing at the origin, on the union of the "
    "unit disk and the unit square (0, 1)^2, a convex domain that is not "
    "strictly convex (Feng-Jensen 2017, Section 8, the quartic problem). "
    "From the survey; the shared test-set specification does not define it yet.",
)

T40 = _dirichlet(
    "T40",
    DiskUnionSquare(),
    _const(0.0, 2),
    _t40_exact,
    "u = |x1|, f = 0: a degenerate equation whose viscosity solution has a "
    "kink along x1 = 0, on the domain of T39 (Feng-Jensen 2017, Section 8, "
    "the nonsmooth problem). From the survey; the shared test-set "
    "specification does not define it yet.",
)

T46 = _dirichlet(
    "T46",
    Box((0.0,) * 3, (np.pi,) * 3),
    _t46_f,
    _t46_exact,
    "Smooth solution u = |x|^2/2 - sin x - sin y - sin z on (0, pi)^3, "
    "f = (1 + sin x)(1 + sin y)(1 + sin z) (Liu et al. 2017, Example 4.5). Not "
    "in the shared test-set specification yet: the id and the definition are "
    "the survey's.",
)

T59 = _dirichlet(
    "T59",
    HalfDisk(),
    _const(0.0, 2),
    _t59_exact,
    "u = |-x sin(pi/10) + y cos(pi/10)|, f = 0, on the half disk x > 0, "
    "|x| < 1: Lipschitz, with a kink along a line through the origin that no "
    "grid direction follows; the prescribed Gaussian curvature equation with "
    "curvature 0 (Froese 2017, Section 6.4.1, Table 1). Not in the shared "
    "test-set specification yet: the id and the definition are the survey's.",
)

_t60_u = _field(2, _t60_exact)

T60 = Problem(
    "T60",
    HalfDisk(),
    RHS(_t60_f, depends={"gradient"}, derivative_p=_t60_f_p),
    Dirichlet(_t60_u),
    exact=_t60_u,
    note="u = -sqrt(1 - |x|^2), the unit hemisphere, of Gaussian curvature 1: "
    "det D^2 u = (1 + |grad u|^2)^2, an RHS of grad u (ADR 0009), on the half "
    "disk of T59; continuous, with a gradient that blows up on the arc "
    "(Froese 2017, Section 6.4.2, Table 1). Not in the shared test-set "
    "specification yet: the id and the definition are the survey's.",
)

CATALOGUE: Mapping[str, Problem] = MappingProxyType(
    {
        p.name: p
        for p in (
            T1,
            T1b,
            T2,
            T2b,
            T3,
            T3b,
            T3c,
            T4,
            T5,
            T6,
            T7,
            T8,
            T9,
            T10,
            T12,
            T14,
            T15a,
            T15b,
            T16,
            T20,
            T20c,
            T22,
            T23,
            T24,
            T25,
            T26,
            T26b,
            T27,
            T28,
            T32,
            T33,
            T34,
            T34b,
            T35,
            T39,
            T40,
            T46,
            T59,
            T60,
        )
    }
)
"""Every catalogue problem by its T id, in id order; read-only."""

SHARED_TEST_SET: tuple[str, ...] = ("T1", "T2", "T20", "T8", "T12", "T9", "T10")
"""Ids of the shared test set, the rows of the comparison table, in its order."""
