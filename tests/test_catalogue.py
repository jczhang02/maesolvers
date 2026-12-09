"""The T-id catalogue against values computed independently of its code.

Four independent checks:

- the point values of the shared test-set specification (Section 4), computed
  there with numpy float64 and printed to 12 significant digits;
- for every problem with an exact solution, ``det D^2 u`` by central finite
  differences of ``u`` (a stencil written here, not the library's) against
  ``f``, or against ``F(x, u, grad u)`` with the gradient by central
  differences for T60, whose ``f`` is an RHS, and ``f / g(grad u)`` for T15a,
  whose target has a density ``g``, at random interior points away from the
  sets where ``u`` is not smooth; and the Dirichlet data against ``u`` on the
  boundary;
- values worked out by hand at special points of the catalogue-only problems,
  and for the Gaussian transports T14, T15a and T15b their separable maps
  written here and values of their exact solutions from mpmath;
- the gradient of ``u`` maps the domain onto a set whose area is the integral
  of ``f``: onto the target for the transport problems, and for T1 and the
  Dirichlet problems with a kink or a singular point, so that a singular part
  of the Monge-Ampere measure that ``f`` omits fails.

The last section runs every included solver on every catalogue problem.
"""

import numpy as np
import pytest
from narrow import dirichlet_of, present, transport_of
from scipy.special import erf, erfi, erfinv

import maesolvers
from maesolvers import FDMultigrid, FDNewton, FDPoisson, FDSemiLagrangian
from maesolvers.catalogue import CATALOGUE, SHARED_TEST_SET
from maesolvers.core import (
    Box,
    ConvexPolygon,
    CutQuarterDisk,
    Dirichlet,
    Disk,
    DiskUnionSquare,
    Ellipse,
    Ellipsoid,
    HalfDisk,
    Result,
    Transport,
    UnsupportedProblemError,
    check_mass_balance,
    f_of_x,
)
from maesolvers.core.problem import RHS
from maesolvers.metrics import evaluate, shared_grid

# The catalogue as a whole


def test_catalogue_is_keyed_by_t_id():
    assert list(CATALOGUE) == [
        "T1",
        "T1b",
        "T2",
        "T2b",
        "T3",
        "T3b",
        "T3c",
        "T4",
        "T5",
        "T6",
        "T7",
        "T8",
        "T9",
        "T10",
        "T12",
        "T14",
        "T15a",
        "T15b",
        "T16",
        "T20",
        "T20c",
        "T22",
        "T23",
        "T24",
        "T25",
        "T26",
        "T26b",
        "T27",
        "T28",
        "T32",
        "T33",
        "T34",
        "T34b",
        "T35",
        "T39",
        "T40",
        "T46",
        "T59",
        "T60",
    ]
    assert all(problem.name == key for key, problem in CATALOGUE.items())


def test_catalogue_is_read_only():
    with pytest.raises(TypeError):
        CATALOGUE["T99"] = CATALOGUE["T1"]  # ty: ignore[invalid-assignment]


def test_every_problem_is_exported_at_the_top_level():
    assert set(CATALOGUE) <= set(maesolvers.__all__)
    assert set(maesolvers.catalogue.__all__) == {
        *CATALOGUE,
        "CATALOGUE",
        "SHARED_TEST_SET",
    }
    assert all(getattr(maesolvers, k) is p for k, p in CATALOGUE.items())


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_fields_reject_points_of_the_wrong_dimension(name):
    problem = CATALOGUE[name]
    fields = [None if isinstance(problem.f, RHS) else f_of_x(problem), problem.exact]
    if isinstance(problem.boundary, Dirichlet):
        fields.append(problem.boundary.g)
    else:
        fields += [problem.boundary.density, problem.boundary.density_gradient]
    for field in filter(None, fields):
        for shape in [(3, problem.dim + 1), (problem.dim + 1,), (problem.dim, 3)]:
            if shape[-1] == problem.dim:
                continue
            with pytest.raises(ValueError, match=r"points must have shape \(\.\.\., "):
                field(np.zeros(shape))


def test_shared_test_set_is_in_the_catalogue():
    assert SHARED_TEST_SET == ("T1", "T2", "T20", "T8", "T12", "T9", "T10")
    assert set(SHARED_TEST_SET) <= set(CATALOGUE)


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_every_problem_has_an_exact_solution_or_observables(name):
    problem = CATALOGUE[name]
    assert problem.exact is not None or problem.observables
    assert problem.note


@pytest.mark.parametrize(
    ("name", "dim"),
    [
        ("T1", 2),
        ("T9", 3),
        ("T10", 4),
        ("T2", 2),
        ("T22", 3),
        ("T28", 3),
        ("T35", 3),
    ],
)
def test_unit_box_problems_have_their_dimension(name, dim):
    assert CATALOGUE[name].domain == Box((0,) * dim, (1,) * dim)


# Shared test-set specification, Section 4: |error| <= 1e-10 relative to the
# printed value, absolute when the printed value is 0; T12 with c = 0.

SPEC_POINT_VALUES = [
    ("T1", (0.3, 0.7), 1.33642748803, 2.82194072059),
    ("T1", (0.55, 0.55), 1.35323767642, 2.93915979526),
    ("T1", (0.9, 0.1), 1.50681778511, 4.13230970431),
    ("T2", (0.3, 0.7), -1.19163752878, 0.991866693116),
    ("T2", (0.55, 0.55), -1.1811011811, 1.027736026),
    ("T2", (0.95, 0.95), -0.441588043316, 52.5969756739),
    ("T20", (0.55, 0.6), 0.0, 0.0),
    ("T20", (0.3, 0.7), 0.00343145750508, 0.292893218813),
    ("T20", (0.9, 0.1), 0.0668629150102, 0.646446609407),
    ("T8", (0.0, 0.0), -0.5, 1.0),
    ("T8", (0.3, -0.4), -0.375, 1.0),
    ("T8", (0.6, 0.6), -0.14, 1.0),
    ("T12", (0.0, 0.0), 0.0, 1.0),
    ("T12", (0.3, -0.4), 1.18, 1.0),
    ("T12", (0.6, 0.6), 2.55, 1.0),
    ("T9", (0.3, 0.7, 0.2), 1.36342511413, 4.10590486774),
    ("T9", (0.55, 0.55, 0.55), 1.57420439718, 7.44128451774),
    ("T9", (0.9, 0.1, 0.8), 2.07508060767, 21.9806242622),
    ("T10", (0.3, 0.7, 0.2, 0.4), 1.47698079388, 8.47070181635),
    ("T10", (0.55, 0.55, 0.55, 0.55), 1.83125220889, 24.8533490859),
    ("T10", (0.9, 0.1, 0.8, 0.3), 2.17059212718, 56.6047757677),
]


def _close(value, reference):
    tol = 1e-10 * abs(reference) if reference != 0.0 else 1e-10
    return abs(float(value) - reference) <= tol


@pytest.mark.parametrize(("name", "point", "u", "f"), SPEC_POINT_VALUES)
def test_spec_point_values(name, point, u, f):
    problem = CATALOGUE[name]
    x = np.array(point)
    assert problem.exact is not None
    assert _close(problem.exact(x), u)
    assert _close(f_of_x(problem)(x), f)


def test_spec_covers_the_shared_test_set():
    assert {row[0] for row in SPEC_POINT_VALUES} == set(SHARED_TEST_SET)


# Hand-computed values of the catalogue-only problems.

_SQRT2 = np.sqrt(2.0)
_Q0 = 1.0 / (256.0 * np.pi**3) + 1.0 / (32.0 * np.pi)  # q(0) of T16
_R2 = (_SQRT2 + 0.01) ** 2  # R^2 of T2b
_GAP = 0.02 * _SQRT2 + 1e-4  # R^2 - 2, the gap of T2b at the corner (1, 1)

HAND_VALUES = [
    # T1b, u = exp(2 |x|^2): f = 16 (1 + 4 |x|^2) exp(4 |x|^2), so 16 at the
    # origin and 48 e^2 at (1/2, 1/2), where u = e.
    ("T1b", (0.0, 0.0), 1.0, 16.0),
    ("T1b", (0.5, 0.5), np.e, 48.0 * np.e**2),
    # T2b, u = -sqrt(R^2 - |x|^2): f = R^2 / (R^2 - |x|^2)^2, so 1/R^2 at the
    # origin, and finite at the corner (1, 1).
    ("T2b", (0.0, 0.0), -(_SQRT2 + 0.01), 1.0 / _R2),
    ("T2b", (1.0, 1.0), -np.sqrt(_GAP), _R2 / _GAP**2),
    # |x| = 1: u = 2 sqrt 2 / 3, f = 1/|x| = 1.
    ("T3", (0.6, 0.8), 2.0 * _SQRT2 / 3.0, 1.0),
    # T3b: u = |x|^(10/3), f = 4 (25/9) (7/3) |x|^(8/3) = (700/27) |x|^(8/3);
    # |x| = 1, |x| = 1/2, and the origin, where both vanish.
    ("T3b", (0.6, 0.8), 1.0, 700.0 / 27.0),
    ("T3b", (0.0, 0.5), 0.5 ** (10.0 / 3.0), 700.0 / 27.0 * 0.5 ** (8.0 / 3.0)),
    ("T3b", (0.0, 0.0), 0.0, 0.0),
    # T25: u = x^4 + y^2, f = u_xx u_yy = 12 x^2 * 2 = 24 x^2, which vanishes on
    # the side x = 0; at (1/2, 1/3), u = 1/16 + 1/9 = 25/144 and f = 6.
    ("T25", (0.5, 1.0 / 3.0), 25.0 / 144.0, 6.0),
    ("T25", (0.0, 0.7), 0.49, 0.0),
    ("T25", (1.0, 1.0), 2.0, 24.0),
    # T3c: u = |x|^(3/2), f = 4 (9/16) (1/2) / |x| = (9/8) / |x|.
    ("T3c", (-0.6, 0.8), 1.0, 9.0 / 8.0),
    ("T3c", (0.0, 0.5), 0.5**1.5, 2.25),
    # At the centre u is on its flat part 0.08 and f = 0; at (1, 1),
    # r^2 = 1/2 and r^2 - 0.16 = 0.34:
    # u = 0.08 + (sqrt(0.5 * 0.34) - 0.16 ln((sqrt 0.5 + sqrt 0.34) / 0.4)) / 2.
    ("T4", (0.5, 0.5), 0.08, 0.0),
    (
        "T4",
        (1.0, 1.0),
        0.08
        + 0.5 * (np.sqrt(0.17) - 0.16 * np.log((np.sqrt(0.5) + np.sqrt(0.34)) / 0.4)),
        1.0,
    ),
    # Either side of the circle of radius 0.4: r = 0.41, sqrt(r^2 - 0.16) = 0.09.
    ("T4", (0.5, 0.89), 0.08, 0.0),
    ("T4", (0.5, 0.91), 0.08 + 0.5 * (0.41 * 0.09 - 0.16 * np.log(1.25)), 1.0),
    # r = sqrt 2: sqrt(r^2 - 1) = 1, u = sqrt 2 - ln(sqrt 2 + 1); inside the
    # unit circle u = f = 0.
    ("T5", (1.0, 1.0), _SQRT2 - np.log(_SQRT2 + 1.0), 4.0),
    ("T5", (0.5, 0.5), 0.0, 0.0),
    # Either side of the unit circle: r^2 = 0.9684 and 1.0825.
    ("T5", (0.6, 0.78), 0.0, 0.0),
    (
        "T5",
        (0.6, 0.85),
        np.sqrt(1.0825 * 0.0825) - np.log(np.sqrt(1.0825) + np.sqrt(0.0825)),
        4.0,
    ),
    # At (1/2, 0) the exponential is 7/10: u = 0.7 + 0.25 - 0.5,
    # f = 0.49 * 2 + 4 * 0.7 = 3.78.
    ("T6", (0.5, 0.0), 0.45, 3.78),
    # q'(0) = 0, q''(0) = -2 pi, so u = 4 q(0)^2 and
    # f = 1 - 16 pi q(0) + 64 pi^2 q(0)^2 = (1 - 8 pi q(0))^2.
    ("T16", (0.0, 0.0), 4.0 * _Q0**2, (1.0 - 8.0 * np.pi * _Q0) ** 2),
    # T20c: |x| = 0.5 at (0.3, 0.4): u = 0.4^2 / 2 = 0.08, f = 1 - 0.1/0.5;
    # on the flat disk u = f = 0, also at the origin itself.
    ("T20c", (0.3, 0.4), 0.08, 0.8),
    ("T20c", (0.06, -0.08), 0.0, 0.0),
    ("T20c", (0.0, 0.0), 0.0, 0.0),
    # At the origin u = -sqrt 3, f = 3 * 3^(-5/2).
    ("T22", (0.0, 0.0, 0.0), -np.sqrt(3.0), 3.0**-1.5),
    # M = M(10, pi/3): M11 = cos^2/10 + 10 sin^2 = 1/40 + 30/4 = 7.525,
    # M22 = sin^2/10 + 10 cos^2 = 3/40 + 10/4 = 2.575, M12 = (1/10 - 10) cos sin
    # = -9.9 sqrt(3)/4; u = <x, M x>/2 and f = det M = 1 everywhere.
    ("T23", (1.0, 0.0), 7.525 / 2.0, 1.0),
    ("T23", (0.0, 1.0), 2.575 / 2.0, 1.0),
    ("T23", (1.0, 1.0), (7.525 + 2.575 - 9.9 * np.sqrt(3.0) / 2.0) / 2.0, 1.0),
    # At x0, u = delta = 0.1 and f = 1/delta^2; at (0.5, 0.8), delta^2 + r^2
    # = 0.1, so u = sqrt(0.1) and f = 0.01/0.01; at the corner r^2 = 1/2.
    ("T24", (0.5, 0.5), 0.1, 100.0),
    ("T24", (0.5, 0.8), np.sqrt(0.1), 1.0),
    ("T24", (0.0, 0.0), np.sqrt(0.51), 0.01 / 0.51**2),
    # T26, u = 20 exp(x1^6/6 + x2), f = 2000 x1^4 exp(x1^6/3 + 2 x2): f
    # vanishes on x1 = 0; at (1, 1/2) the exponents are 2/3 and 4/3.
    ("T26", (0.0, 0.0), 20.0, 0.0),
    ("T26", (0.0, 1.0), 20.0 * np.e, 0.0),
    ("T26", (1.0, 0.5), 20.0 * np.exp(2.0 / 3.0), 2000.0 * np.exp(4.0 / 3.0)),
    # T26b, the same on the unit disk: at (-1, 0) the exponents are 1/6 and 1/3.
    ("T26b", (-1.0, 0.0), 20.0 * np.exp(1.0 / 6.0), 2000.0 * np.exp(1.0 / 3.0)),
    ("T26b", (0.0, -1.0), 20.0 / np.e, 0.0),
    # T27, u = exp(phi), f = exp(3 phi) (x^10 + 5 x^4 (1 + y^2 + z^2)): at the
    # origin u = 1 and f = 0; at (1, 0, 0), phi = 1/6 and f = 6 e^(1/2); at
    # (0, 1/2, 0), phi = 1/8 and f = 0; at (1/2, 1/4, 1/4), phi = 1/384 + 1/16.
    ("T27", (0.0, 0.0, 0.0), 1.0, 0.0),
    ("T27", (1.0, 0.0, 0.0), np.exp(1.0 / 6.0), 6.0 * np.exp(0.5)),
    ("T27", (0.0, 0.5, 0.0), np.exp(0.125), 0.0),
    (
        "T27",
        (0.5, 0.25, 0.25),
        np.exp(1.0 / 384.0 + 1.0 / 16.0),
        np.exp(3.0 / 384.0 + 3.0 / 16.0) * (2.0**-10 + 5.0 / 16.0 * 1.125),
    ),
    # |x| = 1: u = 1/3, f = 1/16; at (1, 1, 1), |x|^2 = 3: u = 3^(3/4) / 3,
    # f = 3^(-3/4) / 16.
    ("T28", (0.48, 0.6, 0.64), 1.0 / 3.0, 1.0 / 16.0),
    ("T28", (1.0, 1.0, 1.0), 3.0**0.75 / 3.0, 3.0**-0.75 / 16.0),
    # R = 2: at the origin u = -2, f = 4 / 16; at (1, 1), |x|^2 = 2, u = -sqrt 2,
    # f = 4 / 4.
    ("T32", (0.0, 0.0), -2.0, 0.25),
    ("T32", (1.0, 1.0), -_SQRT2, 1.0),
    # |x| = 1: u = 1, f = 50/27; at (1, 1), u = 2^(5/6), f = (50/27) 2^(-1/3).
    ("T33", (0.6, 0.8), 1.0, 50.0 / 27.0),
    ("T33", (1.0, 1.0), 2.0 ** (5.0 / 6.0), 50.0 / 27.0 * 2.0 ** (-1.0 / 3.0)),
    # u = |x|^2, f = 4, at a corner of the hexagon and inside it.
    ("T34", (1.0, 0.0), 1.0, 4.0),
    ("T34", (0.5, 0.25), 0.3125, 4.0),
    # u = tan(r^2): at the origin u = 0 and f = 4 sec^0 = 4; at (1/2, 0),
    # r^2 = 1/4, so f = 4 sec^4(1/4) (1 + 4 (1/4) tan(1/4)).
    ("T34b", (0.0, 0.0), 0.0, 4.0),
    ("T34b", (0.5, 0.0), np.tan(0.25), 4.0 * (1.0 + np.tan(0.25)) / np.cos(0.25) ** 4),
    # u = exp(|x|^2 / 3), f = (8/81) (3 + 2 |x|^2) exp(|x|^2): at the origin
    # u = 1 and f = 24/81; at (1, 1, 1), |x|^2 = 3, u = e and f = (72/81) e^3;
    # at (0.3, 0.4, 0), |x|^2 = 1/4, u = e^(1/12) and f = (28/81) e^(1/4).
    ("T35", (0.0, 0.0, 0.0), 1.0, 24.0 / 81.0),
    ("T35", (1.0, 1.0, 1.0), np.e, 72.0 / 81.0 * np.e**3),
    ("T35", (0.3, 0.4, 0.0), np.exp(1.0 / 12.0), 28.0 / 81.0 * np.exp(0.25)),
    # u = |x|^4 and f = 48 |x|^4: on the unit circle, at the corner (1, 1)
    # of the square (|x|^2 = 2), and at (0.5, -0.5) (|x|^2 = 1/2); f vanishes
    # at the origin.
    ("T39", (0.6, 0.8), 1.0, 48.0),
    ("T39", (1.0, 1.0), 4.0, 192.0),
    ("T39", (0.5, -0.5), 0.25, 12.0),
    ("T39", (0.0, 0.0), 0.0, 0.0),
    # u = |x1|, f = 0, on the kink and either side of it.
    ("T40", (-0.3, 0.9), 0.3, 0.0),
    ("T40", (0.0, -0.5), 0.0, 0.0),
    ("T40", (0.9, 0.9), 0.9, 0.0),
    # sin(pi/2) = 1, sin(pi/6) = 1/2, sin 0 = 0.
    (
        "T46",
        (np.pi / 2, np.pi / 6, 0.0),
        0.5 * (np.pi**2 / 4 + np.pi**2 / 36) - 1.5,
        2.0 * 1.5 * 1.0,
    ),
    ("T46", (np.pi,) * 3, 1.5 * np.pi**2, 1.0),
    # u = |-x sin(pi/10) + y cos(pi/10)|: on the kink, and at (0, 1) and
    # (1, 0), where it is cos(pi/10) and sin(pi/10); f = 0.
    ("T59", (np.cos(np.pi / 10), np.sin(np.pi / 10)), 0.0, 0.0),
    ("T59", (0.0, 1.0), np.cos(np.pi / 10), 0.0),
    ("T59", (1.0, 0.0), np.sin(np.pi / 10), 0.0),
]


@pytest.mark.parametrize(("name", "point", "u", "f"), HAND_VALUES)
def test_hand_computed_values(name, point, u, f):
    problem = CATALOGUE[name]
    x = np.array(point)
    assert problem.exact is not None
    assert problem.exact(x) == pytest.approx(u, rel=1e-12, abs=1e-15)
    assert f_of_x(problem)(x) == pytest.approx(f, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize(
    ("point", "u", "p", "f"),
    [
        # At (0.6, 0): u = -0.8, grad u = x / (-u) = (0.75, 0), and
        # (1 + |p|^2)^2 = 1.5625^2 = 1 / 0.64^2, det D^2 u = 1 / u^4.
        ((0.6, 0.0), -0.8, (0.75, 0.0), 1.5625**2),
        # At (0.3, 0.4): |x| = 1/2, u = -sqrt(3)/2, |p|^2 = 1/3, F = 16/9.
        (
            (0.3, 0.4),
            -np.sqrt(0.75),
            (0.3 / np.sqrt(0.75), 0.4 / np.sqrt(0.75)),
            16 / 9,
        ),
        ((0.5, 0.0), -np.sqrt(0.75), (0.5 / np.sqrt(0.75), 0.0), 16 / 9),
    ],
)
def test_t60_is_the_hemisphere_of_unit_curvature(point, u, p, f):
    problem = CATALOGUE["T60"]
    assert isinstance(problem.domain, HalfDisk)
    rhs = problem.f
    assert isinstance(rhs, RHS) and rhs.forms == {"rhs_gradient"}
    x, p = np.array(point), np.array(p)
    assert present(problem.exact)(x) == pytest.approx(u, rel=1e-14)
    assert rhs.values(x, np.array(u), p) == pytest.approx(f, rel=1e-14)
    _, derivative = rhs.derivatives(x, np.array(u), p)
    np.testing.assert_allclose(derivative, 4.0 * (1.0 + p @ p) * p, rtol=1e-14)
    # The determinant, 1 / u^4, is F at the exact gradient.
    assert f == pytest.approx(1.0 / u**4, rel=1e-14)


def test_t59_and_t60_are_on_the_half_disk():
    for name in ("T59", "T60"):
        assert CATALOGUE[name].domain == HalfDisk()
    assert CATALOGUE["T59"].f is not None and not isinstance(CATALOGUE["T59"].f, RHS)


@pytest.mark.parametrize("name", ["T34", "T34b"])
def test_t34_is_the_hexagon_with_corners_on_the_unit_circle(name):
    domain = CATALOGUE[name].domain
    assert isinstance(domain, ConvexPolygon)
    corners = np.array(domain.vertices)
    angles = np.arange(6) * np.pi / 3.0
    expected = np.column_stack([np.cos(angles), np.sin(angles)])
    np.testing.assert_allclose(corners, expected, atol=1e-15)


@pytest.mark.parametrize(
    ("name", "point"),
    [
        ("T2", (1.0, 1.0)),
        ("T3", (0.0, 0.0)),
        ("T3c", (0.0, 0.0)),
        ("T22", (1.0,) * 3),
        ("T28", (0.0,) * 3),
        ("T33", (0.0, 0.0)),
    ],
)
def test_f_is_infinite_at_its_singular_point(name, point):
    problem = CATALOGUE[name]
    assert problem.exact is not None
    with np.errstate(all="raise"):
        assert f_of_x(problem)(np.array(point)) == np.inf
        assert np.isfinite(problem.exact(np.array(point)))


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_f_and_exact_are_finite_on_the_shared_grid_away_from_singular_points(name):
    problem = CATALOGUE[name]
    grid = shared_grid(problem.domain)
    singular = {
        "T2": (1, 1),
        "T3": (0, 0),
        "T3c": (0, 0),
        "T22": (1, 1, 1),
        "T28": (0, 0, 0),
        "T33": (0, 0),
    }.get(name)
    if singular is not None:
        grid = grid[np.any(grid != singular, axis=-1)]
    with np.errstate(all="raise"):
        f = _f_at_the_exact_solution(problem, grid)
        assert np.all(np.isfinite(f)) and np.all(f >= 0)
        if problem.exact is not None:
            assert np.all(np.isfinite(problem.exact(grid)))


# det D^2 u = f by finite differences


def _hessian(u, p, h=1e-4):
    """The central-difference Hessian of ``u`` at points ``p`` (M, d), (M, d, d)."""
    d = p.shape[-1]
    e = h * np.eye(d)
    hess = np.empty((len(p), d, d))
    for i in range(d):
        hess[:, i, i] = (u(p + e[i]) - 2.0 * u(p) + u(p - e[i])) / h**2
        for j in range(i):
            cross = (
                u(p + e[i] + e[j])
                - u(p + e[i] - e[j])
                - u(p - e[i] + e[j])
                + u(p - e[i] - e[j])
            ) / (4.0 * h**2)
            hess[:, i, j] = hess[:, j, i] = cross
    return hess


def _hessian_det(u, p, h=1e-4):
    """det of the central-difference Hessian of ``u`` at points ``p`` (M, d)."""
    return np.linalg.det(_hessian(u, p, h))


# Sets where u is not smooth: the circles where D^2 u jumps, and the interior
# point where it blows up (radius 0).
KINKS = {
    "T3c": ((0.0, 0.0), 0.0),
    "T4": ((0.5, 0.5), 0.4),
    "T5": ((0.0, 0.0), 1.0),
    "T20": ((0.5, 0.5), 0.2),
    "T20c": ((0.0, 0.0), 0.1),
}

# Lines where D u jumps: normal . x = value.
KINK_LINES = {
    "T40": ((1.0, 0.0), 0.0),
    "T59": ((-np.sin(np.pi / 10), np.cos(np.pi / 10)), 0.0),
}


def _f_at_the_exact_solution(problem, p):
    """The right-hand side of the equation at points ``p`` and the exact solution.

    ``f``; ``F(x, u, grad u)`` for an RHS; ``f / g(grad u)`` for a transport
    problem with a target density ``g``.
    """
    if isinstance(problem.f, RHS):
        u = present(problem.exact)
        return problem.f.values(p, u(p), _gradient(u, p))
    f = f_of_x(problem)(p)
    if isinstance(problem.boundary, Transport) and problem.boundary.density is not None:
        return f / problem.boundary.density(_gradient(present(problem.exact), p))
    return f


def _smooth_interior_points(problem, rng, count=300, margin=0.05):
    """Random points at least ``margin`` from the boundary and from kinks."""
    box = problem.domain.bbox
    d = problem.dim
    offsets = margin * np.concatenate([np.eye(d), -np.eye(d)])
    if d == 2:
        diagonals = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) / np.sqrt(2)
        offsets = np.concatenate([offsets, margin * diagonals])
    p = rng.uniform(box.lo, box.hi, size=(50 * count, d))
    keep = np.all([problem.domain.interior(p + o) for o in offsets], axis=0)
    if problem.name in KINKS:
        center, radius = KINKS[problem.name]
        r = np.linalg.norm(p - center, axis=-1)
        keep &= np.abs(r - radius) > margin
    if problem.name in KINK_LINES:
        normal, value = KINK_LINES[problem.name]
        keep &= np.abs(p @ np.array(normal) - value) > margin
    p = p[keep]
    assert len(p) >= count
    return p[:count]


@pytest.mark.parametrize(
    "name", [k for k, p in CATALOGUE.items() if p.exact is not None]
)
def test_exact_solution_satisfies_the_equation(name):
    problem = CATALOGUE[name]
    p = _smooth_interior_points(problem, np.random.default_rng(0))
    # The stencil's rounding error, about |u| eps / h^2 in each second
    # difference, enters the determinant times the Hessian: it grows with |u|^2,
    # which matters where f is small and u is not (T26 near x1 = 0, u ~ 60).
    exact = problem.exact
    assert exact is not None
    scale = max(1.0, float(np.max(np.abs(exact(p)))))
    assert np.allclose(
        _hessian_det(problem.exact, p),
        _f_at_the_exact_solution(problem, p),
        rtol=1e-4,
        atol=1e-6 * scale**2,
    )


# Dirichlet data is the trace of the exact solution


def _boundary_points(domain, rng, count=400):
    """Random points on the boundary of a catalogue domain."""
    if isinstance(domain, Box):
        d = domain.dim
        p = rng.uniform(domain.lo, domain.hi, size=(count, d))
        axis = rng.integers(d, size=count)
        side = np.where(rng.integers(2, size=(count, 1)) == 1, domain.hi, domain.lo)
        p[np.arange(count), axis] = side[np.arange(count), axis]
        return p
    if isinstance(domain, Disk):
        t = rng.uniform(0.0, 2.0 * np.pi, count)
        return np.asarray(domain.center) + domain.radius * np.stack(
            [np.cos(t), np.sin(t)], axis=-1
        )
    if isinstance(domain, Ellipsoid):
        direction = rng.standard_normal((count, 3))
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        return np.asarray(domain.center) + np.asarray(domain.semi_axes) * direction
    if isinstance(domain, DiskUnionSquare):
        s = rng.uniform(0.0, 1.0, count)[:, None]
        t = rng.uniform(np.pi / 2, 2.0 * np.pi, count)
        return np.concatenate(
            [
                np.hstack([np.ones_like(s), s]),  # the side x = 1
                np.hstack([s, np.ones_like(s)]),  # the side y = 1
                np.stack([np.cos(t), np.sin(t)], axis=-1),  # the arc
            ]
        )
    if isinstance(domain, HalfDisk):
        s = rng.uniform(-1.0, 1.0, count)
        t = rng.uniform(-np.pi / 2, np.pi / 2, count)
        return np.concatenate(
            [
                np.stack([np.zeros_like(s), s], axis=-1),  # the side on the y axis
                np.stack([np.cos(t), np.sin(t)], axis=-1),  # the arc
            ]
        )
    if isinstance(domain, ConvexPolygon):
        start = np.array(domain.vertices)
        edge = rng.integers(len(start), size=count)
        s = rng.uniform(0.0, 1.0, count)[:, None]
        return start[edge] + s * (np.roll(start, -1, axis=0)[edge] - start[edge])
    assert isinstance(domain, CutQuarterDisk)
    corner = np.array([(1.0 + np.sqrt(7.0)) / 4.0, (np.sqrt(7.0) - 1.0) / 4.0])
    s = rng.uniform(0.0, 1.0, count)[:, None]
    t = rng.uniform(np.arctan2(corner[1], corner[0]), np.pi / 2, count)
    return np.concatenate(
        [
            s * [0.0, 1.0],  # the side on the y axis
            s * [0.5, 0.0],  # the side on the x axis
            (1 - s) * [0.5, 0.0] + s * corner,  # the cut y = x - 1/2
            np.stack([np.cos(t), np.sin(t)], axis=-1),  # the arc
        ]
    )


def test_boundary_sample_lies_on_the_boundary():
    """Every catalogue domain is convex and contains the centre of its bbox, so
    a boundary point moves inside towards that centre and outside away from it.
    """
    rng = np.random.default_rng(1)
    for problem in CATALOGUE.values():
        domain = problem.domain
        b = _boundary_points(domain, rng)
        towards_centre = np.mean([domain.bbox.lo, domain.bbox.hi], axis=0) - b
        assert np.all(domain.interior(b + 1e-9 * towards_centre))
        assert not np.any(domain.contains(b - 1e-9 * towards_centre))


@pytest.mark.parametrize(
    "name", [k for k, p in CATALOGUE.items() if isinstance(p.boundary, Dirichlet)]
)
def test_dirichlet_data_is_the_trace_of_the_exact_solution(name):
    problem = CATALOGUE[name]
    b = _boundary_points(problem.domain, np.random.default_rng(2))
    boundary = dirichlet_of(problem)
    if problem.exact is None:
        assert name == "T7"
        assert np.all(boundary.g(b) == 1.0)
        return
    assert np.allclose(boundary.g(b), problem.exact(b), rtol=1e-13, atol=1e-15)


# The area of grad u(Omega) is the integral of f


def _gradient(u, p, h=1e-6):
    e = h * np.eye(p.shape[-1])
    return np.stack([(u(p + ei) - u(p - ei)) / (2 * h) for ei in e], axis=-1)


def _box_loop(box, count):
    """``4 count`` points around the boundary of a 2D box, counterclockwise."""
    (x0, y0), (x1, y1) = box.lo, box.hi
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    t = np.linspace(0.0, 1.0, count, endpoint=False)[:, None]
    return np.concatenate(
        [a + t * (b - a) for a, b in zip(corners, np.roll(corners, -1, 0), strict=True)]
    )


def _enclosed_area(loop):
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


# Integral of f over the domain, by hand. T1: with A = int_0^1 exp(t^2) dt,
# int (1 + x^2 + y^2) exp(x^2 + y^2) = A^2 + 2 A (e - A)/2 = A e; for
# exp(alpha |x|^2 / 2) the same steps give alpha^2 A e^alpha with
# A = int_0^1 exp(alpha t^2) dt = sqrt(pi) erfi(sqrt alpha) / (2 sqrt alpha). T3: the
# integral of 1/|x| over (0, a)^2 is 2 a ln(1 + sqrt 2). T4, T5: the area
# where f > 0 times f. T20: (1 - 0.04 pi) - 0.2 (4 ln(1 + sqrt 2) - 0.4 pi),
# the square of side 1 about the centre being four squares of side 1/2; T20c
# likewise with radius 0.1. T23: f = 1 on the unit square.
_LN = np.log(1.0 + np.sqrt(2.0))
INTEGRAL_OF_F = {
    "T1": np.e * np.sqrt(np.pi) / 2.0 * erfi(1.0),
    # T1b likewise, alpha = 4: alpha^2 A e^alpha with A = int_0^1 exp(4 t^2) dt.
    "T1b": 16.0 * np.exp(4.0) * np.sqrt(np.pi) / 4.0 * erfi(2.0),
    "T3": 2.0 * _LN,
    "T4": 1.0 - 0.16 * np.pi,
    "T5": 4.0 * (1.5**2 - np.pi / 4.0),
    "T20": 1.0 + 0.04 * np.pi - 0.8 * _LN,
    "T20c": 1.0 + 0.01 * np.pi - 0.4 * _LN,
    "T23": 1.0,
    # T14, T15b: f has unit mass, and grad u maps the square onto itself.
    "T14": 1.0,
    "T15b": 1.0,
}


@pytest.mark.parametrize("name", list(INTEGRAL_OF_F))
def test_gradient_image_has_the_mass_of_f(name):
    """For a C^1 convex u on a convex domain, grad u(Omega) is the region the
    image of the boundary encloses; its area is the Monge-Ampere measure of
    Omega, which equals the integral of f only if the measure has no singular
    part, as on a circle where grad u jumps."""
    problem = CATALOGUE[name]
    image = _gradient(problem.exact, _box_loop(problem.domain, 20000))
    assert _enclosed_area(image) == pytest.approx(INTEGRAL_OF_F[name], rel=1e-7)


# Transport problems


def test_t12_gradient_maps_the_circle_onto_the_ellipse():
    problem = CATALOGUE["T12"]
    b = _boundary_points(problem.domain, np.random.default_rng(3))
    grad = _gradient(present(problem.exact), b)
    target = transport_of(problem).target
    assert isinstance(target, Ellipse)
    level = np.sum(((grad - target.center) / target.semi_axes) ** 2, axis=-1)
    assert np.allclose(level, 1.0)


def test_t16_gradient_maps_each_side_of_the_square_into_itself():
    problem = CATALOGUE["T16"]
    b = _boundary_points(problem.domain, np.random.default_rng(4))
    grad = _gradient(problem.exact, b)
    on_side = np.isclose(np.abs(b), 0.5)
    assert np.allclose(grad[on_side], b[on_side], atol=1e-8)
    inside = shared_grid(problem.domain, size=101)
    assert np.all(np.abs(_gradient(problem.exact, inside)) <= 0.5 + 1e-8)


def _box_integral(box, field, count=200):
    """Integral of ``field`` over a 2D box by the tensor Gauss-Legendre rule."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    (x0, y0), (x1, y1) = box.lo, box.hi
    x = x0 + (nodes + 1) * (x1 - x0) / 2
    y = y0 + (nodes + 1) * (y1 - y0) / 2
    w = np.outer(weights, weights) * (x1 - x0) * (y1 - y0) / 4
    p = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    return np.sum(w * field(p))


@pytest.mark.parametrize(
    "name", [k for k, p in CATALOGUE.items() if isinstance(p.boundary, Transport)]
)
def test_transport_mass_balance(name):
    """The integral of f over the domain equals the target's mass: its area, or
    the integral of the target density over it."""
    problem = CATALOGUE[name]
    boundary = transport_of(problem)
    target = boundary.target
    if boundary.density is not None:
        assert isinstance(target, Box)
        mass = _box_integral(target, boundary.density)
    elif isinstance(target, Box):
        mass = np.prod(np.subtract(target.hi, target.lo))
    else:
        assert isinstance(target, Ellipse)
        mass = np.pi * np.prod(target.semi_axes)
    domain = problem.domain
    if isinstance(domain, Box):
        integral = _box_integral(domain, f_of_x(problem))
    else:
        assert isinstance(domain, Disk) and domain.center == (0.0, 0.0)
        nodes, weights = np.polynomial.legendre.leggauss(200)
        r = (nodes + 1) / 2 * domain.radius
        t = np.linspace(0.0, 2 * np.pi, 400, endpoint=False)
        rr, tt = np.meshgrid(r, t, indexing="ij")
        p = np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1)
        w = (weights * domain.radius / 2 * r)[:, None] * (2 * np.pi / len(t))
        integral = np.sum(w * f_of_x(problem)(p))
    assert integral == pytest.approx(mass, rel=1e-10)


# The Gaussian transports T14, T15a and T15b (Caboussat-Peruso 2025, Sections
# 4.4 to 4.6; Caboussat-Leclercq-Peruso 2026, eqs. (7.1) and (7.2)). Their
# normalising constants by hand, with
# m(a, v) = int_0^1 exp(-(t - a)^2 / (2 v)) dt
#         = sqrt(pi v / 2) (erf((1 - a) / sqrt(2 v)) + erf(a / sqrt(2 v))):
# c1 = 1 / (m(1/4, 1/4) m(3/4, 1/4))
#    = 8 / (pi (erf(3 / (2 sqrt 2)) + erf(1 / (2 sqrt 2)))^2),
# c2 = 1 / (m(1/2, 1/4) (m(1/5, 1/64) + m(4/5, 1/64)))
#    = 8 / (pi erf(1 / sqrt 2) (erf(3.2 sqrt 2) + erf(0.8 sqrt 2))).
_C1 = 8.0 / (np.pi * (erf(3.0 / (2.0 * _SQRT2)) + erf(1.0 / (2.0 * _SQRT2))) ** 2)
_C2 = 8.0 / (np.pi * erf(1.0 / _SQRT2) * (erf(3.2 * _SQRT2) + erf(0.8 * _SQRT2)))
_GAUSSIANS = ("T14", "T15a", "T15b")

# c1 and c2 by mpmath.quad over the square at 30 digits, to 12 significant
# digits (benchmarks/check_gaussian_references.py, the MLflow runs
# diagnostic-constants in maesolvers-catalogue-<problem>).
C1_REFERENCE = 1.63154599017
C2_REFERENCE = 1.97316254030


def test_gaussian_constants_match_an_independent_quadrature():
    np.testing.assert_allclose([_C1, _C2], [C1_REFERENCE, C2_REFERENCE], rtol=1e-11)


GAUSSIAN_SOURCE_VALUES = [
    # T14, sigma^2 = 1/4 about x1 = (1/4, 3/4): c1 at x1, c1 e^(-1/2) at a
    # distance sigma, and c1 e^(-5/4) at the origin, where |x - x1|^2 = 5/8.
    ("T14", (0.25, 0.75), _C1),
    ("T14", (0.75, 0.75), _C1 * np.exp(-0.5)),
    ("T14", (0.25, 0.25), _C1 * np.exp(-0.5)),
    ("T14", (0.0, 0.0), _C1 * np.exp(-1.25)),
    # T15a has T14's source.
    ("T15a", (0.25, 0.75), _C1),
    ("T15a", (1.0, 1.0), _C1 * np.exp(-1.25)),
    # T15b, 1 / (2 sigma_yy^2) = 32 and 1 / (2 sigma_xx^2) = 2: at the lower
    # mode the upper one, 0.6 away, adds e^(-0.36 * 32); halfway between them
    # each gives e^(-0.09 * 32); at (1, 0.8), 1/2 off the axis x1 = 1/2.
    ("T15b", (0.5, 0.2), _C2 * (1.0 + np.exp(-11.52))),
    ("T15b", (0.5, 0.8), _C2 * (1.0 + np.exp(-11.52))),
    ("T15b", (0.5, 0.5), 2.0 * _C2 * np.exp(-2.88)),
    ("T15b", (1.0, 0.8), _C2 * np.exp(-0.5) * (1.0 + np.exp(-11.52))),
    ("T15b", (0.0, 0.0), _C2 * np.exp(-0.5) * (np.exp(-1.28) + np.exp(-20.48))),
]


@pytest.mark.parametrize(("name", "point", "f"), GAUSSIAN_SOURCE_VALUES)
def test_gaussian_source_values(name, point, f):
    assert f_of_x(CATALOGUE[name])(np.array(point)) == pytest.approx(f, rel=1e-13)


@pytest.mark.parametrize(
    ("point", "g"),
    [
        # sigma^2 = 1/4 about y1 = (3/4, 1/4): c1 at y1, c1 e^(-1) at x1,
        # c1 e^(-1/4) at the corner (1, 0), and positive past the square,
        # c1 e^(-25/4) at (-1/2, 3/2), where |y - y1|^2 = 25/8.
        ((0.75, 0.25), _C1),
        ((0.25, 0.75), _C1 * np.exp(-1.0)),
        ((1.0, 0.0), _C1 * np.exp(-0.25)),
        ((-0.5, 1.5), _C1 * np.exp(-6.25)),
        ((2.0, 0.25), _C1 * np.exp(-3.125)),
    ],
)
def test_t15a_target_density_values(point, g):
    density = present(transport_of(CATALOGUE["T15a"]).density)
    assert density(np.array(point)) == pytest.approx(g, rel=1e-13)


def test_gaussian_transports_are_from_the_unit_square_onto_itself():
    square = Box((0.0, 0.0), (1.0, 1.0))
    for name in _GAUSSIANS:
        problem = CATALOGUE[name]
        assert problem.domain == square and transport_of(problem).target == square
        assert (transport_of(problem).density is None) == (name != "T15a")


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_gaussian_densities_have_unit_mass(name):
    problem = CATALOGUE[name]
    square = problem.domain
    assert _box_integral(square, f_of_x(problem)) == pytest.approx(1.0, rel=1e-13)
    density = transport_of(problem).density
    if density is not None:
        assert _box_integral(square, density) == pytest.approx(1.0, rel=1e-13)


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_gaussian_transports_pass_the_library_mass_balance(name):
    check_mass_balance(CATALOGUE[name], rtol=1e-12)


def test_t15a_target_density_is_its_source_turned_about_the_centre():
    problem = CATALOGUE["T15a"]
    density = present(transport_of(problem).density)
    p = np.random.default_rng(5).uniform(-1.0, 2.0, size=(400, 2))
    f = f_of_x(problem)
    np.testing.assert_allclose(density(p), f(1.0 - p), rtol=1e-14)
    np.testing.assert_array_equal(f(p), f_of_x(CATALOGUE["T14"])(p))
    assert np.all(density(p) > 0.0)


def test_t15a_density_gradient_is_the_gradient_of_the_density():
    boundary = transport_of(CATALOGUE["T15a"])
    density, gradient = present(boundary.density), present(boundary.density_gradient)
    p = np.random.default_rng(6).uniform(-0.5, 1.5, size=(200, 2))
    np.testing.assert_allclose(gradient(p), _gradient(density, p), rtol=1e-6, atol=1e-9)


def test_t15b_source_is_symmetric_about_the_midlines():
    f = f_of_x(CATALOGUE["T15b"])
    p = np.random.default_rng(7).uniform(0.0, 1.0, size=(400, 2))
    np.testing.assert_allclose(f(p), f(p * [1.0, -1.0] + [0.0, 1.0]), rtol=1e-13)
    np.testing.assert_allclose(f(p), f(p * [-1.0, 1.0] + [1.0, 0.0]), rtol=1e-13)


# The exact solutions of the Gaussian transports (#160). Every density is a
# product of one-dimensional factors, each a sum of Gaussian modes (centre a,
# variance v) with unit mass on [0, 1], so the optimal map is separable: on
# each axis the monotone rearrangement T = G^-1(F) of the source's factor onto
# the target's, F and G their distribution functions, and D^2 u is the
# diagonal of T' = p / q(T), p and q the factors as unit densities. Written
# here from the definitions, through scipy's erf and erfinv, with
# int_0^t exp(-(r - a)^2 / (2 v)) dr
#     = sqrt(pi v / 2) (erf((t - a) / sqrt(2 v)) + erf(a / sqrt(2 v))).
GAUSSIAN_FACTORS = {
    # name: (the source's factors along x1 and x2, the target's or None for
    # the uniform density)
    "T14": ((((0.25, 0.25),), ((0.75, 0.25),)), None),
    "T15a": (
        (((0.25, 0.25),), ((0.75, 0.25),)),
        (((0.75, 0.25),), ((0.25, 0.25),)),
    ),
    "T15b": ((((0.5, 0.25),), ((0.2, 1.0 / 64.0), (0.8, 1.0 / 64.0))), None),
}


def _modes_mass(t, modes):
    """Integral over ``[0, t]`` of ``sum exp(-(r - a)^2 / (2 v))`` over the modes."""
    return sum(
        np.sqrt(np.pi * v / 2.0)
        * (erf((t - a) / np.sqrt(2.0 * v)) + erf(a / np.sqrt(2.0 * v)))
        for a, v in modes
    )


def _modes_density(t, modes):
    """The factor of the modes as a unit density on ``[0, 1]``."""
    gaussians = sum(np.exp(-((t - a) ** 2) / (2.0 * v)) for a, v in modes)
    return gaussians / _modes_mass(1.0, modes)


def _gaussian_map(name, x):
    """``grad u = (T1(x1), T2(x2))``, with ``G^-1`` for one mode b through erfinv."""
    source, target = GAUSSIAN_FACTORS[name]
    out = []
    for axis in (0, 1):
        level = _modes_mass(x[..., axis], source[axis]) / _modes_mass(1.0, source[axis])
        if target is None:
            out.append(level)
            continue
        ((b, v),) = target[axis]
        s = np.sqrt(2.0 * v)
        total = erf((1.0 - b) / s) + erf(b / s)
        out.append(b + s * erfinv(level * total - erf(b / s)))
    return np.stack(out, axis=-1)


def _gaussian_hessian_diagonal(name, x):
    """The diagonal of ``D^2 u``, ``T_i'(x_i) = p_i(x_i) / q_i(T_i(x_i))``."""
    source, target = GAUSSIAN_FACTORS[name]
    y = _gaussian_map(name, x)
    out = []
    for axis in (0, 1):
        slope = _modes_density(x[..., axis], source[axis])
        if target is not None:
            slope = slope / _modes_density(y[..., axis], target[axis])
        out.append(slope)
    return np.stack(out, axis=-1)


def _square_points(rng, count=200):
    """Random points of the unit square, and as many on its sides."""
    square = Box((0.0, 0.0), (1.0, 1.0))
    inside = rng.uniform(0.0, 1.0, size=(count, 2))
    return np.concatenate([inside, _boundary_points(square, rng, count)])


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_gaussian_exact_gradient_is_the_separable_map(name):
    p = _square_points(np.random.default_rng(8))
    grad = _gradient(present(CATALOGUE[name].exact), p)
    np.testing.assert_allclose(grad, _gaussian_map(name, p), rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_gaussian_exact_hessian_is_the_diagonal_of_the_map_derivatives(name):
    p = _square_points(np.random.default_rng(9))
    hess = _hessian(present(CATALOGUE[name].exact), p)
    diagonal = np.diagonal(hess, axis1=-2, axis2=-1)
    np.testing.assert_allclose(diagonal, _gaussian_hessian_diagonal(name, p), rtol=1e-5)
    np.testing.assert_allclose(hess[:, 0, 1], 0.0, atol=1e-6)


def _rectangle_masses(density, corners, count=64):
    """Integral of ``density`` over ``[0, c1] x [0, c2]`` for each corner ``c``.

    By the tensor Gauss-Legendre rule; ``corners`` has shape (M, 2).
    """
    nodes, weights = np.polynomial.legendre.leggauss(count)
    s = (nodes + 1.0) / 2.0
    x = corners[:, None, None, 0] * s[None, :, None]
    y = corners[:, None, None, 1] * s[None, None, :]
    p = np.stack(np.broadcast_arrays(x, y), axis=-1)
    w = np.outer(weights, weights) / 4.0
    return np.prod(corners, axis=-1) * np.sum(w * density(p), axis=(1, 2))


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_gaussian_exact_map_carries_the_mass_of_each_rectangle(name):
    """The separable map takes ``[0, x1] x [0, x2]`` onto ``[0, y1] x [0, y2]``,
    ``y = grad u(x)``, so the mass of ``f`` on the first is that of ``g`` on
    the second: mass balance at each point, through the problem's own
    densities and the gradient of its exact solution by central differences.
    """
    problem = CATALOGUE[name]
    x = np.random.default_rng(10).uniform(0.0, 1.0, size=(40, 2))
    y = _gradient(present(problem.exact), x)
    density = transport_of(problem).density
    g = density if density is not None else lambda q: np.ones(q.shape[:-1])
    np.testing.assert_allclose(
        _rectangle_masses(f_of_x(problem), x),
        _rectangle_masses(g, y),
        rtol=1e-8,
        atol=1e-10,
    )


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_gaussian_exact_map_takes_each_side_of_the_square_onto_itself(name):
    problem = CATALOGUE[name]
    exact = present(problem.exact)
    b = _boundary_points(problem.domain, np.random.default_rng(11))
    grad = _gradient(exact, b)
    on_side = np.isclose(b, 0.0) | np.isclose(b, 1.0)
    assert np.allclose(grad[on_side], b[on_side], atol=1e-9)
    inside = _gradient(exact, shared_grid(problem.domain, size=101))
    assert np.all((inside >= -1e-9) & (inside <= 1.0 + 1e-9))


# u - u(1/2, 1/2), grad u and the diagonal of D^2 u, by mpmath at 30 digits
# from the definitions alone (F by quadrature of the factor, G^-1 by root
# finding, the potential by quadrature of the map, D^2 u by differentiation
# of the map), to 15 significant digits (benchmarks/check_gaussian_references.py,
# the artifact reference.txt of the MLflow runs diagnostic-exact in
# maesolvers-catalogue-<problem>).
GAUSSIAN_EXACT_REFERENCE = [
    (
        "T14",
        (0.3, 0.7),
        0.00237705721844421,
        (0.37026871197584, 0.62973128802416),
        (1.2709491871524, 1.2709491871524),
    ),
    (
        "T14",
        (0.05, 0.9),
        0.100731552392046,
        (0.0576969761903414, 0.88225339031892),
        (1.17911482983521, 1.22111455671526),
    ),
    (
        "T14",
        (0.9, 0.15),
        0.244912936381862,
        (0.951984261980753, 0.0772625671197452),
        (0.548682138837326, 0.621738316848914),
    ),
    (
        "T14",
        (1.0, 0.0),
        0.337218112324862,
        (1.0, 0.0),
        (0.414685039760404, 0.414685039760404),
    ),
    (
        "T15a",
        (0.3, 0.7),
        -0.0360608296923055,
        (0.485059903336703, 0.514940096663297),
        (1.14497924435372, 1.14497924435372),
    ),
    (
        "T15a",
        (0.05, 0.9),
        0.0129151482356295,
        (0.11725515491213, 0.78935561185103),
        (2.0559377665983, 1.71053972962035),
    ),
    (
        "T15a",
        (0.9, 0.15),
        0.27193517729945,
        (0.958238055816783, 0.0664872622297717),
        (0.468474398619551, 0.520666191349484),
    ),
    (
        "T15a",
        (0.0, 1.0),
        0.0985115991545122,
        (0.0, 1.0),
        (2.71828182845905, 2.71828182845905),
    ),
    (
        "T15b",
        (0.3, 0.7),
        0.0306572231843555,
        (0.272339045202244, 0.612052247474429),
        (1.07888035349861, 1.22651360908183),
    ),
    (
        "T15b",
        (0.05, 0.9),
        0.14643761563428,
        (0.0372129228703597, 0.916919170628294),
        (0.779520566709775, 1.22594751386672),
    ),
    (
        "T15b",
        (0.55, 0.5),
        0.0264597051999753,
        (0.558339607882864, 0.5),
        (1.16290803373696, 0.189543068260717),
    ),
    (
        "T15b",
        (0.9, 0.15),
        0.155141201962652,
        (0.922072706164845, 0.153289700132345),
        (0.84867734481934, 1.55848667146816),
    ),
]


@pytest.mark.parametrize(
    ("name", "point", "u", "gradient", "hessian"), GAUSSIAN_EXACT_REFERENCE
)
def test_gaussian_exact_solutions_match_an_independent_reference(
    name, point, u, gradient, hessian
):
    exact = present(CATALOGUE[name].exact)
    p = np.array([point])
    assert exact(p)[0] - exact(np.array([0.5, 0.5])) == pytest.approx(u, abs=1e-14)
    np.testing.assert_allclose(_gradient(exact, p)[0], gradient, rtol=0.0, atol=1e-9)
    diagonal = np.diagonal(_hessian(exact, p)[0])
    np.testing.assert_allclose(diagonal, hessian, rtol=1e-6)


def test_t15a_exact_solution_is_defined_where_its_map_is():
    """``x1 > -0.100374`` and ``x2 < 1.100374``, where erfinv's argument is in
    ``(-1, 1)`` (the MLflow run diagnostic-quadrature in
    maesolvers-catalogue-T15a, metric map_lower_end); NaN beyond, though the
    points of the quadrature stop short of the point itself. T14's and
    T15b's are defined everywhere."""
    exact = present(CATALOGUE["T15a"].exact)
    inside = np.array([[-0.1003, 0.5], [0.5, 1.1003], [-0.1, 1.1], [3.0, -2.0]])
    assert np.all(np.isfinite(exact(inside)))
    outside = np.array([[-0.1004, 0.5], [0.5, 1.1004], [-0.2, 2.0]])
    assert np.all(np.isnan(exact(outside)))
    p = np.random.default_rng(12).uniform(-3.0, 4.0, size=(400, 2))
    for name in ("T14", "T15b"):
        assert np.all(np.isfinite(present(CATALOGUE[name].exact)(p)))


@pytest.mark.parametrize("name", _GAUSSIANS)
def test_evaluate_reports_errors_on_the_gaussian_transports(name):
    problem = CATALOGUE[name]
    exact = present(problem.exact)

    def hessian(x):
        return np.broadcast_to(np.eye(2), (*np.shape(x)[:-1], 2, 2))

    shifted = evaluate(Result(problem, lambda x: exact(x) + 0.3, hessian=hessian))
    assert shifted["max"] == pytest.approx(0.0, abs=1e-14)
    assert shifted["rms"] == pytest.approx(0.0, abs=1e-14)
    grid = shared_grid(problem.domain)
    smallest = np.min(_gaussian_hessian_diagonal(name, grid))
    assert shifted["eigmin_exact"] == pytest.approx(smallest, rel=1e-5)
    bump = 1e-3 * grid[:, 0] ** 2
    perturbed = evaluate(Result(problem, lambda x: exact(x) + 1e-3 * x[..., 0] ** 2))
    assert perturbed["max"] == pytest.approx(np.max(np.abs(bump - bump.mean())))
    assert perturbed["rms"] == pytest.approx(np.std(bump))


# Observables


def test_t7_reports_u_at_the_origin():
    problem = CATALOGUE["T7"]
    result = Result(problem, lambda x: 0.3 + np.sum(np.asarray(x) ** 2, axis=-1))
    assert evaluate(result) == {"u_origin": pytest.approx(0.3)}


# Every included solver on every catalogue problem: it either solves and
# evaluate reports finite numbers, or it refuses with UnsupportedProblemError.


@pytest.mark.parametrize(
    "solver",
    [FDPoisson(n=8), FDNewton(n=8), FDMultigrid(n=8), FDSemiLagrangian(n=8)],
    ids=repr,
)
@pytest.mark.parametrize("name", list(CATALOGUE))
def test_every_solver_solves_or_refuses_every_problem(solver, name):
    problem = CATALOGUE[name]
    if not solver.supports(problem):
        with pytest.raises(UnsupportedProblemError):
            solver.solve(problem)
        return
    metrics = evaluate(solver.solve(problem))
    assert metrics and all(np.isfinite(v) for v in metrics.values()), metrics
