"""Test problems 2 and 3 of #97: right-hand sides F(x, u, grad u), shared by the tests.

Both have the solution ``u = -sqrt(R^2 - |x|^2)`` of a sphere of radius
``R``, whose Gaussian curvature is ``1 / R^2``: ``grad u = x / (-u)``,
``1 + |grad u|^2 = R^2 / u^2`` and ``det D^2 u = R^2 / u^4``. So in 2D

- test problem 2, prescribed Gaussian curvature: ``F = (1 + |p|^2)^2 / R^2``
  on the unit square, smooth at ``R = 2``, and T2's solution at
  ``R = sqrt 2``, its gradient unbounded at the corner ``(1, 1)``;
- test problem 3, a right-hand side in ``u``: ``F = (-u)^(-4)`` with
  ``R = 1`` on the disk of radius ``0.5`` about the origin, ``F_u > 0``;
- a right-hand side in both, ``F = (1 + |p|^2) / u^2``, for the tests that
  need ``F_u`` and ``F_p`` both nonzero, on the square with ``R = 2``, and on
  the disk and on an ellipse with unequal semi-axes with ``R = 1``; the
  ellipse's bounding box is not square, so ``hx != hy`` on its grid.

They have no T ids yet (``docs/test-set.md`` in the research repository),
so they are not in the catalogue; ``benchmarks/run_equation_forms_rhs.py``
builds the same problems.
"""

import numpy as np

from maesolvers import RHS, Box, Dirichlet, Disk, Ellipse, Problem

SQUARE = Box((0.0, 0.0), (1.0, 1.0))
CAP_DISK = Disk((0.0, 0.0), 0.5)
ELLIPSE = Ellipse((0.1, 0.0), (0.6, 0.25))


def sphere(radius):
    """The solution ``u = -sqrt(R^2 - |x|^2)``."""

    def u(x):
        x = np.asarray(x, dtype=float)
        return -np.sqrt(radius**2 - np.sum(x**2, axis=-1))

    return u


def sphere_gradient(radius):
    """``grad u = x / sqrt(R^2 - |x|^2)``."""

    def p(x):
        x = np.asarray(x, dtype=float)
        return x / np.sqrt(radius**2 - np.sum(x**2, axis=-1, keepdims=True))

    return p


def _square(p):
    return 1.0 + np.sum(p**2, axis=-1)


def curvature_rhs(radius, derivatives=True, torch=False):
    """Test problem 2's ``F = (1 + |p|^2)^2 / R^2``, Gaussian curvature ``1 / R^2``."""

    def function(x, u, p):
        return _square(p) ** 2 / radius**2

    def derivative_p(x, u, p):
        return 4.0 * _square(p)[..., None] * p / radius**2

    def torch_function(x, u, p):
        return (1.0 + p.pow(2).sum(dim=-1)).pow(2) / radius**2

    return RHS(
        function,
        depends={"gradient"},
        derivative_p=derivative_p if derivatives else None,
        torch_function=torch_function if torch else None,
    )


def cap_rhs(derivatives=True, torch=False):
    """Test problem 3's ``F = (-u)^(-4)``, so ``F_u = 4 (-u)^(-5) > 0``."""

    def function(x, u, p):
        return (-u) ** -4.0

    def derivative_u(x, u, p):
        return 4.0 * (-u) ** -5.0

    def torch_function(x, u, p):
        return (-u).pow(-4.0)

    return RHS(
        function,
        depends=("u",),
        derivative_u=derivative_u if derivatives else None,
        torch_function=torch_function if torch else None,
    )


def mixed_rhs(derivatives=True, torch=False):
    """``F = (1 + |p|^2) / u^2``, the sphere's ``det D^2 u`` at any radius."""

    def function(x, u, p):
        return _square(p) / u**2

    def derivative_u(x, u, p):
        return -2.0 * _square(p) / u**3

    def derivative_p(x, u, p):
        return 2.0 * p / (u**2)[..., None]

    def torch_function(x, u, p):
        return (1.0 + p.pow(2).sum(dim=-1)) / u.pow(2)

    return RHS(
        function,
        depends={"u", "gradient"},
        derivative_u=derivative_u if derivatives else None,
        derivative_p=derivative_p if derivatives else None,
        torch_function=torch_function if torch else None,
    )


def rhs_of(problem) -> RHS:
    """Return the RHS of ``problem``."""
    assert isinstance(problem.f, RHS)
    return problem.f


def _problem(name, domain, rhs, radius, note):
    exact = sphere(radius)
    return Problem(name, domain, rhs, Dirichlet(exact), exact=exact, note=note)


CURVATURE = _problem(
    "rhs2",
    SQUARE,
    curvature_rhs(2.0),
    2.0,
    "#97, problem 2 at R = 2: Gaussian curvature 1/4 on the unit square.",
)
"""Test problem 2 at ``R = 2``, with ``F_p`` given."""

CURVATURE_T2 = _problem(
    "rhs2-T2",
    SQUARE,
    curvature_rhs(np.sqrt(2.0)),
    np.sqrt(2.0),
    "#97, problem 2 at R = sqrt 2: T2's solution, F in grad u.",
)
"""Test problem 2 at ``R = sqrt 2``: T2's solution written with ``F(p)``."""

CAP = _problem(
    "rhs3",
    CAP_DISK,
    cap_rhs(),
    1.0,
    "#97, problem 3: F = (-u)^(-4) on the disk of radius 0.5.",
)
"""Test problem 3, with ``F_u`` given."""

MIXED_SQUARE = _problem(
    "rhs-mixed-square",
    SQUARE,
    mixed_rhs(),
    2.0,
    "F = (1 + |p|^2) / u^2 on the unit square, R = 2.",
)
"""``F`` in ``u`` and ``grad u`` on the square."""

MIXED_DISK = _problem(
    "rhs-mixed-disk",
    CAP_DISK,
    mixed_rhs(),
    1.0,
    "F = (1 + |p|^2) / u^2 on the disk of radius 0.5, R = 1.",
)
"""``F`` in ``u`` and ``grad u`` on test problem 3's disk."""

MIXED_ELLIPSE = _problem(
    "rhs-mixed-ellipse",
    ELLIPSE,
    mixed_rhs(),
    1.0,
    "F = (1 + |p|^2) / u^2 on an ellipse with semi-axes 0.6 and 0.25, R = 1.",
)
"""``F`` in ``u`` and ``grad u`` on an ellipse, where ``hx = 2.4 hy``."""
