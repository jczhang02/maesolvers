"""Test problem 1 of #97: a transport problem with a target density, shared by the tests.

The unit square onto itself with the target density ``g(y) = exp(|y|^2 / 2)``
and the solution ``u = |x|^2 / 2 - cos(pi x1) cos(pi x2) / (5 pi^2)``, so
``f = det D^2 u g(grad u)``. The smallest eigenvalue of ``D^2 u`` is 0.8,
and ``grad u`` maps each side of the square onto itself. It has no T id yet
(``docs/test-set.md`` in the research repository), so it is not in the
catalogue; ``benchmarks/run_icnn_density.py`` builds the same problem.
"""

import dataclasses

import numpy as np

from maesolvers import Box, Problem, Transport

SQUARE = Box((0.0, 0.0), (1.0, 1.0))


def exact(x):
    """The solution ``|x|^2 / 2 - cos(pi x1) cos(pi x2) / (5 pi^2)``."""
    x = np.asarray(x, dtype=float)
    wave = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1])
    return 0.5 * np.sum(x**2, axis=-1) - wave / (5.0 * np.pi**2)


def exact_gradient(x):
    """The transport map ``grad u``."""
    x = np.asarray(x, dtype=float)
    s1, c1 = np.sin(np.pi * x[..., 0]), np.cos(np.pi * x[..., 0])
    s2, c2 = np.sin(np.pi * x[..., 1]), np.cos(np.pi * x[..., 1])
    return np.stack(
        [x[..., 0] + s1 * c2 / (5.0 * np.pi), x[..., 1] + c1 * s2 / (5.0 * np.pi)],
        axis=-1,
    )


def density(y):
    """The target density ``g(y) = exp(|y|^2 / 2)``."""
    return np.exp(0.5 * np.sum(np.asarray(y, dtype=float) ** 2, axis=-1))


def density_gradient(y):
    """``grad g(y) = y g(y)``."""
    y = np.asarray(y, dtype=float)
    return y * density(y)[..., None]


def source(x):
    """The source density ``f = det D^2 u g(grad u)``."""
    x = np.asarray(x, dtype=float)
    c = np.cos(np.pi * x[..., 0]) * np.cos(np.pi * x[..., 1]) / 5.0
    s = np.sin(np.pi * x[..., 0]) * np.sin(np.pi * x[..., 1]) / 5.0
    return ((1.0 + c) ** 2 - s**2) * density(exact_gradient(x))


DENSITY = Problem(
    "density1",
    SQUARE,
    source,
    Transport(SQUARE, density=density),
    exact=exact,
    note="#97, problem 1: the unit square onto itself, g(y) = exp(|y|^2 / 2).",
)
"""Test problem 1, with ``grad g`` by central differences."""

DENSITY_WITH_GRADIENT = dataclasses.replace(
    DENSITY,
    boundary=Transport(SQUARE, density=density, density_gradient=density_gradient),
)
"""Test problem 1 with the exact ``grad g``."""

UNIFORM = dataclasses.replace(
    DENSITY, name="density1-uniform", boundary=Transport(SQUARE)
)
"""The same ``f`` with the uniform target density: out of mass balance."""
