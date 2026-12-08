"""The minimal one-shot solver of #79: one class, one hook.

``tests/test_solver.py`` solves and evaluates it, and ``tests/test_cli.py``
builds it from its ``class_path``, ``one_shot.ExactSpline``, through
``from_config`` and ``maesolvers solve --solver``; ``tests`` is on the import
path under pytest.
"""

from dataclasses import dataclass
from typing import ClassVar

from maesolvers import Box, BoxGrid, Dirichlet, Solution, Solver


@dataclass(frozen=True, kw_only=True)
class ExactSpline(Solver):
    """The cubic spline through the exact solution at the nodes of n cells per side."""

    domains: ClassVar = (Box,)
    boundaries: ClassVar = (Dirichlet,)

    n: int = 8

    def finalize(self, problem, context, state):
        assert problem.exact is not None
        grid = BoxGrid(problem.domain, self.n)
        values = problem.exact(grid.nodes)
        return Solution(
            u=grid.interpolant(values, 3),
            nodes=grid.nodes,
            values=values,
            interior=grid.interior,
        )
