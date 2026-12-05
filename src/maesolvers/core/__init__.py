"""Core types: domains, boundary conditions, problems, results and the solver base.

Everything here needs numpy only. :mod:`maesolvers.metrics` evaluates a
:class:`Result`; the solvers live in :mod:`maesolvers.classical`.
:func:`integer`, :func:`positive`, :func:`nonnegative`, :func:`floats` and
:func:`boolean` check constructor parameters, and :func:`check_part` a part passed to a
solver or to another part, for solvers and parts of your own as for the
shipped ones. :func:`signed_distance`, :func:`support_function`,
:func:`closest_boundary_point`, :func:`volume`, :func:`integrate` and
:func:`check_mass_balance` serve the solvers of transport problems, with the
predicates :func:`knows_support_function` and :func:`can_check_mass_balance`,
and :func:`target_density_gradient` the solvers that handle a target density;
:class:`SupportFunction` lets :func:`support_function` take a target of
your own. :func:`equation_forms` gives a problem's equation forms
(:data:`EQUATION_FORMS`, ADR 0009), which a solver or part handles only if
it declares them in ``forms`` (:class:`DeclaresForms`).
"""

from maesolvers.core._params import boolean, floats, integer, nonnegative, positive
from maesolvers.core.boundary import BoundaryCondition, Dirichlet, Transport
from maesolvers.core.callbacks import Callback
from maesolvers.core.domains import (
    BoundaryDistance,
    BoundarySampling,
    Box,
    ConvexPolygon,
    CutQuarterDisk,
    Disk,
    DiskUnionSquare,
    Domain,
    Ellipse,
    Ellipsoid,
    Field,
    GradientField,
    HessianField,
    SupportFunction,
)
from maesolvers.core.problem import EQUATION_FORMS, Observable, Problem, equation_forms
from maesolvers.core.result import Result
from maesolvers.core.solver import (
    DeclaresForms,
    IterativeSolver,
    Solution,
    Solver,
    Trace,
    UnsupportedProblemError,
    check_part,
)
from maesolvers.core.transport import (
    can_check_mass_balance,
    check_mass_balance,
    closest_boundary_point,
    integrate,
    knows_support_function,
    signed_distance,
    support_function,
    target_density_gradient,
    volume,
)

__all__ = [
    "EQUATION_FORMS",
    "BoundaryCondition",
    "BoundaryDistance",
    "BoundarySampling",
    "Box",
    "Callback",
    "ConvexPolygon",
    "CutQuarterDisk",
    "DeclaresForms",
    "Dirichlet",
    "Disk",
    "DiskUnionSquare",
    "Domain",
    "Ellipse",
    "Ellipsoid",
    "Field",
    "GradientField",
    "HessianField",
    "IterativeSolver",
    "Observable",
    "Problem",
    "Result",
    "Solution",
    "Solver",
    "SupportFunction",
    "Trace",
    "Transport",
    "UnsupportedProblemError",
    "boolean",
    "can_check_mass_balance",
    "check_mass_balance",
    "check_part",
    "closest_boundary_point",
    "equation_forms",
    "floats",
    "integer",
    "integrate",
    "knows_support_function",
    "nonnegative",
    "positive",
    "signed_distance",
    "support_function",
    "target_density_gradient",
    "volume",
]
