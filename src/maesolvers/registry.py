"""The solvers maesolvers ships, by name.

:data:`SOLVERS` lists the presets (ADR 0004), the names the comparison tables
use. A solver of your own needs no registration: pass it to ``solve``
directly, or name it by its ``class_path`` in a config (ADR 0005).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from maesolvers.classical import (
    FDMALBR,
    FDFiltered,
    FDHybrid,
    FDMeshfree,
    FDMixed,
    FDMonotone,
    FDMultigrid,
    FDNewton,
    FDPoisson,
    FDSemiLagrangian,
    FDTransport,
    OlikerPrussnerNewton,
)
from maesolvers.core.solver import Solver
from maesolvers.fem import (
    FEC0IP,
    FEAugmentedLagrangian,
    FELeastSquares,
    FETwoScale,
    FETwoScaleFiltered,
    FEVanishingMoment,
)
from maesolvers.fem.splines import SplineElement
from maesolvers.neural import (
    CPINN,
    DeepRitzSplitting,
    DirichletICNN,
    DirichletKAN,
    PenaltyMLP,
    TransportICNN,
)

SOLVERS: Mapping[str, type[Solver]] = MappingProxyType(
    {
        cls.__name__: cls
        for cls in (
            FDNewton,
            FDPoisson,
            FDMonotone,
            FDHybrid,
            FDFiltered,
            FDMixed,
            FDMultigrid,
            FDTransport,
            FDSemiLagrangian,
            FDMALBR,
            FETwoScale,
            FEAugmentedLagrangian,
            FELeastSquares,
            SplineElement,
            FEVanishingMoment,
            OlikerPrussnerNewton,
            FEC0IP,
            FDMeshfree,
            FETwoScaleFiltered,
            PenaltyMLP,
            DirichletICNN,
            TransportICNN,
            DirichletKAN,
            DeepRitzSplitting,
            CPINN,
        )
    }
)
"""Every preset by class name, read-only: the classical presets (finite
differences, then finite elements), then the neural ones, each in the order
they were added."""
