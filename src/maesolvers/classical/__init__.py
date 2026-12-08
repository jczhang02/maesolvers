"""Classical solvers: a finite-difference scheme composed with an iteration (ADR 0004).

``Newton(scheme=Standard9(n=64))`` and ``PoissonIteration(scheme=...)`` are
the parts; :class:`FDNewton` and :class:`FDPoisson` are the presets for the
standard 9-point scheme, :class:`FDMonotone` for the monotone wide-stencil
scheme :class:`Monotone17`, :class:`FDHybrid` for the hybrid scheme
:class:`Hybrid` that averages the two, :class:`FDFiltered` for the
filtered scheme :class:`Filtered`, which filters one with the other,
:class:`FDMultigrid` for the standard scheme on a 2D or 3D box
:class:`StandardBox` under the full multigrid iteration :class:`Multigrid`,
:class:`FDTransport` for :class:`SecondBoundary`, the transport problem with
its boundary condition on a square grid, :class:`FDMixed` for the monotone
mixed scheme :class:`MixedHJB` of Chen-Wan-Lin 2018, solved by
:class:`PolicyIteration`, :class:`FDSemiLagrangian` for the
semi-Lagrangian scheme :class:`SemiLagrangian` under Howard's algorithm
:class:`Howard`, and :class:`FDMALBR` for the MA-LBR scheme :class:`MALBR`
of Benamou-Collino-Mirebeau 2016 under :class:`Newton`, its stencil refined
by lattice basis reduction (the paper's own solver is
:class:`PositiveNewton` from :class:`ConvexExtension`), and
:class:`OlikerPrussnerNewton` for the geometric discretisation
:class:`OlikerPrussner` of Oliker-Prussner 1988, the measure of the
subdifferential at unstructured nodes, under
:class:`SweepNewton`, Newton's method that falls back on the runs of local
solves :class:`NodalSweep`, and :class:`FDMeshfree` for the meshfree monotone
scheme :class:`Meshfree` of Froese 2017 on a point cloud, with the
prescribed Gaussian curvature equation, under :class:`Newton`. A new scheme
subclasses :class:`Scheme`, a new iteration :class:`SchemeIteration`;
:class:`BoxGrid` is the grid of ``n`` cells per
side over a box in any dimension, with its operators in
:mod:`maesolvers.classical.grid`.
Everything here needs numpy and scipy only.
"""

from maesolvers.classical.filtered import Filtered
from maesolvers.classical.grid import BoxGrid
from maesolvers.classical.hybrid import Hybrid
from maesolvers.classical.iterations import (
    ConvexExtension,
    Howard,
    Newton,
    NodalSweep,
    PoissonIteration,
    PolicyIteration,
    PositiveNewton,
    SchemeIteration,
    SweepNewton,
)
from maesolvers.classical.malbr import MALBR
from maesolvers.classical.meshfree import Meshfree
from maesolvers.classical.mixed import MixedHJB
from maesolvers.classical.monotone import Monotone17
from maesolvers.classical.multigrid import Multigrid
from maesolvers.classical.oliker_prussner import OlikerPrussner
from maesolvers.classical.presets import (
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
from maesolvers.classical.schemes import Scheme, Standard9
from maesolvers.classical.second_boundary import SecondBoundary
from maesolvers.classical.semilagrangian import SemiLagrangian
from maesolvers.classical.standard_box import StandardBox

__all__ = [
    "FDMALBR",
    "MALBR",
    "BoxGrid",
    "ConvexExtension",
    "FDFiltered",
    "FDHybrid",
    "FDMeshfree",
    "FDMixed",
    "FDMonotone",
    "FDMultigrid",
    "FDNewton",
    "FDPoisson",
    "FDSemiLagrangian",
    "FDTransport",
    "Filtered",
    "Howard",
    "Hybrid",
    "Meshfree",
    "MixedHJB",
    "Monotone17",
    "Multigrid",
    "Newton",
    "NodalSweep",
    "OlikerPrussner",
    "OlikerPrussnerNewton",
    "PoissonIteration",
    "PolicyIteration",
    "PositiveNewton",
    "Scheme",
    "SchemeIteration",
    "SecondBoundary",
    "SemiLagrangian",
    "Standard9",
    "StandardBox",
    "SweepNewton",
]
