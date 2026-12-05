"""Neural solvers: a network, a loss, a sampler and an optimizer on one training loop.

:class:`NeuralSolver` composes the four parts (ADR 0004) and trains them on
the shared loop of ADR 0008, a Lightning ``Trainer`` in float64;
:class:`PenaltyMLP` is the preset for the penalty MLP of Nystrom-Vestberg
2023, :class:`DirichletICNN` for its input convex network (:class:`ICNN`),
:class:`TransportICNN` for the input convex network of Caboussat-Peruso
2025 on a transport problem, :class:`DirichletKAN` for the Legendre-KAN
(:class:`LegendreKAN`) of Hu-Jin-Li 2025, :class:`CPINN` for the
Cordes-weighted Newton linearisations of Hu-Jin-Li 2026. A new part
subclasses :class:`Network`, :class:`Loss`, :class:`Sampler` or
:class:`Optimizer` as a frozen dataclass;
:mod:`maesolvers.neural.functional` holds the torch kernels a loss is built
from.

Importing this package needs numpy only, so the solvers can be configured
and listed without the ``neural`` extra; torch and lightning are imported
when a solve starts, and ``solve`` raises an ImportError that names the
extra without them.
"""

from maesolvers.neural.losses import (
    Batch,
    CordesLoss,
    HausdorffLoss,
    Loss,
    PenaltyLoss,
    PINNLoss,
    PoissonRitzLoss,
    RitzLoss,
)
from maesolvers.neural.networks import (
    ICNN,
    MLP,
    HardDirichlet,
    IdentityStart,
    LegendreKAN,
    Network,
    TransfiniteDirichlet,
)
from maesolvers.neural.optimizers import BFGS, LBFGS, Adam, Optimizer, Switch
from maesolvers.neural.presets import (
    CPINN,
    DeepRitzSplitting,
    DirichletICNN,
    DirichletKAN,
    PenaltyMLP,
    TransportICNN,
)
from maesolvers.neural.projections import (
    MongeAmpereProjection,
    Projection,
    monge_ampere_projection,
)
from maesolvers.neural.samplers import (
    Collocation,
    GridSampler,
    Resampler,
    Sampler,
    TransportSampler,
    UniformSampler,
    VoronoiResampler,
    sample_interior,
)
from maesolvers.neural.solver import NeuralSolver
from maesolvers.neural.splitting import SplittingSolver

__all__ = [
    "BFGS",
    "CPINN",
    "ICNN",
    "LBFGS",
    "MLP",
    "Adam",
    "Batch",
    "Collocation",
    "CordesLoss",
    "DeepRitzSplitting",
    "DirichletICNN",
    "DirichletKAN",
    "GridSampler",
    "HardDirichlet",
    "HausdorffLoss",
    "IdentityStart",
    "LegendreKAN",
    "Loss",
    "MongeAmpereProjection",
    "Network",
    "NeuralSolver",
    "Optimizer",
    "PINNLoss",
    "PenaltyLoss",
    "PenaltyMLP",
    "PoissonRitzLoss",
    "Projection",
    "Resampler",
    "RitzLoss",
    "Sampler",
    "SplittingSolver",
    "Switch",
    "TransfiniteDirichlet",
    "TransportICNN",
    "TransportSampler",
    "UniformSampler",
    "VoronoiResampler",
    "monge_ampere_projection",
    "sample_interior",
]
