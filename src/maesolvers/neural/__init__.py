"""Neural solvers: a network, a loss, a sampler and an optimizer on one training loop.

:class:`NeuralSolver` composes the four parts (ADR 0004) and trains them on
the shared loop of ADR 0008, a Lightning ``Trainer`` in float64;
:class:`PenaltyMLP` is the preset for the penalty MLP of Nystrom-Vestberg
2023, :class:`DirichletICNN` for its input convex network (:class:`ICNN`),
:class:`TransportICNN` for the input convex network of Caboussat-Peruso
2025 on a transport problem, :class:`CPINN` for the Cordes-weighted Newton
linearisations of Hu-Jin-Li 2026. A new part subclasses :class:`Network`, :class:`Loss`,
:class:`Sampler` or :class:`Optimizer` as a frozen dataclass;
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
)
from maesolvers.neural.networks import (
    ICNN,
    MLP,
    HardDirichlet,
    IdentityStart,
    Network,
    TransfiniteDirichlet,
)
from maesolvers.neural.optimizers import BFGS, LBFGS, Adam, Optimizer, Switch
from maesolvers.neural.presets import (
    CPINN,
    DirichletICNN,
    PenaltyMLP,
    TransportICNN,
)
from maesolvers.neural.samplers import (
    Collocation,
    Sampler,
    TransportSampler,
    UniformSampler,
    sample_interior,
)
from maesolvers.neural.solver import NeuralSolver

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
    "DirichletICNN",
    "HardDirichlet",
    "HausdorffLoss",
    "IdentityStart",
    "Loss",
    "Network",
    "NeuralSolver",
    "Optimizer",
    "PenaltyLoss",
    "PenaltyMLP",
    "Sampler",
    "Switch",
    "TransfiniteDirichlet",
    "TransportICNN",
    "TransportSampler",
    "UniformSampler",
    "sample_interior",
]
