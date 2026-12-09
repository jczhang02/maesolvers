"""Presets: named neural solvers for the parts of a source paper.

A preset (ADR 0004) is a :class:`~maesolvers.neural.solver.NeuralSolver`
whose parts are built from flat parameters, so the simple call
``PenaltyMLP().solve(problem)`` stays and its
:attr:`~maesolvers.core.solver.Solver.hparams` stay flat. The presets are
what :data:`maesolvers.registry.SOLVERS` and the comparison tables list, and
like every preset they declare their support on the class.
"""

# No `from __future__ import annotations` here: jsonargparse reads the field
# types (ADR 0005); see maesolvers.classical.iterations.

from dataclasses import dataclass, field
from typing import ClassVar

from maesolvers.core._params import integer, positive
from maesolvers.core.boundary import Dirichlet, Transport
from maesolvers.core.domains import (
    Box,
    ConvexPolygon,
    CutQuarterDisk,
    Disk,
    DiskUnionSquare,
    Ellipse,
)
from maesolvers.core.problem import Problem
from maesolvers.core.transport import check_mass_balance
from maesolvers.neural.losses import (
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
from maesolvers.neural.projections import MongeAmpereProjection, Projection
from maesolvers.neural.samplers import (
    GridSampler,
    Resampler,
    Sampler,
    TransportSampler,
    UniformSampler,
    VoronoiResampler,
)
from maesolvers.neural.solver import NeuralSolver
from maesolvers.neural.splitting import SplittingSolver


@dataclass(frozen=True, kw_only=True)
class PenaltyMLP(NeuralSolver):
    """The penalty MLP of Nystrom-Vestberg 2023 (Section 3.1, Example 4.1).

    ``PenaltyMLP(width=w, depth=k, convexity_weight=C, interior_points=M,
    boundary_points=K, fit_steps=s, fit_tol=t, ...)`` is ``NeuralSolver``
    with

    - ``network=HardDirichlet(network=MLP(width=w, depth=k,
      activation="sigmoid"), fit_steps=s, fit_tol=t)``: the ansatz
      ``u = G + D N``;
    - ``loss=PenaltyLoss(convexity_weight=C)``: the squared residual summed
      over the interior points plus ``C`` times the mean diagonal penalty;
    - ``sampler=UniformSampler(interior_points=M, boundary_points=K)``;
    - ``optimizer=LBFGS()``.

    The defaults are the parts' defaults, which are the paper's except for
    what the paper does not give: the cap ``fit_steps`` of the fits of
    ``G`` and ``D``, the step budget ``max_steps`` (the 5000 of the paper's
    Example 4.6) and the L-BFGS memory (``docs/methods/penalty_mlp.md``,
    Differences from the paper). The training runs on the CPU unless
    ``accelerator`` says otherwise, so the seed fixes the result on a given
    machine and thread count. The penalty makes the solution convex only in
    2D, so the preset is 2D only; it needs the domain's boundary sampling
    and distance (:class:`~maesolvers.core.domains.BoundarySampling`,
    :class:`~maesolvers.core.domains.BoundaryDistance`).

    Parameters
    ----------
    width, depth
        Units per hidden layer and hidden layers of ``N``, each at least 1
        (10 and 5: 481 parameters).
    convexity_weight
        ``C``, at least 0.
    interior_points, boundary_points
        Collocation points inside the domain (at least 1) and on its
        boundary (at least 1: the ansatz is fitted there).
    fit_steps, fit_tol
        Most L-BFGS iterations of each fit of ``G`` and ``D``, and the
        largest gradient component at which a fit stops.
    max_steps
        Most L-BFGS iterations.
    tol
        Stop when the largest component of the loss gradient is at most this.
    seed
        Seeds the collocation points and the initial networks.
    accelerator
        ``"cpu"``, ``"gpu"`` or ``"auto"`` (a GPU when there is one).
    """

    domains: ClassVar[tuple[type, ...]] = (
        Box,
        Disk,
        CutQuarterDisk,
        DiskUnionSquare,
        ConvexPolygon,
    )
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = (2,)

    network: Network = field(init=False, repr=False)
    loss: Loss = field(init=False, repr=False)
    sampler: Sampler = field(init=False, repr=False)
    optimizer: Optimizer = field(init=False, repr=False)
    width: int = MLP.width
    depth: int = MLP.depth
    convexity_weight: float = PenaltyLoss.convexity_weight
    interior_points: int = UniformSampler.interior_points
    boundary_points: int = UniformSampler.boundary_points
    fit_steps: int = HardDirichlet.fit_steps
    fit_tol: float = HardDirichlet.fit_tol
    max_steps: int = 5000

    def __post_init__(self) -> None:
        boundary_points = integer("boundary_points", self.boundary_points, 1)
        mlp = MLP(width=self.width, depth=self.depth, activation="sigmoid")
        network = HardDirichlet(
            network=mlp, fit_steps=self.fit_steps, fit_tol=self.fit_tol
        )
        loss = PenaltyLoss(convexity_weight=self.convexity_weight)
        sampler = UniformSampler(
            interior_points=self.interior_points, boundary_points=boundary_points
        )
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "sampler", sampler)
        object.__setattr__(self, "optimizer", LBFGS())
        object.__setattr__(self, "width", mlp.width)
        object.__setattr__(self, "depth", mlp.depth)
        object.__setattr__(self, "convexity_weight", loss.convexity_weight)
        object.__setattr__(self, "interior_points", sampler.interior_points)
        object.__setattr__(self, "boundary_points", sampler.boundary_points)
        object.__setattr__(self, "fit_steps", network.fit_steps)
        object.__setattr__(self, "fit_tol", network.fit_tol)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class DirichletICNN(NeuralSolver):
    """The input convex network of Nystrom-Vestberg 2023 (Section 3.2, Example 4.2).

    ``DirichletICNN(width=w, depth=k, boundary_weight=C, interior_points=M,
    boundary_points=K, ...)`` is ``NeuralSolver`` with

    - ``network=ICNN(width=w, depth=k)``: convex by construction, so the
      loss needs no convexity term;
    - ``loss=PenaltyLoss(convexity_weight=0, boundary_weight=C,
      equation_at_boundary=True)``: the squared residual summed over the
      interior and the boundary points plus ``C`` times the mean squared
      boundary misfit, eq. (3.8) as Example 4.2 uses it;
    - ``sampler=UniformSampler(interior_points=M, boundary_points=K)``;
    - ``optimizer=BFGS()``: dense BFGS, as the paper's SciPy BFGS.

    The defaults are the paper's (5 x 10 softplus, 563 parameters in 2D,
    ``C = 100``, 3000 and 400 points), except for what it does not give: the
    step budget ``max_steps`` is the "at most 10,000 iterations" of its
    Example 4.6, and ``init_std`` is 1 (``docs/methods/icnn.md``,
    Differences from the paper). Nothing in the
    composition depends on the dimension, so the preset takes a Dirichlet
    problem in any dimension on a domain that samples its boundary
    (:class:`~maesolvers.core.domains.BoundarySampling`). The training runs
    on the CPU unless ``accelerator`` says otherwise.

    Parameters
    ----------
    width, depth
        Units per hidden layer and hidden layers of the network, each at
        least 1.
    init_std
        Standard deviation of the initial parameters of the network,
        positive.
    boundary_weight
        ``C``, the weight of the boundary misfit, positive: with no ansatz
        to meet the boundary condition, this term alone imposes it.
    interior_points, boundary_points
        Collocation points inside the domain (at least 1) and on its
        boundary (at least 1: the boundary condition is imposed there).
    max_steps
        Most training steps, one BFGS iteration each.
    tol
        Stop when the largest component of the loss gradient is at most this.
    seed
        Seeds the collocation points and the initial network.
    accelerator
        ``"cpu"``, ``"gpu"`` or ``"auto"`` (a GPU when there is one).
    """

    domains: ClassVar[tuple[type, ...]] = (
        Box,
        Disk,
        Ellipse,
        CutQuarterDisk,
        DiskUnionSquare,
        ConvexPolygon,
    )
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = None

    network: Network = field(init=False, repr=False)
    loss: Loss = field(init=False, repr=False)
    sampler: Sampler = field(init=False, repr=False)
    optimizer: Optimizer = field(init=False, repr=False)
    width: int = ICNN.width
    depth: int = ICNN.depth
    init_std: float = ICNN.init_std
    boundary_weight: float = 100.0
    interior_points: int = UniformSampler.interior_points
    boundary_points: int = UniformSampler.boundary_points
    max_steps: int = 10_000

    def __post_init__(self) -> None:
        boundary_points = integer("boundary_points", self.boundary_points, 1)
        network = ICNN(width=self.width, depth=self.depth, init_std=self.init_std)
        loss = PenaltyLoss(
            convexity_weight=0.0,
            boundary_weight=positive("boundary_weight", self.boundary_weight),
            equation_at_boundary=True,
        )
        sampler = UniformSampler(
            interior_points=self.interior_points, boundary_points=boundary_points
        )
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "sampler", sampler)
        object.__setattr__(self, "optimizer", BFGS())
        object.__setattr__(self, "width", network.width)
        object.__setattr__(self, "depth", network.depth)
        object.__setattr__(self, "init_std", network.init_std)
        object.__setattr__(self, "boundary_weight", loss.boundary_weight)
        object.__setattr__(self, "interior_points", sampler.interior_points)
        object.__setattr__(self, "boundary_points", sampler.boundary_points)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class DirichletKAN(NeuralSolver):
    """The Legendre-KAN of Hu-Jin-Li 2025 on a 2D Dirichlet problem (Example 4.1, Table 4.1).

    ``DirichletKAN(width=w, depth=k, degree=n, equation_weight=lam,
    points_per_side=p, lr=r, ...)`` is ``NeuralSolver`` with

    - ``network=LegendreKAN(width=w, depth=k, degree=n)``: a KAN whose edge
      functions are Legendre series of degree ``n`` of the inputs mapped
      into ``(-1, 1)`` by ``tanh``;
    - ``loss=PINNLoss(equation_weight=lam, boundary_weight=1)``: ``lam``
      times the mean squared residual plus the mean squared boundary misfit,
      eq. (3.7);
    - ``sampler=GridSampler(points_per_side=p)``: the ``p x p`` closed grid,
      its nodes on the sides the boundary points, the lattice of the
      paper's Figure 3.1, where its Section 3.2 says random points;
    - ``optimizer=Adam(lr=r)``, one full-batch step per training step (the
      paper's "epoch").

    The defaults are Table 4.1's: 2 hidden layers of 8 units, degree 6 (616
    parameters), ``lambda = 1e-5``, ``100 x 100`` points, learning rate
    0.01, and the 10000 epochs of Table 4.2. The paper gives no
    initialisation, no Adam setting beyond the learning rate and no
    stopping test: the coefficients start as
    :class:`~maesolvers.neural.networks.LegendreKAN` says, Adam keeps
    torch's other defaults, and ``tol`` is so small that the training runs
    its ``max_steps``, as the paper trains a fixed number of epochs. The
    paper's adaptive sampling (Section 3.3) is left out: it picks points by
    their error against the exact solution, and the paper gives none of
    its settings (``docs/methods/kan.md``, Known limits).

    Table 4.1 gives the settings of a 2D example, so the preset is 2D, on a
    box; the network and the loss take any dimension, and the paper's 3D and
    4D examples (Tables 4.7 and 4.8) are the composed ``NeuralSolver`` with
    the same parts and a grid of their sizes (``benchmarks/kan.md``). The
    training runs on the CPU unless ``accelerator`` says otherwise.

    Parameters
    ----------
    width, depth
        Units per hidden layer and hidden layers of the network, each at
        least 1.
    degree
        The highest degree of the Legendre series, at least 0.
    equation_weight
        ``lambda``, the weight of the mean squared residual, positive.
    points_per_side
        Grid nodes on each side of the box, at least 3.
    lr
        Learning rate of Adam, positive.
    max_steps
        Most training steps, one Adam step each.
    tol
        Stop when the largest component of the loss gradient is at most this.
    seed
        Seeds the initial network; the grid is the same for every seed.
    accelerator
        ``"cpu"``, ``"gpu"`` or ``"auto"`` (a GPU when there is one).
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = (2,)

    network: Network = field(init=False, repr=False)
    loss: Loss = field(init=False, repr=False)
    sampler: Sampler = field(init=False, repr=False)
    optimizer: Optimizer = field(init=False, repr=False)
    width: int = LegendreKAN.width
    depth: int = LegendreKAN.depth
    degree: int = LegendreKAN.degree
    equation_weight: float = 1e-5
    points_per_side: int = GridSampler.points_per_side
    lr: float = 0.01
    max_steps: int = 10_000
    tol: float = 1e-12

    def __post_init__(self) -> None:
        network = LegendreKAN(width=self.width, depth=self.depth, degree=self.degree)
        loss = PINNLoss(equation_weight=self.equation_weight, boundary_weight=1.0)
        sampler = GridSampler(points_per_side=self.points_per_side)
        adam = Adam(lr=self.lr)
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "sampler", sampler)
        object.__setattr__(self, "optimizer", adam)
        object.__setattr__(self, "width", network.width)
        object.__setattr__(self, "depth", network.depth)
        object.__setattr__(self, "degree", network.degree)
        object.__setattr__(self, "equation_weight", loss.equation_weight)
        object.__setattr__(self, "points_per_side", sampler.points_per_side)
        object.__setattr__(self, "lr", adam.lr)
        super().__post_init__()

    def supports(self, problem: Problem) -> bool:
        """Whether the parts support the problem and it is 2D.

        The parts take a Dirichlet problem on a box in any dimension; the
        preset's defaults are those of a 2D example.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return super().supports(problem) and problem.dim == 2


class _TransportPreset(NeuralSolver):
    """The support and the mass check shared by the transport presets.

    Not a solver of its own (it has no parts): a preset subclasses it and
    adds its fields under its own dataclass decorator.
    """

    domains: ClassVar[tuple[type, ...]] = (Box, Disk, Ellipse)
    boundaries: ClassVar[tuple[type, ...]] = (Transport,)
    dims: ClassVar[tuple[int, ...] | None] = None

    def supports(self, problem: Problem) -> bool:
        """Whether the parts support the problem and its domain and target are in ``domains``.

        The class's ``domains`` are the sets whose mass :meth:`check` can
        compute; the parts alone would also take a ``CutQuarterDisk``.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        boundary = problem.boundary
        return (
            super().supports(problem)
            and isinstance(boundary, Transport)
            and isinstance(problem.domain, self.domains)
            and isinstance(boundary.target, self.domains)
        )

    def check(self, problem: Problem) -> None:
        """Raise if the parts do not support the problem or its mass is out of balance.

        Parameters
        ----------
        problem
            The problem to solve.

        Raises
        ------
        UnsupportedProblemError
            If :meth:`supports` is False.
        ValueError
            If the integral of ``f`` over the domain differs from the
            target's mass, its volume or the integral of the target density
            over it, by more than a relative ``1e-3``
            (:func:`~maesolvers.core.transport.check_mass_balance`).
        ImportError
            Without torch or lightning.
        """
        super().check(problem)
        check_mass_balance(problem)


@dataclass(frozen=True, kw_only=True)
class TransportICNN(_TransportPreset):
    """The convex PINN of Caboussat-Peruso 2025: an input convex network on a transport problem.

    ``TransportICNN(width=w, depth=k, init_std=s, fit_steps=n, fit_tol=t,
    boundary_weight=C, interior_points=M, boundary_points=K,
    target_points=L, adam_lr=r, adam_steps=a, ...)`` is ``NeuralSolver``
    with

    - ``network=IdentityStart(network=ICNN(width=w, depth=k, init_std=s),
      fit_steps=n, fit_tol=t)``: convex by construction, and fitted to
      ``grad u = x`` before the training (Section 4.1);
    - ``loss=HausdorffLoss(boundary_weight=C)``: the mean squared residual
      of ``det D^2 u = f / g(grad u)`` plus ``C`` times the Hausdorff-type
      distance between ``grad u`` of the boundary points and the target's
      boundary points, eq. (3.4);
    - ``sampler=TransportSampler(interior_points=M, boundary_points=K,
      target_points=L)``;
    - ``optimizer=Switch(first=Adam(lr=r), then=LBFGS(), after=a)``: Adam
      for ``a`` steps, then L-BFGS with a strong Wolfe line search and step
      1 (Table 1), one iteration per step.

    The defaults are the paper's where it gives them: 4 hidden layers of 10
    softplus units (433 parameters in 2D), ``C = 1``, 800 interior and 800
    boundary points, the switch to L-BFGS after 200 of 2000 steps (Figure
    5; Table 1's 100 epochs of 20 L-BFGS iterations). What it does not
    give is ``docs/methods/icnn.md``'s list: the Adam learning rate, the
    initial parameters, the fit to the identity map, the number of target
    points and the stopping test. ``adam_steps`` at least ``max_steps``
    gives the paper's Adam-only runs (Table 2, "Adam").

    The preset takes a :class:`~maesolvers.core.boundary.Transport`
    problem in any dimension whose domain and target are each a ``Box``,
    a ``Disk`` or an ``Ellipse``: the sets whose boundary the sampler
    draws and whose source and target masses
    :func:`~maesolvers.core.transport.check_mass_balance` computes. Its
    :meth:`supports` is False on another domain or target, such as a
    ``CutQuarterDisk``, on which the composed ``NeuralSolver`` with the
    same parts still runs, with the caller checking the mass. The target
    density may be uniform or a ``Transport.density``, the equation form
    ``target_density`` that ``HausdorffLoss`` declares (ADR 0009): the
    residual is then ``det D^2 u - f / g(grad u)``, the paper's eq. (3.3).
    Its :meth:`check` raises ``ValueError`` when the source mass differs
    from the target's. The training runs on the CPU unless
    ``accelerator`` says otherwise.

    Parameters
    ----------
    width, depth
        Units per hidden layer and hidden layers of the network, each at
        least 1.
    init_std
        Standard deviation of the network's parameters before the fit,
        positive.
    fit_steps, fit_tol
        Most L-BFGS iterations of the fit to the identity map, and the
        largest gradient component at which it stops.
    boundary_weight
        ``C``, the weight of the transport term, positive.
    interior_points, boundary_points, target_points
        Collocation points inside the domain, on its boundary and on the
        target's boundary, each at least 1.
    adam_lr
        Learning rate of Adam, positive.
    adam_steps
        Steps of Adam before L-BFGS, at least 0.
    max_steps
        Most training steps, Adam's and L-BFGS's together.
    tol
        Stop when the largest component of the loss gradient is at most this.
    seed
        Seeds the collocation points and the initial network.
    accelerator
        ``"cpu"``, ``"gpu"`` or ``"auto"`` (a GPU when there is one).
    """

    network: Network = field(init=False, repr=False)
    loss: Loss = field(init=False, repr=False)
    sampler: Sampler = field(init=False, repr=False)
    optimizer: Optimizer = field(init=False, repr=False)
    width: int = ICNN.width
    depth: int = 4
    init_std: float = ICNN.init_std
    fit_steps: int = IdentityStart.fit_steps
    fit_tol: float = IdentityStart.fit_tol
    boundary_weight: float = HausdorffLoss.boundary_weight
    interior_points: int = TransportSampler.interior_points
    boundary_points: int = TransportSampler.boundary_points
    target_points: int = TransportSampler.target_points
    adam_lr: float = Adam.lr
    adam_steps: int = 200
    max_steps: int = 2000
    tol: float = 1e-7

    def __post_init__(self) -> None:
        icnn = ICNN(width=self.width, depth=self.depth, init_std=self.init_std)
        network = IdentityStart(
            network=icnn, fit_steps=self.fit_steps, fit_tol=self.fit_tol
        )
        loss = HausdorffLoss(boundary_weight=self.boundary_weight)
        sampler = TransportSampler(
            interior_points=self.interior_points,
            boundary_points=self.boundary_points,
            target_points=self.target_points,
        )
        adam = Adam(lr=self.adam_lr)
        optimizer = Switch(first=adam, then=LBFGS(), after=self.adam_steps)
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "sampler", sampler)
        object.__setattr__(self, "optimizer", optimizer)
        object.__setattr__(self, "width", icnn.width)
        object.__setattr__(self, "depth", icnn.depth)
        object.__setattr__(self, "init_std", icnn.init_std)
        object.__setattr__(self, "fit_steps", network.fit_steps)
        object.__setattr__(self, "fit_tol", network.fit_tol)
        object.__setattr__(self, "boundary_weight", loss.boundary_weight)
        object.__setattr__(self, "interior_points", sampler.interior_points)
        object.__setattr__(self, "boundary_points", sampler.boundary_points)
        object.__setattr__(self, "target_points", sampler.target_points)
        object.__setattr__(self, "adam_lr", adam.lr)
        object.__setattr__(self, "adam_steps", optimizer.after)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class DeepRitzSplitting(SplittingSolver):
    """The adaptive Deep Ritz splitting of Caboussat-Leclercq-Peruso 2026 on a Dirichlet problem.

    ``DeepRitzSplitting(width=w, depth=k, init_std=s, boundary_weight=C,
    interior_points=M, boundary_points=K, cells=S, every=e, pool=p,
    adam_lr=r, history_size=h, ...)`` is ``SplittingSolver`` with

    - ``network=ICNN(width=w, depth=k, init_std=s)``: convex by
      construction (Section 4.1);
    - ``loss=RitzLoss(boundary_weight=C)``: the Hessian fitted to ``P^n``
      plus ``C`` times the boundary misfit, eq. (4.1);
    - ``sampler=UniformSampler(interior_points=M, boundary_points=K)``;
    - ``optimizer=LBFGS(history_size=h)``: L-BFGS with a strong Wolfe line
      search (Table 1), ``epoch_steps`` iterations per epoch;
    - ``projection=MongeAmpereProjection()``: eq. (2.4) for
      ``det P = f``;
    - ``start=PoissonRitzLoss(boundary_weight=C)``: the Poisson start
      ``Delta u_0 = 2 sqrt f`` of eq. (2.6), by Deep Ritz (Section 5);
    - ``resampler=VoronoiResampler(cells=S, every=e, pool=p)``, or None for
      ``S = 0``, the Deep Ritz method without resampling;
    - ``pretrain=Adam(lr=r)``: Adam before L-BFGS in every training
      (Section 5).

    The defaults are the paper's where it gives them: a 4 x 10 softplus
    input convex network, ``C = 100`` (our reading of its ``lambda``, see
    :class:`~maesolvers.neural.RitzLoss`) and 3000 interior and 300
    boundary points (Section 6.1), L-BFGS with 25 curvature pairs, 20 iterations per
    epoch and the gradient tolerance ``1e-7`` (Table 1), 70 L-BFGS epochs
    in the first trainings and 4 in the later ones (Section 5), and ``S =
    30`` seeds, the smallest of Table 2. What it does not give is read from
    its figures or chosen, and ``docs/methods/deep_ritz_splitting.md``
    lists where each comes from: 25 splitting iterations after the start
    and the epochs of each training, 226 for the start, 192 for each of
    the first six iterations, 135 and 117 for the next two and 110 for
    the rest, 3500 in all (the markers of Figures 3(b), 4 and 8), the fall
    of the L-BFGS epochs placed where the epochs fall, Adam for the epochs
    before L-BFGS, its learning rate, the resampling every 10 epochs
    (arXiv v1, Section 6.1), the pool of the cell volumes and the initial
    parameters. The paper solves 2D problems only, and the projection is
    2D, so the preset takes a 2D Dirichlet problem on a domain that
    samples its boundary
    (:class:`~maesolvers.core.domains.BoundarySampling`). The training
    runs on the CPU unless ``accelerator`` says otherwise.

    Parameters
    ----------
    width, depth
        Units per hidden layer and hidden layers of the network, each at
        least 1.
    init_std
        Standard deviation of the initial parameters of the network,
        positive.
    boundary_weight
        ``C``, the weight of the boundary misfit in the start and in every
        iteration, positive.
    interior_points, boundary_points
        Collocation points inside the domain (at least 1) and on its
        boundary (at least 1).
    cells
        ``S``, the seeds of the adaptive resampling, at least 0; 0 keeps the
        sampler's points.
    every
        Epochs between two resamplings, at least 1.
    pool
        Uniform points that estimate the volumes of the Voronoi cells, at
        least 1.
    target
        The network a resampling projects the target at the new points
        from: ``"frozen"``, the iterate ``u^n`` of eq. (2.4), or ``"live"``,
        the network being trained, a reading the paper does not state
        (``benchmarks/deep_ritz_splitting.md``, Finding 2); with ``cells=0``
        the two give the same solve.
    adam_lr
        Learning rate of Adam, positive.
    history_size
        Curvature pairs of L-BFGS, at least 1.
    iterations, epochs, refine_epochs, epoch_steps
        The schedule of :class:`~maesolvers.neural.splitting.SplittingSolver`.
    tol
        A training stops when the largest component of its loss gradient is
        at most this.
    seed
        Seeds the collocation points, the initial network and the
        resampling.
    accelerator
        ``"cpu"``, ``"gpu"`` or ``"auto"`` (a GPU when there is one).
    """

    domains: ClassVar[tuple[type, ...]] = (
        Box,
        Disk,
        Ellipse,
        CutQuarterDisk,
        DiskUnionSquare,
        ConvexPolygon,
    )
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = (2,)

    network: Network = field(init=False, repr=False)
    loss: Loss = field(init=False, repr=False)
    sampler: Sampler = field(init=False, repr=False)
    optimizer: Optimizer = field(init=False, repr=False)
    projection: Projection = field(init=False, repr=False)
    start: Loss | None = field(init=False, repr=False)
    resampler: Resampler | None = field(init=False, repr=False)
    pretrain: Optimizer | None = field(init=False, repr=False)
    width: int = ICNN.width
    depth: int = 4
    init_std: float = ICNN.init_std
    boundary_weight: float = RitzLoss.boundary_weight
    interior_points: int = UniformSampler.interior_points
    boundary_points: int = 300
    cells: int = VoronoiResampler.cells
    every: int = VoronoiResampler.every
    pool: int = VoronoiResampler.pool
    adam_lr: float = Adam.lr
    history_size: int = 25
    tol: float = 1e-7

    def __post_init__(self) -> None:
        boundary_points = integer("boundary_points", self.boundary_points, 1)
        cells = integer("cells", self.cells, 0)
        network = ICNN(width=self.width, depth=self.depth, init_std=self.init_std)
        loss = RitzLoss(boundary_weight=self.boundary_weight)
        sampler = UniformSampler(
            interior_points=self.interior_points, boundary_points=boundary_points
        )
        optimizer = LBFGS(history_size=self.history_size)
        resampler = VoronoiResampler(
            cells=max(cells, 1), every=self.every, pool=self.pool
        )
        adam = Adam(lr=self.adam_lr)
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "sampler", sampler)
        object.__setattr__(self, "optimizer", optimizer)
        object.__setattr__(self, "projection", MongeAmpereProjection())
        object.__setattr__(
            self, "start", PoissonRitzLoss(boundary_weight=loss.boundary_weight)
        )
        object.__setattr__(self, "resampler", resampler if cells > 0 else None)
        object.__setattr__(self, "pretrain", adam)
        object.__setattr__(self, "width", network.width)
        object.__setattr__(self, "depth", network.depth)
        object.__setattr__(self, "init_std", network.init_std)
        object.__setattr__(self, "boundary_weight", loss.boundary_weight)
        object.__setattr__(self, "interior_points", sampler.interior_points)
        object.__setattr__(self, "boundary_points", sampler.boundary_points)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "every", resampler.every)
        object.__setattr__(self, "pool", resampler.pool)
        object.__setattr__(self, "adam_lr", adam.lr)
        object.__setattr__(self, "history_size", optimizer.history_size)
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class CPINN(NeuralSolver):
    """C-PINN of Hu, Jin and Li 2026: Cordes-weighted Newton linearisations on a PINN.

    The dual-loop C-PINN of arXiv 2604.25606v2 (Sections 3.2 and 4.1,
    Example 4.6) for ``det D^2 u = f`` with Dirichlet data.
    ``CPINN(width=w, depth=k, lift_degree=p, warmup_steps=W,
    newton_steps=E, delta=t, interior_points=M, lr=r, ...)`` is
    ``NeuralSolver`` with

    - ``network=TransfiniteDirichlet(network=MLP(width=w, depth=k,
      activation="silu", init="xavier"), lift_degree=p)``: the hard
      constraint ``u = G + D N`` (eq. (4.1), Table A.1), with ``G`` the
      transfinite interpolation of ``g``;
    - ``loss=CordesLoss(warmup_steps=W, newton_steps=E, delta=t)``: a
      warm-up of ``W`` steps, then a Newton linearisation every ``E``
      steps, each trained on the Cordes loss of eq. (3.7);
    - ``sampler=UniformSampler(interior_points=M, boundary_points=0)``: the
      loss has no boundary term, so no boundary points are drawn;
    - ``optimizer=Adam(lr=r)``: Adam with the paper's ``3e-4``, one
      full-batch step per epoch.

    The paper gives the activation (SiLU), the learning rate, the 10,000
    interior points, ``D`` and the loss. It does not give the network's
    size, its initialization, ``G``, the warm-up, the steps per
    linearisation, ``delta`` or the step budget;
    ``docs/methods/c_pinn.md`` says where each default comes from: 5
    hidden layers of 64 units, the MLP of the same authors on the same
    problem (Hu, Jin and Li 2025, arXiv 2504.05022, Table 4.1); 1000
    warm-up steps and 1000 steps per linearisation, inferred from the
    epochs and Newton iterations of Table 4.8; and 40,000 steps, the cap
    the paper states for its Table 4.1. ``tol`` is so small that only the
    budget ends a run: a small gradient of one frozen linearisation is not
    convergence of the method. The training runs on the CPU unless
    ``accelerator`` says otherwise.

    Parameters
    ----------
    width, depth
        Units per hidden layer and hidden layers of ``N``, each at least 1.
    lift_degree
        Degree of the Chebyshev interpolant of ``g`` on each edge in ``G``,
        at least 1.
    warmup_steps
        Steps of the warm-up, at least 0.
    newton_steps
        Steps per linearisation, at least 1.
    delta
        Added to ``tr(A^2)`` in the Cordes multiplier, positive.
    interior_points
        Collocation points inside the domain, at least 1.
    lr
        Learning rate of Adam, positive.
    max_steps
        Most training steps, the warm-up's included.
    tol
        Stop when the largest component of the loss gradient is at most this.
    seed
        Seeds the collocation points and the initial network.
    accelerator
        ``"cpu"``, ``"gpu"`` or ``"auto"`` (a GPU when there is one).
    """

    domains: ClassVar[tuple[type, ...]] = (Box,)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    dims: ClassVar[tuple[int, ...] | None] = (2,)

    network: Network = field(init=False, repr=False)
    loss: Loss = field(init=False, repr=False)
    sampler: Sampler = field(init=False, repr=False)
    optimizer: Optimizer = field(init=False, repr=False)
    width: int = 64
    depth: int = 5
    lift_degree: int = TransfiniteDirichlet.lift_degree
    warmup_steps: int = CordesLoss.warmup_steps
    newton_steps: int = CordesLoss.newton_steps
    delta: float = CordesLoss.delta
    interior_points: int = 10_000
    lr: float = 3e-4
    max_steps: int = 40_000
    tol: float = 1e-14

    def __post_init__(self) -> None:
        mlp = MLP(width=self.width, depth=self.depth, activation="silu", init="xavier")
        network = TransfiniteDirichlet(network=mlp, lift_degree=self.lift_degree)
        loss = CordesLoss(
            warmup_steps=self.warmup_steps,
            newton_steps=self.newton_steps,
            delta=self.delta,
        )
        sampler = UniformSampler(
            interior_points=self.interior_points, boundary_points=0
        )
        adam = Adam(lr=self.lr)
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "sampler", sampler)
        object.__setattr__(self, "optimizer", adam)
        object.__setattr__(self, "width", mlp.width)
        object.__setattr__(self, "depth", mlp.depth)
        object.__setattr__(self, "lift_degree", network.lift_degree)
        object.__setattr__(self, "warmup_steps", loss.warmup_steps)
        object.__setattr__(self, "newton_steps", loss.newton_steps)
        object.__setattr__(self, "delta", loss.delta)
        object.__setattr__(self, "interior_points", sampler.interior_points)
        object.__setattr__(self, "lr", adam.lr)
        super().__post_init__()
