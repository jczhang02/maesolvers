"""SplittingSolver: a least-squares splitting whose linear step is a Deep Ritz training.

The method of Caboussat, Leclercq and Peruso 2026 (arXiv 2604.27731): the
Monge-Ampere equation as the constrained least-squares problem of
Caboussat-Glowinski-Sorensen 2013, ``D^2 u = P`` with ``det P = f``, solved
by alternating a local projection (eq. (2.4), a
:class:`~maesolvers.neural.projections.Projection`) and a Deep Ritz
training of the network on the linear problem (eq. (2.5), a
:class:`~maesolvers.neural.losses.RitzLoss`), each training warm-started
from the last and run on the shared training loop of ADR 0008.

The solver and its parts need numpy only until a solve starts; torch and
lightning (the ``neural`` extra) are imported then.
"""

# No `from __future__ import annotations` here: jsonargparse reads the field
# types (ADR 0005); see maesolvers.classical.iterations.

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from maesolvers.core._params import integer
from maesolvers.core.callbacks import Callback
from maesolvers.core.problem import Problem, f_of_x
from maesolvers.core.solver import Trace, check_part
from maesolvers.neural.losses import Batch, Loss
from maesolvers.neural.optimizers import Optimizer, Switch
from maesolvers.neural.projections import Projection
from maesolvers.neural.samplers import Resampler
from maesolvers.neural.solver import NeuralSolver, _Context, _Trained

_RESAMPLING_STREAM = 1
"""Second word of the seed of the resampling generator, apart from the collocation's."""

Target = Literal["frozen", "live"]
"""The network a resampling projects the target from: the frozen ``u^n`` or the live one."""

PAPER_EPOCHS: tuple[int, ...] = (226,) + (192,) * 6 + (135, 117) + (110,) * 17
"""Epochs of the start and of each of the 25 iterations, read from the paper's figures.

The markers of Figures 3(b), 4 and 8 of arXiv 2604.27731v2, one at the end
of every training, sit at epochs 226, 418, ..., 1378 (192 apart), 1513,
1630, then 110 apart to 3500, each to within about 2 epochs
(``benchmarks/deep_ritz_splitting.md``).
"""

PAPER_REFINE_EPOCHS: tuple[int, ...] = (70,) * 7 + (24, 9) + (4,) * 17
"""L-BFGS epochs of each training of :data:`PAPER_EPOCHS`: our reading of Section 5.

The paper's "up to 70 L-BFGS epochs" in the first iterations, "as few as
4" in the later ones; the fall is put where the epochs of
:data:`PAPER_EPOCHS` fall, iterations 7 and 8 in proportion, so that Adam
takes 106 to 122 epochs of every iteration and 156 of the start.
"""


@dataclass(frozen=True, eq=False)
class _Split(_Trained):
    """The state :meth:`SplittingSolver.run` returns, with the last training's loss and data."""

    loss: Loss
    batch: Batch


def _hessians(model: Any, points: np.ndarray) -> np.ndarray:
    """Hessians of ``model`` at numpy points, on the model's device; numpy ``(M, d, d)``."""
    import torch

    from maesolvers.neural import functional

    device = next(model.parameters()).device
    x = torch.tensor(np.array(points, dtype=float), device=device)
    return functional.hessian(model, x, create_graph=False).detach().cpu().numpy()


def _tensor(array: np.ndarray) -> Any:
    """Return ``array`` as a float64 CPU tensor."""
    import torch

    return torch.tensor(np.asarray(array, dtype=float), dtype=torch.float64)


@dataclass(frozen=True, kw_only=True)
class SplittingSolver(NeuralSolver):
    """A least-squares splitting with a Deep Ritz linear step (Caboussat-Leclercq-Peruso 2026).

    The plug-in point for the method: a network, the loss of the linear
    step, a sampler, the optimizers, the local projection, the loss of the
    start and an adaptive resampler, each a part (ADR 0004). A solve
    builds the network, trains it on ``start`` (the Poisson start of eq.
    (2.6); with None the network starts as built, such as
    :class:`~maesolvers.neural.networks.IdentityStart` for a transport
    problem), then makes ``iterations`` splitting iterations; iteration
    ``n``

    1. takes the Hessian of the current network ``u^n`` (a frozen copy) at
       the interior points and projects it, point by point, onto the
       constraint (``P^n``, eq. (2.4));
    2. trains the network, from ``u^n``, on ``loss`` with ``P^n`` as
       ``batch.hessian_target`` (``u^{n+1}``, eq. (2.5) by Deep Ritz,
       eq. (4.1)).

    Every training (the start's and each iteration's) is one call of the
    shared training loop, on the solver's ``tol``, ``accelerator`` and
    stopping tests. Training ``k`` (0 the start, ``n`` iteration ``n``)
    has ``epochs[k]`` epochs, of which ``refine_epochs[k]`` are refinement
    epochs (an integer gives every training the same): ``pretrain`` takes
    one step per epoch first, then ``optimizer`` takes ``epoch_steps``
    steps per refinement epoch; ``pretrain`` and ``optimizer`` start
    afresh in each training. The defaults are the schedule of the paper's
    figures (:data:`PAPER_EPOCHS`, :data:`PAPER_REFINE_EPOCHS`).
    With a ``resampler``, the interior points of each iteration's training
    start as the sampler drew them and are redrawn before every epoch the
    resampler's :meth:`~maesolvers.neural.samplers.Resampler.due` names
    (an epoch of ``optimizer`` counts once), from the local loss density
    ``|D^2 u - P^n|^2`` of the network being trained, with the quadrature
    weights in ``batch.weights``; the start trains on the sampler's
    points. The boundary points never change. The resampling draws from
    its own generator, seeded from ``seed``. ``target`` says which network
    the target at the new points is projected from: ``"frozen"``, ``P^n``
    projected anew there from the frozen ``u^n``, as eq. (2.4) reads, or
    ``"live"``, the projection of the Hessian of the network being trained
    at the moment of the resampling, so that each resampling is also a
    step of the splitting; the loss density that places the points is the
    misfit to ``P^n`` of the frozen ``u^n`` with either.

    The iteration count is fixed, as in the paper: there is no convergence
    test of the splitting, so ``Result.info["stop"]`` is ``"max_steps"``
    after the last iteration, or ``"diverged"`` when a training's loss
    stopped being finite, which ends the solve (the start's included);
    ``converged`` is False.

    Parameters
    ----------
    network, loss, sampler, optimizer, tol, seed, accelerator
        As in :class:`~maesolvers.neural.solver.NeuralSolver`; ``loss``
        reads ``batch.hessian_target``, and ``optimizer`` is the one of the
        refinement epochs.
    projection
        The local step (:class:`~maesolvers.neural.projections.Projection`).
    start
        The loss of the start's training, or None to start from the network
        as built.
    resampler
        The adaptive resampling of the interior points
        (:class:`~maesolvers.neural.samplers.Resampler`), or None to keep
        the sampler's points.
    target
        The network a resampling projects the target at the new points
        from: ``"frozen"`` (``u^n``, eq. (2.4)) or ``"live"`` (the network
        being trained). It acts only at a resampling, so without a
        ``resampler`` the two give the same solve.
    pretrain
        The optimizer of the first epochs of each training, one step per
        epoch, or None for none.
    iterations
        Splitting iterations after the start, at least 1.
    epochs
        Epochs of each training, the start's first: an integer for every
        training, or one integer per training (``iterations + 1``), each at
        least the training's ``refine_epochs`` (with a ``pretrain``;
        without one each training has only its refinement epochs).
    refine_epochs
        Epochs of ``optimizer`` in each training, in the same form, each at
        least 0.
    epoch_steps
        Steps of ``optimizer`` per epoch, at least 1.

    Raises
    ------
    TypeError
        On construction, if a part is a class, not an instance of its base,
        or of a class without its own frozen dataclass decorator and
        keyword-only fields; for a parameter of the wrong type.
    ValueError
        On construction, for a parameter out of range.

    Notes
    -----
    ``max_steps`` is not a parameter here: it is the total step budget of
    the schedule, which :meth:`budgets` gives per training.
    ``Result.info`` holds, besides the fields of
    :class:`~maesolvers.neural.solver.NeuralSolver` (``loss_terms``: the
    loss of the last training on its data), ``splitting``: one record per
    training, the start first (iteration 0, with no training when ``start``
    is None), with ``iteration``, ``epochs`` (the epochs of the schedule up
    to the end of this training, the start's included: the epoch axis of
    the paper's figures), ``steps`` (the steps that updated the network),
    ``stop`` (how that training ended), ``loss`` (the loss at the start of
    its last step, None without a step), ``time`` (seconds since the run
    started, after the training) and ``parameters`` (every parameter of
    the network after it, in the order of ``parameters()``, so that a
    network built like the solver's reloads the iterate). Every step's
    metrics are the loss terms of its training, and the callbacks count
    the steps on across the trainings.
    """

    max_steps: int = field(init=False, repr=False)
    projection: Projection
    start: Loss | None = None
    resampler: Resampler | None = None
    target: Target = "frozen"
    pretrain: Optimizer | None = None
    iterations: int = 25
    epochs: int | tuple[int, ...] = PAPER_EPOCHS
    refine_epochs: int | tuple[int, ...] = PAPER_REFINE_EPOCHS
    epoch_steps: int = 20

    def __post_init__(self) -> None:
        name = type(self).__name__
        check_part(f"{name}.projection", self.projection, Projection)
        if self.start is not None:
            check_part(f"{name}.start", self.start, Loss)
        if self.resampler is not None:
            check_part(f"{name}.resampler", self.resampler, Resampler)
        if self.pretrain is not None:
            check_part(f"{name}.pretrain", self.pretrain, Optimizer)
        if self.target not in ("frozen", "live"):
            raise ValueError(f"target must be 'frozen' or 'live', got {self.target!r}")
        object.__setattr__(
            self, "iterations", integer("iterations", self.iterations, 1)
        )
        object.__setattr__(
            self, "epoch_steps", integer("epoch_steps", self.epoch_steps, 1)
        )
        for key, minimum in (("epochs", 1), ("refine_epochs", 0)):
            object.__setattr__(self, key, self._per_training(key, minimum))
        if self.pretrain is not None:
            for stage in range(self.iterations + 1):
                epochs, refine = self.stage_epochs(stage), self.refinement(stage)
                if epochs < refine:
                    raise ValueError(
                        f"epochs ({epochs}) must be at least refine_epochs "
                        f"({refine}) in training {stage}"
                    )
        object.__setattr__(self, "max_steps", max(1, sum(self.budgets())))
        super().__post_init__()

    def _per_training(self, key: str, minimum: int) -> int | tuple[int, ...]:
        """Check ``epochs`` or ``refine_epochs``: an integer, or one per training."""
        value = getattr(self, key)
        if isinstance(value, (tuple, list)):
            out = tuple(
                integer(f"{key}[{k}]", item, minimum) for k, item in enumerate(value)
            )
            if len(out) != self.iterations + 1:
                raise ValueError(
                    f"{key} has {len(out)} entries, one per training; with "
                    f"iterations={self.iterations} give {self.iterations + 1}, "
                    "or an integer"
                )
            return out
        return integer(key, value, minimum)

    def stage_epochs(self, stage: int) -> int:
        """Return the epochs of a training: 0 is the start, ``n`` iteration ``n``.

        Parameters
        ----------
        stage
            From 0 to ``iterations``.

        Returns
        -------
        int
            ``epochs[stage]``, or ``epochs`` if it is an integer; without a
            ``pretrain``, the training's :meth:`refinement` epochs.
        """
        if self.pretrain is None:
            return self.refinement(stage)
        return self.epochs if isinstance(self.epochs, int) else self.epochs[stage]

    def refinement(self, stage: int) -> int:
        """Return the epochs of ``optimizer`` in a training: 0 is the start, ``n`` iteration ``n``.

        Parameters
        ----------
        stage
            From 0 to ``iterations``.

        Returns
        -------
        int
            ``refine_epochs[stage]``, or ``refine_epochs`` if it is an
            integer.
        """
        refine = self.refine_epochs
        return refine if isinstance(refine, int) else refine[stage]

    def pretraining(self, stage: int) -> int:
        """Return the steps (epochs) of ``pretrain`` in a training; 0 without a ``pretrain``.

        Parameters
        ----------
        stage
            From 0 to ``iterations``.

        Returns
        -------
        int
        """
        return self.stage_epochs(stage) - self.refinement(stage)

    def budgets(self) -> tuple[int, ...]:
        """Return the step budget of every training, the start's first (0 without a start).

        Returns
        -------
        tuple of int
            ``iterations + 1`` budgets: the pretraining steps plus
            ``epoch_steps`` per refinement epoch.
        """
        return tuple(
            0
            if stage == 0 and self.start is None
            else self.pretraining(stage) + self.epoch_steps * self.refinement(stage)
            for stage in range(self.iterations + 1)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether every part supports the problem.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return (
            super().supports(problem)
            and self.projection.supports(problem)
            and (self.start is None or self.start.supports(problem))
            and (self.resampler is None or self.resampler.supports(problem))
        )

    def handled_forms(self) -> frozenset[str]:
        """Return the equation forms the loss, the start and the projection all handle.

        Each of the three decides which equation a solve fits (ADR 0009), so
        the solver handles a form only if every one of them declares it.

        Returns
        -------
        frozenset of str
        """
        forms = self.loss.handled_forms() & self.projection.handled_forms()
        if self.start is not None:
            forms &= self.start.handled_forms()
        return forms

    def _stage_optimizer(self, stage: int) -> Optimizer:
        """Return the optimizer of one training: ``pretrain``, then ``optimizer``."""
        pretraining = self.pretraining(stage)
        if self.pretrain is None or pretraining == 0:
            return self.optimizer
        return Switch(first=self.pretrain, then=self.optimizer, after=pretraining)

    def _resamples(self, stage: int, step: int) -> bool:
        """Tell whether the resampler redraws the points before ``step`` of a training."""
        assert self.resampler is not None
        pretraining = self.pretraining(stage)
        if step <= pretraining:
            epoch = step
        elif (step - pretraining - 1) % self.epoch_steps == 0:
            epoch = pretraining + (step - pretraining - 1) // self.epoch_steps + 1
        else:
            return False  # inside a refinement epoch
        return self.resampler.due(epoch)

    def run(
        self, problem: Problem, context: _Context, callbacks: Sequence[Callback]
    ) -> Trace[_Trained]:
        """Train the start, then make the splitting iterations.

        Parameters
        ----------
        problem
            The problem.
        context
            What :meth:`setup` returned.
        callbacks
            Each gets ``on_step_end`` with the loss terms after every step.

        Returns
        -------
        Trace
            With ``info["splitting"]``, the record of every training.
        """
        import copy
        import time

        import torch
        from torch.nn.utils import parameters_to_vector

        from maesolvers.neural import _training

        threads = torch.get_num_threads()
        clock = time.perf_counter()
        rng = np.random.default_rng([self.seed, _RESAMPLING_STREAM])
        budgets = self.budgets()
        base = self._batch(context)
        model, device = context.model, "cpu"
        history: list[float] = []
        records: list[dict[str, Any]] = []
        stop = "max_steps"
        batch, last = base, self.loss if self.start is None else self.start

        def record(stage: int, module: Any) -> None:
            first = 1 if self.start is None else 0
            records.append(
                {
                    "iteration": stage,
                    "epochs": sum(
                        self.stage_epochs(k) for k in range(first, stage + 1)
                    ),
                    "steps": 0 if module is None else len(module.history),
                    "stop": "none" if module is None else module.stop,
                    "loss": (
                        module.metrics.get("loss")
                        if module is not None and module.metrics
                        else None
                    ),
                    "time": time.perf_counter() - clock,
                    "parameters": parameters_to_vector(model.parameters())
                    .detach()
                    .cpu()
                    .tolist(),
                }
            )

        def train(stage: int, loss: Loss, data: Batch, refresh: Any) -> Any:
            nonlocal model, device, stop
            module, _, device = _training.train(
                self,
                model,
                data,
                callbacks,
                loss=loss,
                optimizer=self._stage_optimizer(stage),
                max_steps=budgets[stage],
                refresh=refresh,
                offset=len(history),
            )
            model = module.model
            history.extend(module.history)
            if module.stop == "diverged":
                stop = "diverged"
            record(stage, module)
            return module

        if self.start is None:
            record(0, None)
        else:
            train(0, self.start, base, None)
        for stage in range(1, self.iterations + 1):
            if stop == "diverged":
                break
            frozen = copy.deepcopy(model).requires_grad_(False)
            target = self._target(problem, frozen)
            batch = dataclasses.replace(
                base, hessian_target=_tensor(target(context.collocation.interior))
            )
            refresh = (
                None
                if self.resampler is None
                else self._refresher(problem, stage, base, target, rng)
            )
            module = train(stage, self.loss, batch, refresh)
            batch, last = module.data.to("cpu"), self.loss
        state = _Split(model.cpu(), stop, device, threads, last, batch)
        return Trace(
            state, len(history), False, tuple(history), info={"splitting": records}
        )

    def _target(
        self, problem: Problem, frozen: Any
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return ``P^n`` at any interior points: the projected Hessians of the frozen ``u^n``."""

        def target(points: np.ndarray) -> np.ndarray:
            return self.projection(_hessians(frozen, points), f_of_x(problem)(points))

        return target

    def _refresher(
        self,
        problem: Problem,
        stage: int,
        base: Batch,
        target: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
    ) -> Callable[[Any, int], Batch | None]:
        """Return the data refresh of one iteration's training, for the training loop.

        ``target`` is ``P^n``, the projection of the frozen ``u^n``. The
        indicator is the misfit to it; the target at the new points is
        ``P^n`` there too, unless :attr:`target` is ``"live"``.
        """
        resampler = self.resampler
        assert resampler is not None
        count = base.interior.shape[0]

        def refresh(model: Any, step: int) -> Batch | None:
            if not self._resamples(stage, step):
                return None

            def indicator(points: np.ndarray) -> np.ndarray:
                misfit = _hessians(model, points) - target(points)
                return np.sum(misfit**2, axis=(-2, -1))

            points, weights = resampler.resample(problem.domain, count, indicator, rng)
            f = f_of_x(problem)(points)
            projected = (
                self.projection(_hessians(model, points), f)
                if self.target == "live"
                else target(points)
            )
            return dataclasses.replace(
                base,
                interior=_tensor(points),
                f=_tensor(f),
                hessian_target=_tensor(projected),
                weights=_tensor(weights),
            )

        return refresh

    def _final_terms(
        self, model: Any, context: _Context, state: _Trained
    ) -> "dict[str, Any]":
        """Return the terms of the last training's loss on its data (the start's if it diverged)."""
        assert isinstance(state, _Split)
        return state.loss(model, state.batch)
