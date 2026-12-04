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
from typing import Any

import numpy as np

from maesolvers.core._params import integer
from maesolvers.core.callbacks import Callback
from maesolvers.core.problem import Problem
from maesolvers.core.solver import Trace, check_part
from maesolvers.neural.losses import Batch, Loss
from maesolvers.neural.optimizers import Optimizer, Switch
from maesolvers.neural.projections import Projection
from maesolvers.neural.samplers import Resampler
from maesolvers.neural.solver import NeuralSolver, _Context, _Trained

_RESAMPLING_STREAM = 1
"""Second word of the seed of the resampling generator, apart from the collocation's."""


@dataclass(frozen=True, eq=False)
class _Split(_Trained):
    """The state :meth:`SplittingSolver.run` returns: also the data of the last training."""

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
    stopping tests, and has ``epochs`` epochs: ``pretrain`` takes one step
    per epoch first, then ``optimizer`` takes ``epoch_steps`` steps per
    epoch for the last ``refine_epochs`` epochs of the first training,
    falling linearly (rounded down, integers) to ``last_refine_epochs`` in
    the last; ``pretrain`` and ``optimizer`` start afresh in each training.
    With a ``resampler``, the interior points of each iteration's training
    start as the sampler drew them and are redrawn before every epoch the
    resampler's :meth:`~maesolvers.neural.samplers.Resampler.due` names
    (an epoch of ``optimizer`` counts once), from the local loss density
    ``|D^2 u - P^n|^2`` of the network being trained, ``P^n`` projected
    anew at the new points from the frozen ``u^n``, with the quadrature
    weights in ``batch.weights``; the start trains on the sampler's
    points. The boundary points never change. The resampling draws from
    its own generator, seeded from ``seed``.

    The iteration count is fixed, as in the paper: there is no convergence
    test of the splitting, so ``Result.info["stop"]`` is ``"max_steps"``
    after the last iteration, or ``"diverged"`` when a training's loss
    stopped being finite, which ends the solve; ``converged`` is False.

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
    pretrain
        The optimizer of the first epochs of each training, one step per
        epoch, or None for none.
    iterations
        Splitting iterations after the start, at least 1.
    epochs
        Epochs of each training, at least ``refine_epochs`` (with a
        ``pretrain``; without one each training has only its refinement
        epochs).
    refine_epochs, last_refine_epochs
        Epochs of ``optimizer`` in the first training and in the last, each
        at least 0, the first at least the last.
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
    :class:`~maesolvers.neural.solver.NeuralSolver` (``loss_terms`` on the
    data of the last training), ``splitting``: one record per training,
    the start first (iteration 0, with no training when ``start`` is None),
    with ``iteration``, ``steps`` (the steps that updated the network),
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
    pretrain: Optimizer | None = None
    iterations: int = 16
    epochs: int = 200
    refine_epochs: int = 70
    last_refine_epochs: int = 4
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
        for key, minimum in (
            ("iterations", 1),
            ("epochs", 1),
            ("refine_epochs", 0),
            ("last_refine_epochs", 0),
            ("epoch_steps", 1),
        ):
            object.__setattr__(self, key, integer(key, getattr(self, key), minimum))
        if self.last_refine_epochs > self.refine_epochs:
            raise ValueError(
                f"last_refine_epochs ({self.last_refine_epochs}) must not exceed "
                f"refine_epochs ({self.refine_epochs})"
            )
        if self.pretrain is not None and self.epochs < self.refine_epochs:
            raise ValueError(
                f"epochs ({self.epochs}) must be at least refine_epochs "
                f"({self.refine_epochs})"
            )
        object.__setattr__(self, "max_steps", max(1, sum(self.budgets())))
        super().__post_init__()

    def refinement(self, stage: int) -> int:
        """Return the epochs of ``optimizer`` in a training: 0 is the start, ``n`` iteration ``n``.

        Parameters
        ----------
        stage
            From 0 to ``iterations``.

        Returns
        -------
        int
            ``refine_epochs - (refine_epochs - last_refine_epochs) * stage //
            iterations``.
        """
        drop = self.refine_epochs - self.last_refine_epochs
        return self.refine_epochs - drop * stage // self.iterations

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
        return 0 if self.pretrain is None else self.epochs - self.refinement(stage)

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
        batch = base

        def record(stage: int, module: Any) -> None:
            records.append(
                {
                    "iteration": stage,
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
            batch = module.data.to("cpu")
        state = _Split(model.cpu(), stop, device, threads, batch)
        return Trace(
            state, len(history), False, tuple(history), info={"splitting": records}
        )

    def _target(
        self, problem: Problem, frozen: Any
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return ``P^n`` at any interior points: the projected Hessians of the frozen ``u^n``."""

        def target(points: np.ndarray) -> np.ndarray:
            return self.projection(_hessians(frozen, points), problem.f(points))

        return target

    def _refresher(
        self,
        problem: Problem,
        stage: int,
        base: Batch,
        target: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
    ) -> Callable[[Any, int], Batch | None]:
        """Return the data refresh of one iteration's training, for the training loop."""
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
            return dataclasses.replace(
                base,
                interior=_tensor(points),
                f=_tensor(problem.f(points)),
                hessian_target=_tensor(target(points)),
                weights=_tensor(weights),
            )

        return refresh

    def _final_terms(
        self, model: Any, context: _Context, state: _Trained
    ) -> "dict[str, Any]":
        """Return the loss terms on the data of the last training."""
        assert isinstance(state, _Split)
        return self.loss(model, state.batch)
