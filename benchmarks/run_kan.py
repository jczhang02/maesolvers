"""Regenerate kan_table<k>.csv: the Legendre-KAN of Hu-Jin-Li 2025 on one of its tables.

Trains the network of one table of the paper (arXiv 2504.05022v1, Tables 4.2
to 4.8) on that table's problem, over seeds 0 to 9, and writes the paper's
two errors at every epoch the table prints, next to this file; kan.md reads
the CSVs. The settings of each table are in ``TABLES``: Table 4.1's network,
loss and optimizer everywhere (``DirichletKAN()``'s parts), with the
table's points and epochs. The MLP column of Table 4.2 is the table
``4.2-mlp``: the same loss, points and optimizer with the paper's
``5 x 64`` SiLU MLP (``SiLUMLP``, here only).

The paper's errors (eqs. (4.1), (4.2)) are the max and the mean of
``|u_theta - u|`` over all the training points, interior and boundary. A
loss wrapper (``PaperErrors``) adds them to the logged terms of every step,
without changing the loss, so the terms of step ``e + 1``, taken at the
parameters the step starts from, are the errors after ``e`` updates; the
last epoch's come from the trained network. Each CSV row is one seed at one
printed epoch: ``paper_max`` and ``paper_mean``, and, at the last epoch
only, :func:`~maesolvers.metrics.evaluate` on the shared grid
(``grid_max``, ``grid_rms``, ``nonconvex_fraction``), how the training
stopped and its loss terms.

Two problems are the paper's, not the catalogue's, and carry names of
their own, since a catalogue id is never reused: Table 4.5 is
``T5-unit-square``, T5 on ``(0, 1)^2`` (the catalogue's T5 is on
``(0, 1.5)^2``), and Table 4.6 is ``T4-paper``, which takes the paper's
``u = max(|x - x0|^2 / 2, 0.08)`` as the exact solution, with ``f`` derived
from it (1 outside the circle of radius 0.4, 0 inside) and ``g`` its trace;
the catalogue's T4 is the ``C^1`` Alexandrov solution of the same ``f``
with other boundary data (kan.md, Finding 1).

The tables ``4.2-adaptive`` and ``4.3-adaptive`` are a diagnostic, not
tables of the paper (issue #114, kan.md, Finding 6): Tables 4.2 and 4.3
trained by ``AdaptiveKAN``, which adds interior points where the paper's
``|u_theta - u|`` is largest, as Section 3.3 does, with settings of ours
(``Adaptive``), since the paper gives none. Their CSVs add the errors over
the sampler's points alone (``start_max``, ``start_mean``) next to those
over the grown set (``paper_*``), the number of draws and of added points,
and the load average at the start and end of each seed; their MLflow runs
are named ``diagnostic-adaptive-sampling table <k> seed=<s>``, and
``--summary`` compares them seed by seed with the receipts of Tables 4.2
and 4.3.

Each seed is one MLflow run in maesolvers-kan-<problem>, named by its table
and seed; --workers seeds train at a time, each in its own process with one
CPU thread. Table 4.2 trains on the CPU, as the comparison table does, so its
seeds are those of ``DirichletKAN`` there; the others on a GPU
(``CUDA_VISIBLE_DEVICES`` picks it) unless ``--accelerator cpu`` says
otherwise. The receipts were made on a100server from the repository root by
(kan.md, Rerun), Tables 4.3 and 4.4, on random points, with one seed per
worker, since at d4a8a71 a worker's later seeds reused the exact solution at
its first seed's points (kan.md, Receipts and a fix)::

    python benchmarks/run_kan.py 4.2 --workers 10 --out ...
    env CUDA_VISIBLE_DEVICES=1 python benchmarks/run_kan.py 4.3 --seeds 0 1 2 3 4 \\
        --workers 5 --out ...   # seeds 5 to 9 on GPU 0, then concatenated
    env CUDA_VISIBLE_DEVICES=2 python benchmarks/run_kan.py 4.4 --workers 10 --out ...
    env CUDA_VISIBLE_DEVICES=2 python benchmarks/run_kan.py 4.8 --seeds 0 1 2 3 4 \\
        --workers 5 --out ...   # seeds 5 to 9 on GPU 0, then concatenated
    python benchmarks/run_kan.py --summary   # the bands of every CSV, for kan.md

and alike for the other tables. The diagnostic ran at aa7cb37, all ten
seeds at once, Table 4.2's on the CPU as its receipt, Table 4.3's two at a
time on one GPU::

    python benchmarks/run_kan.py 4.2-adaptive --workers 10 --out ...
    env CUDA_VISIBLE_DEVICES=1 python benchmarks/run_kan.py 4.3-adaptive \\
        --workers 2 --out ...
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from run_penalty_mlp import band

from maesolvers import (
    CATALOGUE,
    Box,
    Dirichlet,
    DirichletKAN,
    GridSampler,
    LegendreKAN,
    NeuralSolver,
    Problem,
    UniformSampler,
    VoronoiResampler,
    tracking,
)
from maesolvers.core import RHS, Callback, Trace, check_part
from maesolvers.metrics import evaluate, summarize_errors
from maesolvers.neural import Batch, Collocation, Loss, Network, Resampler, Sampler

if TYPE_CHECKING:
    import torch

HERE = Path(__file__).parent


# The paper's problems that the catalogue does not hold as printed.


def _t4_paper_exact(x: np.ndarray) -> np.ndarray:
    """``max(|x - (0.5, 0.5)|^2 / 2, 0.08)``, the paper's eq. (4.9)."""
    r2 = np.sum((np.asarray(x, dtype=float) - 0.5) ** 2, axis=-1)
    return np.maximum(0.5 * r2, 0.08)


def _t4_paper_f(x: np.ndarray) -> np.ndarray:
    """``det D^2 u`` of eq. (4.9) off the circle: 1 for ``r > 0.4``, else 0."""
    r2 = np.sum((np.asarray(x, dtype=float) - 0.5) ** 2, axis=-1)
    return np.where(r2 > 0.16, 1.0, 0.0)


_T5 = CATALOGUE["T5"]
assert _T5.exact is not None
T5_PAPER = Problem(
    "T5-unit-square",
    Box((0.0, 0.0), (1.0, 1.0)),
    _T5.f,
    Dirichlet(_T5.exact),  # the catalogue's g is the trace of the same u
    exact=_T5.exact,
    note="T5 on (0, 1)^2, the domain of Hu-Jin-Li 2025, Example 4.3 (Table 4.5).",
)
T4_PAPER = Problem(
    "T4-paper",
    Box((0.0, 0.0), (1.0, 1.0)),
    _t4_paper_f,
    Dirichlet(_t4_paper_exact),
    exact=_t4_paper_exact,
    note=(
        "Hu-Jin-Li 2025, Example 4.3, eq. (4.9): u = max(|x - x0|^2 / 2, 0.08) "
        "as the exact solution, f = 1 for |x - x0| > 0.4 derived from it "
        "(printed with the threshold 0.15^2), g its trace (Table 4.6)."
    ),
)
PROBLEMS: dict[str, Problem] = {
    "T1": CATALOGUE["T1"],
    "T3b": CATALOGUE["T3b"],
    "T3c": CATALOGUE["T3c"],
    "T5-unit-square": T5_PAPER,
    "T4-paper": T4_PAPER,
    "T9": CATALOGUE["T9"],
    "T10": CATALOGUE["T10"],
}
"""The problem of each table by name: catalogue problems by their T id, the
paper's variants of T5 and T4 by names of their own, as an id is never reused."""


@dataclass(frozen=True, kw_only=True)
class SiLUMLP(Network):
    """The MLP of the paper's Table 4.1: ``depth`` SiLU layers of ``width``, torch's init.

    The paper gives the size and the activation; it does not give the
    initialisation, so the layers keep torch's default for ``Linear``.
    """

    width: int = 64
    depth: int = 5

    def build(self, problem: Problem, collocation: Collocation) -> torch.nn.Module:
        import torch

        sizes = [problem.dim] + [self.width] * self.depth
        layers: list[torch.nn.Module] = []
        for fan_in, fan_out in itertools.pairwise(sizes):
            layers += [torch.nn.Linear(fan_in, fan_out), torch.nn.SiLU()]
        layers += [torch.nn.Linear(self.width, 1), torch.nn.Flatten(0)]
        return torch.nn.Sequential(*layers)


_EXACT: dict[tuple[str, int, str], torch.Tensor] = {}
"""The exact solution at the training points of the current seed, by problem,
count and device; ``Setting.solver`` empties it."""


@dataclass(frozen=True, kw_only=True)
class PaperErrors(Loss):
    """A loss with the paper's errors at the training points among its terms.

    The terms of ``loss``, the minimised ``loss`` among them, plus
    ``paper_max`` and ``paper_mean``: the max and mean of ``|u - u_exact|``
    over the interior and boundary points of the batch (eqs. (4.1), (4.2)),
    computed without a gradient, so the training is that of ``loss``.
    With ``initial``, the number of the sampler's interior points, which
    :class:`AdaptiveKAN` keeps first as it adds points, also ``start_max``
    and ``start_mean``: the same errors over those and the boundary points,
    the points of a run without adaptive sampling.
    """

    loss: Loss
    problem: str
    initial: int | None = None

    def supports(self, problem: Problem) -> bool:
        return self.loss.supports(problem)

    def __call__(self, u: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        import torch

        terms = dict(self.loss(u, batch))
        points = torch.cat([batch.interior, batch.boundary])
        key = (self.problem, points.shape[0], str(points.device))
        if key not in _EXACT:
            exact = PROBLEMS[self.problem].exact
            assert exact is not None
            values = exact(points.detach().cpu().numpy())
            _EXACT[key] = torch.tensor(values, dtype=points.dtype, device=points.device)
        with torch.no_grad():
            error = (u(points) - _EXACT[key]).abs()
        terms["paper_max"] = error.max()
        terms["paper_mean"] = error.mean()
        if self.initial is not None:
            start = torch.cat([error[: self.initial], error[batch.interior.shape[0] :]])
            terms["start_max"] = start.max()
            terms["start_mean"] = start.mean()
        return terms


_ADAPTIVE_STREAM = 114
"""Second word of the seed of the added points' generator, ``[seed, 114]``, apart
from the sampler's ``default_rng(seed)``."""


def high_error(error: np.ndarray, active: int) -> np.ndarray:
    """The paper's eq. (3.9) as an indicator: ``error`` at its ``active`` largest, else 0.

    ``epsilon`` is the ``active``-th largest entry, so the entries kept,
    ``error >= epsilon``, are the paper's ``I_higherror`` of ``k = active``
    high-error points (more on ties).

    Parameters
    ----------
    error
        The errors, shape ``(K,)``, ``K >= 1``.
    active
        ``k``, at least 1; all entries are kept if ``K <= k``.

    Returns
    -------
    numpy.ndarray
        Shape ``(K,)``.
    """
    error = np.asarray(error, dtype=float)
    k = min(active, error.size)
    epsilon = np.partition(error, -k)[-k]
    return np.where(error >= epsilon, error, 0.0)


@dataclass(frozen=True, kw_only=True)
class AdaptiveKAN(NeuralSolver):
    """A diagnostic of Section 3.3 (#114): add points where ``|u_theta - u|`` is largest.

    A :class:`NeuralSolver` whose training, before each step the
    resampler's ``due`` names (steps ``1 + k every``, ``k >= 1``), draws
    ``increment`` interior points with ``resampler`` from the indicator
    :func:`high_error` of the paper's ``|u_theta - u|`` (eq. (3.8)), the
    error against the exact solution, at the resampler's seeds, and appends
    them to the interior points: ``X_interior <- X_interior u X_new``, so
    the set grows and the sampler's points stay first. The loss stays the
    plain mean over all the points, as eq. (3.4) is; the quadrature weights
    the resampler returns are dropped. Section 3.3 gives none of its
    settings (the threshold, the perturbation, the increment, how often),
    so every field here is ours; and it needs the exact solution during the
    training, so it is no part of the library.

    ``Result.info["adaptive"]`` holds ``refreshes``, the number of draws,
    and ``added``, the added points in the order drawn, shape ``(R, d)``.

    Parameters
    ----------
    resampler
        Draws the added points; its ``due`` says when.
    increment
        Points added at each draw, at least 1.
    active
        ``k`` of :func:`high_error`: the resampler's seeds whose cells get
        points, at least 1.
    """

    resampler: Resampler
    increment: int
    active: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        check_part("AdaptiveKAN.resampler", self.resampler, Resampler)
        for name in ("increment", "active"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")

    def supports(self, problem: Problem) -> bool:
        """Whether the parts support the problem, which has an exact solution and an ``f(x)``."""
        return (
            super().supports(problem)
            and self.resampler.supports(problem)
            and problem.exact is not None
            and not isinstance(problem.f, RHS)
        )

    def run(
        self, problem: Problem, context: Any, callbacks: Sequence[Callback]
    ) -> Trace:
        """Train as :class:`NeuralSolver` does, adding points as the resampler says."""
        import torch

        from maesolvers.neural import _training
        from maesolvers.neural.solver import _Trained

        threads = torch.get_num_threads()
        added: list[np.ndarray] = []
        batch = self._batch(context)
        module, steps, device = _training.train(
            self,
            context.model,
            batch,
            callbacks,
            refresh=self._refresher(problem, batch, added),
        )
        state = _Trained(module.model.cpu(), module.stop, device, threads)
        points = np.concatenate(added) if added else np.empty((0, problem.dim))
        return Trace(
            state,
            steps,
            module.stop == "converged",
            tuple(module.history),
            info={"adaptive": {"refreshes": len(added), "added": points}},
        )

    def _refresher(
        self, problem: Problem, base: Batch, added: list[np.ndarray]
    ) -> Callable[[Any, int], Batch | None]:
        """Return the training's data refresh; it appends each draw to ``added``."""
        import torch

        exact, source = problem.exact, problem.f
        assert exact is not None and not isinstance(source, RHS)
        rng = np.random.default_rng([self.seed, _ADAPTIVE_STREAM])
        current = [base]

        def tensor(array: np.ndarray) -> torch.Tensor:
            return torch.tensor(np.asarray(array, dtype=float), dtype=torch.float64)

        def refresh(model: Any, step: int) -> Batch | None:
            if not self.resampler.due(step):
                return None
            device = next(model.parameters()).device

            def indicator(points: np.ndarray) -> np.ndarray:
                x = torch.tensor(points, dtype=torch.float64, device=device)
                with torch.no_grad():
                    u = model(x).cpu().numpy()
                return high_error(np.abs(u - exact(points)), self.active)

            new, _ = self.resampler.resample(
                problem.domain, self.increment, indicator, rng
            )
            added.append(new)
            _EXACT.clear()  # the points changed
            batch = current[0]
            current[0] = dataclasses.replace(
                batch,
                interior=torch.cat([batch.interior, tensor(new)]),
                f=torch.cat([batch.f, tensor(source(new))]),
            )
            return current[0]

        return refresh


@dataclass(frozen=True)
class Adaptive:
    """The settings of the adaptive-sampling diagnostic (#114), all ours.

    Section 3.3 gives none. Every ``every`` steps, ``increment`` points
    (1% of the table's interior points) go into the Voronoi cells of the
    ``active`` of ``cells`` random seeds with the largest error, in
    proportion to it (:class:`AdaptiveKAN`): three cells of a hundred, about
    as many clusters as Figure 3.1 draws for Example 4.1, each about 0.1
    across on the unit square, the size of a cluster there.
    """

    increment: int
    every: int = 500
    cells: int = 100
    active: int = 3


@dataclass(frozen=True)
class Setting:
    """One table: its problem, epochs, network, sampler and device.

    With ``adaptive``, the table is the adaptive-sampling diagnostic of the
    table it names in ``table``: the same setting, trained by
    :class:`AdaptiveKAN` with those settings.
    """

    problem: str
    epochs: tuple[int, ...]
    sampler: Sampler
    network: Network = field(default_factory=LegendreKAN)
    accelerator: Literal["cpu", "gpu"] = "gpu"
    adaptive: Adaptive | None = None
    table: str | None = None

    def solver(self, seed: int, max_steps: int | None = None) -> NeuralSolver:
        """The table's solver for one seed, with the paper's errors among its terms.

        Empties the cache of exact values: a random sampler draws other
        points for another seed, and a worker process trains seed after
        seed (until d4a8a71 the cache outlived the seed, so the receipts of
        Tables 4.3 and 4.4 ran one seed per worker; kan.md).
        """
        _EXACT.clear()
        preset = DirichletKAN()  # Table 4.1: loss weight, optimizer, tol
        steps = max_steps or self.epochs[-1]
        if self.adaptive is None:
            return NeuralSolver(
                network=self.network,
                loss=PaperErrors(loss=preset.loss, problem=self.problem),
                sampler=self.sampler,
                optimizer=preset.optimizer,
                max_steps=steps,
                tol=preset.tol,
                seed=seed,
                accelerator=self.accelerator,
            )
        start = self.sampler.sample(PROBLEMS[self.problem], np.random.default_rng(seed))
        adaptive = self.adaptive
        return AdaptiveKAN(
            network=self.network,
            loss=PaperErrors(
                loss=preset.loss, problem=self.problem, initial=len(start.interior)
            ),
            sampler=self.sampler,
            optimizer=preset.optimizer,
            max_steps=steps,
            tol=preset.tol,
            seed=seed,
            accelerator=self.accelerator,
            resampler=VoronoiResampler(cells=adaptive.cells, every=adaptive.every),
            increment=adaptive.increment,
            active=adaptive.active,
        )


SHORT = (2000, 4000, 6000, 8000, 10_000)
LONG = (4000, 8000, 12_000, 16_000, 20_000)
TABLES: dict[str, Setting] = {
    "4.2": Setting("T1", SHORT, GridSampler(points_per_side=100), accelerator="cpu"),
    "4.2-mlp": Setting(
        "T1", SHORT, GridSampler(points_per_side=100), network=SiLUMLP()
    ),
    "4.3": Setting(
        "T3b", SHORT, UniformSampler(interior_points=400_000, boundary_points=5000)
    ),
    "4.4": Setting(
        "T3c", SHORT, UniformSampler(interior_points=20_000, boundary_points=5000)
    ),
    "4.5": Setting("T5-unit-square", LONG, GridSampler(points_per_side=100)),
    "4.6": Setting("T4-paper", LONG, GridSampler(points_per_side=100)),
    "4.7": Setting("T9", LONG, GridSampler(points_per_side=50)),
    "4.8": Setting("T10", LONG, GridSampler(points_per_side=25)),
    # The adaptive-sampling diagnostic (#114), not a table of the paper.
    "4.2-adaptive": Setting(
        "T1",
        SHORT,
        GridSampler(points_per_side=100),
        accelerator="cpu",
        adaptive=Adaptive(increment=100),
        table="4.2",
    ),
    "4.3-adaptive": Setting(
        "T3b",
        SHORT,
        UniformSampler(interior_points=400_000, boundary_points=5000),
        adaptive=Adaptive(increment=4000),
        table="4.3",
    ),
}
"""The setting of each table: the points the paper gives (Table 4.1, and
Sections 4.2 to 4.4), its epochs, and Table 4.1's network otherwise; and the
adaptive-sampling diagnostic of Tables 4.2 and 4.3, on the device of their
receipts."""

PUBLISHED: dict[str, dict[int, tuple[float, float]]] = {
    "4.2": {
        2000: (3.0988e-02, 8.8013e-03),
        4000: (7.9581e-03, 2.6861e-03),
        6000: (2.9458e-03, 8.5039e-04),
        8000: (1.6961e-03, 5.5504e-04),
        10_000: (1.6394e-03, 4.7582e-04),
    },
    "4.2-mlp": {
        2000: (2.5614e-02, 7.8799e-03),
        4000: (2.1003e-02, 6.2241e-03),
        6000: (1.4624e-02, 4.3464e-03),
        8000: (1.0678e-02, 3.2886e-03),
        10_000: (7.2107e-03, 2.3997e-03),
    },
    "4.3": {
        2000: (1.8029e-02, 3.4555e-03),
        4000: (9.5146e-03, 8.3358e-04),
        6000: (6.6757e-03, 7.9307e-04),
        8000: (4.9622e-03, 6.4746e-04),
        10_000: (3.9409e-03, 5.2477e-04),
    },
    "4.4": {
        2000: (9.1863e-03, 2.1531e-03),
        4000: (5.2631e-03, 1.2424e-03),
        6000: (4.2815e-03, 8.0742e-04),
        8000: (3.2548e-03, 8.2895e-04),
        10_000: (2.8084e-03, 7.3896e-04),
    },
    "4.5": {
        4000: (2.2981e-02, 5.4725e-03),
        8000: (1.7256e-02, 3.2934e-03),
        12_000: (1.3755e-02, 2.6114e-03),
        16_000: (1.1019e-02, 2.6465e-03),
        20_000: (1.1103e-02, 2.9164e-03),
    },
    "4.6": {
        4000: (6.4817e-02, 9.8045e-03),
        8000: (3.8014e-02, 6.0000e-03),
        12_000: (3.4852e-02, 5.8119e-03),
        16_000: (3.3606e-02, 5.9575e-03),
        20_000: (3.3187e-02, 6.0944e-03),
    },
    "4.7": {
        4000: (3.3850e-02, 1.1135e-03),
        8000: (1.6960e-02, 6.4061e-04),
        12_000: (1.9277e-02, 6.1667e-04),
        16_000: (1.1706e-02, 5.1749e-04),
        20_000: (9.6383e-03, 4.8441e-04),
    },
    "4.8": {
        4000: (1.3353e-01, 5.0458e-03),
        8000: (6.7133e-02, 3.8067e-03),
        12_000: (5.7263e-02, 3.4383e-03),
        16_000: (4.4092e-02, 3.3622e-03),
        20_000: (3.8233e-02, 3.5325e-03),
    },
}
"""Max and average error by epoch, as Tables 4.2 to 4.8 print them
(transcribed in kan.md); a diagnostic is compared with its table's."""
PUBLISHED.update(
    {name: PUBLISHED[s.table] for name, s in TABLES.items() if s.table is not None}
)

FIELDS = (
    "table",
    "problem",
    "seed",
    "epoch",
    "paper_max",
    "paper_mean",
    "grid_max",
    "grid_rms",
    "nonconvex_fraction",
    "stop",
    "loss",
    "equation",
    "boundary",
    "interior_points",
    "boundary_points",
    "time",
    "device",
    "threads",
    "commit",
)
ADAPTIVE_FIELDS = (
    *FIELDS[:6],
    "start_max",
    "start_mean",
    *FIELDS[6:],
    "refreshes",
    "added_points",
    "load_start",
    "load_end",
)
"""The columns of a diagnostic's CSV: the paper's errors over the grown points
(``paper_*``) and over the sampler's (``start_*``), the number of draws and
of added points, and the 1-minute load average at the start and end of the
seed. The final ``loss``, ``equation``, ``boundary`` and ``interior_points``
are, as in a table's CSV, those of ``Result.info``, over the sampler's
points, not over the grown set: the added points count in ``added_points``
only."""

ERRORS = ("paper_max", "paper_mean", "start_max", "start_mean")


class Epochs(Callback):
    """Keep the paper's errors (``ERRORS``) after each of the given numbers of updates."""

    def __init__(self, epochs: Sequence[int]) -> None:
        self.epochs = set(epochs)
        self.errors: dict[int, dict[str, float]] = {}

    def on_step_end(self, solver: Any, step: int, metrics: Mapping[str, float]) -> None:
        if step - 1 in self.epochs:  # the terms of the parameters after step - 1
            self.errors[step - 1] = {k: metrics[k] for k in ERRORS if k in metrics}


def paper_errors(result: Any, solver: NeuralSolver) -> dict[str, float]:
    """Max and mean ``|u - u_exact|`` of the trained network at its training points.

    ``paper_max`` and ``paper_mean`` over all of them, the added points of an
    :class:`AdaptiveKAN` among them; for an :class:`AdaptiveKAN`, also
    ``start_max`` and ``start_mean`` over the sampler's points alone.
    """
    points = solver.collocation(result.problem)

    def errors(x: np.ndarray) -> tuple[float, float]:
        error = np.abs(result.u(x) - result.problem.exact(x))
        return float(np.max(error)), float(np.mean(error))

    start = np.concatenate([points.interior, points.boundary])
    if "adaptive" not in result.info:
        return dict(zip(ERRORS[:2], errors(start), strict=True))
    added = result.info["adaptive"]["added"]
    grown = np.concatenate([points.interior, added, points.boundary])
    return dict(zip(ERRORS, errors(grown) + errors(start), strict=True))


def commit() -> str:
    """The checkout's commit, with ``+dirty`` if tracked files have changes."""
    tags = tracking.git_tags()
    dirty = "+dirty" if tags["git.dirty"] == "true" else ""
    return tags["mlflow.source.git.commit"] + dirty


def run_name(
    table: str,
    seed: int,
    max_steps: int | None = None,
    accelerator: Literal["cpu", "gpu"] | None = None,
) -> tuple[str, dict[str, str]]:
    """The MLflow run name and tags of one seed of a table.

    ``table <k> seed=<s>``, with any setting changed from the table's
    appended; a diagnostic's name starts with ``diagnostic-adaptive-sampling``
    and its tags say so.
    """
    changed = {"max_steps": max_steps, "accelerator": accelerator}
    name = " ".join(
        [f"table {table} seed={seed}"]
        + [f"{k}={v}" for k, v in changed.items() if v is not None]
    )
    tags = {"table": table}
    if TABLES[table].adaptive is not None:
        name = f"diagnostic-adaptive-sampling {name}"
        tags.update(diagnostic="adaptive-sampling", issue="114")
    return name, tags


def run_seed(
    table: str,
    seed: int,
    max_steps: int | None,
    log: bool,
    accelerator: Literal["cpu", "gpu"] | None = None,
) -> list[dict[str, Any]]:
    """Train one seed of a table, log it to MLflow, return its rows.

    The keys of the rows are among ``FIELDS``, or ``ADAPTIVE_FIELDS`` for a
    diagnostic.
    """
    import torch

    load_start = os.getloadavg()[0]
    torch.set_num_threads(1)
    setting = TABLES[table]
    if accelerator is not None:
        setting = dataclasses.replace(setting, accelerator=accelerator)
    problem = PROBLEMS[setting.problem]
    solver = setting.solver(seed, max_steps)
    epochs = Epochs(setting.epochs)
    if log:
        import mlflow

        logger = tracking.MLflowLogger()
        name, tags = run_name(table, seed, max_steps, accelerator)
        with tracking.run(f"maesolvers-kan-{problem.name}", run_name=name, tags=tags):
            result = solver.solve(problem, callbacks=[epochs, logger])
            last = paper_errors(result, solver)
            mlflow.log_metrics(last, step=solver.max_steps)
        metrics = logger.evaluation or evaluate(result)
    else:
        result = solver.solve(problem, callbacks=[epochs])
        last = paper_errors(result, solver)
        metrics = evaluate(result)
    epochs.errors[solver.max_steps] = last
    info = result.info
    terms = info["loss_terms"]
    shared = {"table": table, "problem": setting.problem, "seed": seed}
    rows = [
        {**shared, "epoch": e, **errors} for e, errors in sorted(epochs.errors.items())
    ]
    rows[-1].update(
        grid_max=metrics["max"],
        grid_rms=metrics["rms"],
        nonconvex_fraction=metrics["nonconvex_fraction"],
        stop=info["stop"],
        loss=terms["loss"],
        equation=terms["equation"],
        boundary=terms["boundary"],
        interior_points=info["collocation"]["interior_points"],
        boundary_points=info["collocation"]["boundary_points"],
        time=info["time"],
        device=info["device"],
        threads=info["threads"],
        commit=commit(),
    )
    if "adaptive" in info:
        rows[-1].update(
            refreshes=info["adaptive"]["refreshes"],
            added_points=len(info["adaptive"]["added"]),
            load_start=load_start,
            load_end=os.getloadavg()[0],
        )
    print(
        f"table {table} seed {seed}: {rows[-1]['paper_max']:.4e}, {info['time']:.0f} s",
        flush=True,
    )
    return rows


def csv_path(table: str) -> Path:
    """The receipt of a table: kan_table4_2.csv, kan_table4_2_mlp.csv and so on."""
    return HERE / f"kan_table{table.replace('.', '_').replace('-', '_')}.csv"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def summary(paths: Sequence[Path], quantile: Callable = band) -> None:
    """Print, for every table and printed epoch, the bands of both errors and the verdict."""
    for path in paths:
        rows = read(path)
        table = rows[0]["table"]
        print(f"## {table} ({path.name}): {len({r['seed'] for r in rows})} seeds")
        for epoch, (pub_max, pub_mean) in PUBLISHED[table].items():
            at = [r for r in rows if int(r["epoch"]) == epoch]
            if not at:
                continue
            for name, published in (("max", pub_max), ("mean", pub_mean)):
                values = [float(r[f"paper_{name}"]) for r in at]
                s = summarize_errors(values, threshold=np.inf)
                inside = s.q05 <= published <= s.q95
                print(
                    f"{epoch:>6} {name:>4}: published {published:.4e}, "
                    f"ours {quantile(values)}, ratio {s.median / published:.2f}, "
                    f"{'inside' if inside else 'outside'}"
                )
        final = [r for r in rows if r["stop"]]
        stops = sorted({r["stop"] for r in final})
        print(
            f"stops: {stops}; grid max: {band([float(r['grid_max']) for r in final])}"
        )
        if "start_max" in rows[0]:
            paired(rows, read(csv_path(TABLES[table].table or table)), quantile)


def paired(
    rows: Sequence[Mapping[str, str]],
    fixed: Sequence[Mapping[str, str]],
    quantile: Callable = band,
) -> None:
    """Print a diagnostic against its table's receipt, seed by seed.

    At every printed epoch, the bands of the errors over the sampler's
    points (``start_*``), those of the receipt at the same epoch, and the
    median over the seeds of the ratio of a seed's error to the receipt's
    for the same seed (the same initial network and, until the first draw,
    the same training); at the last epoch, each seed's max errors and its
    non-convex fraction on the shared grid, both runs.
    """

    def by_seed(table: Sequence[Mapping[str, str]], epoch: int) -> dict[str, Any]:
        return {r["seed"]: r for r in table if int(r["epoch"]) == epoch}

    epochs = sorted({int(r["epoch"]) for r in rows})
    for epoch in epochs:
        ours, theirs = by_seed(rows, epoch), by_seed(fixed, epoch)
        seeds = sorted(set(ours) & set(theirs), key=int)
        for name in ("max", "mean"):
            start = [float(ours[s][f"start_{name}"]) for s in seeds]
            receipt = [float(theirs[s][f"paper_{name}"]) for s in seeds]
            ratio = np.median(np.divide(start, receipt))
            print(
                f"{epoch:>6} {name:>4}: start {quantile(start)}, "
                f"receipt {quantile(receipt)}, median ratio {ratio:.2f}"
            )
    ours, theirs = by_seed(rows, epochs[-1]), by_seed(fixed, epochs[-1])
    for s in sorted(set(ours) & set(theirs), key=int):
        a, b = ours[s], theirs[s]
        print(
            f"seed {s}: max {float(b['paper_max']):.3e} -> grown "
            f"{float(a['paper_max']):.3e}, start {float(a['start_max']):.3e}; "
            f"non-convex {float(b['nonconvex_fraction']):.3g} -> "
            f"{float(a['nonconvex_fraction']):.3g}; added {a['added_points']}, "
            f"{float(a['time']) / 3600:.2f} h, load {a['load_start']} to {a['load_end']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", nargs="?", choices=list(TABLES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--max-steps", type=int, default=None, help="smoke test")
    parser.add_argument("--accelerator", choices=("cpu", "gpu"), default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary", action="store_true", help="print the bands")
    args = parser.parse_args()
    if args.summary:
        summary(sorted(HERE.glob("kan_table*.csv")))
        return
    if args.table is None:
        parser.error("give a table, or --summary")
    changed = args.max_steps or args.accelerator or args.seeds != list(range(10))
    if changed and args.out is None:
        parser.error("--max-steps, --accelerator or --seeds differ: give --out")
    out = args.out or csv_path(args.table)
    start = time.time()
    context = get_context("spawn")  # CUDA cannot be forked
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                run_seed,
                args.table,
                s,
                args.max_steps,
                not args.no_mlflow,
                args.accelerator,
            )
            for s in args.seeds
        ]
        rows = [row for f in futures for row in f.result()]
    with out.open("w", newline="") as file:
        fields = FIELDS if TABLES[args.table].adaptive is None else ADAPTIVE_FIELDS
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6e}" if isinstance(v, float) else v for k, v in row.items()}
            )
    print(f"wrote {out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
