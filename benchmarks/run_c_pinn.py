"""Regenerate c_pinn_t1.csv and c_pinn_t1_targets.csv: CPINN on T1 over seeds 0 to 9.

Trains C-PINN (Hu, Jin and Li 2026) with the preset's defaults (``CPINN()``)
on T1, the paper's Example 4.6 (Section 4.7; its distance function is in
Table A.1), one seed per process, and measures it as the paper's Table 4.8
does: every EVERY steps (the paper's "every 10 epochs"), the l2 error (root
mean square) and the l-infinity error (max) at the 200 x 200 uniform grid of
[0, 1]^2, ends included (Section 4.2, "evaluated on a uniform 200 x 200
grid"). We take one step to be one epoch, which the paper does not define:
one full-batch Adam step on the 10,000 collocation points.

c_pinn_t1_targets.csv has one row per seed and target of Table 4.8
(l2 at most 1e-3, 5e-4, 1e-4, 5e-5):

- ``reached``: whether the l2 error fell to the target within the steps;
- ``epochs``: the first probed step count with l2 at most the target, and
  ``l2``, ``linf`` there;
- ``newton_iterations``: the linearisation that step trained on,
  ``CordesLoss.linearisation(epochs - 1)``; the paper's Newton Iters are
  ``floor(epochs / 1000)`` in all four of its rows, which this count
  reproduces with the preset's schedule;
- ``time``: the seconds of training to that step, without the probes;
- ``paper_epochs``, ``l2_at_paper_epochs``, ``linf_at_paper_epochs``: the
  errors of this seed after the epochs the paper reports for the target;
- ``commit``: the commit of the checkout that ran it, as in comparison.csv.

c_pinn_t1.csv has one row per seed: :func:`~maesolvers.metrics.evaluate`
(``grid_max``, ``grid_rms``, ``nonconvex_fraction``: the shared evaluation
grid of ADR 0007), the l2 and l-infinity errors at the 200 x 200 grid after
the last step, the steps, why it stopped, the final loss terms, the lift's
misfit on the boundary, the time, the device and the commit.

Each seed is one MLflow run in maesolvers-cpinn-T1, named by its seed and
the settings that differ from the preset (after --name, if given), with the
probed curves (``l2``, ``linf``, ``train_time``, by step) and the steps to
each target. The seeds train at a time on the GPU of
``CUDA_VISIBLE_DEVICES``, each in its own process with THREADS_PER_SEED CPU
threads (default 1): a step is bound by kernel launches, not by the GPU. Run
it on a100server from the repository root; --summary prints the bands of the
CSVs against Table 4.8 without training::

    CUDA_VISIBLE_DEVICES=1 python benchmarks/run_c_pinn.py
    CUDA_VISIBLE_DEVICES=1 python benchmarks/run_c_pinn.py --max-steps 2000 --out /tmp/c.csv
    CUDA_VISIBLE_DEVICES=1 python benchmarks/run_c_pinn.py --warmup-steps 0 --out /tmp/w.csv
    python benchmarks/run_c_pinn.py --summary

Two diagnostics take the same options:

- ``--lift-alone`` measures the lift ``G`` of the preset's ansatz on
  --problem without training (:func:`lift_alone`), at the collocation points
  of the first of --seeds, and logs it as the MLflow run
  ``diagnostic-lift-alone`` in maesolvers-cpinn-<problem>;
- ``--diagnose`` trains the seeds on --problem with a :class:`StageProbe`,
  logs each as the MLflow run ``diagnostic-stages seed=<s> ...`` in
  maesolvers-cpinn-<problem>, and writes its rows to --out, by default
  c_pinn_<problem>_checks.csv; with --summary it prints the medians of
  that CSV over the seeds (:func:`diagnosis_summary`)::

    python benchmarks/run_c_pinn.py --lift-alone --problem T2
    CUDA_VISIBLE_DEVICES=2 python benchmarks/run_c_pinn.py --diagnose --problem T2 \\
        --max-steps 5000 --workers 8
    python benchmarks/run_c_pinn.py --diagnose --problem T2 --summary
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import os
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from comparison import with_parts
from run_comparison import commit

from maesolvers import CATALOGUE, CPINN, Problem, tracking
from maesolvers.core import f_of_x
from maesolvers.core.callbacks import Callback
from maesolvers.core.solver import Solver
from maesolvers.metrics import evaluate, seed_error, shared_grid, summarize_errors
from maesolvers.neural import Batch, Collocation, CordesLoss, Network

if TYPE_CHECKING:
    import torch

    from maesolvers.core.result import Result

HERE = Path(__file__).parent
EVERY = 10
"""Steps between two probes, the paper's "every 10 epochs" (Section 4.2)."""
GRID = 200
"""Points per side of the paper's evaluation grid."""
DIAGNOSIS_EVERY = 50
"""Steps between two points of a :class:`StageProbe`'s curves."""

TARGETS = (1e-3, 5e-4, 1e-4, 5e-5)
PAPER: dict[float, dict[str, float]] = {
    1e-3: {
        "epochs": 10490,
        "newton": 10,
        "time": 110.52,
        "l2": 9.90e-4,
        "linf": 2.33e-3,
    },
    5e-4: {
        "epochs": 11500,
        "newton": 11,
        "time": 121.07,
        "l2": 4.90e-4,
        "linf": 1.86e-3,
    },
    1e-4: {
        "epochs": 24630,
        "newton": 24,
        "time": 259.68,
        "l2": 9.75e-5,
        "linf": 4.12e-4,
    },
    5e-5: {
        "epochs": 28590,
        "newton": 28,
        "time": 301.35,
        "l2": 4.92e-5,
        "linf": 3.70e-4,
    },
}
"""Table 4.8, the C-PINN rows: epochs, Newton iterations, seconds, l2, l-infinity."""

OPTIONS = ("max_steps", "interior_points", "warmup_steps")
"""Preset settings the command line can change; a change needs --out."""

SEED_FIELDS = (
    "problem",
    "seed",
    "grid_max",
    "grid_rms",
    "l2",
    "linf",
    "nonconvex_fraction",
    "iterations",
    "stop",
    "loss",
    "equation",
    "lift_boundary_misfit",
    "time",
    "device",
    "threads",
    "commit",
)
TARGET_FIELDS = (
    "problem",
    "seed",
    "target",
    "reached",
    "epochs",
    "newton_iterations",
    "time",
    "l2",
    "linf",
    "paper_epochs",
    "l2_at_paper_epochs",
    "linf_at_paper_epochs",
    "commit",
)

GROUPS: tuple[tuple[str, float, float], ...] = (
    ("0-0.01", 0.0, 0.01),
    ("0.01-0.03", 0.01, 0.03),
    ("0.03-0.1", 0.03, 0.1),
    ("0.1-0.3", 0.1, 0.3),
    ("0.3-", 0.3, np.inf),
)
"""Groups of points by their distance ``r`` to the corner, ``lo <= r < hi``."""
NEAR = ("0-0.01", "0.01-0.03", "0.03-0.1")
"""The groups within 0.1 of the corner, which :func:`diagnosis_summary` adds up."""
QUARTILES = (("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1.0))
"""The quantiles of the size of the Cordes weights in the checks CSV."""

CHECK_FIELDS = (
    "problem",
    "seed",
    "state",
    "step",
    "linearisation",
    "group",
    "grid_points",
    "grid_max",
    "grid_nonconvex_fraction",
    "grid_eigmin",
    "points",
    "not_pd",
    "weight_pd_median",
    "weight_not_pd_median",
    "weight_not_pd_min",
    "weight_not_pd_max",
    "abs_weight_pd_q25",
    "abs_weight_pd_median",
    "abs_weight_pd_q75",
    "abs_weight_pd_max",
    "abs_weight_not_pd_q25",
    "abs_weight_not_pd_median",
    "abs_weight_not_pd_q75",
    "abs_weight_not_pd_max",
    "loss",
    "loss_not_pd",
    "loss_point_max",
    "stage_loss",
    "equation",
    "equation_not_pd",
    "commit",
    "run_id",
)
"""The columns of the checks CSV that --diagnose writes; see :class:`StageProbe`."""

_BUILT: list[torch.nn.Module] = []
"""The modules :class:`Probed` built in this process, the last one in training."""
_ON_BUILD: list[Callable[[torch.nn.Module, Collocation], None]] = []
"""Called with each module :class:`Probed` builds and its collocation points."""


@dataclass(frozen=True, kw_only=True)
class Probed(Network):
    """A network part that remembers the module it builds, for the probes.

    Benchmark-only: the solver's callbacks see the step's metrics, not the
    module, and the probes need the module during training; a
    :class:`StageProbe` also needs it before the first step, so each
    function in :data:`_ON_BUILD` is called with the module as built.
    """

    network: Network

    def supports(self, problem: Problem) -> bool:
        """Whatever the wrapped network supports."""
        return self.network.supports(problem)

    def build(self, problem: Problem, collocation: Collocation) -> torch.nn.Module:
        """Build the wrapped network's module, remember it and pass it on."""
        module = self.network.build(problem, collocation)
        _BUILT.append(module)
        for hook in _ON_BUILD:
            hook(module, collocation)
        return module


def probe_points(problem: Problem, n: int = GRID) -> np.ndarray:
    """The ``n x n`` uniform grid of the problem's box, ends included."""
    box = problem.domain.bbox
    axes = [np.linspace(lo, hi, n) for lo, hi in zip(box.lo, box.hi, strict=True)]
    return np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], axis=-1)


class Probe(Callback):
    """The l2 (root mean square) and l-infinity errors every ``every`` steps.

    Attributes
    ----------
    steps, l2, linf, train_time : list
        One entry per probe: the steps done, the two errors at the grid, and
        the seconds since the solve started, less the probes' own time.
    """

    def __init__(self, problem: Problem, every: int = EVERY) -> None:
        assert problem.exact is not None
        self.every = every
        self.points = probe_points(problem)
        self.exact = problem.exact(self.points)
        self.steps: list[int] = []
        self.l2: list[float] = []
        self.linf: list[float] = []
        self.train_time: list[float] = []
        self._start = 0.0
        self._probing = 0.0
        self._device_data: tuple[torch.Tensor, torch.Tensor] | None = None

    def on_solve_start(self, solver: Solver, problem: Problem) -> None:
        """Start the clock."""
        self._start = time.perf_counter()

    def on_step_end(
        self, solver: Solver, step: int, metrics: Mapping[str, float]
    ) -> None:
        """Probe the module after every ``every``-th step."""
        if step % self.every:
            return
        import torch

        begin = time.perf_counter()
        module = _BUILT[-1]
        device = next(module.parameters()).device
        if self._device_data is None or self._device_data[0].device != device:
            self._device_data = (
                torch.tensor(self.points, dtype=torch.float64, device=device),
                torch.tensor(self.exact, dtype=torch.float64, device=device),
            )
        x, exact = self._device_data
        with torch.no_grad():
            error = module(x) - exact
            l2 = float(error.pow(2).mean().sqrt())
            linf = float(error.abs().max())
        self.steps.append(step)
        self.l2.append(l2)
        self.linf.append(linf)
        self.train_time.append(begin - self._start - self._probing)
        self._probing += time.perf_counter() - begin

    def at(self, step: int) -> tuple[float, float]:
        """The two errors after ``step`` steps, NaN if that step was not probed."""
        if step in self.steps:
            i = self.steps.index(step)
            return self.l2[i], self.linf[i]
        return np.nan, np.nan

    def first_below(self, target: float) -> int | None:
        """The index of the first probe with l2 at most ``target``, None if none."""
        return next((i for i, e in enumerate(self.l2) if e <= target), None)


def _nan_stat(function: Callable[[np.ndarray], Any], values: np.ndarray) -> float:
    """``function(values)`` as a float, NaN for no values."""
    return float(function(values)) if values.size else float("nan")


def _sizes(prefix: str, weights: np.ndarray) -> dict[str, float]:
    """The :data:`QUARTILES` of ``|weights|``, as ``<prefix>_<quantile>``."""
    size = np.abs(weights)
    if not size.size:
        return {f"{prefix}_{name}": float("nan") for name, _ in QUARTILES}
    return {f"{prefix}_{name}": float(np.quantile(size, q)) for name, q in QUARTILES}


class StageProbe(Callback):
    """C-PINN at the start of each stage of its schedule, by groups of points.

    Records the rows of the checks CSV (:data:`CHECK_FIELDS`, less ``seed``,
    ``commit`` and ``run_id``) for the lift ``G`` of the ansatz alone
    (``state`` "lift", ``step`` None) and for the network (``state``
    "network") at step 0, at every step where a linearisation starts (the
    first one at the end of the warm-up) and after the last step. Step
    ``s`` is the network after ``s`` updates, the one that the step after
    it linearises at; ``linearisation`` is the equation that step trains on
    (``CordesLoss.linearisation(s)``). Each state has a row for all points
    (``group`` "all"), one for the boundary points of the shared grid
    ("boundary"), and one per group of points by their distance to
    ``corner`` (:data:`GROUPS`). In each row:

    - on the shared evaluation grid of ADR 0007: the points, the largest
      error, the share of points where the Hessian has a negative
      eigenvalue (``evaluate``'s ``nonconvex_fraction``) and the smallest
      eigenvalue;
    - at the collocation points: the points, at how many the cofactor
      ``cof(D^2 u)``, the coefficients a linearisation at ``u`` freezes, is
      not positive definite (``not_pd``, its smallest eigenvalue at most
      0), and the Cordes weights ``w = tr A / (tr A^2 + delta)`` of the
      cofactor there and at the other points: the median of ``w``, at the
      ``not_pd`` points also its extremes, and the quartiles and the largest
      of ``|w|`` (``abs_weight_pd_*``, ``abs_weight_not_pd_*``);
    - the group's contribution to the loss of the stage that starts at the
      state (``loss``: the warm-up's at step 0, a linearisation at ``G``
      for the lift), to the loss of the stage that ends there
      (``stage_loss``, NaN at step 0 and for the lift), and to the mean
      squared residual ``(det D^2 u - f)^2`` (``equation``): the sum over
      the group's points divided by the number of all points, so the
      distance groups add up to "all". ``loss_point_max`` is the largest
      contribution of a single point; ``loss_not_pd`` and
      ``equation_not_pd`` are the contributions of the group's ``not_pd``
      points. At a linearisation's start the loss at a point is
      ``w^2 (det D^2 u - f)^2``, so ``loss_not_pd / loss`` against
      ``equation_not_pd / equation`` is how the weight moves the share of
      the ``not_pd`` points.

    Every ``every`` steps it also records the largest error, the
    non-convex share and the smallest eigenvalue on the shared grid
    (``curves``, by ``curve_steps``). :meth:`start` must see the module
    before the training; ``_ON_BUILD.append(probe.start)`` does it.

    Parameters
    ----------
    problem
        A problem with an exact solution and ``f(x)``.
    loss
        The solver's loss, whose schedule the stages follow.
    max_steps
        The solver's step budget; the network is recorded after it too.
    every
        Steps between two points of the curves.
    corner
        The point the groups measure the distance to; by default the
        upper corner of the domain's box, ``(1, 1)`` on the unit square.
    """

    def __init__(
        self,
        problem: Problem,
        loss: CordesLoss,
        max_steps: int,
        every: int = DIAGNOSIS_EVERY,
        corner: np.ndarray | None = None,
    ) -> None:
        assert problem.exact is not None
        self.problem = problem
        self.loss = loss
        self.max_steps = max_steps
        self.every = every
        hi = problem.domain.bbox.hi if corner is None else corner
        self.corner = np.asarray(hi, dtype=float)
        self.grid = shared_grid(problem.domain)
        self.exact = problem.exact(self.grid)
        self._grid_groups = self._groups(self.grid, ~problem.domain.interior(self.grid))
        self.rows: list[dict[str, Any]] = []
        self.curve_steps: list[int] = []
        self.curves: dict[str, list[float]] = {
            "probe_max": [],
            "probe_nonconvex_fraction": [],
            "probe_eigmin": [],
        }
        self._module: torch.nn.Module | None = None
        self._points = np.empty((0, problem.dim))
        self._f = np.empty(0)
        self._point_groups: list[tuple[str, np.ndarray]] = []
        self._frozen: Mapping[str, torch.Tensor] | None = None

    def _groups(
        self, points: np.ndarray, boundary: np.ndarray
    ) -> list[tuple[str, np.ndarray]]:
        """The masks of "all", "boundary" and the distance groups of ``points``."""
        r = np.linalg.norm(points - self.corner, axis=-1)
        groups = [("all", np.ones(len(points), dtype=bool)), ("boundary", boundary)]
        return groups + [(name, (r >= lo) & (r < hi)) for name, lo, hi in GROUPS]

    def starts(self, step: int) -> bool:
        """Whether a stage starts after ``step`` steps: at 0 or a linearisation."""
        since = step - self.loss.warmup_steps
        return step == 0 or (since >= 0 and since % self.loss.newton_steps == 0)

    def start(self, module: torch.nn.Module, collocation: Collocation) -> None:
        """Take the module and its points; record the lift and step 0."""
        self._module = module
        self._points = np.asarray(collocation.interior, dtype=float)
        self._f = np.asarray(f_of_x(self.problem)(self._points), dtype=float)
        self._point_groups = self._groups(
            self._points, np.zeros(len(self._points), dtype=bool)
        )
        import torch

        lift = getattr(module, "lift", None)
        if isinstance(lift, torch.nn.Module):
            self.record("lift", lift, None)
        self.record("network", module, 0)

    def on_step_end(
        self, solver: Solver, step: int, metrics: Mapping[str, float]
    ) -> None:
        """Add to the curves every ``every`` steps; record each stage's start."""
        assert self._module is not None, "StageProbe.start was not called"
        if step % self.every == 0:
            error, eig = self._grid(self._module)
            self.curve_steps.append(step)
            self.curves["probe_max"].append(float(error.max()))
            self.curves["probe_nonconvex_fraction"].append(float(np.mean(eig < 0)))
            self.curves["probe_eigmin"].append(float(eig.min()))
        if self.starts(step) or step == self.max_steps:
            self.record("network", self._module, step)

    def _device(self) -> torch.device:
        import torch

        assert self._module is not None
        parameter = next(self._module.parameters(), None)
        return torch.device("cpu") if parameter is None else parameter.device

    def _grid(self, u: torch.nn.Module) -> tuple[np.ndarray, np.ndarray]:
        """The error and the smallest Hessian eigenvalue of ``u`` on the shared grid."""
        import torch

        from maesolvers.neural import functional

        device = self._device()
        grid = torch.tensor(self.grid, dtype=torch.float64, device=device)
        exact = torch.tensor(self.exact, dtype=torch.float64, device=device)
        with torch.no_grad():
            error = (u(grid) - exact).abs()
        hess = functional.hessian(u, grid, create_graph=False)
        eig = torch.linalg.eigvalsh(hess)[:, 0]
        return error.cpu().numpy(), eig.detach().cpu().numpy()

    @staticmethod
    def _pointwise(
        hess: torch.Tensor, frozen: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Each point's term of the Cordes loss with ``frozen`` at ``hess``."""
        linear = (frozen["coefficients"] * hess).sum(dim=(-2, -1)) - frozen["source"]
        return (frozen["weight"] * linear).pow(2)

    def record(self, state: str, u: torch.nn.Module, step: int | None) -> None:
        """Add the rows of ``u`` after ``step`` steps (None for the lift)."""
        import torch

        from maesolvers.neural import functional

        device = self._device()
        x = torch.tensor(self._points, dtype=torch.float64, device=device)
        f = torch.tensor(self._f, dtype=torch.float64, device=device)
        batch = Batch(interior=x, f=f, boundary=x[:0], g=None, f_boundary=f[:0])
        error, grid_eig = self._grid(u)
        hess = functional.hessian(u, x, create_graph=False).detach()
        cofactor = functional.cofactor(hess)
        not_pd = (torch.linalg.eigvalsh(cofactor)[:, 0] <= 0).cpu().numpy()
        weight = functional.cordes_weight(cofactor, self.loss.delta).cpu().numpy()
        equation = (torch.linalg.det(hess) - f).pow(2).cpu().numpy()
        stage = np.full(len(x), np.nan)
        if step is None:  # a linearisation at the lift
            at_lift = dataclasses.replace(self.loss, warmup_steps=0)
            starting = at_lift.prepare(u, batch, 0).frozen
        else:
            if self._frozen is not None:
                frozen = {k: v.to(device) for k, v in self._frozen.items()}
                stage = self._pointwise(hess, frozen).cpu().numpy()
                batch = dataclasses.replace(batch, frozen=frozen)
            starting = self.loss.prepare(u, batch, step).frozen
            self._frozen = starting
        assert starting is not None
        loss = self._pointwise(hess, starting).cpu().numpy()
        points = len(x)
        for (group, on_grid), (_, at_points) in zip(
            self._grid_groups, self._point_groups, strict=True
        ):
            eig, w, bad = grid_eig[on_grid], weight[at_points], not_pd[at_points]
            self.rows.append(
                {
                    "problem": self.problem.name,
                    "state": state,
                    "step": step,
                    "linearisation": (
                        None if step is None else self.loss.linearisation(step)
                    ),
                    "group": group,
                    "grid_points": int(on_grid.sum()),
                    "grid_max": _nan_stat(np.max, error[on_grid]),
                    "grid_nonconvex_fraction": _nan_stat(np.mean, eig < 0),
                    "grid_eigmin": _nan_stat(np.min, eig),
                    "points": int(at_points.sum()),
                    "not_pd": int(bad.sum()),
                    "weight_pd_median": _nan_stat(np.median, w[~bad]),
                    "weight_not_pd_median": _nan_stat(np.median, w[bad]),
                    "weight_not_pd_min": _nan_stat(np.min, w[bad]),
                    "weight_not_pd_max": _nan_stat(np.max, w[bad]),
                    **_sizes("abs_weight_pd", w[~bad]),
                    **_sizes("abs_weight_not_pd", w[bad]),
                    "loss": float(loss[at_points].sum() / points),
                    "loss_not_pd": float(loss[at_points & not_pd].sum() / points),
                    "loss_point_max": _nan_stat(np.max, loss[at_points]) / points,
                    "stage_loss": float(stage[at_points].sum() / points),
                    "equation": float(equation[at_points].sum() / points),
                    "equation_not_pd": float(
                        equation[at_points & not_pd].sum() / points
                    ),
                }
            )


def _log_curves(run_id: str, steps: list[int], curves: dict[str, list[float]]) -> None:
    import mlflow
    from mlflow.entities import Metric

    now = int(time.time() * 1000)
    metrics = [
        Metric(key, float(value), now, step)
        for key, values in curves.items()
        for step, value in zip(steps, values, strict=True)
    ]
    mlflow.MlflowClient().log_batch(run_id, metrics=metrics)


def seed_rows(
    problem: Problem,
    seed: int,
    result: Result,
    probe: Probe,
    loss: CordesLoss,
    metrics: Mapping[str, Any],
    checkout: str,
) -> tuple[dict, list[dict]]:
    """A seed's row of c_pinn_t1.csv and its rows of c_pinn_t1_targets.csv.

    The seed row also holds ``failed``, not a CSV column: whether the seed
    failed by the rule of :func:`~maesolvers.metrics.seed_error`.

    Parameters
    ----------
    problem, seed
        What was solved, and the seed.
    result
        The solve's result.
    probe
        The probe that watched the solve.
    loss
        The solver's loss, for the linearisation of a step.
    metrics
        :func:`~maesolvers.metrics.evaluate` of the result.
    checkout
        The commit of the checkout, for the ``commit`` column.

    Returns
    -------
    tuple
        The seed row and one row per target of Table 4.8.
    """
    info = result.info
    u = result.u(probe.points)
    targets = []
    for target in TARGETS:
        i = probe.first_below(target)
        epochs = PAPER[target]["epochs"]
        l2_paper, linf_paper = probe.at(int(epochs))
        row: dict[str, Any] = {
            "problem": problem.name,
            "seed": seed,
            "target": target,
            "reached": i is not None,
            "paper_epochs": int(epochs),
            "l2_at_paper_epochs": l2_paper,
            "linf_at_paper_epochs": linf_paper,
            "commit": checkout,
        }
        if i is not None:
            step = probe.steps[i]
            row |= {
                "epochs": step,
                "newton_iterations": loss.linearisation(step - 1),
                "time": probe.train_time[i],
                "l2": probe.l2[i],
                "linf": probe.linf[i],
            }
        targets.append(row)
    seed_row = {
        "problem": problem.name,
        "seed": seed,
        "grid_max": metrics["max"],
        "grid_rms": metrics["rms"],
        "l2": float(np.sqrt(np.mean((u - probe.exact) ** 2))),
        "linf": float(np.max(np.abs(u - probe.exact))),
        "nonconvex_fraction": metrics["nonconvex_fraction"],
        "iterations": info["iterations"],
        "stop": info["stop"],
        "loss": info["loss_terms"]["loss"],
        "equation": info["loss_terms"]["equation"],
        "lift_boundary_misfit": info["network"]["lift_boundary_misfit"],
        "time": info["time"],
        "device": info["device"],
        "threads": info["threads"],
        "commit": checkout,
        "failed": seed_error(result) is None,
    }
    return seed_row, targets


def run_seed(
    seed: int, options: dict, label: str, prefix: str = ""
) -> tuple[dict, list[dict]]:
    """Train one seed on T1, log it to MLflow, and return its rows (:func:`seed_rows`).

    The MLflow run is named ``<prefix> seed=<seed> <label>``.
    """
    import mlflow
    import torch

    torch.set_num_threads(int(os.environ.get("THREADS_PER_SEED", "1")))
    problem = CATALOGUE["T1"]
    preset = CPINN(seed=seed, accelerator="gpu", **options)
    solver = with_parts(preset, network=Probed(network=preset.network))
    loss = preset.loss
    assert isinstance(loss, CordesLoss)
    probe = Probe(problem)
    logger = tracking.MLflowLogger()
    name = f"{prefix} seed={seed} {label}".strip()
    with tracking.run("maesolvers-cpinn-T1", run_name=name) as active:
        mlflow.set_tags({"preset": "CPINN", "benchmark": "c_pinn"})
        result = solver.solve(problem, callbacks=[probe, logger])
        curves = {"l2": probe.l2, "linf": probe.linf, "train_time": probe.train_time}
        _log_curves(active.info.run_id, probe.steps, curves)
        metrics = logger.evaluation or evaluate(result)
        seed_row, targets = seed_rows(
            problem, seed, result, probe, loss, metrics, commit()
        )
        for row in targets:
            if row["reached"]:
                mlflow.log_metrics(
                    {
                        f"epochs_to_{row['target']:.0e}": row["epochs"],
                        f"linf_at_{row['target']:.0e}": row["linf"],
                        f"time_to_{row['target']:.0e}": row["time"],
                    }
                )
        mlflow.log_metrics({"l2_final": seed_row["l2"], "linf_final": seed_row["linf"]})
        mlflow.log_params(
            {"device": result.info["device"], "threads": seed_row["threads"]}
        )
    return seed_row, targets


def lift_alone(problem: Problem, seed: int = 0) -> dict[str, float]:
    """Measure the lift ``G`` of the preset's ansatz alone, without training.

    Parameters
    ----------
    problem
        A problem ``CPINN`` supports, with an exact solution.
    seed
        Draws the collocation points, as the preset's.

    Returns
    -------
    dict
        At the 200 x 200 grid of the paper: ``lift_l2`` and ``lift_linf``,
        the errors of ``G``. At the collocation points: the smallest
        eigenvalue of ``D^2 G`` (``lift_min_eigenvalue``) and the extremes
        of ``det D^2 G / f`` (``lift_det_ratio_min``, ``lift_det_ratio_max``).
        On the shared evaluation grid: the errors (``lift_max``,
        ``lift_rms``), the largest at the grid's boundary points
        (``lift_boundary_max``), the share of points where ``D^2 G`` has a
        negative eigenvalue (``lift_nonconvex_fraction``) and the smallest
        eigenvalue (``lift_eigmin``). And the ansatz's own report,
        ``lift_boundary_misfit``.
    """
    import torch

    from maesolvers.neural import functional

    exact = problem.exact
    assert exact is not None
    context = CPINN(seed=seed).setup(problem)
    lift, report = context.model.lift, context.model.report  # TransfiniteDirichlet

    def errors(points: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            values = lift(torch.tensor(points, dtype=torch.float64)).numpy()
        return np.abs(values - exact(points))

    def hessians(points: np.ndarray) -> torch.Tensor:
        x = torch.tensor(points, dtype=torch.float64)
        return functional.hessian(lift, x, create_graph=False).detach()

    paper = errors(probe_points(problem))
    interior = np.asarray(context.collocation.interior)
    hess = hessians(interior)
    ratio = (torch.linalg.det(hess) / torch.tensor(context.f)).numpy()
    grid = shared_grid(problem.domain)
    error = errors(grid)
    eig = torch.linalg.eigvalsh(hessians(grid))[:, 0].numpy()
    boundary = ~problem.domain.interior(grid)
    return {
        "lift_l2": float(np.sqrt(np.mean(paper**2))),
        "lift_linf": float(np.max(paper)),
        "lift_min_eigenvalue": float(torch.linalg.eigvalsh(hess)[:, 0].min()),
        "lift_det_ratio_min": float(ratio.min()),
        "lift_det_ratio_max": float(ratio.max()),
        "lift_max": float(error.max()),
        "lift_rms": float(np.sqrt(np.mean(error**2))),
        "lift_boundary_max": float(error[boundary].max()),
        "lift_nonconvex_fraction": float(np.mean(eig < 0)),
        "lift_eigmin": float(eig.min()),
        "lift_boundary_misfit": float(report["lift_boundary_misfit"]),
    }


def run_lift_alone(problem_id: str, seed: int) -> dict[str, float]:
    """Log :func:`lift_alone` as the MLflow run ``diagnostic-lift-alone``."""
    import mlflow

    problem = CATALOGUE[problem_id]
    experiment = f"maesolvers-cpinn-{problem.name}"
    with tracking.run(experiment, run_name="diagnostic-lift-alone") as active:
        mlflow.set_tags({"preset": "CPINN", "benchmark": "c_pinn"})
        mlflow.log_params(
            {"lift_degree": CPINN.lift_degree, "seed": seed, "problem": problem.name}
        )
        measures = lift_alone(problem, seed)
        mlflow.log_metrics(measures)
        print(f"MLflow run {active.info.run_id} in {experiment}")
    return measures


def diagnose_seed(
    seed: int, options: dict, label: str, problem_id: str
) -> list[dict[str, Any]]:
    """Train one seed with a :class:`StageProbe`, log it, return its rows."""
    import mlflow
    import torch

    torch.set_num_threads(int(os.environ.get("THREADS_PER_SEED", "1")))
    problem = CATALOGUE[problem_id]
    preset = CPINN(seed=seed, accelerator="gpu", **options)
    loss = preset.loss
    assert isinstance(loss, CordesLoss)
    probe = StageProbe(problem, loss, preset.max_steps)
    solver = with_parts(preset, network=Probed(network=preset.network))
    logger = tracking.MLflowLogger()
    experiment = f"maesolvers-cpinn-{problem.name}"
    name = f"diagnostic-stages seed={seed} {label}".strip()
    with tracking.run(experiment, run_name=name) as active:
        mlflow.set_tags({"preset": "CPINN", "benchmark": "c_pinn"})
        _ON_BUILD[:] = [probe.start]  # a worker may have run another seed
        try:
            solver.solve(problem, callbacks=[probe, logger])
        finally:
            _ON_BUILD.clear()
        run_id = active.info.run_id
        _log_curves(run_id, probe.curve_steps, probe.curves)
        checkout = commit()
        rows = [
            {**row, "seed": seed, "commit": checkout, "run_id": run_id}
            for row in probe.rows
        ]
        for row in rows:
            if row["group"] == "all" and row["state"] == "network":
                mlflow.log_metrics(
                    {
                        f"stage_{key}": float(row[key])
                        for key in ("grid_max", "grid_nonconvex_fraction", "not_pd")
                    },
                    step=int(row["step"]),
                )
        mlflow.log_text(_csv_text(CHECK_FIELDS, rows), "checks.csv")
    return rows


def _cell(value: Any) -> Any:
    return f"{value:.6e}" if isinstance(value, float) else value


def _csv_text(fields: tuple[str, ...], rows: list[dict]) -> str:
    lines = [",".join(fields)]
    lines += [",".join(str(_cell(row.get(k, ""))) for k in fields) for row in rows]
    return "\n".join(lines) + "\n"


def write(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    """Write ``rows`` with the columns ``fields``; a missing value is empty."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k, "")) for k in fields})


def band(values: list[float | None]) -> str:
    """Median and 5% to 95% quantiles over the seeds, a failed seed as inf (ADR 0007)."""
    s = summarize_errors(values, threshold=np.inf)
    return f"{s.median:.4g} [{s.q05:.4g}, {s.q95:.4g}], {s.failed} failed"


def inside(values: list[float | None], published: float) -> bool:
    """Whether the published number lies in the 5% to 95% band of ``values``."""
    s = summarize_errors(values, threshold=np.inf)
    return bool(s.q05 <= published <= s.q95)


def summary(seeds_csv: Path, targets_csv: Path) -> None:
    """Print the bands of the receipts against Table 4.8."""
    with seeds_csv.open() as file:
        seeds = list(csv.DictReader(file))
    with targets_csv.open() as file:
        targets = list(csv.DictReader(file))
    for key in ("grid_max", "grid_rms", "l2", "linf", "time"):
        print(f"final {key}: {band([float(r[key]) for r in seeds])}")
    stops = [r["stop"] for r in seeds]
    print(f"stops: {dict((s, stops.count(s)) for s in sorted(set(stops)))}")
    for target in TARGETS:
        rows = [r for r in targets if float(r["target"]) == target]
        print(
            f"target {target:.0e}: reached by {sum(r['reached'] == 'True' for r in rows)}"
        )
        for key, paper in (
            ("epochs", "epochs"),
            ("newton_iterations", "newton"),
            ("time", "time"),
            ("l2", "l2"),
            ("linf", "linf"),
        ):
            values = [float(r[key]) if r["reached"] == "True" else None for r in rows]
            published = PAPER[target][paper]
            mark = "inside" if inside(values, published) else "outside"
            print(f"  {key}: {band(values)}; paper {published:.4g}, {mark}")
        for key in ("l2_at_paper_epochs", "linf_at_paper_epochs"):
            values = [
                float(r[key]) if r[key] not in ("", "nan") else None for r in rows
            ]
            print(f"  {key}: {band(values)}")


def diagnosis_summary(checks_csv: Path) -> None:
    """Print, for each state of the checks CSV, the median and range over the seeds.

    On the shared grid: the non-convex share, the smallest eigenvalue and
    the largest error, and the first and last in the group farthest from the
    corner, and the largest error at the grid's boundary points. At the
    collocation points: how many have a cofactor that is not positive
    definite, and their share; the Cordes weights there and elsewhere, signed
    (the medians, and the extremes at the ``not_pd`` points) and in size (the
    quartiles and the largest of ``|w|``, and the ratios of the median and of
    the largest at the ``not_pd`` points to those at the others); the loss
    that starts and the loss that ends; the share of the ``not_pd`` points in
    the loss that starts and in the equation's residual; the points within
    0.1 of the corner (:data:`NEAR`), and the share of these points, of the
    farthest group and of the largest single point in the loss that starts,
    the loss that ends and the equation's residual.
    """
    with checks_csv.open() as file:
        rows = list(csv.DictReader(file))
    table = {(r["state"], r["step"], r["seed"], r["group"]): r for r in rows}
    states = dict.fromkeys((r["state"], r["step"]) for r in rows)
    seeds = sorted({r["seed"] for r in rows}, key=int)
    far = GROUPS[-1][0]

    def column(state: tuple[str, str], group: str, key: str) -> np.ndarray:
        """The column ``key`` of ``group`` at ``state``, seed by seed."""
        return np.array([float(table[(*state, seed, group)][key]) for seed in seeds])

    def show(name: str, values: np.ndarray) -> str:
        return (
            f"{name} {np.median(values):.3g} [{values.min():.3g}, {values.max():.3g}]"
        )

    sizes = [
        f"abs_weight_{kind}_{name}"
        for kind in ("not_pd", "pd")
        for name, _ in QUARTILES
    ]
    for state in states:
        at = functools.partial(column, state)
        lines = [
            show(key, at("all", key))
            for key in (
                "grid_nonconvex_fraction",
                "grid_eigmin",
                "grid_max",
                "not_pd",
                "weight_not_pd_median",
                "weight_not_pd_min",
                "weight_not_pd_max",
                "weight_pd_median",
                *sizes,
                "loss",
                "stage_loss",
            )
        ]
        with np.errstate(divide="ignore", invalid="ignore"):
            lines.append(
                show(
                    "not_pd share of points", at("all", "not_pd") / at("all", "points")
                )
            )
            for name in ("median", "max"):
                ratio = at("all", f"abs_weight_not_pd_{name}") / at(
                    "all", f"abs_weight_pd_{name}"
                )
                lines.append(show(f"abs_weight {name} not_pd / pd", ratio))
            for key in ("loss", "equation"):
                share = at("all", f"{key}_not_pd") / at("all", key)
                lines.append(show(f"not_pd share of {key}", share))
            for key in ("grid_nonconvex_fraction", "grid_max"):
                lines.append(show(f"{far} {key}", at(far, key)))
            lines.append(show("boundary grid_max", at("boundary", "grid_max")))
            lines.append(
                show("near points", np.sum([at(g, "points") for g in NEAR], axis=0))
            )
            for key in ("loss", "stage_loss", "equation"):
                for name, groups in (("near", NEAR), (far, (far,))):
                    part = np.sum([at(group, key) for group in groups], axis=0)
                    lines.append(show(f"{name} share of {key}", part / at("all", key)))
            largest = at("all", "loss_point_max") / at("all", "loss")
            lines.append(show("largest point share of loss", largest))
        print(f"{state[0]} step {state[1] or '-'} ({len(seeds)} seeds):")
        for line in lines:
            print(f"  {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--max-steps", type=int, default=CPINN.max_steps)
    parser.add_argument("--interior-points", type=int, default=CPINN.interior_points)
    parser.add_argument("--warmup-steps", type=int, default=CPINN.warmup_steps)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None, help="the seed CSV")
    parser.add_argument("--summary", action="store_true", help="print, do not train")
    parser.add_argument("--problem", default="T1", help="T1 but for the diagnostics")
    parser.add_argument(
        "--name", default="", help="put before the MLflow run names, e.g. diagnostic-x"
    )
    parser.add_argument(
        "--lift-alone", action="store_true", help="measure the lift, do not train"
    )
    parser.add_argument(
        "--diagnose", action="store_true", help="train with a StageProbe"
    )
    args = parser.parse_args()
    options = {name: getattr(args, name) for name in OPTIONS}
    changed = {k: v for k, v in options.items() if v != getattr(CPINN, k)}
    label = " ".join(f"{k}={v}" for k, v in changed.items())
    if args.lift_alone:
        for key, value in run_lift_alone(args.problem, args.seeds[0]).items():
            print(f"{key}: {value:.6e}")
        return
    if args.diagnose:
        name = f"c_pinn_{args.problem.lower()}_checks.csv"
        checks = args.out or HERE / name
        if not args.summary:
            arguments = (label, args.problem)
            per_seed = _pool(
                args.workers, args.seeds, options, diagnose_seed, arguments
            )
            write(checks, CHECK_FIELDS, [row for rows in per_seed for row in rows])
            print(f"wrote {checks}")
        diagnosis_summary(checks)
        return
    if args.problem != "T1":
        parser.error("the receipts are on T1, Table 4.8's problem")
    if changed and args.out is None:
        parser.error(f"{', '.join(changed)} differ from the preset: give --out")
    out = args.out or HERE / "c_pinn_t1.csv"
    targets_out = out.with_name(out.stem + "_targets.csv")
    if args.summary:
        summary(out, targets_out)
        return
    start = time.time()
    arguments = (label or "preset", args.name)
    results = _pool(args.workers, args.seeds, options, run_seed, arguments)
    results = sorted(results, key=lambda r: r[0]["seed"])
    write(out, SEED_FIELDS, [seed for seed, _ in results])
    write(targets_out, TARGET_FIELDS, [row for _, rows in results for row in rows])
    summary(out, targets_out)
    print(f"failed seeds: {sum(seed['failed'] for seed, _ in results)}")
    print(f"wrote {out} and {targets_out} in {time.time() - start:.0f} s")


def _pool(
    workers: int,
    seeds: list[int],
    options: dict,
    function: Callable[..., Any],
    arguments: tuple,
) -> list[Any]:
    """``function(seed, options, *arguments)`` for every seed, ``workers`` at a time."""
    context = get_context("spawn")  # CUDA cannot be forked
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [pool.submit(function, s, options, *arguments) for s in seeds]
        return [f.result() for f in futures]


if __name__ == "__main__":
    main()
