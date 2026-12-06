"""Regenerate c_pinn_t1.csv and c_pinn_t1_targets.csv: CPINN on T1 over seeds 0 to 9.

Trains C-PINN (Hu, Jin and Li 2026) with the preset's defaults (``CPINN()``)
on T1, the paper's Example 4.5 (Table A.1), one seed per process, and
measures it as the paper's Table 4.8 does: every EVERY steps (the paper's
"every 10 epochs"), the l2 error (root mean square) and the l-infinity error
(max) at the 200 x 200 uniform grid of [0, 1]^2, ends included (Section 4,
"evaluated on a uniform 200 x 200 grid"). One step is one epoch: one
full-batch Adam step on the 10,000 collocation points.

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
  errors of this seed after the epochs the paper reports for the target.

c_pinn_t1.csv has one row per seed: :func:`~maesolvers.metrics.evaluate`
(``grid_max``, ``grid_rms``, ``nonconvex_fraction``: the shared evaluation
grid of ADR 0007), the l2 and l-infinity errors at the 200 x 200 grid after
the last step, the steps, why it stopped, the final loss terms, the lift's
misfit on the boundary, the time and the device.

Each seed is one MLflow run in maesolvers-cpinn-T1, named by its seed and
the settings that differ from the preset, with the probed curves (``l2``,
``linf``, ``train_time``, by step) and the steps to each target. The seeds
train at a time on the GPU of ``CUDA_VISIBLE_DEVICES``, each in its own
process with THREADS_PER_SEED CPU threads (default 1): a step is bound by
kernel launches, not by the GPU. Run it on a100server from the repository
root; --summary prints the bands of the CSVs against Table 4.8 without
training::

    CUDA_VISIBLE_DEVICES=1 python benchmarks/run_c_pinn.py
    CUDA_VISIBLE_DEVICES=1 python benchmarks/run_c_pinn.py --max-steps 2000 --out /tmp/c.csv
    CUDA_VISIBLE_DEVICES=1 python benchmarks/run_c_pinn.py --warmup-steps 0 --out /tmp/w.csv
    python benchmarks/run_c_pinn.py --summary
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from comparison import with_parts

from maesolvers import CPINN, T1, Problem, tracking
from maesolvers.core.callbacks import Callback
from maesolvers.core.solver import Solver
from maesolvers.metrics import evaluate, seed_error, summarize_errors
from maesolvers.neural import Collocation, CordesLoss, Network

if TYPE_CHECKING:
    import torch

HERE = Path(__file__).parent
EXPERIMENT = "maesolvers-cpinn-T1"
EVERY = 10
"""Steps between two probes, the paper's "every 10 epochs" (Section 4.6)."""
GRID = 200
"""Points per side of the paper's evaluation grid."""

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
)

_BUILT: list[torch.nn.Module] = []
"""The modules :class:`Probed` built in this process, the last one in training."""


@dataclass(frozen=True, kw_only=True)
class Probed(Network):
    """A network part that remembers the module it builds, for :class:`Probe`.

    Benchmark-only: the solver's callbacks see the step's metrics, not the
    module, and the probe needs the module during training.
    """

    network: Network

    def supports(self, problem: Problem) -> bool:
        """Whatever the wrapped network supports."""
        return self.network.supports(problem)

    def build(self, problem: Problem, collocation: Collocation) -> torch.nn.Module:
        """Build the wrapped network's module and remember it."""
        module = self.network.build(problem, collocation)
        _BUILT.append(module)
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


def _log_curves(probe: Probe, run_id: str) -> None:
    import mlflow
    from mlflow.entities import Metric

    now = int(time.time() * 1000)
    metrics = [
        Metric(key, float(value), now, step)
        for key, values in (
            ("l2", probe.l2),
            ("linf", probe.linf),
            ("train_time", probe.train_time),
        )
        for step, value in zip(probe.steps, values, strict=True)
    ]
    mlflow.MlflowClient().log_batch(run_id, metrics=metrics)


def run_seed(seed: int, options: dict, label: str) -> tuple[dict, list[dict]]:
    """Train one seed, log it to MLflow, and return its row and its target rows.

    The seed row also holds ``failed``, not a CSV column: whether the seed
    failed by the rule of :func:`~maesolvers.metrics.seed_error`.
    """
    import mlflow
    import torch

    torch.set_num_threads(int(os.environ.get("THREADS_PER_SEED", "1")))
    problem = T1
    preset = CPINN(seed=seed, accelerator="gpu", **options)
    solver = with_parts(preset, network=Probed(network=preset.network))
    loss = preset.loss
    assert isinstance(loss, CordesLoss)
    probe = Probe(problem)
    logger = tracking.MLflowLogger()
    with tracking.run(EXPERIMENT, run_name=f"seed={seed} {label}") as active:
        mlflow.set_tags({"preset": "CPINN", "benchmark": "c_pinn"})
        result = solver.solve(problem, callbacks=[probe, logger])
        _log_curves(probe, active.info.run_id)
        info = result.info
        u = result.u(probe.points)
        final_l2 = float(np.sqrt(np.mean((u - probe.exact) ** 2)))
        final_linf = float(np.max(np.abs(u - probe.exact)))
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
                mlflow.log_metrics(
                    {
                        f"epochs_to_{target:.0e}": step,
                        f"linf_at_{target:.0e}": probe.linf[i],
                        f"time_to_{target:.0e}": probe.train_time[i],
                    }
                )
            targets.append(row)
        mlflow.log_metrics({"l2_final": final_l2, "linf_final": final_linf})
        mlflow.log_params({"device": info["device"], "threads": info["threads"]})
    metrics = logger.evaluation or evaluate(result)
    seed_row = {
        "problem": problem.name,
        "seed": seed,
        "grid_max": metrics["max"],
        "grid_rms": metrics["rms"],
        "l2": final_l2,
        "linf": final_linf,
        "nonconvex_fraction": metrics["nonconvex_fraction"],
        "iterations": info["iterations"],
        "stop": info["stop"],
        "loss": info["loss_terms"]["loss"],
        "equation": info["loss_terms"]["equation"],
        "lift_boundary_misfit": info["network"]["lift_boundary_misfit"],
        "time": info["time"],
        "device": info["device"],
        "threads": info["threads"],
        "failed": seed_error(result) is None,
    }
    return seed_row, targets


def _cell(value: Any) -> Any:
    return f"{value:.6e}" if isinstance(value, float) else value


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--max-steps", type=int, default=CPINN.max_steps)
    parser.add_argument("--interior-points", type=int, default=CPINN.interior_points)
    parser.add_argument("--warmup-steps", type=int, default=CPINN.warmup_steps)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None, help="the seed CSV")
    parser.add_argument("--summary", action="store_true", help="print, do not train")
    args = parser.parse_args()
    options = {name: getattr(args, name) for name in OPTIONS}
    changed = {k: v for k, v in options.items() if v != getattr(CPINN, k)}
    if changed and args.out is None:
        parser.error(f"{', '.join(changed)} differ from the preset: give --out")
    out = args.out or HERE / "c_pinn_t1.csv"
    targets_out = out.with_name(out.stem + "_targets.csv")
    if args.summary:
        summary(out, targets_out)
        return
    label = " ".join(f"{k}={v}" for k, v in changed.items()) or "preset"
    start = time.time()
    context = get_context("spawn")  # CUDA cannot be forked
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = [pool.submit(run_seed, s, options, label) for s in args.seeds]
        results = sorted((f.result() for f in futures), key=lambda r: r[0]["seed"])
    write(out, SEED_FIELDS, [seed for seed, _ in results])
    write(targets_out, TARGET_FIELDS, [row for _, rows in results for row in rows])
    summary(out, targets_out)
    print(f"failed seeds: {sum(seed['failed'] for seed, _ in results)}")
    print(f"wrote {out} and {targets_out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
