"""The diagnostics of benchmarks/run_deep_ritz_splitting.py (deep_ritz_splitting.md).

Each test pins one part of what the script adds for the diagnostics of the
start (Finding 3) and the PINN baseline (Finding 4) with a check that a
plausible slip there fails: the settings that reach the preset, the problem
of ``u / c`` and its measure, the point sets and their weights, the file of
each point set, the first measure below the threshold, the end of the
training among them, the row and the metrics of a PINN run, the PINN's rows
of Table 2, a probe that measures the network being trained without changing
its training, also in the second solve of a process, and the errors
themselves, on a module whose errors are known in closed form. A run with a
scale trains on and measures against the problem of ``u / c``, and a PINN run
records each load in its own column; these two call the script's runs
themselves, with MLflow stubbed (#192).
"""

import csv
import importlib.util
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from narrow import dirichlet_of, present

from maesolvers import T1, Callback, DeepRitzSplitting, DirichletICNN, Problem, T1b
from maesolvers.core import f_of_x

ROOT = Path(__file__).parent.parent


def _load(name: str):
    """benchmarks/<name>.py as a module, with the benchmarks on the path for its imports.

    The module is in ``sys.modules`` while it runs, where its dataclasses look.
    """
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmarks" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    path = [str(ROOT / "benchmarks"), *sys.path]
    with mock.patch.object(sys, "path", path), mock.patch.dict(sys.modules):
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


drs = _load("run_deep_ritz_splitting")

_X = np.random.default_rng(0).uniform(size=(20, 2))


# The settings of the start


def test_the_adam_rate_and_the_initial_spread_reach_the_preset():
    options = drs.schedule_options(1, [70, 192], [70, 70], None, 1000.0, 1e-4, 0.3)
    solver = drs.preset(0, 3, "cpu", options, "frozen")
    assert solver.pretrain.lr == 1e-4 and solver.adam_lr == 1e-4
    assert solver.network.init_std == 0.3 and solver.init_std == 0.3
    assert solver.loss.boundary_weight == 1000.0
    assert solver.epochs == (70, 192) and solver.refine_epochs == (70, 70)
    assert solver.pretraining(0) == 0 and solver.pretraining(1) == 122
    default = drs.schedule_options(25, list(drs.PAPER_EPOCHS), [70], None)
    assert default["adam_lr"] == DeepRitzSplitting().adam_lr
    assert default["init_std"] == DeepRitzSplitting().init_std


# The problem of u / c


@pytest.mark.parametrize("c", [10.0, 0.01])
def test_the_scaled_problem_is_solved_by_u_over_c(c):
    problem = drs.scaled(T1b, c)
    assert problem.name == "T1b"
    assert np.allclose(f_of_x(problem)(_X), f_of_x(T1b)(_X) / c**2, rtol=1e-14)
    g, g_c = dirichlet_of(T1b).g, dirichlet_of(problem).g
    assert np.allclose(g_c(_X), g(_X) / c, rtol=1e-14)
    exact, exact_c = present(T1b.exact), present(problem.exact)
    assert np.allclose(exact_c(_X), exact(_X) / c, rtol=1e-14)
    # det D^2 (u / c) = f / c^2 at every point, from the Hessian in closed form.
    hessian = drs.exact_hessian("T1b", _X) / c
    assert np.allclose(np.linalg.det(hessian), f_of_x(problem)(_X), rtol=1e-12)


def test_scale_one_is_the_problem_itself_and_a_scale_is_positive():
    assert drs.scaled(T1, 1.0) is T1
    with pytest.raises(ValueError, match="positive"):
        drs.scaled(T1, 0.0)


def test_the_measure_of_a_scaled_problem_divides_u_and_its_hessian_by_c():
    plain, divided = drs.measure("T1b"), drs.measure("T1b", scale=10.0)
    assert np.array_equal(plain.x, divided.x)
    assert np.array_equal(plain.weights, divided.weights)
    assert np.allclose(divided.u, plain.u / 10.0, rtol=1e-15)
    assert np.allclose(divided.hessian, plain.hessian / 10.0, rtol=1e-15)


# Where the errors are measured


def _norm(at):
    return np.sqrt(np.sum(at.weights * np.sum(at.hessian**2, axis=(-2, -1))))


def test_the_gauss_rule_integrates_over_the_square():
    x, weights = drs.measure_points("T1b", "gauss")
    assert x.shape == (drs.GAUSS**2, 2) and np.all((x > 0.0) & (x < 1.0))
    assert weights.sum() == pytest.approx(1.0, rel=1e-13)
    # Exact for a polynomial of degree below 2 GAUSS in each variable.
    moment = np.sum(weights * x[:, 0] ** 5 * x[:, 1] ** 7)
    assert moment == pytest.approx(1.0 / 48.0, rel=1e-13)


def test_the_point_sets_agree_on_the_norm_of_the_hessian():
    # ||D^2 u||_{L^2} = 226.2 on T1b (deep_ritz_splitting.md); the trapezoidal
    # rule of the grid gives it to O(h^2), the Gauss rule to rounding.
    grid, gauss = _norm(drs.measure("T1b")), _norm(drs.measure("T1b", "gauss"))
    assert grid == pytest.approx(226.2, abs=0.05)
    assert gauss == pytest.approx(grid, rel=5e-4)


def test_the_collocation_points_are_the_interior_points_of_the_solve():
    collocation = DeepRitzSplitting(seed=3).collocation(T1b)
    x, weights = drs.measure_points("T1b", "collocation", collocation)
    assert np.array_equal(x, collocation.interior)
    assert np.allclose(weights, 1.0 / len(x)) and weights.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="collocation"):
        drs.measure_points("T1b", "collocation")


def test_each_point_set_after_the_first_has_its_own_csv():
    outs = drs.outputs(Path("/d/start.csv"), ["grid", "gauss", "collocation"])
    assert outs == {
        "grid": Path("/d/start.csv"),
        "gauss": Path("/d/start-gauss.csv"),
        "collocation": Path("/d/start-collocation.csv"),
    }


def test_the_curves_give_the_spread_over_the_seeds():
    rows = [
        {"problem": "T1b", "cells": "0", "iteration": "0", "epochs": "226",
         "relative_hessian_error": str(e)}
        for e in (0.2, 0.4, 19.0)
    ]  # fmt: skip
    spread = drs.curves(rows)[("T1b", 0)][0]
    assert spread.epochs == 226
    assert spread.median == 0.4 and spread.mean == pytest.approx(19.6 / 3)
    assert (spread.low, spread.high) == (0.2, 19.0)


# The PINN baseline


def test_the_first_probe_below_the_threshold_is_strictly_below():
    probe = drs.HessianProbe(drs.measure("T1"), every=10)
    probe.errors = [float("nan"), 0.08, 0.05, 0.049, 0.01]
    assert probe.first_below(0.05) == 3
    probe.errors = [float("nan"), 0.06]
    assert probe.first_below(0.05) is None


def _probed(errors, end=5.5, final=0.02):
    """A probe after a solve, every 25 steps, one training second between probes."""
    probe = drs.HessianProbe(drs.measure("T1"), every=25)
    probe.steps = [25 * (k + 1) for k in range(len(errors))]
    probe.times = [float(k + 1) for k in range(len(errors))]
    probe.errors = list(errors)
    probe.end, probe.final = end, final
    return probe


_INFO = {"iterations": 130, "stop": "max_steps", "loss_terms": {"loss": 1e-6},
         "device": "cpu"}  # fmt: skip


def test_a_pinn_row_takes_the_first_probe_below_the_threshold():
    # Below 5% first at the fourth probe (step 100, 4 s), and again after it.
    probe = _probed([float("nan"), 0.2, 0.06, 0.049, 0.03])
    row = drs.pinn_row("T1b", 3, 25, probe, _INFO, 12.0, 14.0)
    assert tuple(row) == drs.PINN_FIELDS
    assert row["reached"] == 1
    assert (row["steps_to_threshold"], row["time_to_threshold"]) == (100, 4.0)
    assert (row["steps"], row["stop"], row["time"]) == (130, "max_steps", 5.5)
    assert row["relative_hessian_error"] == 0.02
    assert row["min_relative_hessian_error"] == 0.03
    assert (row["problem"], row["seed"], row["every"]) == ("T1b", 3, 25)
    assert (row["loss"], row["device"]) == (1e-6, "cpu")
    assert (row["load_start"], row["load_end"]) == (12.0, 14.0)
    metrics = drs.pinn_metrics(row)
    assert metrics == {"success": 1.0, "wall_time": 4.0,
                       "final_relative_hessian_error": 0.02, "load_start": 12.0,
                       "load_end": 14.0}  # fmt: skip
    # Below 5% at the first probe, index 0.
    row = drs.pinn_row("T1", 0, 25, _probed([0.04, 0.03]), _INFO, 12.0, 14.0)
    assert row["reached"] == 1 and row["steps_to_threshold"] == 25
    assert row["time_to_threshold"] == drs.pinn_metrics(row)["wall_time"] == 1.0


def test_a_run_that_first_falls_below_the_threshold_at_its_end_reaches_it_there():
    # 130 steps: probes at steps 25 to 125, all above 5%, then the measure at
    # the end of the solve, below it, at step 130 and 5.5 s (#192).
    probe = _probed([0.4, 0.2, 0.09, 0.07, 0.06], end=5.5, final=0.045)
    assert probe.first_below(0.05) == 5
    row = drs.pinn_row("T1", 2, 25, probe, _INFO, 12.0, 14.0)
    assert row["reached"] == 1
    assert (row["steps_to_threshold"], row["time_to_threshold"]) == (130, 5.5)
    assert drs.pinn_metrics(row)["wall_time"] == 5.5
    assert row["min_relative_hessian_error"] == 0.06  # the probes' alone
    # A probe below the threshold comes first, and the end at it is not below.
    probe.errors[2] = 0.04
    assert probe.first_below(0.05) == 2
    probe.errors[2], probe.final = 0.09, 0.05
    assert probe.first_below(0.05) is None
    assert drs.pinn_row("T1", 2, 25, probe, _INFO, 12.0, 14.0)["reached"] == 0


def test_a_pinn_row_that_never_reaches_the_threshold_takes_the_cap():
    probe = _probed([0.4, 0.2, 0.06], end=3.5, final=0.055)
    row = drs.pinn_row("T1b", 0, 25, probe, _INFO, 12.0, 14.0)
    assert row["reached"] == 0
    assert (row["steps_to_threshold"], row["time_to_threshold"]) == ("", "")
    assert row["min_relative_hessian_error"] == 0.06
    metrics = drs.pinn_metrics(row)
    assert (metrics["success"], metrics["wall_time"]) == (0.0, 3.5)


def test_the_probe_times_leave_out_the_probes_own(monkeypatch):
    # Each measure takes 0.1 s and the training between them none, so the
    # training time stays near 0 however many measures ran.
    def slow(module, at):
        time.sleep(0.1)
        return {"relative_hessian_error": 0.5}

    monkeypatch.setattr(drs, "errors", slow)
    monkeypatch.setattr(drs, "_BUILT", [object()])
    probe = drs.HessianProbe(drs.measure("T1"), every=1)
    probe.on_solve_start(None, T1)
    for step in range(1, 5):
        probe.on_step_end(None, step, {})
    probe.on_solve_end(None, None)
    assert probe.steps == [1, 2, 3, 4] and probe.errors == [0.5] * 4
    assert max(*probe.times, probe.end) < 0.05


def test_the_pinn_rows_of_table_2_take_the_time_to_the_threshold_or_the_cap(
    tmp_path, capsys
):
    path = tmp_path / "pinn.csv"
    rows = [
        {"problem": "T1b", "seed": 0, "reached": 1, "steps_to_threshold": 400,
         "time_to_threshold": 60.0, "time": 900.0, "load_start": 10,
         "load_end": 12},
        {"problem": "T1b", "seed": 1, "reached": 0, "steps_to_threshold": "",
         "time_to_threshold": "", "time": 600.0, "load_start": 11,
         "load_end": 20},
    ]  # fmt: skip
    drs.write_rows(path, rows, "w", tuple(rows[0]))
    drs.pinn_summary(path)
    line = capsys.readouterr().out
    # 1 of 2, (1 + 10) / 2 minutes, 400 steps; Table 2's PINN at alpha = 4 is 2/10.
    assert line.startswith("T1b PINN: 1/2 ")
    assert "wall 5.50 min (load 10 to 20)" in line
    assert "steps to 5% 400" in line
    assert "paper 2/10 (inside" in line and "9.39 min" in line
    with path.open() as file:
        assert [r["reached"] for r in csv.DictReader(file)] == ["1", "0"]


# The probe on a short training (torch)


@pytest.mark.neural
def test_the_probe_measures_the_network_being_trained_and_changes_nothing():
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    bare = DirichletICNN(seed=0, max_steps=6, interior_points=40, boundary_points=16)
    plain = bare.solve(T1)
    solver = drs.with_parts(bare, network=drs.Probed(network=bare.network))
    probe = drs.HessianProbe(drs.measure("T1"), every=2)
    probed = solver.solve(T1, callbacks=[probe])
    # The same training, step by step.
    assert probed.info["history"] == plain.info["history"]
    assert len(plain.info["history"]) == 6
    assert np.array_equal(probed.u(_X), plain.u(_X))
    assert probe.steps == [2, 4, 6]
    times = [*probe.times, probe.end]
    assert times == sorted(times) and times[0] > 0.0
    # The last probe and the final measure see the trained network.
    module = drs._BUILT[-1]
    final = drs.errors(module, drs.measure("T1"))["relative_hessian_error"]
    assert probe.errors[-1] == final == probe.final
    assert probe.errors[0] != final


def _relative_hessian_error(result, at):
    """The relative Hessian error of a solve's ``Result.hessian`` on a measure."""
    h = result.hessian(at.x) - at.hessian
    return np.sqrt(np.sum(at.weights * np.sum(h**2, axis=(-2, -1)))) / _norm(at)


@pytest.mark.neural
def test_a_second_probed_solve_in_one_process_is_measured_on_its_own_network(
    monkeypatch,
):
    # The default --pinn run gives each worker process two seeds; the
    # probe of the second must measure the second network, not the first.
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    monkeypatch.setattr(drs, "_BUILT", [])
    at = drs.measure("T1")
    results, probes = [], []
    for seed in (0, 1):
        bare = DirichletICNN(
            seed=seed, max_steps=4, interior_points=40, boundary_points=16
        )
        solver = drs.with_parts(bare, network=drs.Probed(network=bare.network))
        probes.append(drs.HessianProbe(at, every=2))
        results.append(solver.solve(T1, callbacks=[probes[-1]]))
    assert len(drs._BUILT) == 2
    first, second = (_relative_hessian_error(r, at) for r in results)
    assert first != pytest.approx(second, rel=1e-6)
    assert probes[0].final == pytest.approx(first, rel=1e-12)
    assert probes[1].final == pytest.approx(second, rel=1e-12)
    assert probes[1].errors[-1] == probes[1].final


@pytest.mark.neural
def test_the_errors_of_the_exact_solution_times_one_plus_eps_are_eps_times_its_norms():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")

    class Multiple(torch.nn.Module):
        """T1's exact solution exp(|x|^2 / 2) times a parameter."""

        def __init__(self, factor):
            super().__init__()
            self.factor = torch.nn.Parameter(torch.tensor(factor, dtype=torch.float64))

        def forward(self, x):
            return self.factor * torch.exp(0.5 * torch.sum(x**2, dim=-1))

    eps = 0.01
    at = drs.measure("T1")
    got = drs.errors(Multiple(1.0 + eps), at)
    # D^2 ((1 + eps) u) - D^2 u = eps D^2 u, and likewise for u.
    assert got["relative_hessian_error"] == pytest.approx(eps, rel=1e-10)
    assert got["hessian_error"] == pytest.approx(eps * _norm(at), rel=1e-10)
    assert _norm(at) == pytest.approx(3.156, abs=5e-4)
    l2 = np.sqrt(np.sum(at.weights * at.u**2))
    assert got["l2_error"] == pytest.approx(eps * l2, rel=1e-10)


@pytest.mark.neural
def test_a_network_of_u_over_c_has_the_relative_hessian_error_of_its_multiple():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    solver = DeepRitzSplitting(seed=1)
    # Built as iterate_errors builds it, float64 once an iterate is loaded.
    module = solver.network.build(T1b, solver.collocation(T1b)).double()

    class Divided(torch.nn.Module):
        def __init__(self, inner, c):
            super().__init__()
            self.inner, self.c = inner, c

        def forward(self, x):
            return self.inner(x) / self.c

    plain = drs.errors(module, drs.measure("T1b"))
    divided = drs.errors(Divided(module, 10.0), drs.measure("T1b", scale=10.0))
    assert divided["relative_hessian_error"] == pytest.approx(
        plain["relative_hessian_error"], rel=1e-12
    )
    assert divided["hessian_error"] == pytest.approx(plain["hessian_error"] / 10.0)
    assert divided["l2_error"] == pytest.approx(plain["l2_error"] / 10.0)


# The runs themselves, MLflow stubbed (torch)


def _stub_mlflow(monkeypatch) -> dict[str, Any]:
    """Stand in for mlflow and the script's ``tracking``; return what a run logs."""
    logged: dict[str, Any] = {"runs": [], "metrics": {}, "params": {}, "steps": []}

    class Client:
        def log_metric(self, run_id, key, value, step=0):
            logged["steps"].append((key, step, value))

        def log_batch(self, run_id, metrics=()):
            logged["steps"].extend((m.key, m.step, m.value) for m in metrics)

    @contextmanager
    def run(
        experiment, params=None, run_name=None
    ) -> Generator[SimpleNamespace, None, None]:
        logged["runs"].append((experiment, run_name))
        yield SimpleNamespace(info=SimpleNamespace(run_id="stub"))

    def metric(key, value, timestamp, step):
        return SimpleNamespace(key=key, value=value, step=step)

    fake = SimpleNamespace(
        MlflowClient=Client,
        log_metrics=logged["metrics"].update,
        log_params=logged["params"].update,
        set_tags=lambda tags: None,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setitem(sys.modules, "mlflow.entities", SimpleNamespace(Metric=metric))
    monkeypatch.setattr(
        drs, "tracking", SimpleNamespace(run=run, MLflowLogger=Callback)
    )
    return logged


def _exact_splitting(torch):
    """A stand-in for the preset whose every iterate solves the problem it is given.

    Its network is T1b's exact solution ``exp(2 |x|^2)`` times its one
    parameter, and its solve records that parameter as ``u_c / u`` of the
    problem it solved, so its iterates are that problem's exact solution.
    """

    class Multiple(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.factor = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

        def forward(self, x):
            return self.factor * torch.exp(2.0 * torch.sum(x**2, dim=-1))

    class Exact:
        network = SimpleNamespace(build=lambda problem, collocation: Multiple())

        def __init__(self):
            self.solved: list[Problem] = []

        def collocation(self, problem):
            return None

        def solve(self, problem, callbacks=()):
            self.solved.append(problem)
            x = np.array([[0.3, 0.6]])
            factor = present(problem.exact)(x)[0] / present(T1b.exact)(x)[0]
            records = [
                {"iteration": k, "epochs": 226 + 192 * k, "steps": 10, "time": 1.0 + k,
                 "stop": "max_steps", "loss": 1.0, "parameters": [float(factor)]}
                for k in (0, 1)
            ]  # fmt: skip
            return SimpleNamespace(info={"splitting": records, "device": "cpu"})

    return Exact()


@pytest.mark.neural
def test_the_iterates_are_measured_against_the_solution_of_the_scaled_problem():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    # u / 10, (1 + eps) u / 10 and u against the solution u / 10 of T1b / 10.
    eps = 0.01
    rows = drs.iterate_errors(
        "T1b", _exact_splitting(torch), [[0.1], [0.1 * (1 + eps)], [1.0]], scale=10.0
    )
    assert rows[0]["relative_hessian_error"] < 1e-12 and rows[0]["l2_error"] < 1e-12
    assert rows[1]["relative_hessian_error"] == pytest.approx(eps, rel=1e-10)
    assert rows[2]["relative_hessian_error"] == pytest.approx(9.0, rel=1e-10)


@pytest.mark.neural
def test_a_run_with_a_scale_trains_on_and_measures_the_problem_of_u_over_c(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    logged = _stub_mlflow(monkeypatch)
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    solver = _exact_splitting(torch)
    monkeypatch.setattr(drs, "preset", lambda *args: solver)
    options = drs.schedule_options(1, [226, 192], [70], None)
    rows, _ = drs.run_seed("T1b", 0, 3, "cpu", "cells={} seed={}", options, scale=10.0)
    (problem,) = solver.solved
    assert np.allclose(f_of_x(problem)(_X), f_of_x(T1b)(_X) / 100.0, rtol=1e-14)
    # Its iterates solve T1b / 10, and are measured against u / 10.
    assert [r["iteration"] for r in rows["grid"]] == [0, 1]
    assert max(r["relative_hessian_error"] for r in rows["grid"]) < 1e-12
    assert logged["metrics"]["final_relative_hessian_error"] < 1e-12
    assert logged["metrics"]["success"] == 1.0
    assert logged["params"]["scale"] == 10.0
    assert logged["runs"] == [("maesolvers-deep-ritz-splitting-T1b", "cells=0 seed=3")]


@pytest.mark.neural
def test_a_pinn_run_records_each_load_in_its_own_column(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    logged = _stub_mlflow(monkeypatch)
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    monkeypatch.setattr(drs, "_BUILT", [])
    monkeypatch.setattr(
        drs,
        "DirichletICNN",
        lambda seed: DirichletICNN(
            seed=seed, max_steps=4, interior_points=40, boundary_points=16
        ),
    )
    loads = [3.0, 7.0]  # before the solve, after it
    monkeypatch.setattr(drs.os, "getloadavg", lambda: (loads.pop(0), 0.0, 0.0))
    row = drs.pinn_seed("T1", 0, 2, "pinn seed={}")
    assert loads == []
    assert (row["load_start"], row["load_end"]) == (3.0, 7.0)
    metrics = logged["metrics"]
    assert (metrics["load_start"], metrics["load_end"]) == (3.0, 7.0)
    assert row["steps"] == 4 and [s for _, s, _ in logged["steps"]] == [2, 4, 2, 4]
