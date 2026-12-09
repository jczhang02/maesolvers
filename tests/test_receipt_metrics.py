"""The MLflow metrics of three receipts' rows: run_c0ip, run_feng_neilan, run_nd_grids.

Each logs the columns of a row that are numbers; a numpy integer or float
among them is a metric too, and a column that is neither a number nor logged
otherwise raises rather than being dropped (#183). The scripts import the
methods of ``maesolvers.fem``, which load without scikit-fem. A real row of
run_c0ip and of run_nd_grids goes through its script's ``_log`` too, with
MLflow stubbed, so that the columns each call site logs otherwise are pinned
(#190).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent


def _load(name: str):
    """benchmarks/<name>.py as a module, in ``sys.modules`` while it runs.

    Only its own name leaves ``sys.modules`` afterwards: the modules it
    imports stay, since numpy's extensions cannot load twice in a process.
    """
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmarks" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


@pytest.mark.parametrize("name", ["run_c0ip", "run_feng_neilan", "run_nd_grids"])
def test_every_number_of_a_row_is_a_metric_and_other_columns_raise(name):
    metrics = _load(name).metrics
    row = {
        "problem": "T1",
        "n": 8,
        "dofs": np.int64(729),
        "l2": np.float32(0.5),
        "linf": 2.5e-3,
        "converged": True,
        "stop": "converged",
    }
    logged = {"problem", "stop", "n"}
    got = metrics(row, logged)
    assert got == {"dofs": 729.0, "l2": 0.5, "linf": 2.5e-3, "converged": 1.0}
    assert all(type(value) is float for value in got.values())
    with pytest.raises(TypeError, match="column stop = 'converged'"):
        metrics(row, {"problem", "n"})
    with pytest.raises(TypeError, match="column ok"):
        metrics({**row, "ok": np.bool_(True)}, logged)


def _stub_mlflow(module, monkeypatch) -> dict[str, set[str]]:
    """Stand in for mlflow and ``tracking.run``; return the names each logs."""
    logged: dict[str, set[str]] = {"params": set(), "metrics": set(), "tags": set()}

    @contextmanager
    def run(experiment, params, **kwargs):
        logged["params"].update(params)
        yield

    fake = types.SimpleNamespace(
        log_metrics=lambda metrics, **kwargs: logged["metrics"].update(metrics),
        set_tags=lambda tags: logged["tags"].update(tags),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setattr(module, "tracking", types.SimpleNamespace(run=run))
    return logged


@pytest.mark.parametrize(
    "name", [pytest.param("run_c0ip", marks=pytest.mark.fem), "run_nd_grids"]
)
def test_a_real_row_logs_every_column(name, monkeypatch):
    if name == "run_c0ip":
        pytest.importorskip("skfem")
    module = _load(name)
    logged = _stub_mlflow(module, monkeypatch)
    if name == "run_c0ip":
        # The interpolant needs no solve, and its stages and stop are strings.
        row = next(module.rows("start-t1", (2,), (8,), None, "interpolant", True))
    else:
        row = next(module.rows(True))  # T9 at n = 8, degree 1
    assert logged["params"] | logged["tags"] | logged["metrics"] == set(row)
