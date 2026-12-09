"""The MLflow metrics of three receipts' rows: run_c0ip, run_feng_neilan, run_nd_grids.

Each logs the columns of a row that are numbers; a numpy integer or float
among them is a metric too, and a column that is neither a number nor logged
otherwise raises rather than being dropped (#183). The scripts import the
methods of ``maesolvers.fem``, which load without scikit-fem.
"""

from __future__ import annotations

import importlib.util
import sys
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
