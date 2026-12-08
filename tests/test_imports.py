"""``import maesolvers`` needs numpy and scipy only (ADR 0006); the command needs the cli extra.

``maesolvers.fem`` imports without scikit-fem too, and names the ``fem`` extra
when one of its functions is first used without it.
"""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "extra", ["jsonargparse", "torch", "lightning", "mlflow", "skfem"]
)
def test_import_maesolvers_does_not_import_an_extra(extra):
    code = f"import sys, maesolvers; sys.exit({extra!r} in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_the_command_without_the_cli_extra_exits_with_a_hint(monkeypatch, capsys):
    from maesolvers.cli import main

    monkeypatch.setitem(sys.modules, "jsonargparse", None)  # import fails
    with pytest.raises(SystemExit) as exit_info:
        main(["solve", "--problem", "T1"])
    assert exit_info.value.code == 2
    message = capsys.readouterr().err
    assert message.count("\n") == 1
    assert "jsonargparse" in message
    assert '"maesolvers[cli] @ git+https://github.com/jczhang02/maesolvers"' in message


def test_maesolvers_fem_imports_without_scikit_fem_and_names_the_extra():
    code = """
import sys
sys.modules["skfem"] = None  # import fails
import maesolvers.fem as fem
try:
    fem.solution
except ImportError as error:
    assert '"maesolvers[fem] @ git+https://github.com/jczhang02/maesolvers"' in str(error)
    assert error.__cause__ is not None
else:
    raise AssertionError("no ImportError")
try:
    from maesolvers.fem import domain_mesh  # noqa: F401
except ImportError as error:
    assert "fem extra" in str(error)
else:
    raise AssertionError("no ImportError")
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_the_c0ip_preset_is_configured_without_scikit_fem_and_names_it_to_solve():
    code = """
import sys
sys.modules["skfem"] = None  # import fails
from maesolvers import SOLVERS, T1, T9, T12, UnsupportedProblemError
solver = SOLVERS["FEC0IP"](n=4)
assert solver.supports(T1) and solver.supports(T9) and not solver.supports(T12)
try:
    solver.solve(T1)
except ImportError as error:
    assert '"maesolvers[fem] @ git+https://github.com/jczhang02/maesolvers"' in str(error)
else:
    raise AssertionError("no ImportError")
try:
    solver.solve(T12)
except UnsupportedProblemError:
    pass
else:
    raise AssertionError("T12 not refused")
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_the_finite_element_presets_need_the_fem_extra_to_solve_only():
    code = """
import sys
sys.modules["skfem"] = None  # import fails
from maesolvers import SOLVERS, T1, FEVanishingMoment
solver = SOLVERS["FEVanishingMoment"](n=4)
assert solver.supports(T1)
try:
    solver.solve(T1)
except ImportError as error:
    assert '"maesolvers[fem] @ git+https://github.com/jczhang02/maesolvers"' in str(error)
else:
    raise AssertionError("no ImportError")
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_the_fem_package_does_not_import_the_neural_package():
    # `import maesolvers` loads every family, so the top-level package is
    # replaced by a bare one: what loads is what maesolvers.fem itself imports.
    code = """
import importlib.util, sys, types
spec = importlib.util.find_spec("maesolvers")
package = types.ModuleType("maesolvers")
package.__path__ = list(spec.submodule_search_locations)
sys.modules["maesolvers"] = package
import maesolvers.fem, maesolvers.fem.dean_glowinski, maesolvers.fem.splines
assert "maesolvers.fem.splines" in sys.modules
loaded = sorted(name for name in sys.modules if name.startswith("maesolvers.neural"))
assert not loaded, loaded
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_a_spline_function_without_scikit_fem_names_the_extra():
    code = """
import sys
sys.modules["skfem"] = None  # import fails
import numpy as np
from maesolvers.fem.splines import SplineFunction
vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
spline = SplineFunction(vertices, np.array([[0, 1, 2]]), np.ones((1, 3)), 1)
try:
    spline(np.array([[0.2, 0.3]]))
except ImportError as error:
    assert '"maesolvers[fem] @ git+https://github.com/jczhang02/maesolvers"' in str(error)
    assert error.__cause__ is not None
else:
    raise AssertionError("no ImportError")
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_maesolvers_fem_has_no_other_names():
    import maesolvers.fem

    with pytest.raises(AttributeError, match="has no attribute 'mesh'"):
        maesolvers.fem.mesh  # noqa: B018
