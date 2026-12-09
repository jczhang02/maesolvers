"""The reference checks of #110 run from their command lines, without MLflow.

``benchmarks/check_gaussian_references.py`` and
``benchmarks/check_splitting_loss_ratio.py`` ran once as the MLflow runs that
``benchmarks/sources.md``, the catalogue and ``benchmarks/deep_ritz_splitting.md``
cite; these tests run them again so that a change to the catalogue or to the
command line that breaks them shows (#190). The Gaussian checks need mpmath,
which comes with sympy in the neural extra; their check ``quadrature`` first
runs ``exact`` at 30 digits, more than a minute, so it runs only with --slow.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from maesolvers import T1, T1b

ROOT = Path(__file__).parent.parent


def _load(name: str):
    """benchmarks/<name>.py as a module, in ``sys.modules`` while it runs."""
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


def test_the_loss_ratio_check_gives_the_ratios_finding_3_cites(capsys):
    check = _load("check_splitting_loss_ratio")
    t1, t1b = check.norms(T1, 1.0), check.norms(T1b, 4.0)
    for row in (t1, t1b):  # the closed forms are the catalogue's problems
        differences = ("exact_difference", "f_difference", "boundary_difference")
        assert max(row[key] for key in differences) < 1e-14
    assert (t1["ratio"], t1b["ratio"]) == pytest.approx((3.663, 223.7), rel=1e-3)
    check.main(["--no-mlflow"])
    assert "T1b over T1: 61.08;" in capsys.readouterr().out


@pytest.fixture
def gaussian(monkeypatch):
    """The Gaussian checks, mpmath's precision restored afterwards."""
    mpmath = pytest.importorskip("mpmath")
    monkeypatch.setattr(mpmath.mp, "dps", mpmath.mp.dps)  # the script sets 30
    return _load("check_gaussian_references")


def test_the_gaussian_checks_run_every_check_unless_some_are_named(
    gaussian, monkeypatch
):
    calls: list[str] = []

    def stub(name):
        def check(*args):
            calls.append(name)
            return {}

        return check

    for name in gaussian.CHECKS:
        monkeypatch.setattr(gaussian, name, stub(name))
    gaussian.main(["--no-mlflow"])  # refused by argparse's choices before 3.12
    assert calls == ["constants", "exact", "quadrature"]
    calls.clear()
    gaussian.main(["--no-mlflow", "quadrature"])  # exact gives its reference
    assert calls == ["exact", "quadrature"]
    with pytest.raises(SystemExit):
        gaussian.main(["--no-mlflow", "constant"])


def test_the_gaussian_constants_meet_their_closed_forms(gaussian, capsys):
    gaussian.main(["--no-mlflow", "constants"])
    out = capsys.readouterr().out
    differences = [float(x) for x in re.findall(r"relative difference (\S+)", out)]
    residuals = [float(x) for x in re.findall(r"at \d+ points (\S+)", out)]
    assert len(differences) == 4 and max(differences) < 1e-25  # c1 twice, c2, cg
    assert len(residuals) == 3 and max(residuals) < 1e-25  # T14, T15b, T15a
    digits = dict(re.findall(r"(c[12]): 12 significant digits (\S+)", out))
    assert float(digits["c1"]) == pytest.approx(1.63154599017, rel=1e-11)
    assert float(digits["c2"]) == pytest.approx(1.97316254030, rel=1e-11)


@pytest.mark.slow
def test_the_gaussian_quadrature_check_meets_the_reference(gaussian, capsys):
    """T15a's quadrature of the map against the reference of ``exact`` at 30 digits.

    Slow, so neither CI nor ``just remote-pins`` runs it. Run it after a
    change to the catalogue's Gaussians, T14, T15a or T15b, or to
    ``benchmarks/check_gaussian_references.py``: on a100server with one BLAS
    thread, after ``just push``, ``just remote env OMP_NUM_THREADS=1
    MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest --slow
    tests/test_reference_checks.py`` (#192).
    """
    gaussian.main(["--no-mlflow", "quadrature"])
    out = capsys.readouterr().out
    rows = re.findall(r"T15a N=\s*(\d+): max \|du - ref\| (\S+),.* (\S+)\n", out)
    assert [int(n) for n, _, _ in rows] == [8, 12, 16, 20, 24, 28, 32, 48, 64]
    assert max(float(du) for n, du, _ in rows if int(n) >= 20) < 1e-15
    assert max(float(fine) for n, _, fine in rows if int(n) >= 20) < 1e-15
    assert "the map of axis 1 is defined for x1 > -0.100374" in out
