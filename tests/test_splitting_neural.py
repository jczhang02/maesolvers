"""Training the Deep Ritz splitting on CPU: its losses and a few short solves.

Every solve here runs a schedule of a few epochs on a few points, so the
tests check the protocol (the stages, the resampling, the records), not
the accuracy; the accuracy is the reproduction's business
(benchmarks/deep_ritz_splitting.md).
"""

import numpy as np
import pytest
from narrow import transport_of

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from maesolvers import (  # noqa: E402
    ICNN,
    LBFGS,
    T1,
    T12,
    Callback,
    DeepRitzSplitting,
    IdentityStart,
    MongeAmpereProjection,
    RitzLoss,
    SplittingSolver,
    TransportSampler,
    VoronoiResampler,
)
from maesolvers.core import check_mass_balance  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402
from maesolvers.neural import Batch, PoissonRitzLoss  # noqa: E402

pytestmark = pytest.mark.neural


class _Quadratic(torch.nn.Module):
    """``u = a |x|^2 / 2``, Hessian ``a I``."""

    def __init__(self, a=1.0):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(a, dtype=torch.float64))

    def forward(self, x):
        return 0.5 * self.a * x.pow(2).sum(dim=-1)


def _batch(**fields):
    rng = np.random.default_rng(0)
    interior = torch.tensor(rng.uniform(size=(50, 2)))
    boundary = torch.tensor(rng.uniform(size=(20, 2)))
    data = {
        "interior": interior,
        "f": torch.ones(50, dtype=torch.float64),
        "boundary": boundary,
        "g": 0.5 * boundary.pow(2).sum(dim=-1),
        "f_boundary": torch.ones(20, dtype=torch.float64),
    }
    return Batch(**{**data, **fields})


# The losses


def test_the_ritz_loss_fits_the_hessian_to_the_target_in_the_frobenius_norm():
    u = _Quadratic()
    exact = RitzLoss()(u, _batch(hessian_target=torch.eye(2).expand(50, 2, 2)))
    assert float(exact["hessian"]) == pytest.approx(0.0, abs=1e-24)
    assert float(exact["boundary"]) == pytest.approx(0.0, abs=1e-24)
    terms = RitzLoss(boundary_weight=10.0)(
        _Quadratic(2.0), _batch(hessian_target=torch.eye(2).expand(50, 2, 2))
    )
    # |2 I - I|^2 = 2 at every point; the boundary misfit is (|x|^2 / 2)^2.
    assert float(terms["hessian"]) == pytest.approx(2.0)
    misfit = (0.5 * _batch().boundary.pow(2).sum(dim=-1)).pow(2).mean()
    assert float(terms["boundary"]) == pytest.approx(float(misfit))
    assert float(terms["loss"]) == pytest.approx(2.0 + 10.0 * float(misfit))


def test_the_ritz_loss_takes_the_weighted_sum_after_a_resampling():
    weights = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    weights = weights / weights.sum() * 3.0
    target = torch.eye(2).expand(50, 2, 2)
    terms = RitzLoss()(_Quadratic(2.0), _batch(hessian_target=target, weights=weights))
    assert float(terms["hessian"]) == pytest.approx(2.0 * 3.0)


def test_the_ritz_loss_needs_the_target_of_the_splitting():
    with pytest.raises(ValueError, match="hessian_target"):
        RitzLoss()(_Quadratic(), _batch())


def test_the_ritz_loss_takes_the_transport_terms_on_a_transport_problem():
    boundary = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    batch = _batch(
        boundary=boundary,
        g=None,
        target=transport_of(T12).target,
        target_boundary=boundary,
        hessian_target=torch.eye(2).expand(50, 2, 2),
    )
    terms = RitzLoss()(_Quadratic(), batch)  # grad u = x maps each point to itself
    assert set(terms) == {"loss", "hessian", "into", "onto"}
    assert float(terms["into"]) == float(terms["onto"]) == 0.0


def test_the_poisson_ritz_energy_of_the_start():
    batch = _batch()
    terms = PoissonRitzLoss()(_Quadratic(), batch)
    # |grad u|^2 / 2 + 2 sqrt(f) u = |x|^2 / 2 + |x|^2 with f = 1; g = u.
    expected = 1.5 * batch.interior.pow(2).sum(dim=-1).mean()
    assert float(terms["energy"]) == pytest.approx(float(expected))
    assert float(terms["boundary"]) == pytest.approx(0.0, abs=1e-24)


# Short solves


def _small(*, seed: int = 0, cells: int = 5) -> DeepRitzSplitting:
    """The preset on a schedule of a few epochs and a few points."""
    return DeepRitzSplitting(
        interior_points=80,
        boundary_points=24,
        iterations=2,
        epochs=6,
        refine_epochs=2,
        last_refine_epochs=1,
        epoch_steps=2,
        pool=2000,
        cells=cells,
        every=2,
        seed=seed,
    )


class Recorder(Callback):
    def __init__(self):
        self.steps = []

    def on_step_end(self, solver, step, metrics):
        self.steps.append((step, dict(metrics)))


@pytest.fixture(scope="module")
def t1_run():
    recorder = Recorder()
    result = _small().solve(T1, callbacks=[recorder])
    return result, recorder


def test_a_solve_records_every_training_and_counts_the_steps_on(t1_run):
    result, recorder = t1_run
    records = result.info["splitting"]
    assert [r["iteration"] for r in records] == [0, 1, 2]
    assert sum(r["steps"] for r in records) == result.info["iterations"]
    assert [step for step, _ in recorder.steps] == list(
        range(1, result.info["iterations"] + 1)
    )
    assert "energy" in recorder.steps[0][1]  # the start's loss
    assert "hessian" in recorder.steps[-1][1]  # an iteration's loss
    times = [r["time"] for r in records]
    assert times == sorted(times) and times[-1] <= result.info["time"]
    assert result.info["stop"] == "max_steps" and result.info["converged"] is False
    assert set(result.info["loss_terms"]) == {"loss", "hessian", "boundary"}


def test_a_solve_is_measured_like_any_neural_result(t1_run):
    result, _ = t1_run
    metrics = evaluate(result)
    assert np.isfinite(metrics["max"]) and metrics["nonconvex_fraction"] == 0.0


def test_the_records_reload_the_iterates(t1_run):
    result, _ = t1_run
    from torch.nn.utils import vector_to_parameters

    from maesolvers.neural import _torch

    module = _torch.InputConvex(2, 10, 4, 1.0)
    last = result.info["splitting"][-1]["parameters"]
    vector_to_parameters(torch.tensor(last, dtype=torch.float64), module.parameters())
    points = np.random.default_rng(1).uniform(size=(20, 2))
    np.testing.assert_allclose(_torch.values(module, points, 2), result.u(points))


def test_a_seed_fixes_the_result():
    first = _small().solve(T1)
    second = _small().solve(T1)
    points = np.random.default_rng(2).uniform(size=(20, 2))
    np.testing.assert_array_equal(first.u(points), second.u(points))
    other = _small(seed=1).solve(T1)
    assert not np.array_equal(first.u(points), other.u(points))


def test_the_points_are_redrawn_when_the_resampler_is_due(monkeypatch):
    calls = []
    original = VoronoiResampler.resample

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(VoronoiResampler, "resample", counting)
    result = _small().solve(T1)
    # Iteration 1: 4 Adam epochs, 2 L-BFGS epochs; iteration 2: 5 and 1. With
    # every = 2 the points change before epochs 3 and 5 of each.
    assert len(calls) == 4
    assert all(r["stop"] == "max_steps" for r in result.info["splitting"][1:])
    calls.clear()
    _small(cells=0).solve(T1)
    assert not calls


def test_a_transport_problem_runs_from_the_identity_start():
    check_mass_balance(T12)
    solver = SplittingSolver(
        network=IdentityStart(network=ICNN(width=6, depth=2)),
        loss=RitzLoss(boundary_weight=1.0),
        sampler=TransportSampler(
            interior_points=60, boundary_points=30, target_points=30
        ),
        optimizer=LBFGS(),
        projection=MongeAmpereProjection(),
        iterations=1,
        epochs=2,
        refine_epochs=2,
        last_refine_epochs=2,
        epoch_steps=2,
    )
    result = solver.solve(T12)
    records = result.info["splitting"]
    assert records[0]["steps"] == 0 and records[0]["stop"] == "none"
    assert records[1]["steps"] > 0
    assert set(result.info["loss_terms"]) == {"loss", "hessian", "into", "onto"}
