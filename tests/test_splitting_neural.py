"""Training the Deep Ritz splitting on CPU: its losses and a few short solves.

Every solve here runs a schedule of a few epochs on a few points, so the
tests check the protocol (the stages, the resampling, the records), not
the accuracy; the accuracy is the reproduction's business
(benchmarks/deep_ritz_splitting.md).
"""

from dataclasses import dataclass
from typing import ClassVar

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
    Adam,
    Callback,
    DeepRitzSplitting,
    IdentityStart,
    MongeAmpereProjection,
    RitzLoss,
    SplittingSolver,
    TransportSampler,
    UniformSampler,
    VoronoiResampler,
)
from maesolvers.core import check_mass_balance, f_of_x  # noqa: E402
from maesolvers.metrics import evaluate  # noqa: E402
from maesolvers.neural import (  # noqa: E402
    Batch,
    Loss,
    PoissonRitzLoss,
    Resampler,
    functional,
    monge_ampere_projection,
)
from maesolvers.neural.splitting import Target  # noqa: E402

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


def test_the_ritz_loss_weights_both_transport_terms_by_c():
    # grad u = 2 x maps the boundary points (1, 0) and (0, 1) to (2, 0) and
    # (0, 2), off the target's boundary points (1, 0), (0, 1) and (0, 0).
    # into: from each image to its nearest target point, 1 and 1, mean 1;
    # onto: from each target point to its nearest image, 1, 1 and 4, mean 2.
    batch = _batch(
        boundary=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        g=None,
        target=transport_of(T12).target,
        target_boundary=torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float64
        ),
        hessian_target=torch.eye(2).expand(50, 2, 2),
    )
    terms = RitzLoss(boundary_weight=10.0)(_Quadratic(2.0), batch)
    assert float(terms["hessian"]) == pytest.approx(2.0)  # |2 I - I|^2
    assert float(terms["into"]) == pytest.approx(1.0)
    assert float(terms["onto"]) == pytest.approx(2.0)
    assert float(terms["loss"]) == pytest.approx(2.0 + 10.0 * (1.0 + 2.0))


def test_the_poisson_ritz_energy_of_the_start():
    batch = _batch()
    terms = PoissonRitzLoss()(_Quadratic(), batch)
    # |grad u|^2 / 2 + 2 sqrt(f) u = |x|^2 / 2 + |x|^2 with f = 1; g = u.
    expected = 1.5 * batch.interior.pow(2).sum(dim=-1).mean()
    assert float(terms["energy"]) == pytest.approx(float(expected))
    assert float(terms["boundary"]) == pytest.approx(0.0, abs=1e-24)


def test_the_poisson_ritz_loss_weights_the_boundary_misfit_by_c():
    batch = _batch()
    terms = PoissonRitzLoss(boundary_weight=1000.0)(_Quadratic(2.0), batch)
    # u = |x|^2: |grad u|^2 / 2 + 2 sqrt(f) u = 2 |x|^2 + 2 |x|^2 with f = 1,
    # and the misfit to g = |x|^2 / 2 is (|x|^2 / 2)^2 at a boundary point.
    energy = float(4.0 * batch.interior.pow(2).sum(dim=-1).mean())
    misfit = float((0.5 * batch.boundary.pow(2).sum(dim=-1)).pow(2).mean())
    assert misfit > 0.0
    assert float(terms["energy"]) == pytest.approx(energy)
    assert float(terms["boundary"]) == pytest.approx(misfit)
    assert float(terms["loss"]) == pytest.approx(energy + 1000.0 * misfit)


@pytest.mark.parametrize("dim", [2, 3])
def test_the_poisson_ritz_energy_takes_the_root_of_a_varying_f(dim):
    # Eq. (2.6): the start solves Delta u0 = 2 sqrt f in 2D, d f^(1/d) in d
    # dimensions. With f = (1 + |x|^2)^d its root is 1 + |x|^2, and f differs
    # from 1 and from its root at every point but the origin.
    rng = np.random.default_rng(3)
    interior = torch.tensor(rng.uniform(size=(50, dim)))
    boundary = torch.tensor(rng.uniform(size=(20, dim)))
    r2 = interior.pow(2).sum(dim=-1)
    batch = _batch(
        interior=interior,
        f=(1.0 + r2).pow(dim),
        boundary=boundary,
        g=0.5 * boundary.pow(2).sum(dim=-1),
    )
    terms = PoissonRitzLoss()(_Quadratic(), batch)
    # u = |x|^2 / 2: |grad u|^2 / 2 = |x|^2 / 2 and d f^(1/d) u = d (1 + |x|^2) |x|^2 / 2.
    expected = (0.5 * r2 + dim * (1.0 + r2) * 0.5 * r2).mean()
    assert float(terms["energy"]) == pytest.approx(float(expected), rel=1e-12)
    assert float(terms["boundary"]) == pytest.approx(0.0, abs=1e-24)


# Short solves


def _small(
    *,
    seed: int = 0,
    cells: int = 5,
    epochs: int | tuple[int, ...] = 6,
    target: Target = "frozen",
) -> DeepRitzSplitting:
    """The preset on a schedule of a few epochs and a few points."""
    return DeepRitzSplitting(
        target=target,
        interior_points=80,
        boundary_points=24,
        iterations=2,
        epochs=epochs,
        refine_epochs=(2, 2, 1),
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
    assert [r["epochs"] for r in records] == [6, 12, 18]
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
    # Each training runs its full budget, and its record keeps the loss of its
    # last step, as the callbacks saw it.
    assert [r["stop"] for r in records] == ["max_steps"] * 3
    ends = np.cumsum([r["steps"] for r in records])
    assert [r["loss"] for r in records] == [
        recorder.steps[end - 1][1]["loss"] for end in ends
    ]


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


def test_the_live_target_changes_the_iterates_only_through_a_resampling(t1_run):
    frozen = t1_run[0].info["splitting"]
    live = _small(target="live").solve(T1).info["splitting"]
    # The start trains without resampling, so it is the same; the iterations
    # train on the live targets after their resamplings.
    assert live[0]["parameters"] == frozen[0]["parameters"]
    assert all(
        a["parameters"] != b["parameters"]
        for a, b in zip(live[1:], frozen[1:], strict=True)
    )
    # Without a resampler there is nothing for the target to act on.
    plain = _small(cells=0).solve(T1).info["splitting"]
    still = _small(cells=0, target="live").solve(T1).info["splitting"]
    assert [r["parameters"] for r in still] == [r["parameters"] for r in plain]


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


def test_each_training_runs_on_its_own_split_of_the_schedule(monkeypatch):
    from maesolvers.neural import _training

    trainings = []  # the keyword arguments of each training, the start's first
    original_train = _training.train

    def train(*args, **kwargs):
        trainings.append(kwargs)
        return original_train(*args, **kwargs)

    recorder = Recorder()
    draws = []  # (training, its step) before which the resampler draws
    original_resample = VoronoiResampler.resample

    def resample(self, *args, **kwargs):
        # The refresh runs before its step: the recorder has seen the steps of
        # the earlier trainings (the offset) and the earlier steps of this one.
        step = len(recorder.steps) - trainings[-1]["offset"] + 1
        draws.append((len(trainings) - 1, step))
        return original_resample(self, *args, **kwargs)

    monkeypatch.setattr(_training, "train", train)
    monkeypatch.setattr(VoronoiResampler, "resample", resample)
    solver = _small(epochs=(6, 6, 8))
    result = solver.solve(T1, callbacks=[recorder])
    # Adam epochs 4, 4 and 7, then 2, 2 and 1 L-BFGS epochs of 2 steps: the
    # trainings split differently, and each gets its own budget and switch.
    budgets = [t["max_steps"] for t in trainings]
    assert budgets == list(solver.budgets()) == [8, 8, 9]
    switches = [t["optimizer"] for t in trainings]
    assert switches == [solver._stage_optimizer(k) for k in range(3)]
    assert [switch.after for switch in switches] == [4, 4, 7]
    assert [r["stop"] for r in result.info["splitting"]] == ["max_steps"] * 3
    # With every = 2 the points change before epochs 3, 5 and 7: steps 3 and 5
    # of iteration 1 (its 8 steps end in epoch 6), steps 3, 5 and 7 of
    # iteration 2. On iteration 1's split, epoch 7 would start at step 9.
    assert draws == [(1, 3), (1, 5), (2, 3), (2, 5), (2, 7)]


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
        epoch_steps=2,
    )
    recorder = Recorder()
    result = solver.solve(T12, callbacks=[recorder])
    records = result.info["splitting"]
    assert records[0]["steps"] == 0 and records[0]["stop"] == "none"
    assert records[1]["steps"] > 0
    assert [r["epochs"] for r in records] == [0, 2]  # no start ran
    # No start ran, so its record has no loss; iteration 1 keeps its last step's.
    assert records[0]["loss"] is None
    assert records[1]["loss"] == recorder.steps[-1][1]["loss"]
    assert set(result.info["loss_terms"]) == {"loss", "hessian", "into", "onto"}


# What the splitting computes: the target, the refreshed data, divergence


@dataclass(frozen=True, kw_only=True)
class _Recording(RitzLoss):
    """The Ritz loss, keeping every batch it is evaluated on, in order."""

    seen: ClassVar[list[Batch]] = []

    def __call__(self, u, batch):
        self.seen.append(batch)
        return super().__call__(u, batch)


@dataclass(frozen=True, kw_only=True)
class _Measuring(_Recording):
    """The recording Ritz loss, also measuring ``|D^2 u - P^n|^2`` at each evaluation.

    ``densities[i]`` is that of the network ``u`` the loss is evaluated on,
    at the points of ``seen[i]``, with the parameters of that evaluation.
    """

    densities: ClassVar[list[np.ndarray]] = []

    def __call__(self, u, batch):
        assert batch.hessian_target is not None
        hessians = functional.hessian(u, batch.interior, create_graph=False)
        misfit = hessians.detach() - batch.hessian_target
        self.densities.append(misfit.pow(2).sum(dim=(-2, -1)).numpy())
        return super().__call__(u, batch)


@dataclass(frozen=True, kw_only=True)
class _Hessians(_Recording):
    """The recording Ritz loss, also keeping the Hessians of ``u`` at each evaluation.

    ``hessians[i]`` is the Hessian of the network ``u`` the loss is evaluated
    on, at the points of ``seen[i]``, with the parameters of that evaluation.
    """

    hessians: ClassVar[list[np.ndarray]] = []

    def __call__(self, u, batch):
        hessians = functional.hessian(u, batch.interior, create_graph=False)
        self.hessians.append(hessians.detach().numpy())
        return super().__call__(u, batch)


@dataclass(frozen=True, kw_only=True)
class _Known(Resampler):
    """A resampler that draws known points and weights, every other epoch."""

    drawn: ClassVar[list[tuple[np.ndarray, np.ndarray]]] = []
    indicated: ClassVar[list[np.ndarray]] = []  # the indicator at the drawn points

    def due(self, epoch):
        return epoch in (3, 5)

    def resample(self, domain, count, indicator, rng):
        k = len(self.drawn)
        points = np.random.default_rng(100 + k).uniform(0.05, 0.95, size=(count, 2))
        weights = np.linspace(1.0, 2.0 + k, count)
        weights = weights / weights.sum()
        values = indicator(points)
        assert values.shape == (count,) and np.all(np.isfinite(values))
        self.drawn.append((points, weights))
        self.indicated.append(values)
        return points, weights


@dataclass(frozen=True, kw_only=True)
class _NaN(Loss):
    """A loss that is never finite."""

    def __call__(self, u, batch):
        return {"loss": u(batch.interior).sum() * float("nan")}


_RITZ = RitzLoss(boundary_weight=100.0)
_POISSON = PoissonRitzLoss(boundary_weight=100.0)


def _tiny(
    *,
    loss: Loss = _RITZ,
    start: Loss | None = _POISSON,
    resampler: Resampler | None = None,
    iterations: int = 2,
    target: Target = "frozen",
) -> SplittingSolver:
    """A splitting of a few epochs on a few points; Adam moves the network visibly."""
    return SplittingSolver(
        network=ICNN(width=6, depth=2),
        loss=loss,
        sampler=UniformSampler(interior_points=40, boundary_points=16),
        optimizer=LBFGS(),
        projection=MongeAmpereProjection(),
        start=start,
        resampler=resampler,
        target=target,
        pretrain=Adam(lr=1e-2),
        iterations=iterations,
        epochs=6,
        refine_epochs=2,
        epoch_steps=2,
    )


def _iterate(solver, record):
    """The network with the parameters a record holds: the iterate ``u^n``."""
    from torch.nn.utils import vector_to_parameters

    module = solver.network.build(T1, solver.collocation(T1))
    vector = torch.tensor(record["parameters"], dtype=torch.float64)
    vector_to_parameters(vector, module.parameters())
    return module


def _projected(module, points):
    """``P^n`` at the points: the projected Hessian of ``module``, numpy."""
    x = torch.as_tensor(np.asarray(points), dtype=torch.float64)
    hessians = functional.hessian(module, x, create_graph=False).detach().numpy()
    return monge_ampere_projection(hessians, f_of_x(T1)(np.asarray(points)))


def test_each_iteration_fits_the_projection_of_the_frozen_last_iterate():
    _Recording.seen.clear()
    solver = _tiny(loss=_Recording(boundary_weight=100.0))
    result = solver.solve(T1)
    records = result.info["splitting"]
    targets = []  # the distinct targets, in the order the loss saw them
    for batch in _Recording.seen:
        target = batch.hessian_target
        assert target is not None
        if not targets or not torch.equal(target, targets[-1]):
            targets.append(target)
    # One target per iteration, the same in every evaluation of its training.
    assert len(targets) == 2
    interior = _Recording.seen[0].interior.numpy()
    f = f_of_x(T1)(interior)
    for n, target in enumerate(targets):
        p = target.numpy()
        np.testing.assert_allclose(np.linalg.det(p), f, rtol=1e-9)
        frozen = _iterate(solver, records[n])  # u^n: after training n
        np.testing.assert_allclose(p, _projected(frozen, interior), rtol=1e-10)
        # The iterate's own Hessian does not meet the constraint: P^n is not it.
        x = _Recording.seen[0].interior
        hessians = functional.hessian(frozen, x, create_graph=False).numpy()
        assert not np.allclose(np.linalg.det(hessians), f, rtol=1e-3)


def test_a_refresh_brings_the_resampler_points_and_the_frozen_target_there():
    _Recording.seen.clear()
    _Known.drawn.clear()
    solver = _tiny(
        loss=_Recording(boundary_weight=100.0), resampler=_Known(), iterations=1
    )
    result = solver.solve(T1)
    # Iteration 1: Adam steps 1 to 4 (epochs 1 to 4), L-BFGS epochs 5 and 6;
    # the points change before epochs 3 and 5.
    assert len(_Known.drawn) == 2
    base = _Recording.seen[0]
    frozen = _iterate(solver, result.info["splitting"][0])  # u^0, after the start
    for points, weights in _Known.drawn:
        fresh = [
            b for b in _Recording.seen if np.array_equal(b.interior.numpy(), points)
        ]
        assert fresh, "the loss never saw the resampled points"
        batch = fresh[0]
        np.testing.assert_array_equal(batch.f.numpy(), f_of_x(T1)(points))
        assert batch.weights is not None and batch.hessian_target is not None
        np.testing.assert_array_equal(batch.weights.numpy(), weights)
        np.testing.assert_allclose(
            batch.hessian_target.numpy(), _projected(frozen, points), rtol=1e-10
        )
        assert torch.equal(batch.boundary, base.boundary)
        assert torch.equal(batch.g, base.g)
    # The network has moved since u^0, so a target projected from it differs.
    moved = _iterate(solver, result.info["splitting"][1])
    points = _Known.drawn[0][0]
    assert not np.allclose(_projected(moved, points), _projected(frozen, points))
    # The evaluations before the first refresh use the sampler's points, and
    # the loss terms of the result are on the last refreshed data.
    assert base.weights is None
    assert np.array_equal(_Recording.seen[-1].interior.numpy(), _Known.drawn[-1][0])


def test_a_live_refresh_projects_the_target_from_the_network_being_trained():
    _Recording.seen.clear()
    _Hessians.hessians.clear()
    _Known.drawn.clear()
    _Known.indicated.clear()
    solver = _tiny(
        loss=_Hessians(boundary_weight=100.0),
        resampler=_Known(),
        iterations=1,
        target="live",
    )
    result = solver.solve(T1)
    assert len(_Known.drawn) == 2  # before epochs 3 (Adam) and 5 (L-BFGS)
    frozen = _iterate(solver, result.info["splitting"][0])  # u^0, after the start
    for (points, weights), indicated in zip(
        _Known.drawn, _Known.indicated, strict=True
    ):
        # The first evaluation on the new points sees the parameters of the
        # network v that the refresh saw (as in the test below).
        first = next(
            i
            for i, batch in enumerate(_Recording.seen)
            if np.array_equal(batch.interior.numpy(), points)
        )
        batch, hessians = _Recording.seen[first], _Hessians.hessians[first]
        f = f_of_x(T1)(points)
        np.testing.assert_array_equal(batch.f.numpy(), f)
        assert batch.weights is not None and batch.hessian_target is not None
        np.testing.assert_array_equal(batch.weights.numpy(), weights)
        # The target there is the projection of D^2 v, not of the frozen u^0.
        target = batch.hessian_target.numpy()
        np.testing.assert_allclose(
            target, monge_ampere_projection(hessians, f), rtol=1e-10
        )
        assert not np.allclose(target, _projected(frozen, points), rtol=1e-6)
        # The points are still placed by the misfit of v to P^n of u^0.
        stale = np.sum((hessians - _projected(frozen, points)) ** 2, axis=(-2, -1))
        np.testing.assert_allclose(indicated, stale, rtol=1e-10, atol=0.0)


def test_the_resampler_reads_the_misfit_of_the_network_being_trained():
    _Recording.seen.clear()
    _Measuring.densities.clear()
    _Known.drawn.clear()
    _Known.indicated.clear()
    solver = _tiny(
        loss=_Measuring(boundary_weight=100.0), resampler=_Known(), iterations=1
    )
    result = solver.solve(T1)
    assert len(_Known.indicated) == 2  # before epochs 3 (Adam) and 5 (L-BFGS)
    frozen = _iterate(solver, result.info["splitting"][0])  # u^0, after the start
    for (points, _), indicated in zip(_Known.drawn, _Known.indicated, strict=True):
        # The refresh runs just before the evaluation of its step, so the first
        # evaluation on the new points sees the parameters the resampler saw:
        # the indicator is |D^2 v - P^n|^2 of the network v being trained.
        first = next(
            i
            for i, batch in enumerate(_Recording.seen)
            if np.array_equal(batch.interior.numpy(), points)
        )
        density = _Measuring.densities[first]
        assert np.all(density > 0.0)
        np.testing.assert_allclose(indicated, density, rtol=1e-10, atol=0.0)
        # Not the misfit of the frozen u^0, whose projection P^n is.
        x = torch.as_tensor(points, dtype=torch.float64)
        hessians = functional.hessian(frozen, x, create_graph=False).numpy()
        stale = np.sum((hessians - _projected(frozen, points)) ** 2, axis=(-2, -1))
        assert not np.allclose(indicated, stale, rtol=1e-6, atol=0.0)


def test_the_next_evaluation_uses_the_batch_a_refresh_returns():
    from maesolvers.neural import _training

    seen = []

    @dataclass(frozen=True, kw_only=True)
    class Seeing(Loss):
        def __call__(self, u, batch):
            seen.append(batch.interior)
            return {"loss": (u(batch.interior) - 1.0).pow(2).mean()}

    base, fresh = (
        _batch(),
        _batch(interior=torch.full((50, 2), 0.25, dtype=torch.float64)),
    )
    calls = []

    def refresh(model, step):
        calls.append(step)
        return fresh if step == 3 else None

    module, steps, _ = _training.train(
        DeepRitzSplitting(),
        _Quadratic(),
        base,
        (),
        loss=Seeing(),
        optimizer=Adam(lr=1e-2),
        max_steps=5,
        refresh=refresh,
    )
    assert steps == 5 and calls == [1, 2, 3, 4, 5]
    assert [torch.equal(x, fresh.interior) for x in seen] == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert torch.equal(module.data.interior, fresh.interior)


def test_a_diverging_iteration_ends_the_solve():
    result = _tiny(loss=_NaN(), iterations=3).solve(T1)
    records = result.info["splitting"]
    assert [r["iteration"] for r in records] == [0, 1]
    assert records[0]["stop"] == "max_steps" and records[1]["stop"] == "diverged"
    assert records[1]["steps"] == 0
    assert result.info["stop"] == "diverged" and result.info["converged"] is False


def test_a_diverging_start_ends_the_solve_before_the_first_iteration():
    result = _tiny(start=_NaN()).solve(T1)
    records = result.info["splitting"]
    assert [(r["iteration"], r["stop"]) for r in records] == [(0, "diverged")]
    assert result.info["stop"] == "diverged" and result.info["iterations"] == 0
    assert set(result.info["loss_terms"]) == {"loss"}  # the start's loss
