"""C-PINN's parts: the Cordes loss and its training-loop hook, the transfinite ansatz.

The solves here train a few steps on a few points, so they check the
protocol, not the accuracy; the accuracy is benchmarks/c_pinn.md's business.
"""

import csv
import dataclasses
import functools
import importlib.util
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from maesolvers import (  # noqa: E402
    CPINN,
    LBFGS,
    MLP,
    RHS,
    T1,
    T2,
    Adam,
    Box,
    CordesLoss,
    Dirichlet,
    NeuralSolver,
    PenaltyLoss,
    Problem,
    TransfiniteDirichlet,
    UniformSampler,
)
from maesolvers.core import Callback, f_of_x  # noqa: E402
from maesolvers.metrics import evaluate, shared_grid  # noqa: E402
from maesolvers.neural import Batch, Collocation, Loss, _torch  # noqa: E402
from maesolvers.neural import functional as F  # noqa: E402

pytestmark = pytest.mark.neural


class _Function(torch.nn.Module):
    """A plain function of the points, as the module a loss is called with."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)


def _batch(points: np.ndarray, f: np.ndarray) -> Batch:
    """A batch of interior points and right-hand side, no boundary points."""
    tensor = torch.tensor(points, dtype=torch.float64)
    return Batch(
        interior=tensor,
        f=torch.tensor(f, dtype=torch.float64),
        boundary=tensor[:0],
        g=None,
        f_boundary=torch.zeros(0, dtype=torch.float64),
    )


def _t1_batch(m: int = 50, seed: int = 0) -> Batch:
    points = np.random.default_rng(seed).uniform(0.0, 1.0, size=(m, 2))
    return _batch(points, f_of_x(T1)(points))


def _t1_exact(x):
    return torch.exp(0.5 * (x**2).sum(dim=-1))


def _t1_boundary(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random points on the boundary of T1's unit square, and T1's data there."""
    points = Box((0.0, 0.0), (1.0, 1.0)).sample_boundary(n, np.random.default_rng(seed))
    return points, np.exp(0.5 * (points**2).sum(axis=-1))


# Kernels


def test_the_cofactor_of_a_2x2_matrix():
    hess = torch.tensor([[[2.0, 3.0], [5.0, 7.0]]], dtype=torch.float64)
    expected = torch.tensor([[[7.0, -5.0], [-3.0, 2.0]]], dtype=torch.float64)
    torch.testing.assert_close(F.cofactor(hess), expected)


@pytest.mark.parametrize("d", [1, 3, 4])
def test_the_cofactor_is_the_determinant_times_the_inverse_transpose(d):
    rng = np.random.default_rng(d)
    hess = torch.tensor(rng.normal(size=(6, d, d)), dtype=torch.float64)
    expected = torch.linalg.det(hess)[:, None, None] * torch.linalg.inv(hess).mT
    torch.testing.assert_close(F.cofactor(hess), expected)
    double = (F.cofactor(hess) * hess).sum(dim=(-2, -1))  # Jacobi: cof(H) : H
    torch.testing.assert_close(double, d * torch.linalg.det(hess))


def test_the_cofactor_of_a_singular_matrix_is_finite():
    hess = torch.tensor([[[1.0, 2.0], [2.0, 4.0]]], dtype=torch.float64)
    torch.testing.assert_close(
        F.cofactor(hess),
        torch.tensor([[[4.0, -2.0], [-2.0, 1.0]]], dtype=torch.float64),
    )


def test_the_cordes_weight_of_a_multiple_of_the_identity():
    c = torch.tensor([0.0, 0.5, 2.0], dtype=torch.float64)
    a = c[:, None, None] * torch.eye(2, dtype=torch.float64)
    torch.testing.assert_close(F.cordes_weight(a, 1e-8), 2 * c / (2 * c**2 + 1e-8))


# The training-loop hook


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Recording(Loss):
    """The plain residual loss, which tags each step's batch with its step and records.

    ``prepared`` holds the step of every ``prepare`` call, ``seen`` the tag of
    the batch of every evaluation.
    """

    prepared: list = dataclasses.field(default_factory=list)
    seen: list = dataclasses.field(default_factory=list)

    def prepare(self, u, batch, step):
        self.prepared.append(step)
        tag = torch.tensor(float(step), device=batch.f.device)
        return dataclasses.replace(batch, frozen={"step": tag})

    def __call__(self, u, batch):
        if batch.frozen is not None:
            self.seen.append(int(batch.frozen["step"]))
        return PenaltyLoss(convexity_weight=0.0)(u, batch)


@pytest.mark.parametrize("optimizer", [Adam(lr=1e-3), LBFGS()])
def test_the_loop_prepares_each_step_and_keeps_its_batch_for_every_evaluation(
    optimizer,
):
    loss = _Recording()
    solver = NeuralSolver(
        network=MLP(width=4, depth=1),
        loss=loss,
        sampler=UniformSampler(interior_points=20, boundary_points=0),
        optimizer=optimizer,
        max_steps=4,
        tol=1e-300,
    )
    assert solver.solve(T1).info["iterations"] == 4
    assert loss.prepared == [0, 1, 2, 3]
    # Each step's evaluations (L-BFGS's line search included) see its own batch.
    assert sorted(set(loss.seen)) == [0, 1, 2, 3]
    assert loss.seen == sorted(loss.seen)


class _Linear(torch.nn.Module):
    """``u(x) = w . x``, one trainable vector."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

    def forward(self, x):
        return x @ self.w


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Receiving(Loss):
    """A loss that records the points ``prepare`` gets and those it evaluates on."""

    received: list = dataclasses.field(default_factory=list)
    evaluated: list = dataclasses.field(default_factory=list)

    def prepare(self, u, batch, step):
        self.received.append(batch.interior)
        return dataclasses.replace(batch, frozen={"step": torch.tensor(float(step))})

    def __call__(self, u, batch):
        assert batch.frozen is not None  # every evaluation follows a prepare
        self.evaluated.append(batch.interior)
        return {"loss": (u(batch.interior) - 1.0).pow(2).mean()}


def test_a_resampled_batch_reaches_prepare_in_the_step_that_resamples():
    from maesolvers.neural import _training

    loss = _Receiving()
    base, fresh = _t1_batch(seed=0), _t1_batch(seed=1)
    solver = NeuralSolver(
        network=MLP(width=4, depth=1),
        loss=loss,
        sampler=UniformSampler(interior_points=20, boundary_points=0),
        optimizer=Adam(lr=1e-2),
        max_steps=3,
        tol=1e-300,
    )

    def refresh(model, call):
        return fresh if call == 2 else None

    _training.train(solver, _Linear(), base, (), refresh=refresh)
    # The refresh comes first in its step, so prepare and the evaluation see it.
    for points in (loss.received, loss.evaluated):
        assert [torch.equal(x, fresh.interior) for x in points] == [False, True, True]


def test_by_default_a_loss_prepares_nothing():
    batch = _t1_batch()
    assert PenaltyLoss().prepare(_Function(_t1_exact), batch, 7) is batch


def test_a_batch_moves_its_frozen_tensors():
    batch = dataclasses.replace(
        _t1_batch(), frozen={"weight": torch.ones(3, dtype=torch.float64)}
    )
    moved = batch.to("meta")
    assert moved.interior.device.type == "meta"
    assert moved.frozen is not None and moved.frozen["weight"].device.type == "meta"
    assert batch.frozen is not None and batch.frozen["weight"].device.type == "cpu"


def test_moving_or_preparing_a_batch_keeps_its_rhs():
    rhs = RHS(lambda x, u, p: np.exp(u), depends={"u"})
    batch = dataclasses.replace(_t1_batch(), rhs=rhs)
    assert batch.to("meta").rhs is rhs
    prepared = CordesLoss(warmup_steps=1).prepare(_Function(_t1_exact), batch, 0)
    assert prepared.frozen is not None and prepared.rhs is rhs


# The Cordes loss


def test_the_cordes_loss_declares_no_form_so_cpinn_refuses_an_rhs():
    """ADR 0009: the linearisation freezes ``f(x)``, so ``F(x, u, grad u)`` is refused."""
    rhs = RHS(lambda x, u, p: np.exp(u), depends={"u"})
    problem = Problem("rhs_u", T1.domain, rhs, T1.boundary)
    assert CordesLoss().handled_forms() == frozenset()
    assert CordesLoss().supports(T1) and not CordesLoss().supports(problem)
    assert not CPINN().supports(problem)


def test_the_warm_up_freezes_the_poisson_equation():
    loss = CordesLoss(warmup_steps=3, newton_steps=2)
    batch = _t1_batch()
    prepared = loss.prepare(_Function(_t1_exact), batch, 0)
    assert prepared.frozen is not None
    eye = torch.eye(2, dtype=torch.float64).expand(50, 2, 2)
    assert set(prepared.frozen) == {"coefficients", "source", "weight"}
    torch.testing.assert_close(prepared.frozen["coefficients"], eye)
    torch.testing.assert_close(prepared.frozen["source"], 2.0 * batch.f.sqrt())
    assert loss.prepare(_Function(_t1_exact), prepared, 1) is prepared


def test_a_linearisation_freezes_the_cofactor_of_the_network():
    loss = CordesLoss(warmup_steps=3, newton_steps=2)
    batch = _t1_batch()
    u = _Function(lambda x: x[:, 0] ** 2 + 3.0 * x[:, 0] * x[:, 1] + 4.0 * x[:, 1] ** 2)
    hess = torch.tensor([[2.0, 3.0], [3.0, 8.0]], dtype=torch.float64)
    for step in (3, 5, 7):
        frozen = loss.prepare(u, batch, step).frozen
        assert frozen is not None
        torch.testing.assert_close(
            frozen["coefficients"], F.cofactor(hess).expand(50, 2, 2)
        )
        # f - det H + cof(H) : H = f + det H in 2D
        torch.testing.assert_close(frozen["source"], batch.f + 7.0)
        torch.testing.assert_close(
            frozen["weight"],
            torch.full((50,), 10.0 / (86.0 + 1e-8), dtype=torch.float64),
        )
    assert loss.prepare(u, batch, 4) is batch


def test_the_loss_vanishes_at_the_exact_solution_of_its_linearisation():
    loss = CordesLoss()
    batch = _t1_batch()
    linearised = loss.prepare(_Function(_t1_exact), batch, loss.warmup_steps)
    terms = loss(_Function(_t1_exact), linearised)
    assert set(terms) == {"loss", "equation"}
    assert float(terms["loss"]) < 1e-24 and float(terms["equation"]) < 1e-24


def test_the_loss_of_a_frozen_linearisation_is_the_weighted_linear_residual():
    loss = CordesLoss(warmup_steps=0)
    batch = _t1_batch()
    linearised = loss.prepare(_Function(_t1_exact), batch, 0)
    assert linearised.frozen is not None
    u = _Function(lambda x: 1.5 * (x**2).sum(dim=-1))  # Hessian 3 I
    a, source, w = (linearised.frozen[k] for k in ("coefficients", "source", "weight"))
    residual = 3.0 * torch.diagonal(a, dim1=-2, dim2=-1).sum(dim=-1) - source
    terms = loss(u, linearised)
    torch.testing.assert_close(terms["loss"], (w * residual).pow(2).mean())
    torch.testing.assert_close(terms["equation"], (9.0 - batch.f).pow(2).mean())


def test_without_frozen_coefficients_the_loss_is_the_weighted_monge_ampere_residual():
    loss = CordesLoss()
    batch = _t1_batch()
    u = _Function(lambda x: 1.5 * (x**2).sum(dim=-1))  # Hessian 3 I, cofactor 3 I
    weight = 6.0 / (18.0 + loss.delta)
    terms = loss(u, batch)
    torch.testing.assert_close(terms["loss"], (weight * (9.0 - batch.f)).pow(2).mean())


def test_the_loss_trains_the_network_through_the_hessian():
    loss = CordesLoss(warmup_steps=0)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 6), torch.nn.SiLU(), torch.nn.Linear(6, 1)
    )
    model = model.double()
    u = _Function(lambda x: model(x).squeeze(-1) + 0.5 * (x**2).sum(dim=-1))
    batch = loss.prepare(u, _t1_batch(), 0)
    loss(u, batch)["loss"].backward()
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model[0].parameters()
    )


# The transfinite ansatz


def _box_problem(g, lo=(0.0, -1.0), hi=(2.0, 0.5)) -> Problem:
    return Problem(
        name="box",
        domain=Box(lo, hi),
        f=lambda x: np.ones(len(x)),
        boundary=Dirichlet(g),
    )


_ONE_POINT = Collocation(interior=np.full((1, 2), 0.5), boundary=np.empty((0, 2)))


def _ansatz(problem: Problem, degree: int = 32):
    network = TransfiniteDirichlet(network=MLP(width=4, depth=1), lift_degree=degree)
    with _torch.building(0):
        return network.build(problem, _ONE_POINT)


def test_the_lift_reproduces_a_sum_of_univariate_polynomials_everywhere():
    def g(x):
        return x[..., 0] ** 2 - 3.0 * x[..., 0] + x[..., 1] ** 3

    module = _ansatz(_box_problem(g))
    points = np.random.default_rng(0).uniform((0.0, -1.0), (2.0, 0.5), size=(200, 2))
    lift = module.lift(torch.tensor(points)).detach().numpy()
    np.testing.assert_allclose(lift, g(points), rtol=0, atol=1e-11)


def test_the_series_and_its_derivatives_of_every_order():
    coefficients = np.random.default_rng(3).normal(size=(2, 6))
    chains = torch.tensor(np.stack([_torch.derivative_chain(c) for c in coefficients]))
    t = np.linspace(0.0, 1.0, 11)
    for order in range(8):
        expected = [
            np.polynomial.chebyshev.chebval(
                2 * t - 1, np.polynomial.chebyshev.chebder(c, order, scl=2.0)
            )
            for c in coefficients
        ]
        values = _torch.series(torch.tensor(t), chains, order).numpy()
        np.testing.assert_allclose(values, np.stack(expected, axis=-1), atol=1e-9)
    inside = torch.tensor(t[1:-1], requires_grad=True)
    assert torch.autograd.gradgradcheck(lambda x: _torch.series(x, chains), (inside,))


def test_the_lift_has_the_hessian_of_the_data_it_reproduces():
    def g(x):
        return x[..., 0] ** 2 - 3.0 * x[..., 0] + x[..., 1] ** 3

    module = _ansatz(_box_problem(g))
    points = np.random.default_rng(1).uniform((0.0, -1.0), (2.0, 0.5), size=(30, 2))
    x = torch.tensor(points)
    hess = F.hessian(module.lift, x)
    expected = torch.zeros(30, 2, 2, dtype=torch.float64)
    expected[:, 0, 0], expected[:, 1, 1] = 2.0, 6.0 * x[:, 1]
    torch.testing.assert_close(hess, expected, rtol=0, atol=1e-9)
    hess.pow(2).sum().backward()  # a loss on the Hessian back-propagates through it


def test_the_ansatz_meets_smooth_data_on_the_boundary():
    module = _ansatz(T1)
    boundary, g = _t1_boundary(400, 1)
    u = module(torch.tensor(boundary)).detach().numpy()
    np.testing.assert_allclose(u, g, rtol=0, atol=1e-12)
    assert module.report["lift_degree"] == 32
    assert module.report["lift_boundary_misfit"] < 1e-12


def test_the_distance_is_the_box_polynomial():
    module = _ansatz(T1)
    x = torch.tensor(
        [[0.5, 0.5], [0.25, 0.75], [0.0, 0.3], [1.0, 1.0]], dtype=torch.float64
    )
    expected = x[:, 0] * (1 - x[:, 0]) * x[:, 1] * (1 - x[:, 1])
    torch.testing.assert_close(module.distance(x), expected)


def test_a_low_degree_lift_reports_its_misfit():
    module = _ansatz(T1, degree=2)
    assert 1e-6 < module.report["lift_boundary_misfit"] < 1e-1


def test_only_the_inner_network_trains():
    module = _ansatz(T1)
    trained = {name for name, p in module.named_parameters() if p.requires_grad}
    assert trained and all(name.startswith("network.") for name in trained)


# The preset


def test_a_short_cpinn_solve_follows_the_schedule_and_meets_the_data():
    solver = CPINN(
        width=6,
        depth=2,
        interior_points=40,
        warmup_steps=2,
        newton_steps=3,
        max_steps=8,
        lift_degree=16,
    )
    result = solver.solve(T1)
    info = result.info
    assert (info["iterations"], info["stop"]) == (8, "max_steps")
    assert set(info["loss_terms"]) == {"loss", "equation"}
    assert info["collocation"]["boundary_points"] == 0
    assert info["network"]["lift_boundary_misfit"] < 1e-12
    boundary, g = _t1_boundary(100, 2)
    np.testing.assert_allclose(result.u(boundary), g, rtol=0, atol=1e-12)
    assert np.isfinite(evaluate(result)["max"])


def test_the_xavier_start_of_the_mlp():
    with _torch.building(0):
        module = MLP(width=200, depth=2, activation="silu", init="xavier").build(
            T1, _ONE_POINT
        )
    linears = [m for m in module.modules() if isinstance(m, torch.nn.Linear)]
    assert any(isinstance(m, torch.nn.SiLU) for m in module.modules())
    assert all(float(m.bias.abs().max()) == 0.0 for m in linears)
    hidden = linears[1].weight
    assert abs(float(hidden.std()) - (2.0 / 400.0) ** 0.5) < 0.005
    # Normal, not uniform: Xavier uniform has the same standard deviation but
    # no weight beyond sqrt(6 / (fan_in + fan_out)).
    assert float(hidden.abs().max()) > (6.0 / 400.0) ** 0.5


# The benchmark's probes (benchmarks/run_c_pinn.py)


@functools.cache
def _runner():
    """benchmarks/run_c_pinn.py as a module, with the benchmarks' own imports."""
    benchmarks = Path(__file__).parent.parent / "benchmarks"
    spec = importlib.util.spec_from_file_location(
        "run_c_pinn", benchmarks / "run_c_pinn.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_c_pinn"] = module  # its dataclasses look their module up there
    with mock.patch.object(sys, "path", [str(benchmarks), *sys.path]):
        spec.loader.exec_module(module)
    return module


def _small_cpinn(**options) -> CPINN:
    return CPINN(
        width=6,
        depth=2,
        interior_points=40,
        warmup_steps=2,
        newton_steps=3,
        lift_degree=16,
        **options,
    )


class _Steps(Callback):
    """Every step's metrics, by the step number the callbacks see."""

    def __init__(self):
        self.metrics = {}

    def on_step_end(self, solver, step, metrics):
        self.metrics[step] = dict(metrics)


def test_the_receipt_rows_carry_the_commit(tmp_path):
    runner = _runner()
    preset = _small_cpinn(max_steps=20)
    probe = runner.Probe(T1)
    solver = runner.with_parts(preset, network=runner.Probed(network=preset.network))
    result = solver.solve(T1, callbacks=[probe])
    seed_row, targets = runner.seed_rows(
        T1, 3, result, probe, preset.loss, evaluate(result), "abc123"
    )
    assert seed_row["commit"] == "abc123" and seed_row["seed"] == 3
    assert [row["commit"] for row in targets] == ["abc123"] * len(runner.TARGETS)
    path = tmp_path / "seeds.csv"
    runner.write(path, runner.SEED_FIELDS, [seed_row])
    with path.open() as file:
        assert next(csv.DictReader(file))["commit"] == "abc123"
    assert runner.TARGET_FIELDS[-1] == "commit"


def test_the_stage_probe_records_the_network_each_stage_starts_from():
    """Step s is the network the step after it trains from, on what prepare froze."""
    runner = _runner()
    preset = _small_cpinn(max_steps=8)
    probe = runner.StageProbe(T2, preset.loss, preset.max_steps, every=4)
    steps = _Steps()
    solver = runner.with_parts(preset, network=runner.Probed(network=preset.network))
    runner._ON_BUILD[:] = [probe.start]
    try:
        solver.solve(T2, callbacks=[probe, steps])
    finally:
        runner._ON_BUILD.clear()
    every = {(r["state"], r["step"]): r for r in probe.rows if r["group"] == "all"}
    assert list(every) == [
        ("lift", None),
        ("network", 0),
        ("network", 2),
        ("network", 5),
        ("network", 8),
    ]
    assert [every["network", s]["linearisation"] for s in (0, 2, 5, 8)] == [0, 1, 2, 3]
    for s in (0, 2, 5):
        for key in ("loss", "equation"):
            expected = steps.metrics[s + 1][key]
            assert every["network", s][key] == pytest.approx(expected, rel=1e-9)
    assert np.isnan(every["network", 0]["stage_loss"])
    assert every["network", 2]["stage_loss"] > 0
    assert probe.curve_steps == [4, 8]
    assert len(probe.curves["probe_nonconvex_fraction"]) == 2
    for state, step in every:
        rows = [r for r in probe.rows if (r["state"], r["step"]) == (state, step)]
        groups = [r for r in rows if r["group"] not in ("all", "boundary")]
        assert [r["group"] for r in groups] == [name for name, _, _ in runner.GROUPS]
        for key in ("points", "grid_points", "not_pd"):
            assert sum(r[key] for r in groups) == every[state, step][key]
        for key in ("loss", "loss_not_pd", "equation", "equation_not_pd"):
            total = sum(r[key] for r in groups)
            assert total == pytest.approx(every[state, step][key], rel=1e-12)
    # D = 0 on the boundary, so every state has the lift's error there
    boundary = {r["grid_max"] for r in probe.rows if r["group"] == "boundary"}
    assert len(boundary) == 1


@pytest.mark.parametrize(
    ("u", "eigmin", "det", "laplace", "weight"),
    [
        # cof = diag(-1, 1): not positive definite, of trace 0, so of weight 0
        (lambda x: 0.5 * (x[:, 0] ** 2 - x[:, 1] ** 2), -1.0, -1.0, 0.0, 0.0),
        # cof = I
        (lambda x: 0.5 * (x**2).sum(dim=-1), 1.0, 1.0, 2.0, 2.0 / (2.0 + 1e-8)),
        # cof = -I: not positive definite, of a negative weight
        (lambda x: -0.5 * (x**2).sum(dim=-1), -1.0, 1.0, -2.0, -2.0 / (2.0 + 1e-8)),
    ],
)
def test_the_stage_probe_measures_a_known_hessian(u, eigmin, det, laplace, weight):
    runner = _runner()
    loss = CordesLoss(warmup_steps=2, newton_steps=3)
    probe = runner.StageProbe(T2, loss, max_steps=8)
    collocation = CPINN(interior_points=40).collocation(T2)
    probe.start(_Function(u), collocation)
    probe.record("network", _Function(u), 2)
    f = f_of_x(T2)(collocation.interior)
    convex = eigmin > 0
    kind, other = ("pd", "not_pd") if convex else ("not_pd", "pd")
    rows = {r["step"]: r for r in probe.rows if r["group"] == "all"}
    for row in rows.values():
        assert row["grid_nonconvex_fraction"] == (0.0 if convex else 1.0)
        assert row["grid_eigmin"] == pytest.approx(eigmin)
        assert row["not_pd"] == (0 if convex else 40)
        assert row[f"weight_{kind}_median"] == pytest.approx(weight, abs=1e-15)
        for name in ("q25", "median", "q75", "max"):
            size = row[f"abs_weight_{kind}_{name}"]
            assert size == pytest.approx(abs(weight), abs=1e-15)
            assert np.isnan(row[f"abs_weight_{other}_{name}"])
        assert row["equation"] == pytest.approx(np.mean((det - f) ** 2), rel=1e-12)
        assert row["equation_not_pd"] == (0.0 if convex else row["equation"])
        assert row["loss_not_pd"] == (0.0 if convex else row["loss"])
    # step 0 starts the warm-up, laplace u = 2 sqrt(f), with the weight of A = I
    identity = 2.0 / (2.0 + 1e-8)
    warmup = (identity * (laplace - 2.0 * np.sqrt(f))) ** 2
    assert rows[0]["loss"] == pytest.approx(np.mean(warmup), rel=1e-12)
    assert rows[0]["loss_point_max"] == pytest.approx(warmup.max() / 40, rel=1e-12)
    assert rows[2]["stage_loss"] == pytest.approx(np.mean(warmup), rel=1e-12)
    # step 2 linearises at u, where the residual is det D^2 u - f
    linearised = (weight * (det - f)) ** 2
    assert rows[2]["loss"] == pytest.approx(np.mean(linearised), rel=1e-12)
    largest = rows[2]["loss_point_max"]
    assert largest == pytest.approx(linearised.max() / 40, rel=1e-12)


_AROUND_THE_CORNER = np.array(
    [
        [0.995, 0.995],  # 0.0071 from (1, 1)
        [0.98, 0.98],  # 0.028
        [0.95, 0.95],  # 0.071
        [0.85, 0.85],  # 0.21
        [0.4, 0.5],  # 0.78
        [0.005, 0.005],  # 1.41, and 0.0071 from (0, 0)
        [0.02, 0.02],  # 1.39, and 0.028 from (0, 0)
    ]
)
"""Collocation points of T2 at known distances to the corner (1, 1)."""


def _cubic(c: float):
    """``c (x_1 - 1/2)^3 + x_2^2 / 2``: ``D^2 u = diag(6 c s, 1)``, ``s = x_1 - 1/2``.

    Its cofactor ``diag(1, 6 c s)`` is positive definite where ``s > 0``.
    """
    return lambda x: c * (x[:, 0] - 0.5) ** 3 + 0.5 * x[:, 1] ** 2


def _probe_at(points: np.ndarray, u):
    """A StageProbe of T2 that records ``u`` at ``points`` at steps 0 and 2."""
    runner = _runner()
    probe = runner.StageProbe(T2, CordesLoss(warmup_steps=2, newton_steps=3), 8)
    probe.start(_Function(u), Collocation(interior=points, boundary=np.empty((0, 2))))
    probe.record("network", _Function(u), 2)
    return probe


def test_the_stage_probe_groups_points_by_their_distance_to_1_1():
    """The default corner of T2 is (1, 1), where f is unbounded, not (0, 0).

    The collocation points tell the two corners apart; the counts on the
    shared grid, which is symmetric about the square's centre, would not.
    """
    u = lambda x: 0.5 * (x**2).sum(dim=-1)  # noqa: E731
    probe = _probe_at(_AROUND_THE_CORNER, u)
    rows = {r["group"]: r for r in probe.rows if r["step"] == 0}
    points = {group: row["points"] for group, row in rows.items()}
    assert points == {
        "all": 7,
        "boundary": 0,
        "0-0.01": 1,
        "0.01-0.03": 1,
        "0.03-0.1": 1,
        "0.1-0.3": 1,
        "0.3-": 3,
    }
    equation = (1.0 - f_of_x(T2)(_AROUND_THE_CORNER)) ** 2 / 7  # det D^2 u = 1
    for i, group in enumerate(("0-0.01", "0.01-0.03", "0.03-0.1", "0.1-0.3")):
        assert rows[group]["equation"] == pytest.approx(equation[i], rel=1e-12)
    # on the shared grid: the points within 0.01 of (1, 1), and the error there
    grid = shared_grid(T2.domain)
    near = grid[np.linalg.norm(grid - 1.0, axis=-1) < 0.01]
    assert rows["0-0.01"]["grid_points"] == len(near) == 4
    assert T2.exact is not None
    error = np.abs(0.5 * (near**2).sum(axis=-1) - T2.exact(near))
    assert rows["0-0.01"]["grid_max"] == pytest.approx(error.max(), rel=1e-12)


def test_the_stage_probe_measures_the_size_of_the_cordes_weights():
    """The quartiles of |w| at either kind of point, and their share of the loss."""
    probe = _probe_at(_AROUND_THE_CORNER, _cubic(1.0))
    row = next(r for r in probe.rows if r["step"] == 2 and r["group"] == "all")
    s = 6.0 * (_AROUND_THE_CORNER[:, 0] - 0.5)  # D^2 u = diag(s, 1), cof diag(1, s)
    weight = (1.0 + s) / (1.0 + s**2 + 1e-8)
    bad = s <= 0
    assert row["not_pd"] == 3
    # the weights at the three not_pd points take both signs
    assert row["weight_not_pd_min"] == pytest.approx(weight[bad].min(), rel=1e-12)
    assert row["weight_not_pd_max"] == pytest.approx(weight[bad].max(), rel=1e-12)
    assert row["weight_not_pd_min"] < 0 < row["weight_not_pd_max"]
    quantiles = {"q25": 0.25, "median": 0.5, "q75": 0.75, "max": 1.0}
    for kind, at in (("pd", ~bad), ("not_pd", bad)):
        for name, q in quantiles.items():
            expected = np.quantile(np.abs(weight[at]), q)
            assert row[f"abs_weight_{kind}_{name}"] == pytest.approx(
                expected, rel=1e-12
            )
    # step 2 linearises at u: the loss at a point is w^2 (det D^2 u - f)^2
    residual = (s - f_of_x(T2)(_AROUND_THE_CORNER)) ** 2
    assert row["equation_not_pd"] == pytest.approx(residual[bad].sum() / 7, rel=1e-12)
    loss = (weight**2 * residual)[bad].sum() / 7
    assert row["loss_not_pd"] == pytest.approx(loss, rel=1e-12)


def test_the_diagnosis_summary_reads_the_checks_csv(tmp_path, capsys):
    """Two seeds' rows, as --diagnose writes them, and the lines Finding 4 quotes."""
    runner = _runner()
    rows = []
    for seed, c in enumerate((1.0, 2.0)):
        probe = _probe_at(_AROUND_THE_CORNER, _cubic(c))
        rows += [
            {**r, "seed": seed, "commit": "abc", "run_id": "x"} for r in probe.rows
        ]
    path = tmp_path / "checks.csv"
    runner.write(path, runner.CHECK_FIELDS, rows)
    runner.diagnosis_summary(path)
    out = capsys.readouterr().out
    assert out.startswith("network step 0 (2 seeds):\n")
    step2 = out[out.index("network step 2 (2 seeds):\n") :]
    assert "  near points 3 [3, 3]\n" in step2
    assert "  not_pd 3 [3, 3]\n" in step2
    assert "  not_pd share of points 0.429 [0.429, 0.429]\n" in step2

    def line(name: str, values: list[float]) -> str:
        median = np.median(values)
        return f"  {name} {median:.3g} [{min(values):.3g}, {max(values):.3g}]\n"

    at = {(r["seed"], r["group"]): r for r in rows if r["step"] == 2}
    near = ("0-0.01", "0.01-0.03", "0.03-0.1")

    def share(part: str, of: str, groups=("all",)) -> list[float]:
        return [
            sum(at[seed, g][part] for g in groups) / at[seed, "all"][of]
            for seed in (0, 1)
        ]

    expected = {
        "near share of loss": share("loss", "loss", near),
        "0.3- share of equation": share("equation", "equation", ("0.3-",)),
        "largest point share of loss": share("loss_point_max", "loss"),
        "not_pd share of loss": share("loss_not_pd", "loss"),
        "not_pd share of equation": share("equation_not_pd", "equation"),
        "abs_weight median not_pd / pd": share(
            "abs_weight_not_pd_median", "abs_weight_pd_median"
        ),
        "abs_weight max not_pd / pd": share(
            "abs_weight_not_pd_max", "abs_weight_pd_max"
        ),
        "abs_weight_not_pd_q75": [
            at[seed, "all"]["abs_weight_not_pd_q75"] for seed in (0, 1)
        ],
        "weight_not_pd_max": [at[seed, "all"]["weight_not_pd_max"] for seed in (0, 1)],
    }
    for name, values in expected.items():
        assert line(name, values) in step2, name


def test_the_lift_alone_on_t1_repeats_its_first_run():
    """The numbers of the MLflow run "lift alone" (maesolvers-cpinn-T1, 4a1654f)."""
    measures = _runner().lift_alone(T1, seed=0)
    expected = {
        "lift_l2": 0.019958586596231034,
        "lift_linf": 0.03745484828715662,
        "lift_min_eigenvalue": 0.5922768569056476,
        "lift_det_ratio_min": 0.8388228577358678,
        "lift_det_ratio_max": 1.3829299156788093,
    }
    for key, value in expected.items():
        assert measures[key] == pytest.approx(value, rel=1e-9), key
    assert measures["lift_nonconvex_fraction"] == 0.0
    assert measures["lift_boundary_misfit"] < 1e-12
    assert measures["lift_boundary_max"] < 1e-12
