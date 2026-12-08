"""The neural solver and its parts as configuration: numpy only, no training."""

import dataclasses
import sys
from dataclasses import dataclass

import numpy as np
import pytest

from maesolvers import (
    BFGS,
    CATALOGUE,
    CPINN,
    ICNN,
    LBFGS,
    MLP,
    SOLVERS,
    T1,
    T2,
    T6,
    T8,
    T9,
    T10,
    T12,
    T16,
    T20,
    T39,
    T40,
    Adam,
    CordesLoss,
    Dirichlet,
    DirichletICNN,
    DirichletKAN,
    GridSampler,
    HardDirichlet,
    LegendreKAN,
    NeuralSolver,
    PenaltyLoss,
    PenaltyMLP,
    PINNLoss,
    Problem,
    T3c,
    TransfiniteDirichlet,
    TransportICNN,
    UniformSampler,
    UnsupportedProblemError,
)
from maesolvers.core import Ellipse, f_of_x
from maesolvers.neural import Loss, Network, Optimizer, Sampler
from maesolvers.neural.solver import Accelerator


def _solver(
    *,
    network: Network | None = None,
    loss: Loss | None = None,
    sampler: Sampler | None = None,
    optimizer: Optimizer | None = None,
    max_steps: int = 1000,
    tol: float = 1e-5,
    seed: int = 0,
    accelerator: Accelerator = "cpu",
) -> NeuralSolver:
    """A solver of the default parts; each part you leave out takes a default."""
    return NeuralSolver(
        network=HardDirichlet(network=MLP()) if network is None else network,
        loss=PenaltyLoss() if loss is None else loss,
        sampler=UniformSampler() if sampler is None else sampler,
        optimizer=LBFGS() if optimizer is None else optimizer,
        max_steps=max_steps,
        tol=tol,
        seed=seed,
        accelerator=accelerator,
    )


def test_the_preset_is_the_paper_composition():
    preset = PenaltyMLP()
    assert preset.network == HardDirichlet(
        network=MLP(width=10, depth=5, activation="sigmoid"),
        lift_width=20,
        distance_width=40,
        distance_points=300,
        fit_steps=10_000,
        fit_tol=1e-5,
    )
    assert preset.loss == PenaltyLoss(convexity_weight=1e4, boundary_weight=0.0)
    assert preset.sampler == UniformSampler(interior_points=3000, boundary_points=400)
    assert preset.optimizer == LBFGS()
    composed = _solver(max_steps=5000)
    assert all(
        getattr(preset, f.name) == getattr(composed, f.name)
        for f in dataclasses.fields(NeuralSolver)
    )


def test_the_preset_records_flat_hyperparameters():
    assert PenaltyMLP(width=8, seed=3).hparams == {
        "class_path": "maesolvers.PenaltyMLP",
        "init_args": {
            "max_steps": 5000,
            "tol": 1e-5,
            "seed": 3,
            "accelerator": "cpu",
            "width": 8,
            "depth": 5,
            "convexity_weight": 1e4,
            "interior_points": 3000,
            "boundary_points": 400,
            "fit_steps": 10_000,
            "fit_tol": 1e-5,
        },
    }


def test_the_cpinn_preset_is_its_composition():
    preset = CPINN()
    mlp = MLP(width=64, depth=5, activation="silu", init="xavier")
    assert preset.network == TransfiniteDirichlet(network=mlp, lift_degree=32)
    assert preset.loss == CordesLoss(warmup_steps=1000, newton_steps=1000, delta=1e-8)
    assert preset.sampler == UniformSampler(interior_points=10_000, boundary_points=0)
    assert preset.optimizer == Adam(lr=3e-4)
    assert (preset.max_steps, preset.tol, preset.accelerator) == (40_000, 1e-14, "cpu")


def test_the_cpinn_preset_passes_every_parameter_to_its_part():
    preset = CPINN(
        width=8,
        depth=3,
        lift_degree=12,
        warmup_steps=7,
        newton_steps=50,
        delta=1e-6,
        interior_points=123,
        lr=1e-3,
        max_steps=99,
    )
    mlp = MLP(width=8, depth=3, activation="silu", init="xavier")
    assert preset.network == TransfiniteDirichlet(network=mlp, lift_degree=12)
    assert preset.loss == CordesLoss(warmup_steps=7, newton_steps=50, delta=1e-6)
    assert preset.sampler == UniformSampler(interior_points=123, boundary_points=0)
    assert preset.optimizer == Adam(lr=1e-3)
    assert preset.max_steps == 99


def test_the_cpinn_preset_records_flat_hyperparameters():
    assert CPINN(width=8, newton_steps=50, seed=2).hparams == {
        "class_path": "maesolvers.CPINN",
        "init_args": {
            "max_steps": 40_000,
            "tol": 1e-14,
            "seed": 2,
            "accelerator": "cpu",
            "width": 8,
            "depth": 5,
            "lift_degree": 32,
            "warmup_steps": 1000,
            "newton_steps": 50,
            "delta": 1e-8,
            "interior_points": 10_000,
            "lr": 3e-4,
        },
    }


def test_the_cpinn_preset_supports_dirichlet_problems_on_2d_boxes():
    preset = CPINN()
    assert all(preset.supports(p) for p in (T1, T2, T20))
    assert not any(preset.supports(p) for p in (T6, T8, T9, T12))


def test_the_cordes_loss_assigns_steps_to_the_warm_up_and_the_linearisations():
    loss = CordesLoss(warmup_steps=3, newton_steps=2)
    assert [loss.linearisation(step) for step in range(8)] == [0, 0, 0, 1, 1, 2, 2, 3]
    no_warmup = CordesLoss(warmup_steps=0, newton_steps=2)
    assert [no_warmup.linearisation(step) for step in range(4)] == [1, 1, 2, 2]


def test_the_composed_solver_records_its_parts():
    config = _solver(optimizer=Adam(lr=0.01)).hparams
    assert config["class_path"] == "maesolvers.NeuralSolver"
    assert config["init_args"]["optimizer"] == {
        "class_path": "maesolvers.Adam",
        "init_args": {"lr": 0.01},
    }
    assert config["init_args"]["network"]["init_args"]["network"] == {
        "class_path": "maesolvers.MLP",
        "init_args": {
            "width": 10,
            "depth": 5,
            "activation": "sigmoid",
            "init": "normal",
        },
    }


def test_the_registry_lists_the_neural_presets():
    assert SOLVERS["PenaltyMLP"] is PenaltyMLP
    assert SOLVERS["DirichletICNN"] is DirichletICNN
    assert SOLVERS["DirichletKAN"] is DirichletKAN
    assert SOLVERS["CPINN"] is CPINN
    # In the order they were added: DeepRitzSplitting (#47) came after
    # DirichletKAN, and CPINN (#45) after DeepRitzSplitting.
    assert list(SOLVERS)[-3:] == ["DirichletKAN", "DeepRitzSplitting", "CPINN"]


@pytest.mark.parametrize(
    "preset", [PenaltyMLP, DirichletICNN, TransportICNN, DirichletKAN, CPINN]
)
@pytest.mark.parametrize("name", sorted(CATALOGUE))
def test_the_preset_class_declaration_agrees_with_its_parts(preset, name):
    problem = CATALOGUE[name]
    declared = (
        isinstance(problem.domain, preset.domains)
        and isinstance(problem.boundary, preset.boundaries)
        and (preset.dims is None or problem.dim in preset.dims)
    )
    assert preset().supports(problem) == declared


def test_the_icnn_preset_is_the_paper_composition():
    preset = DirichletICNN()
    assert preset.network == ICNN(width=10, depth=5)
    assert preset.loss == PenaltyLoss(
        convexity_weight=0.0, boundary_weight=100.0, equation_at_boundary=True
    )
    assert preset.sampler == UniformSampler(interior_points=3000, boundary_points=400)
    assert preset.optimizer == BFGS()
    assert (preset.max_steps, preset.tol) == (10_000, 1e-5)


def test_the_icnn_preset_records_flat_hyperparameters():
    assert DirichletICNN(boundary_weight=10, seed=2).hparams == {
        "class_path": "maesolvers.DirichletICNN",
        "init_args": {
            "max_steps": 10_000,
            "tol": 1e-5,
            "seed": 2,
            "accelerator": "cpu",
            "width": 10,
            "depth": 5,
            "init_std": 1.0,
            "boundary_weight": 10.0,
            "interior_points": 3000,
            "boundary_points": 400,
        },
    }


def test_the_icnn_preset_supports_dirichlet_problems_in_any_dimension():
    preset = DirichletICNN()
    assert all(preset.supports(p) for p in (T1, T6, T8, T9, T10, T39, T40))
    assert not preset.supports(T12) and not preset.supports(T16)  # transport
    ellipse = Problem("E", Ellipse((0, 0), (2, 1)), T1.f, Dirichlet(f_of_x(T1)))
    assert preset.supports(ellipse)  # an ellipse samples its boundary


def test_the_penalty_mlp_supports_2d_dirichlet_problems_on_sampled_domains():
    assert PenaltyMLP().supports(T1) and PenaltyMLP().supports(T6)
    assert PenaltyMLP().supports(T8)
    assert PenaltyMLP().supports(T39) and PenaltyMLP().supports(T40)
    assert not PenaltyMLP().supports(T9)  # 3D: the penalty does not imply convexity
    assert not PenaltyMLP().supports(T12)  # transport
    ellipse = Problem("E", Ellipse((0, 0), (2, 1)), T1.f, Dirichlet(f_of_x(T1)))
    assert not PenaltyMLP().supports(ellipse)  # no boundary distance


def test_the_kan_preset_is_the_paper_composition():
    preset = DirichletKAN()
    assert preset.network == LegendreKAN(width=8, depth=2, degree=6)
    assert preset.loss == PINNLoss(equation_weight=1e-5, boundary_weight=1.0)
    assert preset.sampler == GridSampler(points_per_side=100)
    assert preset.optimizer == Adam(lr=0.01)
    assert (preset.max_steps, preset.tol) == (10_000, 1e-12)
    composed = NeuralSolver(
        network=LegendreKAN(),
        loss=PINNLoss(equation_weight=1e-5),
        sampler=GridSampler(),
        optimizer=Adam(lr=0.01),
        max_steps=10_000,
        tol=1e-12,
    )
    assert all(
        getattr(preset, f.name) == getattr(composed, f.name)
        for f in dataclasses.fields(NeuralSolver)
    )


def test_the_kan_preset_records_flat_hyperparameters():
    assert DirichletKAN(degree=4, seed=1).hparams == {
        "class_path": "maesolvers.DirichletKAN",
        "init_args": {
            "max_steps": 10_000,
            "tol": 1e-12,
            "seed": 1,
            "accelerator": "cpu",
            "width": 8,
            "depth": 2,
            "degree": 4,
            "equation_weight": 1e-5,
            "points_per_side": 100,
            "lr": 0.01,
        },
    }


def test_the_kan_preset_supports_2d_dirichlet_problems_on_a_box():
    preset = DirichletKAN()
    assert preset.supports(T1) and preset.supports(T2)
    assert not preset.supports(T8)  # a disk: the grid is on a box
    assert not preset.supports(T3c)  # a polygon
    assert not preset.supports(T9) and not preset.supports(T10)  # Table 4.1 is 2D
    assert not preset.supports(T12)  # transport
    with pytest.raises(UnsupportedProblemError, match="DirichletKAN does not support"):
        preset.solve(T9)
    # The parts alone take a box in any dimension.
    composed = NeuralSolver(
        network=LegendreKAN(),
        loss=PINNLoss(),
        sampler=GridSampler(points_per_side=5),
        optimizer=Adam(),
    )
    assert composed.supports(T9) and composed.supports(T10)
    assert not composed.supports(T8)


def test_the_kan_parts_have_defaults_and_store_plain_numbers():
    assert (LegendreKAN().width, LegendreKAN().depth, LegendreKAN().degree) == (8, 2, 6)
    assert type(LegendreKAN(degree=np.int64(3)).degree) is int  # ty: ignore[invalid-argument-type]
    assert type(PINNLoss(equation_weight=np.float32(2)).equation_weight) is float  # ty: ignore[invalid-argument-type]
    assert type(GridSampler(points_per_side=np.int32(7)).points_per_side) is int  # ty: ignore[invalid-argument-type]
    assert LegendreKAN(degree=0).degree == 0


def test_the_composed_solver_supports_what_all_its_parts_support():
    plain = _solver(network=MLP(), loss=PenaltyLoss(convexity_weight=0.0))
    assert plain.supports(T9)  # a plain MLP and no penalty: any dimension
    assert not _solver(loss=PenaltyLoss(convexity_weight=0.0)).supports(T12)
    with pytest.raises(
        UnsupportedProblemError, match="NeuralSolver does not support T9"
    ):
        _solver().solve(T9)


@dataclass(frozen=True, kw_only=True)
class BoundaryMisfit(Loss):
    """A loss of your own that reads the Dirichlet data and keeps the default supports."""

    def __call__(self, u, batch):
        from maesolvers.neural import functional

        misfit = functional.mean_squared_misfit(u(batch.boundary), batch.g)
        return {"loss": misfit}


def test_a_loss_supports_dirichlet_problems_by_default():
    loss = BoundaryMisfit()
    assert loss.supports(T1) and loss.supports(T9)
    assert not loss.supports(T12) and not loss.supports(T16)  # transport


def test_a_solver_with_a_loss_on_dirichlet_data_refuses_a_transport_problem():
    solver = _solver(network=MLP(), loss=BoundaryMisfit(), optimizer=Adam())
    assert solver.supports(T1)
    assert not solver.supports(T12) and not solver.supports(T16)
    with pytest.raises(UnsupportedProblemError, match="does not support T12"):
        solver.solve(T12)


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: MLP(width=0), ValueError, "width must be at least 1"),
        (lambda: MLP(depth=2.0), TypeError, "depth must be an integer"),  # ty: ignore[invalid-argument-type]
        (lambda: MLP(activation="relu"), ValueError, "activation must be"),  # ty: ignore[invalid-argument-type]
        (lambda: MLP(init="he"), ValueError, "init must be 'normal' or 'xavier'"),  # ty: ignore[invalid-argument-type]
        (
            lambda: TransfiniteDirichlet(network=MLP(), lift_degree=0),
            ValueError,
            "lift_degree must be at least 1",
        ),
        (lambda: TransfiniteDirichlet(network=MLP), TypeError, "write MLP"),  # ty: ignore[invalid-argument-type]
        (lambda: CordesLoss(warmup_steps=-1), ValueError, "warmup_steps"),
        (lambda: CordesLoss(newton_steps=0), ValueError, "newton_steps"),
        (lambda: CordesLoss(newton_steps=2.0), TypeError, "must be an integer"),  # ty: ignore[invalid-argument-type]
        (lambda: CordesLoss(delta=0.0), ValueError, "delta must be positive"),
        (lambda: CPINN(interior_points=0), ValueError, "interior_points"),
        (lambda: CPINN(lr=-1.0), ValueError, "lr must be positive"),
        (lambda: HardDirichlet(network=MLP, fit_steps=1), TypeError, "write MLP"),  # ty: ignore[invalid-argument-type]
        (lambda: HardDirichlet(network=PenaltyLoss()), TypeError, "subclass Network"),  # ty: ignore[invalid-argument-type]
        (lambda: HardDirichlet(network=MLP(), fit_steps=0), ValueError, "fit_steps"),
        (lambda: HardDirichlet(network=MLP(), fit_tol=0), ValueError, "fit_tol"),
        (lambda: PenaltyLoss(convexity_weight=-1), ValueError, "nonnegative"),
        (lambda: PenaltyLoss(boundary_weight="1"), TypeError, "real number"),  # ty: ignore[invalid-argument-type]
        (lambda: LBFGS(lr=0), ValueError, "lr must be positive"),
        (lambda: LBFGS(history_size=0), ValueError, "history_size"),
        (lambda: Adam(lr=float("nan")), ValueError, "lr must be positive"),
        (lambda: _solver(max_steps=0), ValueError, "max_steps must be at least 1"),
        (lambda: _solver(tol=0.0), ValueError, "tol must be positive"),
        (lambda: _solver(seed=-1), ValueError, "seed must be at least 0"),
        (lambda: _solver(accelerator="tpu"), ValueError, "accelerator must be"),  # ty: ignore[invalid-argument-type]
        (lambda: _solver(sampler=MLP()), TypeError, "sampler must subclass Sampler"),  # ty: ignore[invalid-argument-type]
        (
            lambda: PenaltyMLP(boundary_points=0),
            ValueError,
            "boundary_points must be at least 1",
        ),
        (lambda: PenaltyMLP(fit_tol=-1.0), ValueError, "fit_tol must be positive"),
        (lambda: PenaltyMLP(width=1.5), TypeError, "width must be an integer"),  # ty: ignore[invalid-argument-type]
        (lambda: ICNN(width=0), ValueError, "width must be at least 1"),
        (lambda: ICNN(depth=1.0), TypeError, "depth must be an integer"),  # ty: ignore[invalid-argument-type]
        (lambda: ICNN(init_std=0.0), ValueError, "init_std must be positive"),
        (
            lambda: PenaltyLoss(equation_at_boundary="yes"),  # ty: ignore[invalid-argument-type]
            TypeError,
            "equation_at_boundary must be a bool",
        ),
        (
            lambda: DirichletICNN(boundary_points=0),
            ValueError,
            "boundary_points must be at least 1",
        ),
        (
            lambda: DirichletICNN(boundary_weight=-1),
            ValueError,
            "boundary_weight must be positive",
        ),
        (  # without an ansatz, the boundary term alone imposes g
            lambda: DirichletICNN(boundary_weight=0),
            ValueError,
            "boundary_weight must be positive",
        ),
        (lambda: LegendreKAN(width=0), ValueError, "width must be at least 1"),
        (lambda: LegendreKAN(depth=0), ValueError, "depth must be at least 1"),
        (lambda: LegendreKAN(degree=-1), ValueError, "degree must be at least 0"),
        (lambda: LegendreKAN(degree=2.0), TypeError, "degree must be an integer"),  # ty: ignore[invalid-argument-type]
        (lambda: PINNLoss(equation_weight=0), ValueError, "equation_weight must be"),
        (lambda: PINNLoss(boundary_weight=0), ValueError, "boundary_weight must be"),
        (lambda: PINNLoss(boundary_weight="1"), TypeError, "real number"),  # ty: ignore[invalid-argument-type]
        (
            lambda: GridSampler(points_per_side=2),
            ValueError,
            "points_per_side must be at least 3",
        ),
        (lambda: DirichletKAN(lr=0), ValueError, "lr must be positive"),
        (lambda: DirichletKAN(degree=-1), ValueError, "degree must be at least 0"),
        (
            lambda: DirichletKAN(points_per_side=1),
            ValueError,
            "points_per_side must be at least 3",
        ),
    ],
)
def test_parts_and_solvers_check_their_parameters(make, error, message):
    with pytest.raises(error, match=message):
        make()


def test_a_part_needs_its_own_frozen_dataclass_decorator():
    class Loose(Loss):  # no decorator
        def __call__(self, u, batch):
            return {}

    with pytest.raises(
        TypeError, match=r"NeuralSolver\.loss: Loose must carry its own"
    ):
        _solver(loss=Loose())


def test_parts_store_plain_numbers():
    mlp = MLP(width=np.int64(4))  # ty: ignore[invalid-argument-type]
    assert type(mlp.width) is int
    assert type(PenaltyLoss(convexity_weight=np.float32(2)).convexity_weight) is float  # ty: ignore[invalid-argument-type]
    assert type(PenaltyMLP(interior_points=np.int32(10)).interior_points) is int  # ty: ignore[invalid-argument-type]
    assert type(ICNN(depth=np.int64(2)).depth) is int  # ty: ignore[invalid-argument-type]
    flag = PenaltyLoss(equation_at_boundary=np.bool_(True)).equation_at_boundary  # ty: ignore[invalid-argument-type]
    assert flag is True


def test_the_collocation_points_follow_the_seed_and_the_sampler():
    solver = PenaltyMLP(interior_points=40, boundary_points=12)
    first = solver.collocation(T6)
    np.testing.assert_array_equal(first.interior, solver.collocation(T6).interior)
    other = PenaltyMLP(interior_points=40, boundary_points=12, seed=1).collocation(T6)
    assert first.fingerprint() != other.fingerprint()
    # Another solver with an equal sampler and the same seed draws the same points.
    plain = _solver(
        network=MLP(), sampler=UniformSampler(interior_points=40, boundary_points=12)
    )
    assert plain.collocation(T6).fingerprint() == first.fingerprint()


def test_solving_without_the_neural_extra_names_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import fails
    with pytest.raises(ImportError, match=r'"maesolvers\[neural\] @ git\+'):
        PenaltyMLP().solve(T1)


def test_the_preset_reads_its_defaults_from_its_parts():
    preset = PenaltyMLP()
    assert preset.network == HardDirichlet(network=MLP())
    assert preset.loss == PenaltyLoss() and preset.sampler == UniformSampler()


def test_the_part_bases_are_abstract():
    for base in (Network, Loss, Sampler):
        with pytest.raises(TypeError):
            base()
