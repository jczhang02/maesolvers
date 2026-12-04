"""The Deep Ritz splitting as configuration, and its numpy parts: no training.

The projection of eq. (2.4) against a brute-force search over every
symmetric positive definite matrix with the right determinant, the Voronoi
resampler, the schedule and the preset's composition. The training is in
test_splitting_neural.py.
"""

import dataclasses

import numpy as np
import pytest

from maesolvers import (
    CATALOGUE,
    ICNN,
    LBFGS,
    SOLVERS,
    T1,
    T8,
    T9,
    T12,
    Adam,
    Box,
    DeepRitzSplitting,
    Disk,
    MongeAmpereProjection,
    NeuralSolver,
    PoissonRitzLoss,
    RitzLoss,
    SplittingSolver,
    UniformSampler,
    VoronoiResampler,
)
from maesolvers.neural import (
    Loss,
    Optimizer,
    Projection,
    Resampler,
    monge_ampere_projection,
)

# The projection of eq. (2.4)


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def _brute_force(h, f):
    """The closest R diag(a, f/a) R^T, over a grid of angles and log-spaced a."""
    theta = np.linspace(0.0, np.pi, 721)[:, None]
    a = np.sqrt(f) * np.geomspace(1e-3, 1e3, 4001)[None, :]
    r = _rotation(theta)  # (T, 1, 2, 2)
    diag = np.zeros((1, a.shape[1], 2, 2))
    diag[..., 0, 0], diag[..., 1, 1] = a, f / a
    q = r @ diag @ np.swapaxes(r, -1, -2)
    return np.min(np.sum((q - h) ** 2, axis=(-2, -1)))


def _symmetric(rng, count, scale=3.0):
    m = rng.normal(scale=scale, size=(count, 2, 2))
    return 0.5 * (m + np.swapaxes(m, -1, -2))


def test_the_projection_is_the_closest_matrix_with_the_determinant():
    rng = np.random.default_rng(0)
    h = _symmetric(rng, 24)
    h[:4] = (
        np.eye(2) * np.array([3.0, 0.2, -1.0, 5.0])[:, None, None]
    )  # on the diagonal
    f = rng.uniform(0.1, 4.0, size=24)
    q = monge_ampere_projection(h, f)
    assert np.allclose(np.linalg.det(q), f, rtol=1e-12)
    assert np.all(np.linalg.eigvalsh(q) > 0.0)
    assert np.allclose(q, np.swapaxes(q, -1, -2))
    ours = np.sum((q - h) ** 2, axis=(-2, -1))
    for k in range(len(h)):
        assert ours[k] <= _brute_force(h[k], f[k]) * (1 + 1e-6) + 1e-12


def test_a_matrix_that_meets_the_constraint_is_its_own_projection():
    rng = np.random.default_rng(1)
    r = _rotation(rng.uniform(0.0, np.pi, 10))
    lam = rng.uniform(0.2, 5.0, size=(10, 2))
    h = r @ (lam[..., :, None] * np.eye(2)) @ np.swapaxes(r, -1, -2)
    q = monge_ampere_projection(h, np.prod(lam, axis=-1))
    assert np.allclose(q, h, rtol=1e-12, atol=1e-12)
    assert np.allclose(monge_ampere_projection(q, np.prod(lam, axis=-1)), q)


def test_where_f_vanishes_the_projection_keeps_the_larger_nonnegative_eigenvalue():
    h = np.array([np.diag([2.0, -1.0]), np.diag([-1.0, -3.0]), np.diag([0.5, 0.25])])
    q = monge_ampere_projection(h, np.zeros(3))
    assert np.allclose(q, [np.diag([2.0, 0.0]), np.zeros((2, 2)), np.diag([0.5, 0.0])])


def test_the_projection_scales_with_large_and_small_f():
    h = np.array([np.diag([1e4, 3e4]), np.diag([1e-4, 2e-4])])
    f = np.array([1e9, 1e-9])
    q = monge_ampere_projection(h, f)
    assert np.allclose(np.linalg.det(q), f, rtol=1e-10)
    for k in range(2):
        scale = np.sqrt(f[k])
        assert np.sum((q[k] - h[k]) ** 2) <= _brute_force(
            h[k] / scale, 1.0
        ) * scale**2 * (1 + 1e-6)


@pytest.mark.parametrize(
    ("hessians", "f", "message"),
    [
        (np.zeros((3, 3, 3)), np.ones(3), "shape"),
        (np.zeros((3, 2, 2)), np.ones(2), "f must have shape"),
        (np.zeros((1, 2, 2)), -np.ones(1), "non-negative"),
        (np.zeros((1, 2, 2)), np.full(1, np.nan), "non-negative"),
    ],
)
def test_the_projection_checks_its_input(hessians, f, message):
    with pytest.raises(ValueError, match=message):
        monge_ampere_projection(hessians, f)


def test_the_projection_part_is_2d_and_calls_the_kernel():
    part = MongeAmpereProjection()
    assert part.supports(T1) and part.supports(T12) and not part.supports(T9)
    h = _symmetric(np.random.default_rng(2), 5)
    np.testing.assert_array_equal(
        part(h, np.ones(5)), monge_ampere_projection(h, np.ones(5))
    )


# The Voronoi resampler


def test_the_resampler_draws_the_count_inside_the_domain_with_weights_of_the_volume():
    resampler = VoronoiResampler(cells=12, pool=4000)
    disk = Disk((0.0, 0.0), 1.0)

    def indicator(x):
        return 1.0 + 10.0 * (x[:, 0] > 0.5)

    points, weights = resampler.resample(disk, 500, indicator, np.random.default_rng(3))
    assert points.shape == (500, 2) and weights.shape == (500,)
    assert np.all(disk.interior(points)) and np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-12)  # every cell has points
    # The weighted sum of a function estimates its mean over the domain.
    estimate = np.sum(weights * points[:, 0] ** 2)
    assert estimate == pytest.approx(0.25, abs=0.05)  # mean of x^2 over the disk


def test_the_resampler_puts_the_points_where_the_indicator_is_large():
    resampler = VoronoiResampler(cells=30, pool=6000)
    box = Box((0.0, 0.0), (1.0, 1.0))

    def corner(x):
        return np.exp(-50.0 * np.sum((x - 1.0) ** 2, axis=-1))

    points, _ = resampler.resample(box, 1000, corner, np.random.default_rng(4))
    near = np.mean(np.linalg.norm(points - 1.0, axis=-1) < 0.5)
    assert near > 0.5  # the quarter disk is a fifth of the square


def test_a_vanishing_indicator_draws_by_the_cell_volumes():
    resampler = VoronoiResampler(cells=10, pool=5000)
    box = Box((0.0, 0.0), (1.0, 1.0))
    _, weights = resampler.resample(
        box, 1000, lambda x: np.zeros(len(x)), np.random.default_rng(5)
    )
    assert np.allclose(weights, 1.0 / 1000, rtol=0.05)


def test_the_resampler_follows_its_generator():
    resampler = VoronoiResampler(cells=8, pool=2000)
    box = Box((0.0, 0.0), (1.0, 1.0))

    def draw(seed):
        return resampler.resample(
            box, 100, lambda x: x[:, 0], np.random.default_rng(seed)
        )

    first, second, other = draw(6), draw(6), draw(7)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[0], other[0])


def test_the_resampler_is_due_every_few_epochs():
    resampler = VoronoiResampler(every=10)
    assert [e for e in range(1, 40) if resampler.due(e)] == [11, 21, 31]


# The splitting solver and the preset


_LOSS = RitzLoss(boundary_weight=100.0)
_PROJECTION = MongeAmpereProjection()
_START = PoissonRitzLoss(boundary_weight=100.0)
_RESAMPLER = VoronoiResampler(cells=30, every=10)
_PRETRAIN = Adam(lr=1e-3)


def _composed(
    *,
    loss: Loss = _LOSS,
    projection: Projection = _PROJECTION,
    start: Loss | None = _START,
    resampler: Resampler | None = _RESAMPLER,
    pretrain: Optimizer | None = _PRETRAIN,
) -> SplittingSolver:
    """The parts of the preset's defaults; a part you pass replaces its default."""
    return SplittingSolver(
        network=ICNN(width=10, depth=4),
        loss=loss,
        sampler=UniformSampler(interior_points=3000, boundary_points=300),
        optimizer=LBFGS(history_size=25),
        projection=projection,
        start=start,
        resampler=resampler,
        pretrain=pretrain,
        tol=1e-7,
    )


def test_the_preset_is_the_paper_composition():
    preset, composed = DeepRitzSplitting(), _composed()
    for field in dataclasses.fields(SplittingSolver):
        assert getattr(preset, field.name) == getattr(composed, field.name), field.name
    assert DeepRitzSplitting(cells=0).resampler is None
    assert DeepRitzSplitting(cells=60).resampler == VoronoiResampler(cells=60)


def test_the_preset_records_flat_hyperparameters():
    config = DeepRitzSplitting(cells=150, seed=2).hparams
    assert config["class_path"] == "maesolvers.DeepRitzSplitting"
    assert config["init_args"] == {
        "tol": 1e-7,
        "seed": 2,
        "accelerator": "cpu",
        "iterations": 16,
        "epochs": 200,
        "refine_epochs": 70,
        "last_refine_epochs": 4,
        "epoch_steps": 20,
        "width": 10,
        "depth": 4,
        "init_std": 1.0,
        "boundary_weight": 100.0,
        "interior_points": 3000,
        "boundary_points": 300,
        "cells": 150,
        "every": 10,
        "pool": 30_000,
        "adam_lr": 1e-3,
        "history_size": 25,
    }


def test_the_composed_solver_records_its_parts():
    config = _composed(resampler=None).hparams["init_args"]
    assert config["projection"] == {
        "class_path": "maesolvers.MongeAmpereProjection",
        "init_args": {},
    }
    assert config["start"] == {
        "class_path": "maesolvers.PoissonRitzLoss",
        "init_args": {"boundary_weight": 100.0},
    }
    assert config["resampler"] is None
    assert "max_steps" not in config


def test_the_registry_lists_the_preset():
    assert SOLVERS["DeepRitzSplitting"] is DeepRitzSplitting
    assert issubclass(DeepRitzSplitting, NeuralSolver)


@pytest.mark.parametrize("name", sorted(CATALOGUE))
def test_the_preset_class_declaration_agrees_with_its_parts(name):
    problem = CATALOGUE[name]
    preset = DeepRitzSplitting
    declared = (
        isinstance(problem.domain, preset.domains)
        and isinstance(problem.boundary, preset.boundaries)
        and (preset.dims is None or problem.dim in preset.dims)
    )
    assert preset().supports(problem) == declared


def test_the_composed_solver_supports_what_every_part_supports():
    assert DeepRitzSplitting().supports(T1) and DeepRitzSplitting().supports(T8)
    assert not DeepRitzSplitting().supports(T9)  # the projection is 2D
    assert not DeepRitzSplitting().supports(T12)  # the Poisson start is Dirichlet
    assert _composed(start=None).supports(T12)  # the Ritz loss takes Transport


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DensityRitzLoss(RitzLoss):
    forms = frozenset({"target_density"})


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DensityPoissonLoss(PoissonRitzLoss):
    forms = frozenset({"target_density"})


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DensityProjection(MongeAmpereProjection):
    forms = frozenset({"target_density"})


def test_the_solver_handles_a_form_only_if_its_loss_start_and_projection_do():
    assert DeepRitzSplitting().handled_forms() == frozenset()
    loss, start, projection = (
        _DensityRitzLoss(),
        _DensityPoissonLoss(),
        _DensityProjection(),
    )
    density = frozenset({"target_density"})
    assert (
        _composed(loss=loss, start=start, projection=projection).handled_forms()
        == density
    )
    assert (
        _composed(loss=loss, start=None, projection=projection).handled_forms()
        == density
    )
    for solver in (
        _composed(start=start, projection=projection),
        _composed(loss=loss, projection=projection),
        _composed(loss=loss, start=start),
    ):
        assert solver.handled_forms() == frozenset()


def test_the_schedule_falls_from_70_to_4_lbfgs_epochs_in_200_epochs():
    solver = DeepRitzSplitting()
    refinement = [solver.refinement(stage) for stage in range(17)]
    assert refinement[0] == 70 and refinement[-1] == 4
    assert refinement == sorted(refinement, reverse=True)
    assert all(solver.pretraining(s) + refinement[s] == 200 for s in range(17))
    budgets = solver.budgets()
    assert budgets[0] == 130 + 20 * 70 and budgets[-1] == 196 + 20 * 4
    assert solver.max_steps == sum(budgets)
    assert _composed(start=None).budgets()[0] == 0
    assert _composed(pretrain=None).budgets()[0] == 20 * 70


@pytest.mark.parametrize(
    ("every", "steps"), [(3, [4, 7, 10]), (5, [6, 11]), (11, [31])]
)
def test_the_resampling_counts_an_lbfgs_epoch_once(every, steps):
    solver = DeepRitzSplitting(
        refine_epochs=2, last_refine_epochs=2, epochs=12, every=every
    )
    # Epochs 1 to 10 are the 10 Adam steps, epochs 11 and 12 the L-BFGS steps
    # 11 to 30 and 31 to 50; the points change before epochs 1 + k every.
    assert [step for step in range(1, 51) if solver._resamples(1, step)] == steps


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: VoronoiResampler(cells=0), ValueError, "cells must be at least 1"),
        (lambda: VoronoiResampler(every=0), ValueError, "every must be at least 1"),
        (lambda: RitzLoss(boundary_weight=0.0), ValueError, "boundary_weight"),
        (lambda: PoissonRitzLoss(boundary_weight=-1.0), ValueError, "boundary_weight"),
        (lambda: DeepRitzSplitting(cells=-1), ValueError, "cells must be at least 0"),
        (lambda: DeepRitzSplitting(iterations=0), ValueError, "iterations"),
        (
            lambda: DeepRitzSplitting(last_refine_epochs=80),
            ValueError,
            "must not exceed refine_epochs",
        ),
        (lambda: DeepRitzSplitting(epochs=50), ValueError, "epochs .50. must be"),
        (lambda: _composed(projection=ICNN()), TypeError, "subclass Projection"),  # ty: ignore[invalid-argument-type]
        (lambda: _composed(resampler=VoronoiResampler), TypeError, "write Voronoi"),  # ty: ignore[invalid-argument-type]
    ],
)
def test_the_parts_check_their_parameters(make, error, message):
    with pytest.raises(error, match=message):
        make()


def test_the_new_part_bases_are_abstract():
    for base in (Projection, Resampler):
        with pytest.raises(TypeError):
            base()
