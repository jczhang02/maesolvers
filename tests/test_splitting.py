"""The Deep Ritz splitting as configuration, and its numpy parts: no training.

The projection of eq. (2.4) against a brute-force search over every
symmetric positive definite matrix with the right determinant, the Voronoi
resampler, the schedule and the preset's composition. The training is in
test_splitting_neural.py.
"""

import dataclasses

import numpy as np
import pytest
from density import DENSITY, DENSITY_WITH_GRADIENT, UNIFORM

from maesolvers import (
    CATALOGUE,
    ICNN,
    LBFGS,
    SOLVERS,
    T1,
    T8,
    T9,
    T12,
    T39,
    T40,
    Adam,
    Box,
    DeepRitzSplitting,
    Disk,
    MongeAmpereProjection,
    NeuralSolver,
    PoissonRitzLoss,
    RitzLoss,
    SplittingSolver,
    Switch,
    UniformSampler,
    UnsupportedProblemError,
    VoronoiResampler,
)
from maesolvers.neural import (
    Loss,
    Optimizer,
    Projection,
    Resampler,
    monge_ampere_projection,
    samplers,
)
from maesolvers.neural.samplers import sample_interior
from maesolvers.neural.splitting import PAPER_EPOCHS, PAPER_REFINE_EPOCHS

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


def test_the_kernel_lives_in_core_and_neural_re_exports_it():
    import maesolvers.core
    import maesolvers.core.projections
    import maesolvers.neural.projections

    kernel = maesolvers.core.projections.monge_ampere_projection
    assert kernel.__module__ == "maesolvers.core.projections"
    assert maesolvers.core.monge_ampere_projection is kernel
    assert maesolvers.neural.projections.monge_ampere_projection is kernel
    assert monge_ampere_projection is kernel  # from maesolvers.neural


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


class _AtTheSeeds:
    """An indicator of fixed values, one per seed, that keeps the points it gets."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
        self.calls = []

    def __call__(self, x):
        self.calls.append(np.array(x))
        return self.values


@pytest.mark.parametrize(
    ("values", "count", "expected"),
    [
        # A constant indicator: count / S points in every cell, whatever its volume.
        ([1.0] * 30, 3000, [100] * 30),
        # 100 d_s / 23 = 4.35, 8.70, 17.39, 30.43, 39.13: the floors leave two
        # points, which go to the two largest remainders, 0.70 and 0.43 (the
        # two smallest, 0.13 and 0.35, would give 5, 8, 17, 30, 40).
        ([1.0, 2.0, 4.0, 7.0, 9.0], 100, [4, 9, 17, 31, 39]),
    ],
)
def test_each_cell_gets_points_in_proportion_to_the_indicator_at_its_seed(
    values, count, expected
):
    # Section 4.3 of the paper: n_s = count d(X_s) / sum_j d(X_j), rounded by
    # largest remainders, and each point of cell s has the weight |C_s| / n_s.
    from scipy.spatial import KDTree

    cells = len(values)
    resampler = VoronoiResampler(cells=cells)
    box = Box((0.0, 0.0), (1.0, 1.0))
    indicator = _AtTheSeeds(values)
    points, weights = resampler.resample(
        box, count, indicator, np.random.default_rng(0)
    )
    assert len(indicator.calls) == 1  # the indicator is read at the seeds only
    seeds = indicator.calls[0]
    assert seeds.shape == (cells, 2)
    cell = KDTree(seeds).query(points)[1]
    assert np.bincount(cell, minlength=cells).tolist() == expected
    # |C_s| is the share of the pool in cell s; the pool comes after the seeds
    # from the same generator.
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(sample_interior(box, cells, rng), seeds)
    pool = KDTree(seeds).query(sample_interior(box, resampler.pool, rng))[1]
    volume = np.bincount(pool, minlength=cells) / resampler.pool
    np.testing.assert_allclose(
        weights, volume[cell] / np.asarray(expected)[cell], rtol=1e-12
    )


def test_a_cell_that_outgrows_the_pool_takes_its_points_from_new_pools(monkeypatch):
    # 1000 d_s / 23 = 43.48, 86.96, 173.91, 304.35, 391.30 for d = 1, 2, 4, 7,
    # 9: the floors leave three points, which go to the three largest
    # remainders, 0.96, 0.91 and 0.48, so the cells get 44, 87, 174, 304 and
    # 391 points, and the last two more than a whole pool of 200 holds.
    from scipy.spatial import KDTree

    draws = []

    def recording(domain, n, rng):
        out = sample_interior(domain, n, rng)
        draws.append(out)
        return out

    monkeypatch.setattr(samplers, "sample_interior", recording)
    expected = np.array([44, 87, 174, 304, 391])
    resampler = VoronoiResampler(cells=5, pool=200)
    box = Box((0.0, 0.0), (1.0, 1.0))
    indicator = _AtTheSeeds([1.0, 2.0, 4.0, 7.0, 9.0])
    points, weights = resampler.resample(box, 1000, indicator, np.random.default_rng(0))
    assert len(indicator.calls) == 1
    seeds = indicator.calls[0]
    # The seeds, the first pool, then one new pool per round of redraws.
    assert [len(d) for d in draws[:2]] == [5, 200]
    np.testing.assert_array_equal(draws[0], seeds)
    assert len(draws) > 2 and all(len(d) == 200 for d in draws[2:])
    tree = KDTree(seeds)
    first = np.bincount(tree.query(draws[1])[1], minlength=5)
    assert np.all(first > 0)  # every cell is usable, so the counts above hold
    assert np.any(expected > first)  # a cell needs more than the first pool holds
    assert len(points) == len(weights) == 1000
    assert len(np.unique(points, axis=0)) == 1000  # no pool point taken twice
    pooled = {tuple(p) for d in draws[1:] for p in d}
    assert all(tuple(p) in pooled for p in points)  # each a point of a pool
    cell = tree.query(points)[1]  # the cell of a point is its nearest seed
    np.testing.assert_array_equal(np.bincount(cell, minlength=5), expected)
    # |C_s| is the share of the first pool in cell s; the later pools only
    # supply points.
    volume = first / 200
    np.testing.assert_allclose(weights, volume[cell] / expected[cell], rtol=1e-12)


def test_an_infinite_indicator_draws_by_the_cell_volumes():
    # An indicator that overflows at one seed leaves no finite shares, so the
    # counts follow the volumes: the draw of an indicator that vanishes
    # everywhere, from the same generator.
    resampler = VoronoiResampler(cells=10, pool=5000)
    box = Box((0.0, 0.0), (1.0, 1.0))
    values = np.ones(10)
    values[3] = np.inf  # a usable cell: 5000 pool points fill all 10

    def draw(indicator):
        return resampler.resample(box, 1000, indicator, np.random.default_rng(5))

    infinite, vanishing = draw(_AtTheSeeds(values)), draw(_AtTheSeeds(np.zeros(10)))
    np.testing.assert_array_equal(infinite[0], vanishing[0])
    np.testing.assert_array_equal(infinite[1], vanishing[1])


def test_a_cell_that_no_pool_point_falls_in_gets_no_points():
    # With fewer pool points than cells, some cells hold none, so their volume
    # is estimated as 0 and points there would weigh nothing: they get no
    # points, whatever the indicator at their seeds.
    from scipy.spatial import KDTree

    resampler = VoronoiResampler(cells=12, pool=6)
    box = Box((0.0, 0.0), (1.0, 1.0))
    points, weights = resampler.resample(
        box, 60, lambda x: np.ones(len(x)), np.random.default_rng(0)
    )
    assert len(points) == len(weights) == 60
    assert np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-12)
    # The seeds, then the pool, from the same generator.
    rng = np.random.default_rng(0)
    tree = KDTree(sample_interior(box, 12, rng))
    pooled = set(tree.query(sample_interior(box, 6, rng))[1].tolist())
    assert len(pooled) < 12  # some cell holds no pool point
    assert set(tree.query(points)[1].tolist()) <= pooled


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


def test_the_boundary_weight_reaches_the_ritz_loss_and_the_poisson_start():
    # Finding 3 of benchmarks/deep_ritz_splitting.md trains the start at C = 1000.
    preset = DeepRitzSplitting(boundary_weight=1000.0)
    assert preset.loss == RitzLoss(boundary_weight=1000.0)
    assert preset.start == PoissonRitzLoss(boundary_weight=1000.0)


def test_the_preset_records_flat_hyperparameters():
    config = DeepRitzSplitting(cells=150, seed=2).hparams
    assert config["class_path"] == "maesolvers.DeepRitzSplitting"
    assert config["init_args"] == {
        "tol": 1e-7,
        "seed": 2,
        "accelerator": "cpu",
        "iterations": 25,
        "epochs": PAPER_EPOCHS,
        "refine_epochs": PAPER_REFINE_EPOCHS,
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
        "target": "frozen",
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
    assert DeepRitzSplitting().supports(T39) and DeepRitzSplitting().supports(T40)
    assert not DeepRitzSplitting().supports(T9)  # the projection is 2D
    assert not DeepRitzSplitting().supports(T12)  # the Poisson start is Dirichlet
    assert _composed(start=None).supports(T12)  # the Ritz loss takes Transport


@dataclasses.dataclass(frozen=True, kw_only=True)
class _BoxOnly(VoronoiResampler):
    """A resampler that draws in a box only."""

    def supports(self, problem):
        return isinstance(problem.domain, Box)


def test_the_composed_solver_refuses_a_domain_its_resampler_refuses():
    # Every other part takes the disk of T8, so the resampler alone refuses it.
    assert _composed(resampler=_BoxOnly()).supports(T1)
    assert not _composed(resampler=_BoxOnly()).supports(T8)
    assert _composed(resampler=None).supports(T8)
    with pytest.raises(UnsupportedProblemError):
        _composed(resampler=_BoxOnly()).solve(T8)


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


def test_without_the_poisson_start_the_splitting_still_refuses_a_target_density():
    # With start=None the parts take a transport problem (T12), so the forms
    # gate of ADR 0009 is what refuses a target density: the projection solves
    # det P = f and the Ritz loss fits that P, neither with g(grad u).
    solver = _composed(start=None)
    assert solver.supports(UNIFORM)  # the same problem with the uniform density
    assert not solver.supports(DENSITY)
    assert not solver.supports(DENSITY_WITH_GRADIENT)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        solver.solve(DENSITY)


def test_the_schedule_is_the_one_of_the_paper_figures():
    solver = DeepRitzSplitting()
    epochs = [solver.stage_epochs(stage) for stage in range(26)]
    # The markers of Figures 3(b), 4 and 8: the start ends at epoch 226, then
    # six iterations of 192 epochs, one of 135, one of 117, 17 of 110.
    assert epochs == [226] + [192] * 6 + [135, 117] + [110] * 17
    assert sum(epochs) == 3500
    refinement = [solver.refinement(stage) for stage in range(26)]
    assert refinement == [70] * 7 + [24, 9] + [4] * 17
    adam = [solver.pretraining(stage) for stage in range(26)]
    assert adam == [156] + [122] * 6 + [111, 108] + [106] * 17
    budgets = solver.budgets()
    assert budgets[0] == 156 + 20 * 70 and budgets[-1] == 106 + 20 * 4
    assert solver.max_steps == sum(budgets) == 14729
    assert _composed(start=None).budgets()[0] == 0
    assert _composed(pretrain=None).budgets()[0] == 20 * 70


def test_an_integer_schedule_gives_every_training_the_same():
    solver = DeepRitzSplitting(iterations=3, epochs=12, refine_epochs=2)
    assert [solver.stage_epochs(s) for s in range(4)] == [12] * 4
    assert [solver.pretraining(s) for s in range(4)] == [10] * 4
    assert solver.budgets() == (50, 50, 50, 50)
    # A list, as a configuration file gives it, becomes a tuple.
    listed = DeepRitzSplitting(
        iterations=2,
        epochs=[8, 6, 5],  # ty: ignore[invalid-argument-type]
        refine_epochs=[2, 2, 1],  # ty: ignore[invalid-argument-type]
    )
    assert listed.epochs == (8, 6, 5) and listed.refine_epochs == (2, 2, 1)
    assert listed.budgets() == (6 + 40, 4 + 40, 4 + 20)
    # Without a pretrain a training has only its refinement epochs.
    assert _composed(pretrain=None).stage_epochs(1) == PAPER_REFINE_EPOCHS[1]


@pytest.mark.parametrize(
    ("every", "steps"), [(3, [4, 7, 10]), (5, [6, 11]), (11, [31])]
)
def test_the_resampling_counts_an_lbfgs_epoch_once(every, steps):
    solver = DeepRitzSplitting(refine_epochs=2, epochs=12, every=every)
    # Epochs 1 to 10 are the 10 Adam steps, epochs 11 and 12 the L-BFGS steps
    # 11 to 30 and 31 to 50; the points change before epochs 1 + k every.
    assert [step for step in range(1, 51) if solver._resamples(1, step)] == steps


def test_each_training_of_the_paper_schedule_switches_to_lbfgs_after_its_own_adam():
    solver = DeepRitzSplitting()
    switches = []
    for stage in range(26):
        switch = solver._stage_optimizer(stage)
        assert isinstance(switch, Switch)
        switches.append(switch)
    assert all(switch.first == Adam(lr=1e-3) for switch in switches)
    assert all(switch.then == LBFGS(history_size=25) for switch in switches)
    after = [switch.after for switch in switches]
    assert after == [solver.pretraining(stage) for stage in range(26)]
    # The start's 156 Adam epochs, then 122 in iterations 1 to 6, 111, 108,
    # and 106 from iteration 9 on.
    assert after == [156] + [122] * 6 + [111, 108] + [106] * 17


def _resampling_steps(solver, stage):
    budget = solver.budgets()[stage]
    return [step for step in range(1, budget + 1) if solver._resamples(stage, step)]


@pytest.mark.parametrize(
    ("stage", "steps"),
    [
        # 122 Adam epochs (steps 1 to 122), then 70 L-BFGS epochs of 20 steps,
        # epoch 123 + j from step 123 + 20 j: epochs 131 to 191 at 283 to 1483.
        (1, [*range(11, 122, 10), *range(283, 1484, 200)]),
        # 111 Adam epochs, then 24 L-BFGS epochs: epochs 121 and 131.
        (7, [*range(11, 112, 10), 292, 492]),
        # 108 Adam epochs, then 9 L-BFGS epochs: epoch 111.
        (8, [*range(11, 102, 10), 149]),
        # 106 Adam epochs, then 4 L-BFGS epochs (107 to 110), none due.
        (9, [*range(11, 102, 10)]),
        (25, [*range(11, 102, 10)]),
    ],
)
def test_the_paper_schedule_resamples_each_training_on_its_own_epochs(stage, steps):
    assert _resampling_steps(DeepRitzSplitting(), stage) == steps


def test_the_paper_schedule_resamples_308_times():
    solver = DeepRitzSplitting()
    counts = [len(_resampling_steps(solver, stage)) for stage in range(1, 26)]
    # docs/methods/deep_ritz_splitting.md, Known limits.
    assert counts == [19] * 6 + [13, 11] + [10] * 17
    assert sum(counts) == 308


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: VoronoiResampler(cells=0), ValueError, "cells must be at least 1"),
        (lambda: VoronoiResampler(every=0), ValueError, "every must be at least 1"),
        (lambda: RitzLoss(boundary_weight=0.0), ValueError, "boundary_weight"),
        (lambda: PoissonRitzLoss(boundary_weight=-1.0), ValueError, "boundary_weight"),
        (lambda: DeepRitzSplitting(cells=-1), ValueError, "cells must be at least 0"),
        (
            lambda: DeepRitzSplitting(target="moving"),  # ty: ignore[invalid-argument-type]
            ValueError,
            "target must be 'frozen' or 'live', got 'moving'",
        ),
        (lambda: DeepRitzSplitting(iterations=0), ValueError, "iterations"),
        (lambda: DeepRitzSplitting(epochs=50), ValueError, "epochs .50. must be"),
        (
            lambda: DeepRitzSplitting(refine_epochs=120),
            ValueError,
            r"epochs \(117\) must be at least refine_epochs \(120\) in training 8",
        ),
        (
            lambda: DeepRitzSplitting(iterations=16),
            ValueError,
            "epochs has 26 entries, one per training; with iterations=16 give 17",
        ),
        (
            lambda: DeepRitzSplitting(iterations=2, epochs=6, refine_epochs=(2, 1)),
            ValueError,
            "refine_epochs has 2 entries",
        ),
        (
            lambda: DeepRitzSplitting(iterations=1, epochs=(6, 0)),
            ValueError,
            r"epochs\[1\] must be at least 1",
        ),
        (
            lambda: DeepRitzSplitting(iterations=1, epochs=6, refine_epochs=(2, 1.5)),  # ty: ignore[invalid-argument-type]
            TypeError,
            r"refine_epochs\[1\] must be an integer",
        ),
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
