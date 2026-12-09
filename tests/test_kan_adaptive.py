"""The adaptive-sampling diagnostic of benchmarks/run_kan.py (#114; needs the neural extra).

``AdaptiveKAN`` adds interior points where the error against the exact
solution is largest (Hu-Jin-Li 2025, Section 3.3); these tests check that it
appends the points it draws, where the error is largest, keeps the sampler's
points first, trains as ``NeuralSolver`` until the first draw, that the
runner reports the errors over both point sets, and that ``--summary``
compares them with the receipt of the same table (benchmarks/kan.md,
Finding 6).
"""

import csv
import dataclasses
import importlib.util
import itertools
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from maesolvers import (  # noqa: E402
    T1,
    T7,
    GridSampler,
    NeuralSolver,
    PenaltyLoss,
    VoronoiResampler,
)
from maesolvers.core import RHS  # noqa: E402
from maesolvers.neural import Batch  # noqa: E402

pytestmark = pytest.mark.neural

BENCHMARKS = Path(__file__).parent.parent / "benchmarks"


def _t1_f(x):
    f = T1.f
    assert not isinstance(f, RHS)
    return f(x)


def _t1_exact(x):
    exact = T1.exact
    assert exact is not None
    return exact(x)


@pytest.fixture(scope="module")
def run_kan():
    """benchmarks/run_kan.py as a module, with its neighbour run_penalty_mlp importable."""
    spec = importlib.util.spec_from_file_location("run_kan", BENCHMARKS / "run_kan.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # its dataclasses look their module up in sys.modules
    with (
        mock.patch.object(sys, "path", [str(BENCHMARKS), *sys.path]),
        mock.patch.dict(sys.modules, {spec.name: module}),
    ):
        spec.loader.exec_module(module)
        yield module


class _Offset(torch.nn.Module):
    """``u = exact + offset(x)``: a network whose error is ``|offset|``, with one parameter."""

    def __init__(self, offset):
        super().__init__()
        self.offset = offset
        self.weight = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, x):
        exact = torch.exp((x**2).sum(-1) / 2)  # T1's solution
        return exact + self.offset(x) + self.weight


def _bump(x):
    """A bump of height 1 at (0.8, 0.8), width about 0.1."""
    return torch.exp(-((x - 0.8) ** 2).sum(-1) / 0.01)


def _solver(run_kan, every=3, max_steps=6, increment=10, cells=10, seed=0):
    """An AdaptiveKAN on T1's 8 x 8 grid, Table 4.1's loss and optimizer, on the CPU."""
    fixed = run_kan.TABLES["4.2"].solver(seed, max_steps)
    return run_kan.AdaptiveKAN(
        network=fixed.network,
        loss=run_kan.PaperErrors(loss=fixed.loss.loss, problem="T1", initial=36),
        sampler=GridSampler(points_per_side=8),
        optimizer=fixed.optimizer,
        max_steps=max_steps,
        tol=fixed.tol,
        seed=seed,
        accelerator="cpu",
        resampler=VoronoiResampler(cells=cells, every=every),
        increment=increment,
    )


def test_high_error_keeps_the_k_largest_errors(run_kan):
    error = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
    np.testing.assert_array_equal(
        run_kan.high_error(error, 2), [0.0, 0.5, 0.0, 0.9, 0.0]
    )
    np.testing.assert_array_equal(run_kan.high_error(error, 1), [0, 0, 0, 0.9, 0])
    np.testing.assert_array_equal(run_kan.high_error(error, 5), error)
    np.testing.assert_array_equal(run_kan.high_error(error, 9), error)


def test_a_draw_appends_points_and_keeps_the_sampler_points_first(run_kan):
    solver = _solver(run_kan, every=4, increment=7)
    context = solver.setup(T1)
    base = solver._batch(context)
    added = []
    refresh = solver._refresher(T1, base, added)
    model = _Offset(_bump)
    assert refresh(model, 1) is None and refresh(model, 4) is None  # not due
    first = refresh(model, 5)
    assert first is not None and len(added) == 1 and added[0].shape == (7, 2)
    assert first.interior.shape == (36 + 7, 2)
    assert torch.equal(first.interior[:36], base.interior)
    np.testing.assert_array_equal(first.interior[36:].numpy(), added[0])
    np.testing.assert_allclose(first.f[36:].numpy(), _t1_f(added[0]), rtol=1e-15)
    assert torch.equal(first.f[:36], base.f)
    assert torch.equal(first.boundary, base.boundary) and torch.equal(first.g, base.g)
    assert T1.domain.interior(added[0]).all()
    second = refresh(model, 9)
    assert second is not None and second.interior.shape == (36 + 14, 2)
    assert torch.equal(second.interior[:43], first.interior)
    assert torch.equal(second.f[:43], first.f)


def test_each_seed_draws_from_its_own_stream_apart_from_the_samplers(run_kan):
    """The draws take ``default_rng([seed, 114])`` (#177): one seed draws the same
    points twice, another seed others, and neither the stream of a fixed seed nor
    the sampler's ``default_rng(seed)``."""
    model = _Offset(_bump)

    def draw(seed, rng=None):
        solver = _solver(run_kan, every=1, increment=7, seed=seed)
        if rng is not None:  # the resampler's draw with the refresh's indicator

            def indicator(points):
                x = torch.tensor(points, dtype=torch.float64)
                with torch.no_grad():
                    u = model(x).numpy()
                return run_kan.high_error(np.abs(u - _t1_exact(points)), solver.active)

            return solver.resampler.resample(T1.domain, 7, indicator, rng)[0]
        added = []
        refresh = solver._refresher(T1, solver._batch(solver.setup(T1)), added)
        assert refresh(model, 2) is not None
        return added[0]

    first = draw(1)
    np.testing.assert_array_equal(first, draw(1))
    stream = np.random.default_rng([1, run_kan._ADAPTIVE_STREAM])
    np.testing.assert_array_equal(first, draw(1, stream))
    assert not np.array_equal(first, draw(0))
    assert not np.array_equal(first, draw(1, np.random.default_rng(1)))


def test_the_points_go_where_the_error_is_largest(run_kan):
    """An error of 1 everywhere plus a bump: only the top cells get points.

    Drawing in proportion to the error alone (no threshold) would spread the
    points nearly uniformly, where the bump averages about 0.03.
    """
    solver = _solver(run_kan, every=1, increment=400, cells=100)
    base = solver._batch(solver.setup(T1))
    added = []
    refresh = solver._refresher(T1, base, added)
    batch = refresh(_Offset(lambda x: 1.0 + _bump(x)), 2)
    assert batch is not None
    bump = _bump(torch.tensor(added[0])).numpy()
    uniform = _bump(torch.rand(20_000, 2, dtype=torch.float64)).numpy()
    assert uniform.mean() < 0.05
    assert bump.mean() > 0.2
    assert np.median(np.linalg.norm(added[0] - 0.8, axis=1)) < 0.2


def test_it_trains_as_neural_solver_until_the_first_draw(run_kan):
    adaptive = _solver(run_kan, every=3, max_steps=6)
    fixed = NeuralSolver(
        **{
            f.name: getattr(adaptive, f.name)
            for f in dataclasses.fields(NeuralSolver)
            if f.init
        }
    )
    a, b = adaptive.solve(T1), fixed.solve(T1)
    assert a.info["adaptive"]["refreshes"] == 1  # before step 4
    assert a.info["adaptive"]["added"].shape == (10, 2)
    assert a.info["history"][:3] == b.info["history"][:3]
    assert a.info["history"][3] != b.info["history"][3]
    never = dataclasses.replace(
        adaptive, resampler=VoronoiResampler(cells=10, every=10)
    ).solve(T1)
    assert never.info["adaptive"]["refreshes"] == 0
    assert never.info["history"] == b.info["history"]
    x = np.array([[0.3, 0.6], [0.7, 0.2]])
    np.testing.assert_array_equal(never.u(x), b.u(x))


def test_a_run_is_converged_only_when_it_stops_on_its_tolerance(run_kan):
    """``converged`` is the training's stop (#177): False at ``max_steps``, True
    when the largest gradient component meets ``tol``, as for ``NeuralSolver``."""
    solver = _solver(run_kan, every=3, max_steps=2)
    capped = solver.solve(T1)
    assert capped.info["stop"] == "max_steps" and capped.info["converged"] is False
    met = dataclasses.replace(solver, tol=1e30).solve(T1)
    assert met.info["stop"] == "converged" and met.info["converged"] is True


def test_the_errors_cover_the_grown_and_the_sampler_points(run_kan):
    solver = _solver(run_kan, every=2, max_steps=5)
    epochs = run_kan.Epochs((1, 4))
    result = solver.solve(T1, callbacks=[epochs])
    added = result.info["adaptive"]["added"]
    assert result.info["adaptive"]["refreshes"] == 2 and added.shape == (20, 2)
    # epoch 1: the terms of step 2, before the first draw (step 3)
    before = epochs.errors[1]
    assert before["start_max"] == before["paper_max"]
    assert before["start_mean"] == before["paper_mean"]
    after = epochs.errors[4]
    assert after["start_mean"] != after["paper_mean"]
    errors = run_kan.paper_errors(result, solver)
    points = solver.collocation(T1)
    start = np.concatenate([points.interior, points.boundary])
    grown = np.concatenate([start, added])
    for name, x in (("start", start), ("paper", grown)):
        error = np.abs(result.u(x) - _t1_exact(x))
        assert errors[f"{name}_max"] == pytest.approx(np.max(error), rel=1e-12)
        assert errors[f"{name}_mean"] == pytest.approx(np.mean(error), rel=1e-12)
    fixed = run_kan.paper_errors(
        run_kan.TABLES["4.2"].solver(0, 2).solve(T1), run_kan.TABLES["4.2"].solver(0)
    )
    assert set(fixed) == {"paper_max", "paper_mean"}


def test_paper_errors_adds_the_start_errors_only_with_initial(run_kan):
    interior = torch.tensor([[0.2, 0.2], [0.5, 0.5], [0.8, 0.8], [0.79, 0.81]])
    boundary = torch.tensor([[0.0, 0.5], [1.0, 0.8]])
    batch = Batch(
        interior=interior.double(),
        f=torch.zeros(4, dtype=torch.float64),
        boundary=boundary.double(),
        g=torch.zeros(2, dtype=torch.float64),
        f_boundary=torch.zeros(2, dtype=torch.float64),
    )
    model = _Offset(lambda x: 2.0 * _bump(x) + 0.5 * x[:, 1])
    inner = run_kan.DirichletKAN().loss
    run_kan._EXACT.clear()
    plain = run_kan.PaperErrors(loss=inner, problem="T1")(model, batch)
    assert "start_max" not in plain and "start_mean" not in plain
    terms = run_kan.PaperErrors(loss=inner, problem="T1", initial=2)(model, batch)
    with torch.no_grad():
        error = (2.0 * _bump(batch.interior) + 0.5 * batch.interior[:, 1]).numpy()
        on_boundary = (2.0 * _bump(batch.boundary) + 0.5 * batch.boundary[:, 1]).numpy()
    start = np.concatenate([error[:2], on_boundary])
    everything = np.concatenate([error, on_boundary])
    assert float(terms["start_max"]) == pytest.approx(start.max(), rel=1e-12)
    assert float(terms["start_mean"]) == pytest.approx(start.mean(), rel=1e-12)
    assert float(terms["paper_max"]) == pytest.approx(everything.max(), rel=1e-12)
    assert float(terms["paper_mean"]) == pytest.approx(everything.mean(), rel=1e-12)
    assert float(terms["loss"]) == float(plain["loss"])


def test_the_diagnostics_differ_from_their_tables_only_in_the_sampling(run_kan):
    for name, table in (("4.2-adaptive", "4.2"), ("4.3-adaptive", "4.3")):
        setting = run_kan.TABLES[name]
        assert setting.table == table and setting.adaptive is not None
        plain = dataclasses.replace(setting, adaptive=None, table=None)
        assert plain == run_kan.TABLES[table]
        assert run_kan.PUBLISHED[name] == run_kan.PUBLISHED[table]
    solver = run_kan.TABLES["4.2-adaptive"].solver(3)
    fixed = run_kan.TABLES["4.2"].solver(3)
    assert isinstance(solver, run_kan.AdaptiveKAN)
    assert type(fixed) is NeuralSolver and fixed.loss.initial is None
    assert solver.loss.initial == 9604
    assert solver.resampler == VoronoiResampler(cells=100, every=500)
    assert (solver.increment, solver.active) == (100, 3)
    for f in dataclasses.fields(NeuralSolver):
        if f.name != "loss":
            assert getattr(solver, f.name) == getattr(fixed, f.name), f.name
    assert solver.loss.loss == fixed.loss.loss
    t3b = run_kan.TABLES["4.3-adaptive"].solver(0)
    assert t3b.loss.initial == 400_000 and t3b.increment == 4000


def test_it_refuses_an_rhs_even_with_a_loss_that_takes_one(run_kan):
    """The draws need ``f(x)`` at the new points (#177): T1's equation written as
    ``det D^2 u = (1 + |x|^2) u^2``, an RHS of ``u``, is refused, though a loss that
    declares the form and the other parts accept it."""
    rhs = RHS(lambda x, u, p: (1.0 + np.sum(x**2, axis=-1)) * u**2, depends={"u"})
    of_u = dataclasses.replace(T1, name="T1 of u", f=rhs)
    solver = dataclasses.replace(_solver(run_kan), loss=PenaltyLoss())
    fields = dataclasses.fields(NeuralSolver)
    plain = NeuralSolver(**{f.name: getattr(solver, f.name) for f in fields if f.init})
    assert plain.supports(of_u) and solver.supports(T1)
    assert not solver.supports(of_u)


def test_it_needs_an_exact_solution_and_rejects_bad_counts(run_kan):
    solver = _solver(run_kan)
    assert solver.supports(T1)
    assert T7.exact is None and not solver.supports(T7)
    for name in ("increment", "active"):
        for value in (0, 1.5, True):
            with pytest.raises(ValueError, match=name):
                dataclasses.replace(solver, **{name: value})


def test_a_diagnostic_run_is_named_and_tagged_as_one(run_kan):
    assert run_kan.run_name("4.2", 3) == ("table 4.2 seed=3", {"table": "4.2"})
    name, tags = run_kan.run_name("4.3-adaptive", 0, 520, "cpu")
    assert name == (
        "diagnostic-adaptive-sampling table 4.3-adaptive seed=0 "
        "max_steps=520 accelerator=cpu"
    )
    assert tags == {
        "table": "4.3-adaptive",
        "diagnostic": "adaptive-sampling",
        "issue": "114",
    }


def test_the_rows_of_a_seed_fit_the_columns_of_its_csv(run_kan, monkeypatch):
    """A few steps of Table 4.2 and of its diagnostic, before any draw, without MLflow."""
    monkeypatch.setattr(run_kan, "commit", lambda: "0000000")
    threads = torch.get_num_threads()
    try:
        plain = run_kan.run_seed("4.2", 0, 3, log=False)
        adaptive = run_kan.run_seed("4.2-adaptive", 0, 3, log=False)
    finally:
        torch.set_num_threads(threads)  # run_seed trains on one thread
    assert [r["epoch"] for r in plain] == [3] == [r["epoch"] for r in adaptive]
    assert set(plain[0]) <= set(run_kan.FIELDS)
    assert not {"start_max", "start_mean", "refreshes"} & set(plain[0])
    row = adaptive[0]
    assert set(row) <= set(run_kan.ADAPTIVE_FIELDS)
    assert set(run_kan.ADAPTIVE_FIELDS) - set(row) == set()
    assert (row["refreshes"], row["added_points"]) == (0, 0)
    # no draw in 3 steps: the training and the errors are Table 4.2's
    assert row["paper_max"] == row["start_max"] == plain[0]["paper_max"]
    assert row["paper_mean"] == row["start_mean"] == plain[0]["paper_mean"]
    assert row["grid_max"] == plain[0]["grid_max"]


def test_the_row_of_a_diagnostic_counts_the_draws_and_the_added_points(
    run_kan, monkeypatch
):
    """Two draws of five points in three steps: 2 refreshes, 10 added points (#177),
    on Table 4.2's diagnostic shrunk to an 8 x 8 grid and a draw before every step."""
    monkeypatch.setattr(run_kan, "commit", lambda: "0000000")
    small = dataclasses.replace(
        run_kan.TABLES["4.2-adaptive"],
        sampler=GridSampler(points_per_side=8),
        adaptive=run_kan.Adaptive(increment=5, every=1),
    )
    monkeypatch.setitem(run_kan.TABLES, "4.2-adaptive", small)
    threads = torch.get_num_threads()
    try:
        (row,) = run_kan.run_seed("4.2-adaptive", 0, 3, log=False)
    finally:
        torch.set_num_threads(threads)  # run_seed trains on one thread
    assert (row["refreshes"], row["added_points"]) == (2, 10)
    assert row["interior_points"] == 36


def test_paired_compares_each_seed_with_the_receipt_of_the_same_seed(run_kan, capsys):
    def row(seed, epoch, **values):
        return {"seed": str(seed), "epoch": str(epoch)} | {
            k: str(v) for k, v in values.items()
        }

    fixed = [
        row(s, e, paper_max=2.0, paper_mean=1.0, nonconvex_fraction=0.5)
        for s in (0, 1, 2)
        for e in (5, 10)
    ]
    last = {"added_points": 7, "time": 3600.0, "load_start": 1.0, "load_end": 2.0}
    ours = [
        row(
            s,
            e,
            start_max=m,
            start_mean=m,
            paper_max=10 * m,
            paper_mean=10 * m,
            nonconvex_fraction=0.1,
            **last,
        )
        for s, m in ((0, 1.0), (1, 2.0), (2, 8.0), (3, 100.0))  # no receipt of 3
        for e in (5, 10)
    ]
    run_kan.paired(ours, fixed)
    out = capsys.readouterr().out.splitlines()
    # max: 1/2, 2/2, 8/2; mean: 1/1, 2/1, 8/1
    assert sum("median ratio 1.00" in line and " max:" in line for line in out) == 2
    assert sum("median ratio 2.00" in line and "mean:" in line for line in out) == 2
    assert out[-1] == (
        "seed 2: max 2.000e+00 -> grown 8.000e+01, start 8.000e+00; "
        "non-convex 0.5 -> 0.1; added 7, 1.00 h, load 1.0 to 2.0"
    )
    assert not any(line.startswith("seed 3") for line in out)


@pytest.mark.parametrize(
    "files",
    [("kan_table4_2.csv", "kan_table4_2_adaptive.csv"), ("kan_table4_2_adaptive.csv",)],
    ids=["both", "diagnostic-alone"],
)
def test_summary_pairs_a_diagnostic_with_the_receipt_of_its_table(
    files, run_kan, tmp_path, monkeypatch, capsys
):
    """``--summary`` pairs ``4.2-adaptive`` with Table 4.2's receipt, not its own CSV.

    The sampler's errors of the diagnostic are 1/4 and 3/4 of the receipt's
    for seeds 0 and 1, so the median ratio is 0.50; its grown-set errors are
    3 times those, so pairing it with its own CSV would print 0.33. The
    receipt is found by the table's name, whether or not it is among the
    files given (#177).
    """
    monkeypatch.setattr(run_kan, "HERE", tmp_path)  # csv_path reads it

    def write(name, fields, rows):
        with (tmp_path / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:  # as main writes them
                writer.writerow(
                    {
                        k: f"{v:.6e}" if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )

    # seed: {epoch: (max, mean)}, at two of the epochs Table 4.2 prints
    fixed = {
        0: {2000: (4e-2, 1e-2), 10_000: (8e-3, 2e-3)},
        1: {2000: (8e-2, 2e-2), 10_000: (4e-3, 1e-3)},
    }
    share = {0: 0.25, 1: 0.75}
    receipt, diagnostic = [], []
    for seed, epoch in itertools.product(fixed, (2000, 10_000)):
        top, mean = fixed[seed][epoch]
        shared = {"problem": "T1", "seed": seed, "epoch": epoch}
        start = {"start_max": share[seed] * top, "start_mean": share[seed] * mean}
        receipt.append({"table": "4.2", **shared, "paper_max": top, "paper_mean": mean})
        diagnostic.append(
            {
                "table": "4.2-adaptive",
                **shared,
                **start,
                "paper_max": 3 * start["start_max"],
                "paper_mean": 3 * start["start_mean"],
            }
        )
        if epoch == 10_000:
            receipt[-1] |= {
                "grid_max": top,
                "nonconvex_fraction": 0.4 / (1 + seed),
                "stop": "max_steps",
            }
            diagnostic[-1] |= {
                "grid_max": diagnostic[-1]["paper_max"],
                "nonconvex_fraction": 0.1,
                "stop": "max_steps",
                "added_points": 1900,
                "time": 3600.0,
                "load_start": 40.0,
                "load_end": 50.0,
            }
    write("kan_table4_2.csv", run_kan.FIELDS, receipt)
    write("kan_table4_2_adaptive.csv", run_kan.ADAPTIVE_FIELDS, diagnostic)

    run_kan.summary([tmp_path / name for name in files])
    out = capsys.readouterr().out.splitlines()
    assert "## 4.2-adaptive (kan_table4_2_adaptive.csv): 2 seeds" in out
    lines = [line for line in out if "median ratio" in line]
    assert len(lines) == 4  # the diagnostic's two epochs and two errors, none for 4.2
    pairs = zip(lines, itertools.product((2000, 10_000), (0, 1)), strict=True)
    for line, (epoch, k) in pairs:
        values = [fixed[seed][epoch][k] for seed in fixed]
        assert line.startswith(f"{epoch:>6}")
        assert line.endswith(f"receipt {run_kan.band(values)}, median ratio 0.50")
    assert out[-2:] == [
        "seed 0: max 8.000e-03 -> grown 6.000e-03, start 2.000e-03; "
        "non-convex 0.4 -> 0.1; added 1900, 1.00 h, load 4.000000e+01 to 5.000000e+01",
        "seed 1: max 4.000e-03 -> grown 9.000e-03, start 3.000e-03; "
        "non-convex 0.2 -> 0.1; added 1900, 1.00 h, load 4.000000e+01 to 5.000000e+01",
    ]
