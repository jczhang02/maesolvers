"""maesolvers.compare: a solver of your own in the comparison table."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import pytest

from maesolvers import (
    CATALOGUE,
    RHS,
    SHARED_TEST_SET,
    SOLVERS,
    T1,
    T2,
    T8,
    T9,
    T10,
    T12,
    T20,
    T60,
    Box,
    Callback,
    Comparison,
    Dirichlet,
    FDMonotone,
    FDNewton,
    Newton,
    Problem,
    Solution,
    Solver,
    Standard9,
    Trace,
    compare,
)
from maesolvers import comparison as library
from maesolvers.comparison import (
    FIELDS,
    RELATIVE_THRESHOLD,
    SEEDS,
    threshold,
    unsupported_reason,
)

# Solvers of our own, at module level so that a worker process unpickles them.

frozen = dataclasses.dataclass(frozen=True, kw_only=True)


@frozen
class Offset(Solver):
    """The exact solution plus ``offset``, in one step, without nodes."""

    domains: ClassVar = (Box,)
    boundaries: ClassVar = (Dirichlet,)
    dims: ClassVar = (2,)

    offset: float = 1e-3

    def shift(self) -> float:
        return self.offset

    def setup(self, problem):
        return None

    def run(self, problem, context, callbacks):
        for callback in callbacks:
            callback.on_step_end(self, 1, {"update": 0.0})
        return Trace(state=None, iterations=1, converged=True)

    def finalize(self, problem, context, state):
        exact, shift = problem.exact, self.shift()
        return Solution(u=lambda x: exact(x) + shift, unknowns=1)


@frozen
class Seeded(Offset):
    """Offset by ``offset * (1 + seed)``, once per seed."""

    seed: int = 0

    def shift(self) -> float:
        return self.offset * (1 + self.seed)


@frozen
class Raises(Offset):
    def setup(self, problem):
        raise RuntimeError("no  grid\nhere")


@frozen
class Diverges(Offset):
    def finalize(self, problem, context, state):
        solution = super().finalize(problem, context, state)
        return dataclasses.replace(solution, info={"stop": "diverged"})


@frozen
class NotFinite(Offset):
    def shift(self) -> float:
        return math.nan


@frozen
class FailsOnOdd(Seeded):
    """A seeded solver whose odd seeds give a non-finite solution."""

    def shift(self) -> float:
        return math.nan if self.seed % 2 else super().shift()


@frozen
class AnyDim(Offset):
    """``Offset`` in 2D and in 3D."""

    dims: ClassVar = (2, 3)


@frozen
class SeededAnyDim(Seeded):
    """``Seeded`` in 2D and in 3D."""

    dims: ClassVar = (2, 3)


def factory(problem: Problem, seed: int | None) -> Solver:
    """A grid per problem: n = 8 on T1, 10 elsewhere."""
    return FDNewton(n=8 if problem.name == "T1" else 10)


@contextmanager
def stamp(name: str, problem: Problem, seed: int | None):
    """A context that gives a column as its run starts and one as it ends."""
    columns = {"started": f"{name} {problem.name} {seed}"}
    yield columns
    columns["ended"] = "yes"


def _strip(rows):
    """The rows without the time, which differs between two runs."""
    return [{k: v for k, v in row.items() if k != "time"} for row in rows]


# compare


def test_a_solver_of_your_own_runs_beside_a_preset():
    comparison = compare(
        {"Mine": Offset(offset=2e-3), "FDNewton": FDNewton(n=8)}, ["T1", T8]
    )
    assert isinstance(comparison, Comparison)
    assert comparison.solvers == ("Mine", "FDNewton")
    assert [p.name for p in comparison.problems] == ["T1", "T8"]
    rows = {(r["problem"], r["solver"]): r for r in comparison.rows}
    assert list(rows) == [
        ("T1", "Mine"),
        ("T1", "FDNewton"),
        ("T8", "Mine"),
        ("T8", "FDNewton"),
    ]
    mine = rows["T1", "Mine"]
    assert set(mine) == set(FIELDS)
    assert (mine["status"], mine["reason"], mine["seed"], mine["n"]) == (
        "ok",
        "",
        None,
        None,
    )
    assert mine["max"] == pytest.approx(2e-3, rel=1e-9)
    assert (mine["iterations"], mine["unknowns"], mine["converged"]) == (1, 1, True)
    assert (mine["stop"], mine["device"]) == ("", "cpu")
    assert mine["max_grid"] is None and mine["nonconvex_fraction"] is None
    assert json.loads(mine["hparams"]) == Offset(offset=2e-3).hparams
    newton = rows["T1", "FDNewton"]
    assert (newton["status"], newton["n"]) == ("ok", 8)
    assert 0 < newton["max"] < 1e-2 and newton["max_grid"] is not None
    assert rows["T8", "Mine"] == {
        **dict.fromkeys(FIELDS),
        **dict.fromkeys(library._TEXT, ""),
        "solver": "Mine",
        "problem": "T8",
        "status": "unsupported",
        "reason": "not on a Disk",
    }


def test_an_unsupported_pair_is_reported_and_not_run():
    calls = []

    @contextmanager
    def record(name, problem, seed):
        calls.append((name, problem.name, seed))
        yield

    comparison = compare(
        {"FDNewton": FDNewton(n=8), "FDMonotone": FDMonotone(n=8)},
        ["T1", "T9", "T12"],
        context=record,
    )
    assert calls == [
        ("FDNewton", "T1", None),
        ("FDMonotone", "T1", None),
        ("FDMonotone", "T9", None),
    ]
    statuses = [
        (r["problem"], r["solver"], r["status"], r["reason"]) for r in comparison.rows
    ]
    assert statuses == [
        ("T1", "FDNewton", "ok", ""),
        ("T1", "FDMonotone", "ok", ""),
        ("T9", "FDNewton", "unsupported", "2D only"),
        ("T9", "FDMonotone", "ok", ""),
        ("T12", "FDNewton", "unsupported", "Dirichlet only"),
        ("T12", "FDMonotone", "unsupported", "Dirichlet only"),
    ]


def test_a_seeded_solver_runs_once_per_seed_and_another_once():
    comparison = compare(
        {"Seeded": Seeded(offset=1e-3), "Offset": Offset}, [T1], seeds=[0, 2, 5]
    )
    rows = [(r["solver"], r["seed"]) for r in comparison.rows]
    assert rows == [("Seeded", 0), ("Seeded", 2), ("Seeded", 5), ("Offset", None)]
    errors = [r["max"] for r in comparison.rows[:3]]
    assert errors == pytest.approx([1e-3, 3e-3, 6e-3], rel=1e-9)
    hparams = [
        json.loads(r["hparams"])["init_args"]["seed"] for r in comparison.rows[:3]
    ]
    assert hparams == [0, 2, 5]
    assert list(SEEDS) == list(range(10))


def test_the_default_seeds_are_those_of_adr_0008():
    comparison = compare({"Seeded": Seeded}, [T1])
    assert [r["seed"] for r in comparison.rows] == list(range(10))


def test_the_default_problems_are_the_shared_test_set():
    comparison = compare({"Mine": Offset()})
    assert [p.name for p in comparison.problems] == list(SHARED_TEST_SET)
    assert [r["problem"] for r in comparison.rows] == list(SHARED_TEST_SET)
    # Offset declares the 2D box with a Dirichlet condition only
    ran = [r["problem"] for r in comparison.rows if r["status"] == "ok"]
    assert ran == ["T1", "T2", "T20"]


@pytest.mark.parametrize(
    ("solver", "reason"),
    [
        (Raises, "RuntimeError: no grid here"),
        (Diverges, "stopped as diverged"),
        (NotFinite, "non-finite"),
    ],
)
def test_a_failed_run_is_a_row(solver, reason):
    (row,) = compare({"Broken": solver()}, [T1]).rows
    assert (row["status"], row["reason"]) == ("failed", reason)
    assert row["solver"] == "Broken" and row["problem"] == "T1"
    assert json.loads(row["hparams"]) == solver().hparams


def test_a_raising_run_keeps_its_names_and_its_hparams_only():
    (row,) = compare({"Broken": Raises()}, [T1]).rows
    kept = {k: v for k, v in row.items() if v not in (None, "")}
    assert set(kept) == {"solver", "problem", "status", "reason", "hparams"}


def test_a_long_message_of_a_failed_run_is_cut_at_200_characters():
    @frozen
    class Long(Offset):
        def setup(self, problem):
            raise ValueError("x" * 500)

    (row,) = compare({"Long": Long()}, [T1]).rows
    assert row["reason"] == ("ValueError: " + "x" * 500)[:200]


def test_failed_seeds_count_as_infinite_errors():
    comparison = compare({"Odd": FailsOnOdd()}, [T1], seeds=[0, 1, 2])
    assert [r["status"] for r in comparison.rows] == ["ok", "failed", "ok"]
    summary = comparison.summary("Odd", "T1")
    assert (summary.seeds, summary.failed) == (3, 1)
    assert summary.median == pytest.approx(3e-3, rel=1e-9)
    assert summary.q95 == math.inf
    assert summary.success_rate == pytest.approx(2 / 3)
    # the first table's cell: the band reaches infinity; 2 of 3 seeds succeed
    cell = comparison.markdown().splitlines()[4]
    assert cell == (
        r"| T1 | $3.00 \times 10^{-3}$ $[1.20 \times 10^{-3}, \infty]$, $2/3$ |"
    )


def test_a_factory_builds_each_pair_on_its_own_grid():
    seen = []

    def recorded(problem, seed):
        seen.append((problem.name, seed))
        return factory(problem, seed)

    comparison = compare({"FDNewton": recorded}, ["T1", "T2", "T9"])
    assert [r["n"] for r in comparison.rows] == [8, 10, None]
    assert [r["status"] for r in comparison.rows] == ["ok", "ok", "unsupported"]
    # once for the support, once for the run, in this process
    assert seen == [
        ("T1", None),
        ("T2", None),
        ("T9", None),
        ("T1", None),
        ("T2", None),
    ]


def test_a_factory_must_give_a_solver_with_the_seed_it_was_given():
    with pytest.raises(TypeError, match="the factory of F gave a str, not a Solver"):
        compare({"F": lambda problem, seed: "FDNewton"}, [T1])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="gave a solver with seed 0 for seed 1"):
        compare({"F": lambda problem, seed: Seeded()}, [T1], seeds=[0, 1])
    with pytest.raises(TypeError, match="F: int is not a Solver class"):
        compare({"F": int}, [T1])  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="F must be a solver"):
        compare({"F": 3}, [T1])  # ty: ignore[invalid-argument-type]


def test_the_presets_compare_by_class():
    presets = {name: SOLVERS[name] for name in ("FDNewton", "PenaltyMLP")}
    comparison = compare(presets, [T9])  # neither runs: no torch needed
    assert [(r["solver"], r["status"], r["reason"]) for r in comparison.rows] == [
        ("FDNewton", "unsupported", "2D only"),
        ("PenaltyMLP", "unsupported", "2D only"),
    ]


def test_callbacks_see_every_run_and_the_context_wraps_each_solve():
    events = []

    class Record(Callback):
        def on_solve_start(self, solver, problem):
            events.append(("start", type(solver).__name__, problem.name))

        def on_step_end(self, solver, step, metrics):
            events.append(("step", step))

    @contextmanager
    def around(name, problem, seed):
        events.append(("enter", name, problem.name, seed))
        yield
        events.append(("exit", name))

    compare(
        {"Seeded": Seeded()},
        [T1],
        seeds=[3],
        callbacks=[Record()],
        context=around,
    )
    assert events == [
        ("enter", "Seeded", "T1", 3),
        ("start", "Seeded", "T1"),
        ("step", 1),
        ("exit", "Seeded"),
    ]


def test_a_context_that_raises_fails_the_run():
    @contextmanager
    def broken(name, problem, seed):
        raise OSError("no server")
        yield

    (row,) = compare({"Mine": Offset()}, [T1], context=broken).rows
    assert (row["status"], row["reason"]) == ("failed", "OSError: no server")


def test_a_factory_that_raises_in_a_run_fails_that_run_only():
    def flaky(problem, seed):
        if seed == 1:  # in the run of seed 1, not at the check of support
            raise MemoryError("no  room")
        return Seeded() if seed is None else Seeded(seed=seed)

    comparison = compare({"Flaky": flaky}, [T1], seeds=[0, 1, 2], verbose=True)
    assert [(r["seed"], r["status"]) for r in comparison.rows] == [
        (0, "ok"),
        (1, "failed"),
        (2, "ok"),
    ]
    failed = comparison.rows[1]
    assert failed["reason"] == "MemoryError: no room"
    kept = {k: v for k, v in failed.items() if v not in (None, "")}
    assert set(kept) == {"solver", "problem", "seed", "status", "reason"}


def test_a_factory_that_raises_at_the_check_of_support_raises():
    def broken(problem, seed):
        raise MemoryError("no room")

    with pytest.raises(MemoryError, match="no room"):
        compare({"Broken": broken}, [T1])


def test_a_context_whose_call_raises_fails_the_run():
    def broken(name, problem, seed):  # raises when called, not when entered
        raise OSError("no server")

    rows = compare({"Mine": Offset(), "Seeded": Seeded()}, [T1], [0], context=broken)
    assert [(r["status"], r["reason"]) for r in rows.rows] == [
        ("failed", "OSError: no server"),
        ("failed", "OSError: no server"),
    ]
    assert json.loads(rows.rows[0]["hparams"]) == Offset().hparams


def test_a_context_that_gives_a_mapping_adds_its_columns_to_the_row():
    comparison = compare(
        {"Seeded": Seeded(), "Broken": Raises(), "Other": Offset()},
        [T1, T9],
        seeds=[0, 1],
        context=stamp,
    )
    columns = [
        (r["solver"], r["status"], r.get("started"), r.get("ended"))
        for r in comparison.rows
    ]
    assert columns == [
        ("Seeded", "ok", "Seeded T1 0", "yes"),
        ("Seeded", "ok", "Seeded T1 1", "yes"),
        # the solve raised inside the context: its start is kept, no end
        ("Broken", "failed", "Broken T1 None", None),
        ("Other", "ok", "Other T1 None", "yes"),
        ("Seeded", "unsupported", None, None),
        ("Broken", "unsupported", None, None),
        ("Other", "unsupported", None, None),
    ]
    assert "started" in comparison.columns() and "ended" in comparison.columns()


@pytest.mark.parametrize("column", ["max", "status", "u_origin"])
@pytest.mark.parametrize("solver", [Offset(), Raises()], ids=["ok", "failed"])
def test_a_context_may_not_give_a_column_of_the_row(column, solver):
    # A failed run is checked too: else a context's status or reason would
    # overwrite the failed row's own.
    @contextmanager
    def clash(name, problem, seed):
        yield {column: 1.0}

    observed = Problem(
        "OBSERVED",
        T1.domain,
        T1.f,
        T1.boundary,
        exact=T1.exact,
        observables={"u_origin": lambda u: float(u(np.zeros(2)))},
    )
    with pytest.raises(ValueError, match=rf"named like the row's own: \['{column}'\]"):
        compare({"Mine": solver}, [observed], context=clash)


def test_workers_give_the_rows_of_a_run_in_this_process():
    solvers = {"Seeded": Seeded(), "FDNewton": factory}
    problems = ["T1", "T8", "T9"]
    here = compare(solvers, problems, seeds=[0, 1], context=stamp)
    there = compare(solvers, problems, seeds=[0, 1], workers=2, context=stamp)
    assert _strip(there.rows) == _strip(here.rows)
    assert [r.get("ended") for r in there.rows] == [
        None if r["status"] == "unsupported" else "yes" for r in here.rows
    ]
    assert [r["time"] is None for r in there.rows] == [
        r["status"] == "unsupported" for r in here.rows
    ]


def test_workers_take_the_seeded_runs_first_then_the_higher_dimensions(monkeypatch):
    """#179: the workers get the seeded runs (neural, minutes each) first and, among
    runs alike in that, those of higher dimension first, whatever the order of the
    solvers and the problems; the rows come back in the order given."""
    order = []

    class InOrder:
        """A ProcessPoolExecutor that runs the tasks here and records their order."""

        def __init__(self, workers, mp_context=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def map(self, function, tasks):
            tasks = list(tasks)
            order.extend((task.name, task.problem, task.seed) for task in tasks)
            return [function(task) for task in tasks]

    monkeypatch.setattr(library, "ProcessPoolExecutor", InOrder)
    solvers = {"Once": AnyDim(), "Seeded": SeededAnyDim()}
    comparison = compare(solvers, ["T1", "T9"], seeds=[0, 1], workers=2)
    assert order == [
        ("Seeded", "T9", 0),
        ("Seeded", "T9", 1),
        ("Seeded", "T1", 0),
        ("Seeded", "T1", 1),
        ("Once", "T9", None),
        ("Once", "T1", None),
    ]
    assert [(r["problem"], r["solver"], r["seed"]) for r in comparison.rows] == [
        ("T1", "Once", None),
        ("T1", "Seeded", 0),
        ("T1", "Seeded", 1),
        ("T9", "Once", None),
        ("T9", "Seeded", 0),
        ("T9", "Seeded", 1),
    ]
    assert all(r["status"] == "ok" for r in comparison.rows)


def test_workers_need_tasks_that_pickle():
    with pytest.raises(TypeError, match="must pickle"):
        compare({"F": lambda problem, seed: FDNewton(n=8)}, [T1], workers=1)
    local = Problem("LOCAL", T1.domain, lambda x: x[..., 0], T1.boundary)
    with pytest.raises(TypeError, match="must pickle"):
        compare({"FDNewton": FDNewton(n=8)}, [local], workers=1)


def test_a_problem_outside_the_catalogue_runs_in_this_process():
    shifted = Problem("SHIFTED", T1.domain, T1.f, T1.boundary, exact=T1.exact)
    comparison = compare({"Mine": Offset()}, [shifted, "T1"])
    assert [r["problem"] for r in comparison.rows] == ["SHIFTED", "T1"]
    assert comparison.problems[0] is shifted
    assert comparison.rows[0]["max"] == pytest.approx(comparison.rows[1]["max"])


def test_verbose_prints_a_line_per_run(capsys):
    compare({"Mine": Offset(), "Broken": Raises()}, [T1, T9], verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("Mine on T1: ok, max 0.00")
    assert lines[1] == "Broken on T1: failed, RuntimeError: no grid here"


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"solvers": {}}, ValueError, "at least one solver"),
        ({"problems": []}, ValueError, "at least one solver, problem and seed"),
        ({"seeds": []}, ValueError, "at least one solver, problem and seed"),
        ({"seeds": [0, 0]}, ValueError, "the seeds repeat"),
        ({"seeds": [-1]}, ValueError, "seed must be at least 0"),
        ({"problems": ["T1", T1]}, ValueError, "problems' names repeat"),
        ({"problems": ["T999"]}, ValueError, "no problem 'T999'"),
        ({"problems": [3]}, TypeError, "a T id or a Problem"),
        ({"workers": 0}, ValueError, "workers must be at least 1"),
        (
            {"relative_threshold": 0.0},
            ValueError,
            "relative_threshold must be positive",
        ),
    ],
)
def test_compare_checks_its_arguments(kwargs, error, message):
    arguments = {"solvers": {"Mine": Offset()}, "problems": [T1], **kwargs}
    with pytest.raises(error, match=message):
        compare(**arguments)  # ty: ignore[invalid-argument-type]


def test_one_problem_may_be_given_alone():
    assert [r["problem"] for r in compare({"Mine": Offset()}, "T2").rows] == ["T2"]


def test_an_observable_may_not_be_named_like_a_column():
    named = Problem(
        "NAMED", T1.domain, T1.f, T1.boundary, observables={"status": lambda u: 0.0}
    )
    with pytest.raises(ValueError, match=r"NAMED has observables named like columns"):
        compare({"Mine": Offset()}, [named])


# unsupported_reason and threshold


RECTANGLE = Problem("RECT", Box((0.0, 0.0), (1.0, 2.0)), T1.f, T1.boundary)
"""A 2D Dirichlet problem on a box with unequal sides."""

CURVATURE = Problem(
    "CURVATURE",
    T1.domain,
    RHS(lambda x, u, p: (1.0 + np.sum(p**2, axis=-1)) ** 2, depends={"gradient"}),
    T1.boundary,
)
"""T1's box and data with Gaussian curvature 1, the equation form rhs_gradient."""


@pytest.mark.parametrize(
    ("solver", "problem", "reason"),
    [
        ("FDNewton", T12, "Dirichlet only"),
        ("FDMonotone", T12, "Dirichlet only"),
        ("DirichletICNN", T12, "Dirichlet only"),
        ("FDNewton", T9, "2D only"),
        ("PenaltyMLP", T9, "2D only"),
        ("FDMonotone", T10, "2D/3D only"),
        ("FDMonotone", T8, "not on a Disk"),
        ("FDMonotone", RECTANGLE, "unsupported"),
        ("FDTransport", T8, "Transport only"),
        ("FDNewton", T60, "not on a HalfDisk"),  # FDNewton declares rhs_gradient
        ("FDPoisson", CURVATURE, "does not declare rhs_gradient"),
    ],
)
def test_unsupported_reason_says_why(solver, problem, reason):
    instance = SOLVERS[solver]()
    assert not instance.supports(problem)
    assert unsupported_reason(instance, problem) == reason


def test_unsupported_reason_names_the_stencil_of_the_dimension():
    solver = FDMonotone(stencil=17)
    assert not solver.supports(T9)
    assert unsupported_reason(solver, T9) == "3D: stencil=19"
    assert FDMonotone().supports(T9)


def test_unsupported_reason_reads_the_scheme_of_a_composed_solver():
    solver = Newton(scheme=Standard9(n=8))
    assert not hasattr(solver, "boundaries")
    assert unsupported_reason(solver, T9) == "2D only"
    assert unsupported_reason(solver, T12) == "Dirichlet only"


def test_threshold_is_a_share_of_the_exact_oscillation():
    # exp(|x|^2 / 2) on the unit square runs from 1 at 0 to e at (1, 1)
    assert RELATIVE_THRESHOLD == 1e-2
    assert threshold(T1) == pytest.approx(1e-2 * (math.e - 1))
    assert threshold(T1, 0.5) == pytest.approx(0.5 * (math.e - 1))
    # ((|x - x0| - 0.2)^+)^2 / 2 is 0 on the disk, largest at the corners
    assert threshold(T20) == pytest.approx(1e-2 * (0.5**0.5 - 0.2) ** 2 / 2)


def test_threshold_ignores_a_constant_added_to_the_solution():
    exact = T1.exact
    assert exact is not None
    shifted = Problem(
        "T1+1", T1.domain, T1.f, T1.boundary, exact=lambda x: exact(x) + 1
    )
    assert threshold(shifted) == pytest.approx(threshold(T1))
    no_exact = Problem("NONE", T1.domain, T1.f, T1.boundary)
    with pytest.raises(ValueError, match="NONE has no exact solution"):
        threshold(no_exact)


# The CSV


def test_the_csv_round_trips(tmp_path):
    comparison = compare(
        {"Odd": FailsOnOdd(), "FDNewton": factory}, ["T1", "T9"], seeds=[0, 1]
    )
    path = tmp_path / "out" / "comparison.csv"
    comparison.to_csv(path)
    with path.open(newline="") as file:
        header = next(csv.reader(file))
    assert header == list(FIELDS)
    back = Comparison.read_csv(path)
    seven = {
        key: float(f"{value:.6e}") if isinstance(value, float) else value
        for key, value in comparison.rows[0].items()
    }
    assert back.rows[0] == seven
    assert [r["seed"] for r in back.rows] == [0, 1, None, None, None]
    assert back.rows[1]["converged"] is True and back.rows[1]["status"] == "failed"
    assert back.rows[2]["n"] == 8 and back.rows[2]["iterations"] > 0
    assert back.solvers == ("Odd", "FDNewton")
    assert [p.name for p in back.problems] == ["T1", "T9"]
    again = tmp_path / "again.csv"
    back.to_csv(again)
    assert again.read_text() == path.read_text()
    assert back.markdown() == Comparison.read_csv(again).markdown()


def test_the_csv_keeps_observables_and_columns_of_your_own(tmp_path):
    observed = Problem(
        "OBSERVED",
        T1.domain,
        T1.f,
        T1.boundary,
        exact=T1.exact,
        observables={"u_center": lambda u: float(u(np.array([0.5, 0.5])))},
    )
    comparison = compare({"Mine": Offset()}, [observed])
    (row,) = comparison.rows
    assert row["u_center"] == pytest.approx(float(np.exp(0.25)) + 1e-3)
    rows = [{**row, "note": "mine"}]
    path = tmp_path / "observed.csv"
    Comparison(rows, [observed]).to_csv(path)
    assert path.read_text().splitlines()[0].endswith(",hparams,u_center,note")
    (back,) = Comparison.read_csv(path, problems=[observed]).rows
    assert back["u_center"] == pytest.approx(row["u_center"], rel=1e-6)
    assert back["note"] == "mine"
    with pytest.raises(ValueError, match="dict contains fields not in fieldnames"):
        Comparison(rows, [observed]).to_csv(path, columns=FIELDS)


def test_a_row_given_as_text_is_read_in_its_types():
    (row,) = Comparison(
        [
            {
                "solver": "S",
                "problem": "T1",
                "seed": "3",
                "max": "1e-3",
                "converged": "False",
            }
        ]
    ).rows
    assert (row["seed"], row["max"], row["converged"]) == (3, 1e-3, False)
    assert (row["n"], row["reason"]) == (None, "")
    with pytest.raises(ValueError, match="converged must be True or False"):
        Comparison([{"solver": "S", "problem": "T1", "converged": "yes"}])


# The Markdown tables


def _rows(*rows):
    """Rows in their types, each a pair of S on T1 unless it says otherwise."""
    return Comparison([{"solver": "S", "problem": "T1", **row} for row in rows]).rows


def test_numbers_print_with_three_significant_digits():
    assert library._scientific(7.0612e-3) == r"7.06 \times 10^{-3}"
    assert library._scientific(12.5) == r"1.25 \times 10^{1}"
    assert library._scientific(0.0) == "0"
    assert library._scientific(math.inf) == r"\infty"
    assert library._percent(0.0) == "0"
    assert library._percent(0.06693) == r"6.69\%"
    assert library._math_span(library._percent(0.06693)) == "$6.69$%"
    assert library._math_span(r"7.06 \times 10^{-3}") == r"$7.06 \times 10^{-3}$"
    assert library._seconds(911.02) == "911"
    assert library._seconds(0.05124) == "0.0512"


def _classical(**fields):
    defaults = {
        "n": 361,
        "status": "ok",
        "max": 5.276e-7,
        "nonconvex_fraction": 0.0,
        "time": 12.3,
        "converged": True,
    }
    return _rows({**defaults, **fields})[0]


def test_classical_cell_gives_the_error_and_its_grid():
    row = _classical()
    assert library._classical_cell(row, "max") == r"$5.28 \times 10^{-7}$ ($361$)"
    assert library._classical_cell(row, "nonconvex_fraction") == "$0$"
    assert library._classical_cell(row, "time") == "$12.3$"
    assert library._classical_cell(_classical(n=None), "max") == (
        r"$5.28 \times 10^{-7}$"
    )


def test_classical_cell_marks_an_unconverged_run():
    row = _classical(converged=False)
    assert library._classical_cell(row, "max") == "$5.28 \\times 10^{-7}$ ($361$) \\*"
    assert library._classical_cell(row, "time") == "$12.3$ \\*"


def test_classical_cell_of_a_failed_run():
    row = _classical(status="failed", max=None, reason="LinAlgError: singular")
    assert library._classical_cell(row, "max") == "failed ($361$)"
    assert library._classical_cell(row, "time") == "failed"


def test_classical_cell_without_a_value():
    assert (
        library._classical_cell(
            _classical(nonconvex_fraction=math.nan), "nonconvex_fraction"
        )
        == "n/a"
    )
    assert (
        library._classical_cell(
            _classical(nonconvex_fraction=None), "nonconvex_fraction"
        )
        == "n/a"
    )


def _seeds(errors):
    """Seeded rows, one per seed; None for a failed seed."""
    return _rows(
        *(
            {
                "seed": seed,
                "status": "failed" if error is None else "ok",
                "max": error,
                "nonconvex_fraction": 0.01 * seed,
                "time": 400.0 + seed,
            }
            for seed, error in enumerate(errors)
        )
    )


def test_neural_cell_gives_the_band_and_the_successes():
    # threshold on T1: 1e-2 (e - 1) = 1.72e-2, so seeds 0 to 3 (up to 1.6e-2) succeed
    errors = [1e-3 * (1 + seed) ** 2 for seed in range(10)]
    rows = _seeds(errors)
    expected = np.quantile(errors, [0.5, 0.05, 0.95])
    median, q05, q95 = (library._scientific(x) for x in expected)
    success = threshold(T1)
    assert library._neural_cell(rows, "max", success) == (
        f"${median}$ $[{q05}, {q95}]$, $4/10$"
    )
    assert library._neural_cell(rows, "nonconvex_fraction", success) == "$4.5$%"
    assert library._neural_cell(rows, "time", success) == "$404$"


def test_neural_cell_counts_a_failed_seed_as_infinite():
    rows = _seeds([1e-3] * 9 + [None])
    assert library._neural_cell(rows, "max", threshold(T1)) == (
        r"$1.00 \times 10^{-3}$ $[1.00 \times 10^{-3}, \infty]$, $9/10$"
    )
    # the medians of the other metrics leave the failed seed out
    assert library._neural_cell(rows, "time", threshold(T1)) == "$404$"


def test_neural_cell_fails_when_half_the_seeds_fail():
    rows = _seeds([1e-3] * 5 + [None] * 5)
    for key in ("max", "nonconvex_fraction", "time"):
        assert library._neural_cell(rows, key, threshold(T1)) == "failed ($5/10$)"


def test_neural_cell_without_an_exact_solution_gives_no_error():
    rows = _seeds([1e-3, 2e-3])
    assert library._neural_cell(rows, "max", None) == "n/a"
    assert library._neural_cell(rows, "time", None) == "$400$"


def test_unsupported_cell_gives_the_reason_with_its_math_and_code():
    assert library._reason_text("f(x0) <= 0 here") == "$f(x_0) \\le 0$ here"
    assert library._reason_text("3D: stencil=19") == "3D: `stencil=19`"
    assert library._quoted("Dirichlet only") == "`Dirichlet only`"
    assert library._quoted("3D: stencil=19") == "3D: `stencil=19`"


def test_markdown_writes_three_tables_and_their_notes():
    comparison = compare(
        {"Mine": Offset(), "Seeded": Seeded(), "FDNewton": factory},
        ["T1", "T8"],
        seeds=[0, 1],
    )
    text = comparison.markdown(extra=["A note of my own."], grids="as I chose them")
    lines = text.splitlines()
    assert lines[:3] == [
        "**Max error at the primary points**",
        "",
        "| Problem | `Mine` | `Seeded` | `FDNewton` |",
    ]
    assert lines[3] == "|---|---|---|---|"
    assert lines[4].startswith(r"| T1 | $1.00 \times 10^{-3}$ | $1.50 \times 10^{-3}$ ")
    assert lines[4].endswith(" ($8$) |")
    assert lines[5].startswith("| T8 | not on a Disk | not on a Disk | ")
    assert lines[7] == "**Non-convex fraction**"
    assert lines[13:17] == ["", "**Time in seconds**", "", lines[2]]
    notes = lines[21:]
    assert notes[0] == (
        "A classical cell is one run on the grid $n$ in parentheses, as I chose "
        "them, with $h = 1/n$ on T1, $h = 2/n$ on T8 (ADR 0001), and its error at "
        "its own nodes; `\\*` marks a run whose iteration stopped before its "
        "tolerance."
    )
    assert notes[1].startswith("A neural cell is over seeds $0$ to $1$: the median")
    assert "is below $1$% of the exact solution's oscillation" in notes[1]
    assert notes[2].startswith("The non-convex fraction and the time")
    assert notes[3] == "A note of my own."
    assert notes[4] == (
        "A cell with a reason marks a solver that does not support the problem: "
        "`not on a Disk` on T8."
    )
    assert len(notes) == 5


def test_notes_leave_out_what_the_rows_lack():
    comparison = compare({"Mine": Offset()}, [T1])
    (note,) = comparison.notes()
    assert note.startswith(
        "A classical cell is one run on the grid $n$ in parentheses, with "
    )
    seeded = compare({"Seeded": Seeded()}, [T2], seeds=[4], relative_threshold=0.05)
    assert [note[:40] for note in seeded.notes()] == [
        "A neural cell is over seeds $4$ to $4$: ",
        "The non-convex fraction and the time of ",
    ]
    assert "below $5$% of" in seeded.notes()[0]
    assert seeded.summary("Seeded", "T2").success_rate == 1.0


def test_markdown_needs_every_pair():
    with pytest.raises(ValueError, match="the comparison lacks S on T2"):
        Comparison(_rows({"status": "ok", "max": 1e-3}), ["T1", "T2"]).markdown()


def test_a_comparison_counts_successes_below_one_percent_by_default(tmp_path):
    # threshold on T1: 1e-2 (e - 1) = 1.72e-2, so seeds 0 to 3 (up to 1.6e-2)
    # succeed; at 5%, 8.59e-2, seeds 0 to 8 (up to 8.1e-2) would
    rows = [
        {
            "solver": "S",
            "problem": "T1",
            "seed": seed,
            "status": "ok",
            "max": 1e-3 * (1 + seed) ** 2,
        }
        for seed in range(10)
    ]
    comparison = Comparison(rows)
    assert comparison.relative_threshold == RELATIVE_THRESHOLD
    assert comparison.summary("S", "T1").success_rate == pytest.approx(0.4)
    path = tmp_path / "rows.csv"
    comparison.to_csv(path)
    back = Comparison.read_csv(path)
    assert back.relative_threshold == RELATIVE_THRESHOLD
    assert back.summary("S", "T1").success_rate == pytest.approx(0.4)
    at_five = Comparison(rows, relative_threshold=0.05)
    assert at_five.summary("S", "T1").success_rate == pytest.approx(0.9)


def test_summary_aggregates_the_max_error_by_default():
    comparison = compare({"FDNewton": FDNewton(n=8)}, [T1])
    (row,) = comparison.rows
    assert row["max"] != row["rms"]
    assert comparison.summary("FDNewton", "T1").median == row["max"]
    assert comparison.summary("FDNewton", "T1", key="rms").median == row["rms"]


def test_summary_needs_a_supported_pair():
    comparison = compare({"Mine": Offset()}, [T1, T9])
    with pytest.raises(ValueError, match="Mine does not support T9: 2D only"):
        comparison.summary("Mine", "T9")
    with pytest.raises(KeyError, match="no rows of Other on T1"):
        comparison.summary("Other", "T1")


def test_the_catalogue_problems_are_looked_up_by_name():
    comparison = Comparison(_rows({"status": "ok"}))
    assert comparison.problems == (CATALOGUE["T1"],)
    assert "1 rows; problems T1; solvers S" in repr(comparison)
    with pytest.raises(ValueError, match="no problem 'T999'"):
        Comparison([{"solver": "S", "problem": "T999"}])


# A neural preset, once per seed


@pytest.mark.neural
def test_a_neural_preset_trains_once_per_seed():
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    from maesolvers import PenaltyMLP

    comparison = compare(
        {"PenaltyMLP": PenaltyMLP(max_steps=2)}, [T1, T9], seeds=[0, 1]
    )
    rows = [(r["problem"], r["seed"], r["status"]) for r in comparison.rows]
    assert rows == [("T1", 0, "ok"), ("T1", 1, "ok"), ("T9", None, "unsupported")]
    seeds = [json.loads(r["hparams"])["init_args"]["seed"] for r in comparison.rows[:2]]
    assert seeds == [0, 1]
    assert comparison.rows[0]["max"] != comparison.rows[1]["max"]
    assert comparison.rows[0]["stop"] == "max_steps"
