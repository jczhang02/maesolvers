"""The comparison receipt: benchmarks/comparison.py and run_comparison.py.

The library's part, :func:`maesolvers.compare` and its tables, is tested in
tests/test_compare.py; these test what the receipt adds, and the receipt.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

from maesolvers import (
    CATALOGUE,
    SOLVERS,
    T1,
    T9,
    Comparison,
    FDMonotone,
    FDNewton,
    NeuralSolver,
    PenaltyMLP,
    compare,
)
from maesolvers import comparison as library
from maesolvers.catalogue import SHARED_TEST_SET
from maesolvers.neural import BFGS

ROOT = Path(__file__).parent.parent


def _load(name: str):
    """benchmarks/<name>.py as a module, its ``import comparison`` bound to ours.

    Both scripts import numpy and maesolvers only at module level; the runner
    imports torch inside a neural seed's run and mlflow only to log one. The
    module is in ``sys.modules`` while it runs, where its dataclasses look.
    """
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmarks" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    ours = {"comparison": globals().get("comparison"), name: module}
    with mock.patch.dict(sys.modules, ours):
        spec.loader.exec_module(module)
    return module


comparison = _load("comparison")
run_comparison = _load("run_comparison")


def _row(**fields: object) -> dict[str, str]:
    """A CSV row as the file holds it: every field a string."""
    row = dict.fromkeys(comparison.FIELDS, "")
    row.update({key: str(value) for key, value in fields.items()})
    return row


def _classical(**fields: object) -> dict[str, str]:
    defaults = {
        "solver": "FDNewton",
        "problem": "T1",
        "n": 361,
        "status": "ok",
        "max": 5.276e-7,
        "nonconvex_fraction": 0.0,
        "time": 12.3,
        "converged": True,
    }
    return _row(**{**defaults, **fields})


def _seeds(errors: Sequence[float | None], problem: str = "T1") -> list[dict[str, str]]:
    """Neural rows, one per seed; None for a failed seed."""
    return [
        _row(
            solver="PenaltyMLP",
            problem=problem,
            seed=seed,
            status="failed" if error is None else "ok",
            max="" if error is None else error,
            nonconvex_fraction=0.01 * seed,
            time=400.0 + seed,
        )
        for seed, error in enumerate(errors)
    ]


# What the receipt takes from the library


def test_the_receipt_holds_the_librarys_columns_and_its_own():
    assert comparison.FIELDS[: len(library.FIELDS) - 1] == library.FIELDS[:-1]
    assert comparison.FIELDS[-1] == "hparams"
    assert set(comparison.FIELDS) - set(library.FIELDS) == {
        "gpu",
        "shared",
        "threads",
        "cpu",
        "commit",
    }
    for name in ("SEEDS", "STATUSES", "RELATIVE_THRESHOLD"):
        assert getattr(comparison, name) is getattr(library, name)
    assert comparison.threshold is library.threshold
    assert comparison.unsupported_reason is library.unsupported_reason


# The presets' options


def test_preset_options_go_to_the_presets_that_take_them():
    options = {"n": 361, "max_steps": 10, "seed": 3, "accelerator": None}
    assert comparison.preset_options("FDNewton", options) == {"n": 361}
    assert comparison.preset_options("PenaltyMLP", options) == {
        "max_steps": 10,
        "seed": 3,
    }


def test_a_preset_of_the_accelerator_table_trains_there_unless_told_otherwise():
    assert comparison.ACCELERATORS == {"CPINN": "gpu"}
    options = {"n": 361, "max_steps": 10, "seed": 3, "accelerator": None}
    assert comparison.preset_options("CPINN", options, "T1") == {
        "max_steps": 10,
        "seed": 3,
        "accelerator": "gpu",
    }
    assert comparison.preset_options("CPINN", {"n": 361}) == {"accelerator": "gpu"}
    cpu = {"accelerator": "cpu"}
    assert comparison.preset_options("CPINN", cpu) == cpu
    assert comparison.preset_options("PenaltyMLP", {"seed": 3}, "T1") == {"seed": 3}
    assert comparison.preset_options("FDNewton", cpu, "T1") == {}


def test_a_pair_of_grids_takes_its_own_n_only_at_the_tables_grid():
    options = {"n": comparison.N}
    assert comparison.preset_options("FDMonotone", options, "T9") == {"n": 31}
    assert comparison.preset_options("FDMonotone", options, "T1") == {"n": 361}
    assert comparison.preset_options("FDMonotone", options) == {"n": 361}
    assert comparison.preset_options("FDMonotone", {"n": 8}, "T9") == {"n": 8}
    for problem in (None, "T1", "T9"):  # an even n for every problem
        assert comparison.preset_options("FETwoScaleFiltered", options, problem) == {
            "n": 360
        }
    assert comparison.preset_options("FETwoScaleFiltered", {"n": 64}) == {"n": 64}


def test_the_preset_factory_builds_each_pair_on_its_grid_with_its_seed():
    table = comparison.Preset("FDMonotone", {"n": comparison.N, "max_steps": None})
    assert table(T9, None) == FDMonotone(n=31)
    assert table(T1, None) == FDMonotone(n=361)
    neural = comparison.Preset("PenaltyMLP", {"n": comparison.N, "max_steps": 7})
    assert neural(T1, 3) == PenaltyMLP(seed=3, max_steps=7)
    assert neural(T1, None) == PenaltyMLP(max_steps=7)
    # FETwoScaleFiltered refuses the table's odd n = 361; its pairs take 360,
    # so compare can check its support (and reports T9 without running it).
    filtered = comparison.Preset("FETwoScaleFiltered", {"n": comparison.N})
    assert filtered(T1, None).n == 360
    (row,) = compare({"FETwoScaleFiltered": filtered}, ["T9"]).rows
    assert (row["status"], row["reason"]) == ("unsupported", "2D only")


def test_with_parts_swaps_the_named_part_and_keeps_every_other_field():
    preset = PenaltyMLP(seed=3, max_steps=7, tol=1e-6)
    solver = comparison.with_parts(preset, optimizer=BFGS())
    assert type(solver) is NeuralSolver
    assert solver.optimizer == BFGS()
    for field in dataclasses.fields(NeuralSolver):
        if field.name != "optimizer":
            assert getattr(solver, field.name) is getattr(preset, field.name)


def test_with_parts_refuses_a_name_that_is_not_a_field():
    with pytest.raises(TypeError, match="not fields of NeuralSolver: optimiser"):
        comparison.with_parts(PenaltyMLP(), optimiser=BFGS())


# The notes on the machine


def _machine(row: dict[str, str]) -> dict[str, str]:
    return {**row, "threads": "1", "cpu": "Some CPU", "device": "cpu"}


def test_notes_derive_from_the_rows():
    rows = [
        _classical(),
        _classical(problem="T8"),
        *_seeds([1e-3, 2e-3]),
        _row(solver="FDNewton", problem="T9", status="unsupported", reason="2D only"),
        _row(solver="FDNewton", problem="T10", status="unsupported", reason="2D only"),
        _row(solver="FDMonotone", problem="T8", status="unsupported", reason="r"),
        _row(
            solver="FDNewton",
            problem="T12",
            status="unsupported",
            reason="Dirichlet only",
        ),
    ]
    notes = comparison.notes(map(_machine, rows))
    assert notes[0].startswith(
        "A classical cell is one run on the grid $n$ in parentheses, the largest "
        "$N$ of the papers, with "
    )
    assert "$h = 1/n$ on T1, $h = 2/n$ on T8 (ADR 0001)" in notes[0]
    assert "over seeds $0$ to $1$:" in notes[1]
    assert notes[3] == (
        "Every run took $1$ CPU thread and ran on the device `cpu`; CPU: Some CPU."
    )
    assert notes[4].endswith(
        ": `r` on T8; `Dirichlet only` on T12; `2D only` on T9 and T10."
    )
    assert len(notes) == 5


def test_notes_say_where_the_times_come_from_when_the_rows_span_commits():
    rows = [
        _classical(commit="aaa"),
        *({**row, "commit": "aaa"} for row in _seeds([1e-3, 2e-3])),
        _classical(problem="T2", commit="bbb"),
    ]
    notes = comparison.notes(map(_machine, rows))
    assert notes[4] == (
        "The runs come from $2$ commits: a time is that of the row's own run, at the "
        "commit `comparison.csv` records for it, so times compare only roughly "
        "across presets."
    )
    assert len(notes) == 5  # no unsupported pair, so no note on reasons


def test_notes_need_one_machine():
    rows = [_machine(_classical()), {**_machine(_classical(problem="T2")), "cpu": "B"}]
    with pytest.raises(ValueError, match="mixes cpu"):
        comparison.notes(rows)


A100 = {"device": "cuda", "gpu": "NVIDIA A100-SXM4-40GB", "shared": "10"}
"""Where a GPU run trains in the table: ten runs at a time on one A100."""


def _mixed(**gpu: str) -> list[dict[str, str]]:
    """FDNewton on the CPU, PenaltyMLP's two seeds on ``A100`` updated by ``gpu``."""
    rows = [_classical(), *(_seeds([1e-3, 2e-3]))]
    return [
        _machine(row) if row["solver"] == "FDNewton" else {**_machine(row), **A100}
        for row in rows
    ] + [{**_machine(rows[-1]), **A100, "seed": "2", **gpu}]


def test_notes_name_the_presets_that_ran_on_a_gpu_and_how():
    notes = comparison.notes(_mixed())
    assert notes[3] == (
        "Every run took $1$ CPU thread and ran on the device `cpu`, except those of "
        "`PenaltyMLP`, which ran on the device `cuda` (NVIDIA A100-SXM4-40GB), "
        "$10$ runs at a time on one GPU; CPU: Some CPU."
    )
    assert notes[4] == (
        "The times of `PenaltyMLP` are times on a GPU, not comparable with those of "
        "the presets on the CPU."
    )
    assert len(notes) == 5


def test_notes_list_every_device_beside_the_cpu():
    rows = [
        *_mixed(),
        {**_machine(_classical(solver="FDPoisson")), **A100, "shared": "1"},
        {**_machine(_classical(solver="FDMonotone")), "device": "mps"},
    ]
    notes = comparison.notes(rows)
    assert notes[3] == (
        "Every run took $1$ CPU thread and ran on the device `cpu`, except those of "
        "`FDPoisson`, which ran on the device `cuda` (NVIDIA A100-SXM4-40GB), "
        "$1$ run at a time on one GPU, those of `FDMonotone`, which ran on the device "
        "`mps` and those of `PenaltyMLP`, which ran on the device `cuda` (NVIDIA "
        "A100-SXM4-40GB), $10$ runs at a time on one GPU; CPU: Some CPU."
    )
    assert notes[4] == (
        "The times of `FDPoisson` and `PenaltyMLP` are times on a GPU, not comparable "
        "with those of the presets on the CPU."
    )


def test_notes_of_runs_on_one_gpu_name_it_once():
    rows = [{**row, **A100} for row in _mixed()]
    notes = comparison.notes(rows)
    assert notes[3] == (
        "Every run took $1$ CPU thread and ran on the device `cuda`; CPU: Some CPU."
    )
    assert len(notes) == 4


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"device": "cpu", "gpu": "", "shared": ""}, "device"),
        ({"gpu": "NVIDIA H100"}, "gpu"),
        ({"shared": "9"}, "shared"),
    ],
)
def test_notes_need_one_device_per_preset(change, key):
    with pytest.raises(ValueError, match=f"mixes {key} of PenaltyMLP"):
        comparison.notes(_mixed(**change))


# Merging and rendering


def test_merge_replaces_the_rerun_pairs_only():
    old = [
        _classical(problem="T2", max=1.0),
        *_seeds([1e-3, 2e-3, 3e-3]),
        _classical(problem="T1", max=2.0),
    ]
    new = _seeds([4e-3, 5e-3])  # a rerun of PenaltyMLP on T1 with two seeds
    merged = comparison.merge(old, new)
    assert [(r["problem"], r["solver"], r["seed"]) for r in merged] == [
        ("T1", "FDNewton", ""),
        ("T1", "PenaltyMLP", "0"),
        ("T1", "PenaltyMLP", "1"),
        ("T2", "FDNewton", ""),
    ]
    assert [r["max"] for r in merged] == ["2.0", "0.004", "0.005", "1.0"]
    assert all(set(r) == set(comparison.FIELDS) for r in merged)


def test_render_needs_every_pair():
    with pytest.raises(ValueError, match="lacks FDNewton on T1"):
        comparison.render([])


def test_replace_block_keeps_the_text_around_the_markers():
    text = f"intro\n{comparison.START}\nold\n{comparison.END}\nrest\n"
    new = comparison.replace_block(text, "new")
    assert new == f"intro\n{comparison.START}\nnew\n{comparison.END}\nrest\n"
    with pytest.raises(ValueError, match="markers"):
        comparison.replace_block("no markers", "new")


# The receipt


def test_readme_table_is_current():
    """README's block is what comparison.py writes from comparison.csv."""
    readme = comparison.README.read_text()
    block = comparison.render(comparison.read())
    assert comparison.replace_block(readme, block) == readme, (
        "README.md is not current: run `just comparison-table`"
    )


def test_the_receipt_reads_and_writes_back_to_the_byte(tmp_path):
    """The library's CSV format is the receipt's: every field comes back as written."""
    path = tmp_path / "comparison.csv"
    comparison.write(path, comparison.read())
    assert path.read_text() == comparison.CSV.read_text()


def test_csv_covers_every_preset_on_the_shared_test_set():
    """A new preset, a change of support, or of a preset's defaults, needs a rerun."""
    rows = comparison.read()
    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        pairs.setdefault((row["problem"], row["solver"]), []).append(row)
    assert {solver for _, solver in pairs} == set(SOLVERS)
    assert {problem for problem, _ in pairs} == set(SHARED_TEST_SET)
    for (problem_id, name), mine in pairs.items():
        problem, solver = CATALOGUE[problem_id], SOLVERS[name]()
        assert all(r["status"] in comparison.STATUSES for r in mine)
        if not solver.supports(problem):
            reason = comparison.unsupported_reason(solver, problem)
            assert [(r["status"], r["reason"]) for r in mine] == [
                ("unsupported", reason)
            ], (problem_id, name)
            continue
        if isinstance(solver, NeuralSolver):
            assert [r["seed"] for r in mine] == list(comparison.SEEDS)
        else:
            n = comparison.grid(name, problem_id)
            assert len(mine) == 1 and mine[0]["n"] == n, (problem_id, name)
        device = {"gpu": "cuda"}.get(comparison.ACCELERATORS.get(name, ""), "cpu")
        assert {r["device"] for r in mine if r["status"] == "ok"} <= {device}, (
            problem_id,
            name,
        )
        for row in mine:
            options = {"n": comparison.N, "max_steps": None}
            hparams = comparison.Preset(name, options)(problem, row["seed"]).hparams
            recorded = json.loads(row["hparams"])  # a tuple is a list in JSON
            assert recorded == json.loads(json.dumps(hparams)), (
                problem_id,
                name,
                row["seed"],
            )


# The runner


def test_share_counts_the_runs_of_an_invocation_on_its_gpu():
    rows = [{"device": "cuda"}, {"device": "cpu"}, {"device": "cuda"}, {}]
    assert run_comparison.share(rows, workers=16) is rows
    assert [row.get("shared") for row in rows] == [2, None, 2, None]
    assert [r.get("shared") for r in run_comparison.share(rows, workers=1)] == [
        1,
        None,
        1,
        None,
    ]


def test_gpu_model_is_empty_off_the_gpu():
    assert run_comparison.gpu_model("cpu") == ""
    assert run_comparison.gpu_model("") == ""


def test_machine_adds_the_receipt_columns_to_a_run_only(monkeypatch):
    monkeypatch.setattr(run_comparison, "gpu_model", lambda device: f"model {device}")
    monkeypatch.setattr(run_comparison, "commit", lambda: "later")
    monkeypatch.setattr(run_comparison, "cpu", lambda: "Later CPU")
    run = {"status": "ok", "device": "cuda", "max": 1e-3}
    stamped = {**run, "cpu": "Some CPU", "commit": "abc"}
    assert run_comparison.machine(stamped) == {
        **stamped,
        "gpu": "model cuda",
        "shared": "",
        "threads": 1,
    }
    # a run whose context never started has no stamps: they come from here
    assert run_comparison.machine(run) == {
        **run,
        "gpu": "model cuda",
        "shared": "",
        "threads": 1,
        "cpu": "Later CPU",
        "commit": "later",
    }
    unsupported = {"status": "unsupported", "device": "", "reason": "2D only"}
    assert run_comparison.machine(unsupported) == unsupported


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Breaks(FDNewton):
    """FDNewton whose solve raises as it starts."""

    def setup(self, problem):
        raise RuntimeError("broken")


def test_each_run_keeps_the_commit_and_cpu_it_started_at(monkeypatch):
    # The context stamps a run as it starts, in the process that runs it, so
    # a checkout that moves on while compare runs does not restamp it.
    clock = iter(range(100))
    monkeypatch.setattr(run_comparison, "commit", lambda: f"run {next(clock)}")
    monkeypatch.setattr(run_comparison, "cpu", lambda: "Some CPU")
    calls: dict[str, int] = {}

    def factory(problem, seed):
        calls[problem.name] = calls.get(problem.name, 0) + 1
        if problem.name == "T2" and calls["T2"] > 1:  # in its run, not at the check
            raise MemoryError("no room")
        return _Breaks(n=8) if problem.name == "T8" else FDNewton(n=8)

    comparison = compare(
        {"FDNewton": factory},
        ["T1", "T8", "T2"],
        context=run_comparison.Environment({}, False),
    )
    monkeypatch.setattr(run_comparison, "commit", lambda: "after")
    monkeypatch.setattr(run_comparison, "cpu", lambda: "Later CPU")
    rows = [run_comparison.machine(row) for row in comparison.rows]
    assert [(r["problem"], r["status"]) for r in rows] == [
        ("T1", "ok"),
        ("T8", "failed"),
        ("T2", "failed"),
    ]
    assert rows[1]["reason"] == "RuntimeError: broken"
    assert rows[2]["reason"] == "MemoryError: no room"
    # T1 and T8 in the order they ran, the failed solve too; T2's factory
    # raised before its context started, so machine stamps it afterwards
    assert [(r["commit"], r["cpu"]) for r in rows] == [
        ("run 0", "Some CPU"),
        ("run 1", "Some CPU"),
        ("after", "Later CPU"),
    ]


def test_the_environment_opens_the_runs_mlflow_run(monkeypatch):
    opened = []

    @contextmanager
    def run(experiment, **kwargs):
        opened.append((experiment, kwargs))
        yield

    monkeypatch.setattr(run_comparison.tracking, "run", run)
    monkeypatch.setattr(run_comparison, "commit", lambda: "abc")
    monkeypatch.setattr(run_comparison, "cpu", lambda: "Some CPU")
    environment = run_comparison.Environment(
        {"n": comparison.N, "max_steps": None}, True
    )
    with environment("FDMonotone", T9, None) as columns:
        assert columns == {"cpu": "Some CPU", "commit": "abc"}
    assert opened == [
        (
            "maesolvers-fdmonotone-T9",
            {"run_name": "comparison n=31", "tags": {"benchmark": "comparison"}},
        )
    ]
    with run_comparison.Environment({}, False)("FDNewton", T1, None) as columns:
        assert columns == {"cpu": "Some CPU", "commit": "abc"}
    assert len(opened) == 1


@pytest.mark.neural
def test_the_environment_trains_a_neural_run_on_one_thread(monkeypatch):
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with run_comparison.Environment({}, False)("PenaltyMLP", T1, 0):
            assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_the_runner_writes_its_rows_through_compare(tmp_path, monkeypatch):
    # As `python benchmarks/run_comparison.py` has them: the scripts on the
    # path, where the spawned worker imports the factory and the context.
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    monkeypatch.setitem(sys.modules, "comparison", comparison)
    monkeypatch.setitem(sys.modules, "run_comparison", run_comparison)
    out = tmp_path / "comparison.csv"
    argv = ["--solvers", "FDNewton", "--problems", "T1", "T9", "--n", "8"]
    run_comparison.main([*argv, "--workers", "1", "--no-mlflow", "--out", str(out)])
    run, unsupported = comparison.read(out)
    assert (run["solver"], run["problem"], run["seed"], run["n"]) == (
        "FDNewton",
        "T1",
        None,
        8,
    )
    assert (run["status"], run["reason"], run["converged"]) == ("ok", "", True)
    assert json.loads(run["hparams"]) == FDNewton(n=8).hparams
    assert 0.0 < run["max"] < 1e-2 and run["device"] == "cpu"
    assert (run["threads"], run["gpu"], run["shared"]) == ("1", "", "")
    assert run["cpu"] == run_comparison.cpu()
    assert run["commit"] == run_comparison.commit()
    assert {k: v for k, v in unsupported.items() if v not in ("", None)} == {
        "solver": "FDNewton",
        "problem": "T9",
        "status": "unsupported",
        "reason": "2D only",
    }


def test_the_runner_needs_an_out_for_a_run_off_the_tables_settings():
    with pytest.raises(SystemExit):
        run_comparison.main(["--solvers", "FDNewton", "--n", "8"])


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    comparison.write(path, rows)
    return path


def test_merge_takes_the_rows_of_the_solvers_from_each_copy(tmp_path):
    out = _write(tmp_path / "comparison.csv", [_classical(), *_seeds([1e-3])])
    gpu_t1 = _seeds([4e-3, 5e-3])
    gpu_t2 = [*_seeds([6e-3], problem="T2"), _classical(problem="T2", max=9.0)]
    copies = [
        _write(tmp_path / "t1.csv", [_classical(max=7.0), *gpu_t1]),
        _write(tmp_path / "t2.csv", gpu_t2),
    ]
    argv = ["--solvers", "PenaltyMLP", "--out", str(out), "--merge", *map(str, copies)]
    run_comparison.main(argv)
    merged = comparison.read(out)
    assert [(r["problem"], r["solver"], r["seed"], r["max"]) for r in merged] == [
        ("T1", "FDNewton", None, 5.276e-7),
        ("T1", "PenaltyMLP", 0, 4e-3),
        ("T1", "PenaltyMLP", 1, 5e-3),
        ("T2", "PenaltyMLP", 0, 6e-3),
    ]


def test_merge_refuses_a_pair_in_two_copies(tmp_path):
    copies = [_write(tmp_path / f"{i}.csv", _seeds([1e-3])) for i in range(2)]
    with pytest.raises(ValueError, match=r"PenaltyMLP on T1 in .*0\.csv and .*1\.csv"):
        run_comparison.gather(copies, ["PenaltyMLP"])


def test_a_receipt_of_text_rows_is_a_comparison():
    rows = [_classical(), *_seeds([1e-3, 2e-3])]
    table = comparison.table(rows)
    assert isinstance(table, Comparison)
    assert table.solvers == tuple(SOLVERS)
    assert [p.name for p in table.problems] == list(SHARED_TEST_SET)
    assert [r["seed"] for r in table.rows] == [None, 0, 1]
