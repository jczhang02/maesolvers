"""MLflow logging: the git tags, the flattened parameters and the logger."""

import re
import subprocess
import sys
import types
from contextlib import contextmanager

import pytest

from maesolvers import T1, T2, FDNewton, Newton, Standard9, tracking

_ISOLATED = (
    *("-c", "user.name=t", "-c", "user.email=t@t"),
    *("-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"),
)


def _git(cwd, *args):
    subprocess.run(
        ["git", *_ISOLATED, *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_git_tags_come_from_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv(tracking.BRANCH_VARIABLE, raising=False)
    _git(tmp_path, "init", "-q", "-b", "trunk")
    (tmp_path / "a.txt").write_text("1")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True
    ).stdout.strip()
    monkeypatch.chdir(tmp_path)
    assert tracking.git_tags() == {
        "mlflow.source.git.commit": head,
        "git.branch": "trunk",
        "git.dirty": "false",
    }
    (tmp_path / "a.txt").write_text("2")
    assert tracking.git_tags()["git.dirty"] == "true"


def test_git_tags_outside_a_checkout_are_unknown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setenv(tracking.BRANCH_VARIABLE, "feat/x")
    assert set(tracking.git_tags().values()) == {"unknown"}


def test_a_detached_head_takes_its_branch_from_the_environment(tmp_path, monkeypatch):
    """``just push`` checks the server worktree out detached (issue #137).

    ``just remote`` and ``remote-bg`` name the branch in ``MAESOLVERS_GIT_BRANCH``;
    a checked-out branch wins over it, and without it a detached HEAD has none.
    """
    _git(tmp_path, "init", "-q", "-b", "trunk")
    (tmp_path / "a.txt").write_text("1")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(tracking.BRANCH_VARIABLE, "feat/x")
    assert tracking.BRANCH_VARIABLE == "MAESOLVERS_GIT_BRANCH"
    assert tracking.git_tags()["git.branch"] == "trunk"
    _git(tmp_path, "checkout", "-q", "--detach")
    assert tracking.git_tags()["git.branch"] == "feat/x"
    monkeypatch.delenv(tracking.BRANCH_VARIABLE)
    assert tracking.git_tags()["git.branch"] == ""


def test_flatten_dots_nested_parts():
    config = Newton(scheme=Standard9(n=8), max_iter=3).hparams
    assert tracking.flatten(config) == {
        "class_path": "maesolvers.Newton",
        "scheme.class_path": "maesolvers.Standard9",
        "scheme.n": 8,
        "scheme.spline_degree": 3,
        "max_iter": 3,
        "tol": 1e-10,
        "start": None,
    }
    assert tracking.flatten({"terms": ({"w": 1}, 2)}) == {"terms.0.w": 1, "terms.1": 2}


class FakeMLflow(types.ModuleType):
    """Records the calls the tracking module makes."""

    def __init__(self, active=True):
        super().__init__("mlflow")
        self.active, self.calls = active, []
        self.entities = types.ModuleType("mlflow.entities")
        self.entities.Metric = lambda key, value, timestamp, step: (  # ty: ignore[missing-attribute]
            key,
            value,
            step,
        )
        fake = self

        class MlflowClient:
            def log_batch(self, run_id, metrics=()):
                fake.calls.append(("batch", run_id, list(metrics)))

        self.MlflowClient = MlflowClient

    def install(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "mlflow", self)
        monkeypatch.setitem(sys.modules, "mlflow.entities", self.entities)
        return self

    def active_run(self):
        if not self.active:
            return None
        return types.SimpleNamespace(info=types.SimpleNamespace(run_id="id"))

    def set_tracking_uri(self, uri):
        self.calls.append(("uri", uri))

    def set_experiment(self, name):
        self.calls.append(("experiment", name))
        return types.SimpleNamespace(experiment_id=f"id-{name}")

    @contextmanager
    def start_run(self, **kwargs):
        self.calls.append(("start", kwargs))
        yield "run"
        self.calls.append(("end",))

    def _needs_a_run(self, run_id=None):
        # mlflow's fluent API starts a new run when none is active and no run_id is given.
        assert self.active or run_id, "a fluent call would start a new run"

    def set_tags(self, tags):
        self._needs_a_run()
        self.calls.append(("tags", sorted(tags)))

    def log_params(self, params):
        self._needs_a_run()
        self.calls.append(("params", params))

    def log_metrics(self, metrics, step=None, run_id=None):
        self._needs_a_run(run_id)
        self.calls.append(("metrics", metrics, step, run_id))


def test_logger_logs_hparams_steps_and_the_evaluation(monkeypatch):
    fake = FakeMLflow().install(monkeypatch)
    logger = tracking.MLflowLogger()
    result = FDNewton(n=8).solve(T1, callbacks=[logger])
    tags, params, batch, final = fake.calls
    assert tags == ("tags", ["git.branch", "git.dirty", "mlflow.source.git.commit"])
    assert params == (
        "params",
        {
            "class_path": "maesolvers.FDNewton",
            "max_iter": 50,
            "tol": 1e-10,
            "n": 8,
            "spline_degree": 3,
            "problem": "T1",
        },
    )
    history = result.info["history"]
    assert batch == (
        "batch",
        "id",
        [("residual", r, i) for i, r in enumerate(history, start=1)],
    )
    kind, metrics, step, run_id = final
    assert kind == "metrics" and step is None and run_id == "id"
    assert metrics["converged"] == 1.0 and metrics["iterations"] == len(history)
    assert {"max", "rms", "max_grid", "eigmin", "time", "unknowns"} <= set(metrics)
    assert all(type(v) is float for v in metrics.values())
    assert logger.evaluation is not None
    assert logger.evaluation["max"] == metrics["max"]


def test_logger_sends_nothing_between_start_and_end(monkeypatch):
    fake = FakeMLflow().install(monkeypatch)
    solver, logger = FDNewton(n=8), tracking.MLflowLogger()
    logger.on_solve_start(solver, T1)
    logged = list(fake.calls)
    for step in (1, 2, 3):
        logger.on_step_end(solver, step, {"residual": 1.0 / step})
    assert fake.calls == logged
    logger.on_solve_end(solver, solver.solve(T1))
    batches = [call for call in fake.calls if call[0] == "batch"]
    assert batches == [
        (
            "batch",
            "id",
            [("residual", 1.0, 1), ("residual", 0.5, 2), ("residual", 1 / 3, 3)],
        )
    ]


def test_logger_needs_an_active_run(monkeypatch):
    FakeMLflow(active=False).install(monkeypatch)
    with pytest.raises(RuntimeError, match=re.escape("tracking.run")):
        FDNewton(n=8).solve(T1, callbacks=[tracking.MLflowLogger()])


def test_logger_needs_the_run_until_the_end(monkeypatch):
    fake = FakeMLflow().install(monkeypatch)
    solver, logger = FDNewton(n=8), tracking.MLflowLogger()
    logger.on_solve_start(solver, T1)
    logger.on_step_end(solver, 1, {"residual": 1.0})
    fake.active = False
    with pytest.raises(RuntimeError, match=re.escape("tracking.run")):
        logger.on_solve_end(solver, solver.solve(T1))


def test_logger_needs_the_run_at_the_end_without_steps(monkeypatch):
    # A Solver whose run reports no step, or a first step that returns None.
    fake = FakeMLflow().install(monkeypatch)
    solver, logger = FDNewton(n=8), tracking.MLflowLogger()
    result = solver.solve(T1)
    logger.on_solve_start(solver, T1)
    logged = list(fake.calls)
    fake.active = False
    with pytest.raises(RuntimeError, match=re.escape("tracking.run")):
        logger.on_solve_end(solver, result)
    assert fake.calls == logged


def test_run_sets_the_experiment_tags_and_params(monkeypatch):
    fake = FakeMLflow().install(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:/nowhere")
    with tracking.run("maesolvers-x-T1", params={"seed": 0}, run_name="r") as active:
        assert active == "run"
    assert fake.calls == [
        ("uri", "file:/nowhere"),
        ("experiment", "maesolvers-x-T1"),
        ("start", {"experiment_id": "id-maesolvers-x-T1", "run_name": "r"}),
        ("tags", ["git.branch", "git.dirty", "mlflow.source.git.commit"]),
        ("params", {"seed": 0}),
        ("end",),
    ]


def test_logger_against_a_real_mlflow_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    with tracking.run("maesolvers-fdnewton-T2") as active:
        FDNewton(n=8).solve(T2, callbacks=[tracking.MLflowLogger()])
    data = mlflow.get_run(active.info.run_id).data
    assert data.params["n"] == "8" and data.params["problem"] == "T2"
    assert data.metrics["converged"] == 1.0 and "max" in data.metrics
    assert "git.dirty" in data.tags
    history = mlflow.MlflowClient().get_metric_history(active.info.run_id, "residual")
    assert [m.step for m in history] == list(range(1, len(history) + 1))


def test_run_logs_to_its_experiment_when_another_process_created_it(
    tmp_path, monkeypatch
):
    # mlflow.set_experiment, when its create loses the race to another process,
    # returns the experiment without making it active (#54); simulate the loss.
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    created = mlflow.MlflowClient().create_experiment("maesolvers-race-T1")
    lost_race = mlflow.MlflowClient().get_experiment(created)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: lost_race)
    with tracking.run("maesolvers-race-T1") as active:
        pass
    assert mlflow.get_run(active.info.run_id).info.experiment_id == created


def test_importing_the_library_loads_no_extra():
    code = (
        "import sys, maesolvers, maesolvers.tracking; "
        "loaded = {'mlflow', 'torch', 'jsonargparse'} & set(sys.modules); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
