"""The solver lifecycle, the iterative loop, callbacks and hyperparameters."""

from __future__ import annotations

import dataclasses
import json
import re
import time
import types
from dataclasses import InitVar, dataclass
from typing import ClassVar

import numpy as np
import pytest
from one_shot import ExactSpline

from maesolvers import (
    T1,
    T8,
    T12,
    Box,
    Callback,
    Dirichlet,
    FDNewton,
    FDPoisson,
    IterativeSolver,
    Problem,
    Solution,
    Solver,
    UnsupportedProblemError,
)
from maesolvers.core import Disk, Trace
from maesolvers.metrics import evaluate


def _zero(x):
    return np.zeros(np.shape(x)[:-1])


class Recorder(Callback):
    def __init__(self):
        self.events = []

    def on_solve_start(self, solver, problem):
        self.events.append(("start", problem.name))

    def on_step_end(self, solver, step, metrics):
        self.events.append(("step", step, dict(metrics)))

    def on_solve_end(self, solver, result):
        self.events.append(("end", result.info["iterations"]))


@dataclass(frozen=True, kw_only=True)
class Halving(IterativeSolver[float, float]):
    """Halves a number until it is below ``tol``; stalls below ``floor``."""

    domains: ClassVar[tuple[type, ...]] = (Box, Disk)
    boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)
    measure: ClassVar[str] = "size"

    tol: float = 0.1
    floor: float = 0.0

    def setup(self, problem):
        return 1.0

    def initial_guess(self, problem, context):
        return context

    def step(self, problem, context, iterate):
        if iterate / 2 < self.floor:
            return None
        return iterate / 2, iterate / 2

    def converged(self, problem, context, measure):
        return measure < self.tol

    def finalize(self, problem, context, state):
        return Solution(u=_zero, unknowns=1, info={"final": state})


def test_iterative_loop_stops_when_converged():
    recorder = Recorder()
    result = Halving().solve(T1, callbacks=[recorder])
    assert result.info["converged"] and result.info["iterations"] == 4
    assert result.info["history"] == (0.5, 0.25, 0.125, 0.0625)
    assert result.info["final"] == 0.0625 and result.info["unknowns"] == 1
    assert result.info["time"] >= 0.0
    assert result.problem is T1
    assert recorder.events == [
        ("start", "T1"),
        ("step", 1, {"size": 0.5}),
        ("step", 2, {"size": 0.25}),
        ("step", 3, {"size": 0.125}),
        ("step", 4, {"size": 0.0625}),
        ("end", 4),
    ]


def test_iterative_loop_stops_at_max_iter_unconverged():
    result = Halving(max_iter=2).solve(T1)
    assert not result.info["converged"] and result.info["iterations"] == 2


def test_iterative_loop_stops_unconverged_when_a_step_stalls():
    result = Halving(floor=0.2).solve(T1)
    assert not result.info["converged"]
    assert result.info["history"] == (0.5, 0.25)


def test_run_from_steps_from_the_iterate_it_is_given():
    trace = Halving().run_from(T1, 1.0, (), 0.4)
    assert trace.history == (0.2, 0.1, 0.05) and trace.state == 0.05


@dataclass(frozen=True, kw_only=True)
class _Reporting(Halving):
    """Reports through Trace.info what only its run knows."""

    entries: tuple[tuple[str, int], ...] = (("halvings", 4),)

    def run(self, problem, context, callbacks):
        trace = super().run(problem, context, callbacks)
        return dataclasses.replace(trace, info=dict(self.entries))


def test_trace_info_reaches_the_result_info():
    assert _Reporting().solve(T1).info["halvings"] == 4
    assert Halving().run(T1, 1.0, ()).info == {}


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("iterations", r"Trace\.info must not set \['iterations'\]"),
        ("final", r"Trace\.info and Solution\.info both set \['final'\]"),
    ],
)
def test_trace_info_must_not_overwrite_another_entry(key, message):
    with pytest.raises(ValueError, match=message):
        _Reporting(entries=((key, 0),)).solve(T1)


def test_max_iter_must_be_positive():
    with pytest.raises(ValueError, match="max_iter"):
        Halving(max_iter=0)


def test_an_iterative_solver_must_name_its_measure():
    @dataclass(frozen=True, kw_only=True)
    class Unnamed(Halving):
        measure = None  # ty: ignore[invalid-assignment]

    with pytest.raises(TypeError, match="measure"):
        Unnamed()


def test_solvers_take_keyword_arguments_only():
    with pytest.raises(TypeError):
        FDNewton(64)  # ty: ignore[too-many-positional-arguments]


def test_solvers_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        FDNewton().n = 32  # ty: ignore[invalid-assignment]


def test_hparams_record_the_class_and_every_field():
    assert FDNewton(n=16).hparams == {
        "class_path": "maesolvers.FDNewton",
        "init_args": {"max_iter": 50, "n": 16, "tol": 1e-10, "spline_degree": 3},
    }


def test_hparams_name_a_class_maesolvers_does_not_export_by_its_module():
    @dataclass(frozen=True, kw_only=True)
    class FDNewton(Halving):
        pass

    assert FDNewton().hparams["class_path"] == f"{__name__}.{FDNewton.__qualname__}"


def test_result_carries_the_hparams():
    assert Halving(tol=0.3).solve(T1).hparams["init_args"] == {
        "max_iter": 100,
        "tol": 0.3,
        "floor": 0.0,
    }


@pytest.mark.parametrize("solver", [FDNewton(n=16, tol=1e-8), FDPoisson(max_iter=7)])
def test_hparams_rebuild_the_solver_and_serialise(solver):
    assert type(solver)(**solver.hparams["init_args"]) == solver
    result = Halving().solve(T1)
    json.dumps(solver.hparams), json.dumps(result.hparams), json.dumps(result.info)


def test_hparams_nest_dataclass_parts():
    @dataclass(frozen=True)
    class Part:
        k: int = 2

    @dataclass(frozen=True, kw_only=True)
    class Composite(Halving):
        part: Part = Part()

    assert Composite().hparams["init_args"]["part"] == {
        "class_path": f"{__name__}.{Part.__qualname__}",
        "init_args": {"k": 2},
    }


def test_hparams_nest_containers_of_parts():
    @dataclass(frozen=True)
    class Term:
        weight: float = 1.0

    @dataclass(frozen=True, kw_only=True)
    class Weighted(Halving):
        terms: tuple[Term, ...] = (Term(), Term(2.0))
        named: dict = dataclasses.field(default_factory=lambda: {"bc": [Term(3.0)]})

    config = Weighted().hparams["init_args"]
    term = f"{__name__}.{Term.__qualname__}"
    assert config["terms"] == (
        {"class_path": term, "init_args": {"weight": 1.0}},
        {"class_path": term, "init_args": {"weight": 2.0}},
    )
    assert config["named"] == {
        "bc": [{"class_path": term, "init_args": {"weight": 3.0}}]
    }
    json.dumps(config)


def test_supports_checks_domain_boundary_and_dimension():
    assert Halving().supports(T8) and Halving().supports(T1)
    assert not Halving().supports(T12)
    assert FDNewton().supports(T1) and FDNewton().supports(T8)
    assert not FDNewton().supports(T12)
    cube = Problem("C", Box((0,) * 3, (1,) * 3), _zero, Dirichlet(_zero))
    assert Halving().supports(cube) and not FDPoisson().supports(cube)


def test_supports_may_ask_the_parts():
    @dataclass(frozen=True)
    class Scheme:
        n: int = 4

        def supports(self, problem):
            return isinstance(problem.domain, Disk)

    @dataclass(frozen=True, kw_only=True)
    class Composite(Solver[None, None]):
        scheme: Scheme = Scheme()

        def supports(self, problem):
            return self.scheme.supports(problem)

        def setup(self, problem):
            return None

        def run(self, problem, context, callbacks):
            return Trace(None, 0, True)

        def finalize(self, problem, context, state):
            return Solution(u=_zero)

    assert Composite().solve(T8).info["converged"]
    with pytest.raises(UnsupportedProblemError, match="T1, a 2D Box"):
        Composite().solve(T1)


def test_unsupported_problem_is_rejected_before_any_hook():
    recorder = Recorder()
    with pytest.raises(UnsupportedProblemError, match="Transport"):
        Halving().solve(T12, callbacks=[recorder])
    assert recorder.events == []


def test_a_solver_must_declare_what_it_supports():
    @dataclass(frozen=True)
    class Undeclared(Solver):
        def setup(self, problem):
            return None

        def run(self, problem, context, callbacks):
            return Trace(None, 0, True)

        def finalize(self, problem, context, state):
            return Solution(u=_zero)

    with pytest.raises(TypeError, match="declare"):
        Undeclared().solve(T1)


def test_a_minimal_solver_plugs_in():
    @dataclass(frozen=True)
    class Exact(Solver[None, None]):
        domains: ClassVar[tuple[type, ...]] = (Box,)
        boundaries: ClassVar[tuple[type, ...]] = (Dirichlet,)

        def setup(self, problem):
            return None

        def run(self, problem, context, callbacks):
            return Trace(None, 0, True)

        def finalize(self, problem, context, state):
            return Solution(u=problem.exact)

    result = Exact().solve(T1)
    assert result.info["converged"] and "unknowns" not in result.info
    assert result.hparams["init_args"] == {}


# One-shot solvers (#79) ------------------------------------------------------


def test_a_one_shot_solver_overrides_finalize_alone():
    recorder = Recorder()
    result = ExactSpline(n=8).solve(T1, callbacks=[recorder])
    assert result.info == {
        "time": result.info["time"],
        "iterations": 0,
        "converged": True,
        "history": (),
    }
    assert result.hparams == {
        "class_path": "one_shot.ExactSpline",
        "init_args": {"n": 8},
    }
    assert recorder.events == [("start", "T1"), ("end", 0)]
    metrics = evaluate(result)
    assert metrics["max"] == 0.0  # the exact values at the nodes
    assert 0.0 < metrics["max_grid"] < 1e-3  # the spline's error between them


def test_a_one_shot_solver_gets_no_context_and_no_state():
    received = []

    @dataclass(frozen=True, kw_only=True)
    class Watched(ExactSpline):
        def finalize(self, problem, context, state):
            received.append((context, state))
            return super().finalize(problem, context, state)

    Watched().solve(T1)
    assert received == [(None, None)]


def test_the_solve_time_includes_finalize():
    @dataclass(frozen=True, kw_only=True)
    class Slow(ExactSpline):
        def finalize(self, problem, context, state):
            time.sleep(0.05)
            return super().finalize(problem, context, state)

    assert Slow().solve(T1).info["time"] >= 0.05


def test_an_iterative_solver_without_setup_gets_the_context_none():
    received = []

    @dataclass(frozen=True, kw_only=True)
    class Contextless(IterativeSolver[None, float]):
        """Halving from 1 without a setup of its own."""

        domains: ClassVar = (Box,)
        boundaries: ClassVar = (Dirichlet,)
        measure: ClassVar = "size"

        def initial_guess(self, problem, context):
            received.append(("initial_guess", context))
            return 1.0

        def step(self, problem, context, iterate):
            received.append(("step", context))
            return iterate / 2, iterate / 2

        def converged(self, problem, context, measure):
            return measure < 0.1

        def finalize(self, problem, context, state):
            received.append(("finalize", context))
            return Solution(u=_zero, info={"final": state})

    result = Contextless().solve(T1)
    assert result.info["converged"] and result.info["iterations"] == 4
    assert result.info["final"] == 0.0625
    assert received == [
        ("initial_guess", None),
        *[("step", None)] * 4,
        ("finalize", None),
    ]


def test_a_solver_must_implement_finalize():
    @dataclass(frozen=True, kw_only=True)
    class Unfinished(Solver):
        domains: ClassVar = (Box,)
        boundaries: ClassVar = (Dirichlet,)

    with pytest.raises(TypeError, match=r"abstract.*finalize"):
        Unfinished()  # ty: ignore[abstract-class-instantiation]


def _finalize(self, problem, context, state):
    return Solution(u=_zero)


def _solver_with(**hooks):
    """A solver class with these hooks, and ``finalize`` unless one is given."""
    namespace = {
        "domains": (Box,),
        "boundaries": (Dirichlet,),
        "finalize": _finalize,
        **hooks,
    }
    cls = types.new_class(
        "Hooked", (Solver,), exec_body=lambda ns: ns.update(namespace)
    )
    return dataclass(frozen=True, kw_only=True)(cls)


@pytest.mark.parametrize(
    ("name", "hook", "expected", "got"),
    [
        pytest.param(  # the signature of the issue's second attempt
            "run",
            lambda self, problem, context: None,
            "def run(self, problem, context, callbacks) -> Trace",
            "(self, problem, context)",
            id="run-without-callbacks",
        ),
        pytest.param(
            "finalize",
            lambda self, problem: None,
            "def finalize(self, problem, context, state) -> Solution",
            "(self, problem)",
            id="finalize-without-context-and-state",
        ),
        pytest.param(
            "setup",
            lambda self: None,
            "def setup(self, problem) -> ContextT",
            "(self)",
            id="setup-without-problem",
        ),
        pytest.param(
            "finalize",
            lambda self, problem, context, state, scale: None,
            "def finalize(self, problem, context, state) -> Solution",
            "(self, problem, context, state, scale)",
            id="finalize-requiring-one-more",
        ),
        pytest.param(
            "finalize",
            lambda self, problem, *, context, state: None,
            "def finalize(self, problem, context, state) -> Solution",
            "(self, problem, *, context, state)",
            id="finalize-keyword-only",
        ),
    ],
)
def test_a_wrong_hook_signature_is_named_with_the_expected_one(
    name, hook, expected, got
):
    message = f"Hooked.{name} must be {expected}, got def {name}{got}"
    with pytest.raises(TypeError, match=re.escape(message)):
        _solver_with(**{name: hook})()


def test_a_wrong_hook_signature_fails_the_solve_if_construction_skips_the_check():
    @dataclass(frozen=True, kw_only=True)
    class Unchecked(ExactSpline):
        def __post_init__(self):  # no super().__post_init__()
            pass

        def run(self, problem, context):  # ty: ignore[incompatible-method-override]
            raise AssertionError("run must not be called")

    solver = Unchecked()
    with pytest.raises(TypeError, match=r"Unchecked\.run must be def run\("):
        solver.solve(T1)


def test_an_iterative_solver_with_a_wrong_run_is_named_too():
    @dataclass(frozen=True, kw_only=True)
    class Restarted(Halving):
        def run(self, problem, context):  # ty: ignore[incompatible-method-override]
            raise AssertionError("run must not be called")

    with pytest.raises(TypeError, match=r"Restarted\.run must be def run\("):
        Restarted()


class _WrongRun:
    """A mixin, never constructed, whose ``run`` misses ``callbacks``."""

    def run(self, problem, context):
        raise AssertionError("run must not be called")


@dataclass(frozen=True, kw_only=True)
class _WrongRunBase(Solver):
    """An abstract base, never constructed (no ``finalize``), whose ``run`` misses
    ``callbacks``."""

    domains: ClassVar = (Box,)
    boundaries: ClassVar = (Dirichlet,)

    def run(self, problem, context):  # ty: ignore[incompatible-method-override]
        raise AssertionError("run must not be called")


def test_a_wrong_hook_inherited_from_a_base_is_named_on_the_subclass():
    """The check reads the hook a class inherits, not only those of its own body
    (#162): neither subclass defines ``run``, and the base that does is never
    constructed, so only the subclass's construction can name it."""

    @dataclass(frozen=True, kw_only=True)
    class Mixed(_WrongRun, ExactSpline):  # ty: ignore[incompatible-method-override]
        pass

    @dataclass(frozen=True, kw_only=True)
    class Finished(_WrongRunBase):
        def finalize(self, problem, context, state):
            return Solution(u=_zero)

    for cls in (Mixed, Finished):
        assert "run" not in cls.__dict__
        with pytest.raises(TypeError, match=rf"{cls.__name__}\.run must be def run\("):
            cls()


@pytest.mark.parametrize(
    "hook",
    [
        pytest.param(lambda self, p, ctx, s: Solution(u=_zero), id="other-names"),
        pytest.param(
            lambda self, problem, context, state, scale=1.0: Solution(u=_zero),
            id="one-more-with-a-default",
        ),
        pytest.param(lambda self, problem, *rest: Solution(u=_zero), id="star-rest"),
        pytest.param(lambda *args, **kwargs: Solution(u=_zero), id="star-args"),
        pytest.param(
            staticmethod(lambda problem, context, state: Solution(u=_zero)),
            id="staticmethod",
        ),
    ],
)
def test_a_hook_that_takes_the_arguments_solve_passes_is_accepted(hook):
    assert _solver_with(finalize=hook)().solve(T1).info["converged"]


def test_a_hook_whose_signature_cannot_be_read_is_not_checked():
    def finalize(self, problem, context, state):
        return Solution(u=_zero)

    finalize.__signature__ = "unreadable"  # ty: ignore[missing-attribute]
    assert _solver_with(finalize=finalize)().solve(T1).info["converged"]


def test_a_solver_that_is_not_a_dataclass_fails_before_setup():
    class Plain(Solver):
        domains = (Box,)
        boundaries = (Dirichlet,)

        def setup(self, problem):
            raise AssertionError("setup must not run")

        def run(self, problem, context, callbacks):
            raise AssertionError

        def finalize(self, problem, context, state):
            raise AssertionError

    with pytest.raises(TypeError, match="dataclass"):
        Plain().solve(T1)


def test_a_subclass_needs_its_own_dataclass_decorator():
    """Without it the new field misses from hparams and the constructor."""

    class Mine(Halving):
        damping: float = 0.5

    class MyPoisson(FDPoisson):
        damping: float = 0.5

    for cls in (Mine, MyPoisson):
        with pytest.raises(TypeError, match="@dataclass"):
            cls()


def test_a_solver_must_be_frozen():
    @dataclass
    class Mutable(Solver[None, None]):
        domains = (Box,)
        boundaries = (Dirichlet,)

        def setup(self, problem):
            return None

        def run(self, problem, context, callbacks):
            return Trace(None, 0, True)

        def finalize(self, problem, context, state):
            return Solution(u=_zero)

    with pytest.raises(TypeError, match="frozen"):
        Mutable()


def test_a_solver_takes_keyword_arguments_only():
    """A positional field would break the keyword-only constructor (ADR 0005)."""

    @dataclass(frozen=True)
    class Positional(Halving):
        damping: float = 0.5

    with pytest.raises(TypeError, match=r"damping.*kw_only=True"):
        Positional()

    @dataclass(frozen=True)
    class PositionalInitVar(Halving):
        extra: InitVar[int] = 0

        def __post_init__(self, extra):
            super().__post_init__()

    with pytest.raises(TypeError, match=r"extra can be passed by position"):
        PositionalInitVar()

    @dataclass(frozen=True)
    class Fieldless(Halving):
        pass

    assert Fieldless(tol=0.5).tol == 0.5


def test_every_constructor_parameter_of_a_solver_is_a_field():
    """An InitVar would miss from hparams, so the config could not rebuild it."""

    @dataclass(frozen=True, kw_only=True)
    class Unrecorded(Halving):
        extra: InitVar[int] = 0

        def __post_init__(self, extra):
            super().__post_init__()

    with pytest.raises(TypeError, match=r"Unrecorded takes extra, which the config"):
        Unrecorded()


def test_solution_info_may_not_override_run_fields():
    @dataclass(frozen=True, kw_only=True)
    class Clashing(Halving):
        def finalize(self, problem, context, state):
            return Solution(u=_zero, info={"time": 0.0})

    with pytest.raises(ValueError, match="time"):
        Clashing().solve(T1)


@pytest.mark.parametrize("solver", [FDNewton, FDPoisson])
@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (dict(n=1), ValueError, "n must be"),
        (dict(tol=0.0), ValueError, "tol must be"),
        (dict(tol=np.inf), ValueError, "tol must be"),
        (dict(spline_degree=0), ValueError, "spline_degree"),
        (dict(spline_degree=6), ValueError, "spline_degree"),
        (dict(max_iter=0), ValueError, "max_iter"),
        (dict(n=8.5), TypeError, "n must be an integer"),
        (dict(n=True), TypeError, "n must be an integer"),
        (dict(max_iter=2.5), TypeError, "max_iter must be an integer"),
        (dict(spline_degree="3"), TypeError, "spline_degree must be an integer"),
        (dict(tol="1e-3"), TypeError, "tol must be a real number"),
    ],
)
def test_grid_solvers_validate_their_parameters(solver, kwargs, error, message):
    with pytest.raises(error, match=message):
        solver(**kwargs)


@pytest.mark.parametrize("solver", [FDNewton, FDPoisson])
def test_grid_solvers_store_plain_numbers(solver):
    s = solver(n=np.int64(8), max_iter=np.int32(5), tol=np.float32(1e-3))
    assert (s.n, s.max_iter) == (8, 5) and s.tol == pytest.approx(1e-3)
    assert type(s.n) is int and type(s.max_iter) is int and type(s.tol) is float


@pytest.mark.parametrize("solver", [FDNewton, FDPoisson])
def test_grid_solvers_report_nodes_and_their_hessian(solver):
    recorder = Recorder()
    result = solver(n=8).solve(T1, callbacks=[recorder])
    assert result.nodes.shape == (81, 2) and result.values.shape == (81,)
    assert result.node_hessian.shape == (81, 2, 2)
    assert np.sum(np.isfinite(result.node_hessian[:, 0, 0])) == 49
    assert result.interior.dtype == bool and result.interior.sum() == 49
    assert np.all(np.isfinite(result.node_hessian[result.interior]))
    assert result.info["unknowns"] == 49 and result.info["h"] == (0.125, 0.125)
    steps = [e for e in recorder.events if e[0] == "step"]
    assert len(steps) == result.info["iterations"]
    assert set(steps[0][2]) == {solver.measure}


def test_result_arrays_are_read_only():
    result = FDNewton(n=8).solve(T1)
    assert result.interior is not None
    for array in (result.nodes, result.values, result.node_hessian):
        assert array is not None
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 99.0
    with pytest.raises(ValueError, match="read-only"):
        result.interior[0] = True
