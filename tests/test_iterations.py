"""Iterations composed with a scheme, the presets, and the registry (ADR 0004)."""

import dataclasses
import inspect
import json
import re
from typing import ClassVar

import numpy as np
import pytest
from narrow import present

from maesolvers import (
    CPINN,
    FDMALBR,
    FEC0IP,
    SOLVERS,
    T1,
    T2,
    T8,
    T9,
    T12,
    T16,
    DeepRitzSplitting,
    DirichletICNN,
    DirichletKAN,
    FDFiltered,
    FDHybrid,
    FDMeshfree,
    FDMixed,
    FDMonotone,
    FDMultigrid,
    FDNewton,
    FDPoisson,
    FDSemiLagrangian,
    FDTransport,
    FEAugmentedLagrangian,
    FELeastSquares,
    FETwoScale,
    FETwoScaleFiltered,
    FEVanishingMoment,
    Filtered,
    Howard,
    Monotone17,
    Newton,
    OlikerPrussnerNewton,
    PenaltyMLP,
    PoissonIteration,
    Scheme,
    SchemeIteration,
    SplineElement,
    Standard9,
    TransportICNN,
    UnsupportedProblemError,
)
from maesolvers.classical import iterations
from maesolvers.metrics import evaluate


@dataclasses.dataclass(frozen=True, kw_only=True)
class PoissonOnly(Scheme):
    """A user scheme with what PoissonIteration needs, and no Jacobian."""

    n: int = 8

    def _inner(self):
        return Standard9(n=self.n)

    def supports(self, problem):
        return self._inner().supports(problem)

    def discretize(self, problem):
        return self._inner().discretize(problem)

    def rhs(self, grid):
        return self._inner().rhs(grid)

    def solution(self, grid, v):
        return self._inner().solution(grid, v)

    def second_derivatives(self, grid, v):
        return self._inner().second_derivatives(grid, v)

    def solve_laplace(self, grid, rhs):
        return self._inner().solve_laplace(grid, rhs)


@pytest.mark.parametrize(
    ("preset", "iteration"), [(FDNewton, Newton), (FDPoisson, PoissonIteration)]
)
@pytest.mark.parametrize("problem", [T1, T2])
def test_a_preset_is_its_composition(preset, iteration, problem):
    composed = iteration(scheme=Standard9(n=16, spline_degree=2), tol=1e-9)
    ours = preset(n=16, spline_degree=2, tol=1e-9)
    assert ours.scheme == composed.scheme and isinstance(ours, iteration)
    a, b = ours.solve(problem), composed.solve(problem)
    np.testing.assert_array_equal(a.values, b.values)
    assert a.info["history"] == b.info["history"]


@pytest.mark.parametrize(
    ("preset", "defaults"),
    [
        (FDNewton, {"n": 64, "max_iter": 50, "tol": 1e-10, "spline_degree": 3}),
        (FDPoisson, {"n": 64, "max_iter": 10_000, "tol": 1e-12, "spline_degree": 3}),
    ],
)
def test_preset_defaults_and_flat_hparams(preset, defaults):
    assert preset().hparams == {
        "class_path": f"maesolvers.{preset.__name__}",
        "init_args": defaults,
    }
    assert "scheme" not in repr(preset())


def test_composed_hparams_nest_the_scheme():
    config = PoissonIteration(scheme=Standard9(n=8), max_iter=3).hparams
    assert config == {
        "class_path": "maesolvers.PoissonIteration",
        "init_args": {
            "scheme": {
                "class_path": "maesolvers.Standard9",
                "init_args": {"n": 8, "spline_degree": 3},
            },
            "max_iter": 3,
            "tol": 1e-12,
        },
    }
    json.dumps(config)


def test_the_scheme_decides_what_is_supported():
    solver = Newton(scheme=Standard9(n=8))
    assert solver.supports(T1) and not solver.supports(T12)
    with pytest.raises(
        UnsupportedProblemError, match="T12, a 2D Disk problem with a Transport"
    ):
        solver.solve(T12)


def test_an_iteration_needs_a_scheme_with_its_methods():
    with pytest.raises(
        TypeError,
        match="Newton needs a scheme with residual, jacobian, which PoissonOnly",
    ):
        Newton(scheme=PoissonOnly()).solve(T1)
    result = PoissonIteration(scheme=PoissonOnly()).solve(T1)
    assert result.info["converged"]


def test_the_scheme_must_be_a_frozen_dataclass_scheme_instance():
    class Plain(Scheme):
        """Not a dataclass; the four methods are stand-ins."""

        def supports(self, problem):
            return True

        def discretize(self, problem):
            return True

        def rhs(self, grid):
            return True

        def solution(self, grid, v):
            return True

    @dataclasses.dataclass
    class Mutable(Plain):
        pass

    @dataclasses.dataclass(frozen=True)
    class Frozen(Plain):
        pass

    class Undecorated(PoissonOnly):
        """Inherits the decoration, so a new field would miss from hparams."""

    with pytest.raises(TypeError, match="instance, got the class Standard9"):
        Newton(scheme=Standard9)  # ty: ignore[invalid-argument-type]
    with pytest.raises(
        TypeError, match=re.escape("PoissonIteration.scheme must subclass Scheme")
    ):
        PoissonIteration(scheme=object())  # ty: ignore[invalid-argument-type]

    @dataclasses.dataclass(frozen=True)
    class Positional(Plain):
        k: int = 1

    for bad in (Plain(), Mutable(), Undecorated()):
        message = f"Newton.scheme: {type(bad).__name__} must carry its own @dataclass"
        with pytest.raises(TypeError, match=re.escape(message)):
            Newton(scheme=bad)
    with pytest.raises(TypeError, match=r"Positional takes keyword arguments only"):
        Newton(scheme=Positional())
    assert Newton(scheme=Frozen()).scheme == Frozen()


def test_a_new_iteration_writes_three_hooks():
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Jacobi(SchemeIteration):
        """Poisson iteration with the update damped by one half."""

        measure: ClassVar[str] = "update"
        requires: ClassVar[tuple[str, ...]] = ("second_derivatives", "solve_laplace")
        tol: float = 1e-10

        def initial_guess(self, problem, context):
            assert isinstance(self.scheme, Standard9)
            rhs = np.sqrt(2.0 * self.scheme.rhs(context))
            return self.scheme.solve_laplace(context, rhs)

        def step(self, problem, context, iterate):
            assert isinstance(self.scheme, Standard9)
            uxx, uyy, uxy = self.scheme.second_derivatives(context, iterate)
            lap = np.sqrt(uxx**2 + uyy**2 + 2 * uxy**2 + 2 * self.scheme.rhs(context))
            new = 0.5 * (iterate + self.scheme.solve_laplace(context, lap))
            return new, float(np.max(np.abs(new - iterate)))

        def converged(self, problem, context, measure):
            return measure <= self.tol

    solver = Jacobi(scheme=Standard9(n=16), max_iter=500)
    assert solver.supports(T1) and not solver.supports(T12)
    ours = solver.solve(T1)
    reference = PoissonIteration(scheme=Standard9(n=16)).solve(T1)
    assert ours.info["converged"]
    np.testing.assert_allclose(
        present(ours.values), present(reference.values), rtol=1e-8
    )


@pytest.mark.parametrize("iteration", [Newton, PoissonIteration, Howard])
def test_iterations_validate_tol_and_max_iter(iteration):
    with pytest.raises(ValueError, match="tol"):
        iteration(scheme=Standard9(), tol=-1.0)
    with pytest.raises(ValueError, match="max_iter"):
        iteration(scheme=Standard9(), max_iter=0)
    with pytest.raises(TypeError, match="scheme"):
        iteration()


@pytest.mark.parametrize(
    ("scheme", "problem"), [(Standard9(n=12), T1), (Monotone17(n=6, stencil=19), T9)]
)
def test_newtons_start_is_the_mean_bound_d_f_to_the_one_over_d(scheme, problem):
    """``laplace u = d f^(1/d)``: ``2 sqrt(f)`` in 2D to the bit, ``3 f^(1/3)`` in 3D."""
    grid = scheme.discretize(problem)
    start = Newton(scheme=scheme).initial_guess(problem, grid)
    f, d = scheme.rhs(grid), problem.dim
    root = np.sqrt(f) if d == 2 else np.cbrt(f)
    expected = scheme.solve_laplace(grid, d * root)
    if d == 2:
        np.testing.assert_array_equal(start, expected)
    else:
        np.testing.assert_allclose(start, expected, rtol=1e-14)


def test_newton_and_poisson_reach_different_roots_on_t2():
    """Finding 2: same scheme, two iterations, two discrete solutions."""
    scheme = Standard9(n=32)
    newton = evaluate(Newton(scheme=scheme).solve(T2))
    poisson = evaluate(PoissonIteration(scheme=scheme).solve(T2))
    assert poisson["nonconvex_fraction"] == 0.0 < newton["nonconvex_fraction"]


def test_the_registry_lists_the_presets_read_only():
    assert dict(SOLVERS) == {
        "FDFiltered": FDFiltered,
        "FDHybrid": FDHybrid,
        "FDMixed": FDMixed,
        "FDMultigrid": FDMultigrid,
        "FDMonotone": FDMonotone,
        "FDNewton": FDNewton,
        "FDPoisson": FDPoisson,
        "FDTransport": FDTransport,
        "FDSemiLagrangian": FDSemiLagrangian,
        "FDMALBR": FDMALBR,
        "FETwoScale": FETwoScale,
        "FEAugmentedLagrangian": FEAugmentedLagrangian,
        "FELeastSquares": FELeastSquares,
        "SplineElement": SplineElement,
        "FEVanishingMoment": FEVanishingMoment,
        "OlikerPrussnerNewton": OlikerPrussnerNewton,
        "FEC0IP": FEC0IP,
        "FDMeshfree": FDMeshfree,
        "FETwoScaleFiltered": FETwoScaleFiltered,
        "PenaltyMLP": PenaltyMLP,
        "DirichletICNN": DirichletICNN,
        "DeepRitzSplitting": DeepRitzSplitting,
        "TransportICNN": TransportICNN,
        "DirichletKAN": DirichletKAN,
        "CPINN": CPINN,
    }
    with pytest.raises(TypeError):
        SOLVERS["Mine"] = FDNewton  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "solver",
    [
        FDFiltered,
        FDHybrid,
        FDMeshfree,
        FDMixed,
        FDMonotone,
        FDMultigrid,
        FDNewton,
        FDPoisson,
        FDSemiLagrangian,
        FDTransport,
    ],
)
def test_classical_presets_declare_the_support_of_their_scheme(solver):
    scheme = solver().scheme
    # The filtered scheme answers through its parts (ADR 0003): the monotone one is
    # the narrower in domain, the accurate one (2D) in dimension.
    declared = scheme.monotone if isinstance(scheme, Filtered) else scheme
    dims = scheme.accurate.dims if isinstance(scheme, Filtered) else scheme.dims
    assert (solver.domains, solver.boundaries, solver.dims) == (
        declared.domains,
        declared.boundaries,
        dims,
    )
    for problem in (T8, T12, T16, T1, T9):
        assert solver().supports(problem) == scheme.supports(problem)


@pytest.mark.parametrize("preset", [FDNewton, FDPoisson])
def test_preset_scheme_defaults_are_the_schemes(preset):
    assert preset().scheme == Standard9()


@pytest.mark.parametrize(
    "solver",
    [
        Newton(scheme=Standard9(n=8), max_iter=7),
        PoissonIteration(scheme=PoissonOnly(n=12), tol=1e-9),
        FDPoisson(n=10, spline_degree=2),
    ],
    ids=["Newton", "user scheme", "preset"],
)
def test_hparams_rebuild_the_solver_through_jsonargparse(solver):
    jsonargparse = pytest.importorskip("jsonargparse")
    parser = jsonargparse.ArgumentParser(exit_on_error=False)
    parser.add_class_arguments(type(solver), "solver")
    config = parser.parse_object({"solver": solver.hparams["init_args"]})
    assert parser.instantiate(config).solver == solver


def test_a_scheme_is_set_from_the_command_line():
    jsonargparse = pytest.importorskip("jsonargparse")
    parser = jsonargparse.ArgumentParser(exit_on_error=False)
    parser.add_class_arguments(Newton, "solver")
    args = ["--solver.scheme", "Standard9", "--solver.scheme.n", "16"]
    solver = parser.instantiate(parser.parse_args(args)).solver
    assert solver == Newton(scheme=Standard9(n=16))


@pytest.mark.parametrize(
    ("iteration", "protocol"),
    [
        (Newton, iterations._JacobianScheme),
        (PoissonIteration, iterations._PoissonScheme),
        (Howard, iterations._JacobianScheme),
    ],
)
def test_requires_names_the_scheme_methods_the_iteration_is_typed_against(
    iteration, protocol
):
    # `requires` is the runtime check, the Protocol what pyright checks; rhs is in Scheme.
    typed = {name for name, _ in inspect.getmembers(protocol, inspect.isfunction)}
    assert {name for name in typed if not name.startswith("_")} == {
        "rhs",
        *iteration.requires,
    }
