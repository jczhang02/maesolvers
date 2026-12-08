"""Equation forms (ADR 0009): the target density on Transport and the forms gate.

Needs no extra: a neural solver refuses a form before it needs torch, so
these run in the CI leg without extras too. The training on a target
density is in test_target_density.py.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
import pytest
from density import (
    DENSITY,
    DENSITY_WITH_GRADIENT,
    SQUARE,
    UNIFORM,
    density,
    density_gradient,
    exact,
    exact_gradient,
    source,
)
from scipy.special import erfi

from maesolvers import (
    CATALOGUE,
    SOLVERS,
    T1,
    T12,
    Box,
    HausdorffLoss,
    Newton,
    Problem,
    Scheme,
    Solution,
    Solver,
    Trace,
    Transport,
    TransportICNN,
    UnsupportedProblemError,
)
from maesolvers.core import (
    EQUATION_FORMS,
    check_mass_balance,
    equation_forms,
    integrate,
    target_density_gradient,
)
from maesolvers.metrics import gradient_fd, shared_grid
from maesolvers.neural import Loss, NeuralSolver

# A solver and a loss of one's own, written as the guide writes them: they
# check only that the problem is a transport problem.


@dataclass(frozen=True, kw_only=True)
class _Returning(Solver):
    """A solver whose solve returns the exact solution, with the default supports."""

    def setup(self, problem):
        return None

    def run(self, problem, context, callbacks):
        return Trace(None, 0, True)

    def finalize(self, problem, context, state):
        return Solution(u=problem.exact)


@dataclass(frozen=True, kw_only=True)
class TransportOnly(_Returning):
    """A solver of its own that accepts every transport problem, as before ADR 0009."""

    def supports(self, problem):
        return isinstance(problem.boundary, Transport)


@dataclass(frozen=True, kw_only=True)
class TransportPenaltyLoss(Loss):
    """A loss of its own that accepts every transport problem, as the guide's."""

    def supports(self, problem):
        return isinstance(problem.boundary, Transport)

    def __call__(self, u, batch):
        raise AssertionError("not trained here")


def _neural(loss):
    preset = TransportICNN()
    return NeuralSolver(
        network=preset.network,
        loss=loss,
        sampler=preset.sampler,
        optimizer=preset.optimizer,
    )


# The test problem


def test_the_density_problem_solves_its_equation():
    points = shared_grid(SQUARE, 41)
    np.testing.assert_allclose(
        exact_gradient(points), gradient_fd(exact, points), atol=1e-9
    )
    hessian = np.stack(
        [gradient_fd(lambda x, i=i: exact_gradient(x)[..., i], points) for i in (0, 1)],
        axis=-2,
    )
    np.testing.assert_allclose(
        np.linalg.det(hessian) * density(exact_gradient(points)),
        source(points),
        rtol=1e-8,
    )
    assert np.linalg.eigvalsh(hessian).min() == pytest.approx(0.8, abs=1e-8)
    side = np.linspace(0.0, 1.0, 11)
    for axis in (0, 1):
        for value in (0.0, 1.0):
            x = np.insert(side[:, None], axis, value, axis=1)
            np.testing.assert_allclose(exact_gradient(x)[:, axis], value, atol=1e-15)


def test_the_forms_of_a_problem():
    assert frozenset({"target_density", "rhs_u", "rhs_gradient"}) == EQUATION_FORMS
    assert equation_forms(DENSITY) == {"target_density"}
    assert equation_forms(DENSITY_WITH_GRADIENT) == {"target_density"}
    assert equation_forms(UNIFORM) == frozenset()
    for problem in CATALOGUE.values():
        # T60 is the one catalogue problem whose f is an RHS of grad u, T15a
        # the one with a target density.
        expected = {"T60": {"rhs_gradient"}, "T15a": {"target_density"}}.get(
            problem.name, frozenset()
        )
        assert equation_forms(problem) == expected, problem.name


# Transport and its density


def test_transport_takes_the_density_by_keyword_and_checks_it():
    assert Transport(SQUARE) == Transport(SQUARE, density=None)
    assert Transport(SQUARE).density is None
    with pytest.raises(TypeError):
        Transport(SQUARE, density)  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(TypeError, match=r"Transport\.density must be callable"):
        Transport(SQUARE, density=2.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(
        TypeError, match=r"Transport\.density_gradient must be callable"
    ):
        Transport(SQUARE, density=density, density_gradient=1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="density_gradient needs a density"):
        Transport(SQUARE, density_gradient=density_gradient)


def test_the_density_gradient_is_given_central_differences_or_zero():
    points = np.random.default_rng(0).uniform(-1.5, 2.5, size=(50, 2))
    exact_slope = density_gradient(points)
    given = target_density_gradient(
        Transport(SQUARE, density=density, density_gradient=density_gradient), points
    )
    np.testing.assert_array_equal(given, exact_slope)
    central = target_density_gradient(Transport(SQUARE, density=density), points)
    np.testing.assert_allclose(central, exact_slope, rtol=1e-8, atol=1e-8)
    np.testing.assert_array_equal(
        target_density_gradient(Transport(SQUARE), points), np.zeros((50, 2))
    )
    wrong = Transport(SQUARE, density=density, density_gradient=density)
    with pytest.raises(ValueError, match="returned shape"):
        target_density_gradient(wrong, points)


def test_check_mass_balance_integrates_the_target_density():
    # Both sides are (int_0^1 exp(t^2 / 2) dt)^2 = (pi / 2) erfi(1 / sqrt 2)^2.
    mass = np.pi / 2 * erfi(1 / np.sqrt(2)) ** 2
    assert integrate(SQUARE, source) == pytest.approx(mass, rel=1e-12)
    assert integrate(SQUARE, density) == pytest.approx(mass, rel=1e-12)
    check_mass_balance(DENSITY)
    check_mass_balance(DENSITY_WITH_GRADIENT)
    doubled = dataclasses.replace(
        DENSITY, boundary=Transport(SQUARE, density=lambda y: 2.0 * density(y))
    )
    with pytest.raises(ValueError, match="the integral of the target density over"):
        check_mass_balance(doubled)
    with pytest.raises(ValueError, match="the target's volume 1"):
        check_mass_balance(UNIFORM)


# The gate on the presets


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_every_preset_but_transport_icnn_and_fdtransport_refuses_a_target_density(
    name,
):
    solver = SOLVERS[name]()
    if name in ("TransportICNN", "FDTransport"):
        assert solver.supports(DENSITY) and solver.supports(DENSITY_WITH_GRADIENT)
        assert solver.handled_forms() == {"target_density"}
        return
    assert not solver.supports(DENSITY)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        solver.solve(DENSITY)


def test_supports_true_means_check_raises_no_unsupported_problem_error():
    problems = [*CATALOGUE.values(), DENSITY]
    for name, cls in SOLVERS.items():
        solver = cls()
        for problem in problems:
            if not solver.supports(problem):
                continue
            try:
                solver.check(problem)
            except UnsupportedProblemError as error:
                pytest.fail(f"{name} supports {problem.name}, but check: {error}")
            except ImportError:  # a neural preset without the neural extra
                pass


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_forms_are_not_a_hyperparameter(name):
    assert "forms" not in SOLVERS[name]().hparams["init_args"]


# The gate on solvers and parts of one's own


def test_a_solver_of_ones_own_refuses_a_form_it_does_not_declare():
    solver = TransportOnly()
    assert solver.supports(T12) and not solver.supports(T1)
    assert solver.solve(T12).problem is T12
    assert not solver.supports(DENSITY)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        solver.check(DENSITY)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        solver.solve(DENSITY)


def test_a_loss_of_ones_own_refuses_a_form_it_does_not_declare():
    loss = TransportPenaltyLoss()
    assert loss.supports(T12) and not loss.supports(DENSITY)
    solver = _neural(loss)
    assert solver.supports(T12) and not solver.supports(DENSITY)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        solver.solve(DENSITY)


def test_a_check_that_skips_super_does_not_open_the_gate():
    @dataclass(frozen=True, kw_only=True)
    class Careless(TransportOnly):
        def check(self, problem):
            pass

    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        Careless().solve(DENSITY)


def test_a_declaration_counts_on_the_declaring_class_only():
    @dataclass(frozen=True, kw_only=True)
    class Declaring(TransportOnly):
        forms = ("target_density",)  # ty: ignore[invalid-assignment]

    @dataclass(frozen=True, kw_only=True)
    class Heir(Declaring):
        pass

    assert Declaring.forms == frozenset({"target_density"})  # a tuple, normalised
    assert Declaring().supports(DENSITY)
    Declaring().check(DENSITY)
    assert Heir.forms == {"target_density"}  # inherited, but not counted
    assert Heir().handled_forms() == frozenset()
    assert not Heir().supports(DENSITY) and Heir().supports(T12)


def test_a_subclass_of_hausdorff_loss_refuses_the_density_until_it_declares_it():
    @dataclass(frozen=True, kw_only=True)
    class Reweighted(HausdorffLoss):
        pass

    @dataclass(frozen=True, kw_only=True)
    class Declared(HausdorffLoss):
        forms = frozenset({"target_density"})

    assert HausdorffLoss().supports(DENSITY)
    assert Reweighted().supports(T12) and not Reweighted().supports(DENSITY)
    assert not _neural(Reweighted()).supports(DENSITY)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        _neural(Reweighted()).solve(DENSITY)
    assert Declared().supports(DENSITY) and _neural(Declared()).supports(DENSITY)


def test_a_supports_from_a_mixin_is_gated_too():
    class Accepting:
        def supports(self, problem):
            return True

    @dataclass(frozen=True, kw_only=True)
    class Mixed(Accepting, TransportOnly):
        pass

    assert Mixed().supports(T1)
    assert not Mixed().supports(DENSITY)


def test_the_default_supports_is_gated():
    @dataclass(frozen=True, kw_only=True)
    class ByClassVariables(_Returning):
        domains = (Box,)
        boundaries = (Transport,)

    assert ByClassVariables.supports is Solver.supports
    assert ByClassVariables().supports(UNIFORM)
    assert not ByClassVariables().supports(DENSITY)


def test_a_forms_declaration_is_checked_when_the_class_is_made():
    with pytest.raises(TypeError, match="must be a set of equation forms"):

        class Text(TransportOnly):
            forms = "target_density"  # ty: ignore[invalid-assignment]

    with pytest.raises(ValueError, match="'target-density'; the equation forms are"):

        class Typo(TransportOnly):
            forms = frozenset({"target-density"})

    with pytest.raises(TypeError, match="must be a method"):

        class Static(TransportOnly):
            supports = staticmethod(lambda problem: True)

    @dataclass(frozen=True, kw_only=True)
    class AsField(TransportOnly):
        forms: frozenset[str] = frozenset({"target_density"})  # ty: ignore[incompatible-attribute-override]

    with pytest.raises(TypeError, match="has a field forms"):
        AsField()


# A composed classical solver: its own forms, its scheme's and its start's


@dataclass(frozen=True, kw_only=True)
class _TransportScheme(Scheme):
    def supports(self, problem):
        return isinstance(problem.boundary, Transport)

    def discretize(self, problem):
        raise AssertionError("not solved here")

    def rhs(self, grid):
        raise AssertionError("not solved here")

    def solution(self, grid, v):
        raise AssertionError("not solved here")


@dataclass(frozen=True, kw_only=True)
class _DensityScheme(_TransportScheme):
    forms = frozenset({"target_density"})


@dataclass(frozen=True, kw_only=True)
class _DensityNewton(Newton):
    forms = frozenset({"target_density"})


@dataclass(frozen=True, kw_only=True)
class _PlainNewton(Newton):
    """A subclass of Newton, to which Newton's declaration does not pass."""


def test_an_iteration_handles_the_forms_of_its_class_its_scheme_and_its_start():
    scheme, plain = _DensityScheme(), _TransportScheme()
    assert scheme.supports(DENSITY) and not plain.supports(DENSITY)
    assert Newton(scheme=scheme).supports(DENSITY)  # Newton declares it (#99)
    assert not _PlainNewton(scheme=scheme).supports(DENSITY)
    assert _DensityNewton(scheme=scheme).supports(DENSITY)
    assert not _DensityNewton(scheme=plain).supports(DENSITY)
    assert _DensityNewton(scheme=plain).supports(T12)
    declared_start = _DensityNewton(scheme=scheme)
    assert _DensityNewton(scheme=scheme, start=declared_start).supports(DENSITY)
    plain_start = _PlainNewton(scheme=scheme)
    composed = _DensityNewton(scheme=scheme, start=plain_start)
    assert composed.handled_forms() == frozenset()
    assert not composed.supports(DENSITY)
    with pytest.raises(UnsupportedProblemError, match="form target_density"):
        composed.solve(DENSITY)


def test_a_scheme_without_supports_stays_abstract():
    @dataclass(frozen=True, kw_only=True)
    class Partial(Scheme):
        def discretize(self, problem):
            return None

        def rhs(self, grid):
            return np.zeros(0)

        def solution(self, grid, v):
            raise AssertionError

    with pytest.raises(TypeError, match="abstract"):
        Partial()  # ty: ignore[abstract-class-instantiation]


def test_a_problem_keeps_the_source_density_as_its_f():
    assert isinstance(DENSITY, Problem) and DENSITY.f is source
    assert DENSITY.boundary == Transport(SQUARE, density=density)
