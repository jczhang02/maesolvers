"""Narrowing helpers shared by the tests: ``None`` out, the value in."""

from typing import TypeVar

from maesolvers import Dirichlet, Problem, Transport

T = TypeVar("T")


def present(value: T | None) -> T:
    """Return ``value`` after asserting that it is not None."""
    assert value is not None
    return value


def dirichlet_of(problem: Problem) -> Dirichlet:
    """Return the Dirichlet condition of ``problem``."""
    assert isinstance(problem.boundary, Dirichlet)
    return problem.boundary


def transport_of(problem: Problem) -> Transport:
    """Return the transport condition of ``problem``."""
    assert isinstance(problem.boundary, Transport)
    return problem.boundary
