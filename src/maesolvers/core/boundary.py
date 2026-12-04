"""Boundary conditions.

A problem carries exactly one boundary condition, an instance of one of the
types below; solvers declare which types they support.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

from maesolvers.core.domains import Domain, Field, GradientField


@dataclass(frozen=True)
class Dirichlet:
    """``u = g`` on the boundary of the domain.

    Parameters
    ----------
    g
        Boundary values, a :data:`Field`.
    """

    g: Field

    def __post_init__(self) -> None:
        if not callable(self.g):
            raise TypeError(
                f"Dirichlet.g must be callable, got {type(self.g).__name__}"
            )


@dataclass(frozen=True)
class Transport:
    """Second boundary value problem: ``grad u`` maps the domain onto ``target``.

    The source density is the problem's ``f`` and the target density is
    ``density``, uniform 1 on ``target`` when None, so the equation is
    ``det D^2 u = f / g(grad u)`` (``det D^2 u = f`` for the uniform
    density) and mass balance requires the integral of ``f`` over the domain
    to equal the integral of ``g`` over ``target``, its volume for the
    uniform density. The solution is unique up to an additive constant.
    A ``density`` gives the problem the equation form ``target_density``
    (ADR 0009), which a solver solves only if it declares it.

    Parameters
    ----------
    target
        The target set, a :class:`~maesolvers.core.domains.Domain` of the same
        dimension as the problem's domain.
    density
        The target density ``g``, a :data:`~maesolvers.core.domains.Field`
        positive on all of ``R^d``, not only on ``target``, because the
        iterates of ``grad u`` leave the target; None for the uniform
        density 1. Keyword-only.
    density_gradient
        ``grad g``, a :data:`~maesolvers.core.domains.GradientField` from
        points of shape ``(..., d)`` to gradients of shape ``(..., d)``, or
        None for central differences of ``density``
        (:func:`~maesolvers.core.transport.target_density_gradient`).
        Keyword-only; only with a ``density``.

    Raises
    ------
    TypeError
        If ``target`` is not a Domain, or ``density`` or
        ``density_gradient`` is neither callable nor None.
    ValueError
        If ``density_gradient`` is given without a ``density``.
    """

    target: Domain
    _: KW_ONLY
    density: Field | None = None
    density_gradient: GradientField | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target, Domain):
            raise TypeError(
                f"Transport.target must be a Domain, got {type(self.target).__name__}"
            )
        for name in ("density", "density_gradient"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(
                    f"Transport.{name} must be callable or None, "
                    f"got {type(value).__name__}"
                )
        if self.density is None and self.density_gradient is not None:
            raise ValueError(
                "Transport.density_gradient needs a density: the uniform density "
                "1 has the gradient 0"
            )


BoundaryCondition = Dirichlet | Transport
"""Any boundary condition a :class:`~maesolvers.core.problem.Problem` accepts."""
