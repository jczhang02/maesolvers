"""Projections: the local, nonlinear step of a least-squares splitting.

The splitting of Caboussat-Glowinski-Sorensen 2013, which Caboussat,
Leclercq and Peruso 2026 (arXiv 2604.27731, Section 2) solve with a Deep
Ritz network, writes ``F(D^2 u) = 0`` as ``D^2 u = P`` with ``F(P) = 0`` and
alternates two steps: ``P^n``, the matrix field closest to ``D^2 u^n`` that
satisfies the constraint, point by point (eq. (2.4)), and ``u^{n+1}``, the
function whose Hessian is closest to ``P^n`` in ``L^2`` (eq. (2.5)). A
projection part (ADR 0004) is the first step: a frozen dataclass whose
:meth:`Projection.__call__` maps Hessians at points to the constrained
matrices there. Its kernel, :func:`monge_ampere_projection`, lives in
:mod:`maesolvers.core.projections`, which the mixed finite elements of
Dean-Glowinski 2006 share, and is re-exported here. Everything here needs
numpy only.
"""

# No `from __future__ import annotations` in this module: jsonargparse reads the
# field types of the parts (ADR 0005); see maesolvers.classical.iterations.

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from maesolvers.core.problem import Problem
from maesolvers.core.projections import monge_ampere_projection
from maesolvers.core.solver import DeclaresForms

__all__ = ["MongeAmpereProjection", "Projection", "monge_ampere_projection"]


class Projection(DeclaresForms, ABC):
    """Base class of every projection part (ADR 0004).

    A subclass is decorated with ``@dataclass(frozen=True, kw_only=True)``;
    its fields are its hyperparameters, so a solver's
    :attr:`~maesolvers.core.solver.Solver.hparams` record it and jsonargparse
    builds it from a ``class_path`` (ADR 0005). It implements
    :meth:`__call__`, and overrides :meth:`supports` if it does not handle
    every problem. The projection decides which equation the splitting
    solves, ``det Q = f`` for :class:`MongeAmpereProjection`, so a
    projection that takes an equation form into account (ADR 0009) declares
    it in the class variable ``forms``
    (:class:`~maesolvers.core.solver.DeclaresForms`); without the
    declaration :meth:`supports` is False for problems with that form.
    """

    def supports(self, problem: Problem) -> bool:
        """Whether the projection handles the problem's equation; True by default.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return True

    @abstractmethod
    def __call__(self, hessians: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Return the constrained matrices closest to the Hessians, point by point.

        Parameters
        ----------
        hessians
            Shape ``(M, d, d)``: the Hessians of the current iterate.
        f
            Shape ``(M,)``: the right-hand side at the same points.

        Returns
        -------
        numpy.ndarray
            Shape ``(M, d, d)``.
        """


@dataclass(frozen=True, kw_only=True)
class MongeAmpereProjection(Projection):
    """The local step of the splitting for ``det D^2 u = f``: :func:`monge_ampere_projection`.

    The closest symmetric positive semidefinite matrix with determinant
    ``f``, in the Frobenius norm, at each point (Caboussat-Leclercq-Peruso
    2026, eq. (2.4) with Remark 1). The convex branch keeps the iterates
    convex in the sense of the constraint. 2D only, as the paper.
    """

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is 2D.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return problem.dim == 2

    def __call__(self, hessians: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Return :func:`monge_ampere_projection` of the Hessians.

        Parameters
        ----------
        hessians
            Shape ``(M, 2, 2)``.
        f
            Shape ``(M,)``, non-negative.

        Returns
        -------
        numpy.ndarray
            Shape ``(M, 2, 2)``.
        """
        return monge_ampere_projection(hessians, f)
