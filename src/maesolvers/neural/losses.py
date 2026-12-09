"""Losses: the part of a neural solver that the training minimises.

A loss part (ADR 0004) is a frozen dataclass of weights whose
:meth:`Loss.__call__` returns the loss terms of a module on a :class:`Batch`,
the collocation points with the data there. The terms are built from the
pure kernels of :mod:`maesolvers.neural.functional`.

This module imports torch only inside ``__call__``, so the parts can be
configured, compared and recorded without the ``neural`` extra.
"""

# No `from __future__ import annotations` in this module: jsonargparse reads the
# field types of the parts (ADR 0005); see maesolvers.classical.iterations.

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from maesolvers.core._params import boolean, integer, nonnegative, positive
from maesolvers.core.boundary import Dirichlet, Transport
from maesolvers.core.domains import Domain, Field, GradientField
from maesolvers.core.problem import RHS, Problem
from maesolvers.core.solver import DeclaresForms

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Batch:
    """The collocation points of a solve and the problem's data there, as tensors.

    All in float64 and on one device: the training device during training,
    the CPU when the solver evaluates the trained network's loss terms.

    Parameters
    ----------
    interior
        Shape ``(M, d)``: the interior collocation points.
    f
        Shape ``(M,)``: the right-hand side at ``interior``; NaN when the
        problem's ``f`` is an :class:`~maesolvers.core.problem.RHS`, which
        depends on ``u`` and is evaluated from ``rhs`` instead.
    boundary
        Shape ``(K, d)``: the boundary collocation points.
    g
        Shape ``(K,)``: the Dirichlet data at ``boundary``; None for a
        problem with another boundary condition, so that a loss that reads
        it there fails instead of fitting made-up data.
    f_boundary
        Shape ``(K,)``: the right-hand side at ``boundary``, for a loss that
        also evaluates the equation there; NaN for an ``RHS``, as ``f``.
    target
        The target set of a
        :class:`~maesolvers.core.boundary.Transport` problem, for a loss on
        the transport condition (with
        :func:`maesolvers.neural.functional.signed_distance`); None for
        another boundary condition. Not a tensor: :meth:`to` leaves it as it
        is.
    target_boundary
        Shape ``(J, d)``: points on the boundary of the target set, for a
        loss that compares the image of the boundary with it
        (:class:`HausdorffLoss`); None when the sampler drew none.
    hessian_target
        Shape ``(M, d, d)``: the matrix field a least-squares splitting fits
        the Hessian to at ``interior`` (:class:`RitzLoss`); None outside a
        splitting.
    weights
        Shape ``(M,)``: quadrature weights of ``interior``, for a loss that
        takes a weighted sum instead of the mean (after an adaptive
        resampling, :class:`~maesolvers.neural.samplers.VoronoiResampler`);
        None for the plain mean.
    density
        The target density ``g`` of a
        :class:`~maesolvers.core.boundary.Transport` problem, the numpy
        :data:`~maesolvers.core.domains.Field` ``Transport.density``, for a
        loss that puts ``g(grad u)`` into its residual through
        :func:`maesolvers.neural.functional.linearised`; None for the
        uniform density 1 and for another boundary condition. Not a tensor.
    density_gradient
        ``grad g``, the numpy
        :data:`~maesolvers.core.domains.GradientField` from points of shape
        ``(..., d)`` to gradients of shape ``(..., d)``:
        ``Transport.density_gradient``, or central differences of
        ``density`` without one
        (:func:`~maesolvers.core.transport.target_density_gradient`); None
        when ``density`` is None. Not a tensor.
    frozen
        Tensors by name that a loss's :meth:`Loss.prepare` computed from an
        earlier state of the network and holds fixed over the steps until it
        computes them again, such as the coefficients of a linearised
        equation (:class:`CordesLoss`); None until a loss sets them, and in
        the batch the solver builds to report the trained network's loss.
    rhs
        The problem's :class:`~maesolvers.core.problem.RHS`
        ``F(x, u, grad u)``, for a loss that declares its forms and
        evaluates it at every evaluation through
        :func:`maesolvers.neural.functional.rhs_values`; None for a
        right-hand side of ``x`` alone. Not a tensor.
    """

    interior: "torch.Tensor"
    f: "torch.Tensor"
    boundary: "torch.Tensor"
    g: "torch.Tensor | None"
    f_boundary: "torch.Tensor"
    target: "Domain | None" = None
    target_boundary: "torch.Tensor | None" = None
    hessian_target: "torch.Tensor | None" = None
    weights: "torch.Tensor | None" = None
    density: "Field | None" = None
    density_gradient: "GradientField | None" = None
    frozen: "Mapping[str, torch.Tensor] | None" = None
    rhs: "RHS | None" = None

    def to(self, device: "torch.device | str") -> "Batch":
        """Return the batch with every tensor on ``device``; the other fields stay.

        The tensors of ``frozen`` move too.

        Parameters
        ----------
        device
            The device, as torch takes it: ``"cpu"``, ``"cuda:0"``, a
            ``torch.device``.

        Returns
        -------
        Batch
        """
        import torch

        moved: dict[str, object] = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                moved[field.name] = value.to(device)
            elif isinstance(value, Mapping):
                moved[field.name] = {k: v.to(device) for k, v in value.items()}
        return dataclasses.replace(self, **moved)


class Loss(DeclaresForms, ABC):
    """Base class of every loss part (ADR 0004).

    A subclass is decorated with ``@dataclass(frozen=True, kw_only=True)``;
    its fields are its weights, so a solver's
    :attr:`~maesolvers.core.solver.Solver.hparams` record it and jsonargparse
    builds it from a ``class_path`` (ADR 0005). It implements
    :meth:`__call__`, and overrides :meth:`supports` if it does not handle
    every Dirichlet problem, or if it handles another boundary condition,
    and :meth:`prepare` if its terms depend on an earlier state of the
    network, as a linearisation does.
    A loss whose residual takes an equation form into account (ADR 0009),
    such as a target density (``batch.density``), declares it in the class
    variable ``forms`` (:class:`~maesolvers.core.solver.DeclaresForms`):
    a :class:`~maesolvers.neural.solver.NeuralSolver` handles the forms its
    loss declares, and without the declaration :meth:`supports` is False
    for problems with that form.
    """

    def prepare(self, u: "torch.nn.Module", batch: Batch, step: int) -> Batch:
        """Return the batch that training step ``step`` evaluates the loss on.

        The training loop calls it at the start of every step, before the
        first evaluation of the loss, with the network at the parameters the
        step starts from; the step's evaluations, all of an optimizer's line
        search included, see the batch it returns, and so does every later
        step until a call returns another. A loss whose terms depend on an
        earlier state of the network computes that state here and returns it
        in :attr:`Batch.frozen`, on the batch's device. The default returns
        ``batch`` itself, so a loss that does not override it trains as it
        would without the call.

        Parameters
        ----------
        u
            The module being trained, at the parameters the step starts from.
        batch
            The batch of the previous step, or the one a solver that
            resamples (:class:`~maesolvers.neural.splitting.SplittingSolver`)
            put in its place at the start of this step; for step 0, the
            solver's batch, with ``frozen`` None.
        step
            The number of steps that have updated the parameters so far: 0
            for the first step.

        Returns
        -------
        Batch
        """
        return batch

    def supports(self, problem: Problem) -> bool:
        """Whether the loss is a valid objective for the problem.

        A :class:`Batch` carries Dirichlet data only, so by default a loss
        supports exactly the problems with a
        :class:`~maesolvers.core.boundary.Dirichlet` boundary condition. A
        loss for another condition overrides this, and must not read
        ``batch.g``, which is None there; a loss for
        :class:`~maesolvers.core.boundary.Transport` reads ``batch.target``.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return isinstance(problem.boundary, Dirichlet)

    @abstractmethod
    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return the loss terms of ``u`` on the batch.

        Parameters
        ----------
        u
            The module being trained, mapping ``(M, d)`` to ``(M,)``.
        batch
            The collocation points and the data there.

        Returns
        -------
        dict
            Scalar tensors by name. ``"loss"`` is what the training minimises;
            every term is logged after each step under its name (ADR 0008).
        """


@dataclass(frozen=True, kw_only=True)
class PenaltyLoss(Loss):
    """The equation residual plus penalties on non-convexity and on the boundary misfit.

    The loss of Nystrom-Vestberg 2023 (Section 3) is

        E = sum_j (det D^2 u(x_j) - f(x_j))^2
            + C (1/M) sum_j (min(0, u_xx(x_j))^2 + min(0, u_yy(x_j))^2)
            + B (1/K) sum_k (u(y_k) - g(y_k))^2

    over the interior points ``x_j`` and the boundary points ``y_k``, with
    ``C = convexity_weight`` and ``B = boundary_weight``. The penalty MLP
    (eqs. (3.3) to (3.5)) has ``C > 0`` and ``B = 0``, its ansatz meeting
    the boundary condition by itself; the input convex network (eq. (3.8))
    has ``C = 0``, being convex by construction, and ``B > 0``. The
    equation term is a sum, not a mean, as the paper prints it. With
    ``equation_at_boundary`` the sum also runs over the boundary points
    ``y_k``, as in the paper's Example 4.2; the convexity term stays a mean
    over the interior points. The terms are logged as ``equation``,
    ``convexity`` and, when ``B > 0``, ``boundary``.

    The loss declares the equation forms ``rhs_u`` and ``rhs_gradient``
    (ADR 0009). For a problem whose ``f`` is an
    :class:`~maesolvers.core.problem.RHS` the equation term has
    ``F(x_j, u(x_j), grad u(x_j))`` for ``f(x_j)``, at every point of the
    sum, with ``u`` and ``grad u`` from the pass that computes the Hessian
    (:func:`~maesolvers.neural.functional.derivatives`) and ``F`` evaluated
    at every evaluation of the loss
    (:func:`~maesolvers.neural.functional.rhs_values`): its torch version
    when the RHS has one, else its linearisation at the detached current
    values, exact in value and in the first derivative in the network's
    parameters. A subclass handles the forms only if it declares them
    itself.

    Parameters
    ----------
    convexity_weight
        ``C``, at least 0 (``1e4`` for the penalty MLP); with 0 no penalty.
    boundary_weight
        ``B``, at least 0 (100 for the input convex network); with 0 no
        boundary term. With ``B > 0`` the sampler must give boundary points.
    equation_at_boundary
        Whether the equation term also sums over the boundary points. Then
        the sampler must give boundary points.

    Raises
    ------
    TypeError, ValueError
        On construction, for a weight that is not a real number, negative or
        not finite, or an ``equation_at_boundary`` that is not a bool.
    ValueError
        When called with ``B > 0`` or ``equation_at_boundary`` on a batch
        without boundary points, so at the first training step, before any
        update, or with ``B > 0`` without Dirichlet data.
    """

    forms = frozenset({"rhs_u", "rhs_gradient"})

    convexity_weight: float = 1e4
    boundary_weight: float = 0.0
    equation_at_boundary: bool = False

    def __post_init__(self) -> None:
        for name in ("convexity_weight", "boundary_weight"):
            object.__setattr__(self, name, nonnegative(name, getattr(self, name)))
        object.__setattr__(
            self,
            "equation_at_boundary",
            boolean("equation_at_boundary", self.equation_at_boundary),
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is Dirichlet, and 2D when the penalty is on.

        The diagonal penalty implies convexity only in 2D (see
        :func:`~maesolvers.neural.functional.diagonal_convexity_penalty`).

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return super().supports(problem) and (
            self.convexity_weight == 0.0 or problem.dim == 2
        )

    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return ``loss``, ``equation``, ``convexity`` and, if weighted, ``boundary``.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The collocation points and the data there.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If ``boundary_weight > 0`` or ``equation_at_boundary`` and the
            batch has no boundary points, or if ``boundary_weight > 0`` and
            the batch has no Dirichlet data (``batch.g`` is None).
        """
        import torch

        from maesolvers.neural import functional

        for flag, wanted in (
            ("boundary_weight > 0", self.boundary_weight > 0.0),
            ("equation_at_boundary", self.equation_at_boundary),
        ):
            if wanted and batch.boundary.shape[0] == 0:
                raise ValueError(
                    f"PenaltyLoss has {flag} but the sampler gave no boundary points"
                )
        points, f = batch.interior, batch.f
        if self.equation_at_boundary:
            points = torch.cat([points, batch.boundary])
            f = torch.cat([f, batch.f_boundary])
        if batch.rhs is None:
            hess = functional.hessian(u, points)
        else:
            values, gradient, hess = functional.derivatives(u, points)
            f = functional.rhs_values(batch.rhs, points, values, gradient)
        interior = hess[: batch.interior.shape[0]]
        terms = {
            "equation": functional.monge_ampere_residual(hess, f).pow(2).sum(),
            "convexity": functional.diagonal_convexity_penalty(interior),
        }
        loss = terms["equation"] + self.convexity_weight * terms["convexity"]
        if self.boundary_weight > 0.0:
            if batch.g is None:
                raise ValueError(
                    "PenaltyLoss has boundary_weight > 0 but the batch has no "
                    "Dirichlet data"
                )
            terms["boundary"] = functional.mean_squared_misfit(
                u(batch.boundary), batch.g
            )
            loss = loss + self.boundary_weight * terms["boundary"]
        return {"loss": loss, **terms}


@dataclass(frozen=True, kw_only=True)
class PINNLoss(Loss):
    """The weighted mean squared residual plus the mean squared boundary misfit.

    The loss of a physics-informed network with the boundary condition as a
    penalty, as Hu-Jin-Li 2025 print it (Section 3.2, eqs. (3.4), (3.6) and
    (3.7))::

        E = lambda (1/M) sum_j (det D^2 u(x_j) - f(x_j))^2
            + B (1/K) sum_k (u(y_k) - g(y_k))^2

    over the interior points ``x_j`` and the boundary points ``y_k``, with
    ``lambda = equation_weight`` and ``B = boundary_weight``; the paper has
    ``B = 1`` and ``lambda = 1e-5`` (Table 4.1). Both terms are means, unlike
    :class:`PenaltyLoss`, whose equation term is a sum. The terms are logged
    as ``equation`` and ``boundary``, unweighted.

    Parameters
    ----------
    equation_weight
        ``lambda``, positive.
    boundary_weight
        ``B``, positive: with no ansatz to meet the boundary condition, this
        term alone imposes it.

    Raises
    ------
    TypeError, ValueError
        On construction, for a weight that is not a positive real.
    ValueError
        When called on a batch without boundary points or without Dirichlet
        data, so at the first training step, before any update.
    """

    equation_weight: float = 1.0
    boundary_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("equation_weight", "boundary_weight"):
            object.__setattr__(self, name, positive(name, getattr(self, name)))

    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return ``loss``, ``equation`` and ``boundary``.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The collocation points and the data there.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If the batch has no boundary points or no Dirichlet data
            (``batch.g`` is None).
        """
        from maesolvers.neural import functional

        if batch.boundary.shape[0] == 0 or batch.g is None:
            raise ValueError(
                "PINNLoss needs boundary points with Dirichlet data; the sampler "
                "gave no boundary points or the problem is not Dirichlet"
            )
        hess = functional.hessian(u, batch.interior)
        terms = {
            "equation": functional.monge_ampere_residual(hess, batch.f).pow(2).mean(),
            "boundary": functional.mean_squared_misfit(u(batch.boundary), batch.g),
        }
        loss = (
            self.equation_weight * terms["equation"]
            + self.boundary_weight * terms["boundary"]
        )
        return {"loss": loss, **terms}


@dataclass(frozen=True, kw_only=True)
class HausdorffLoss(Loss):
    """The equation residual plus a Hausdorff-type distance between ``grad u(dX)`` and ``dY``.

    The loss of Caboussat-Peruso 2025 (Section 3.3) for a
    :class:`~maesolvers.core.boundary.Transport` problem, the map ``grad u``
    of the domain ``X`` onto the target set ``Y``::

        E = (1/M) sum_j (det D^2 u(x_j) - f(x_j) / g(grad u(x_j)))^2
            + C [ (1/K) sum_k min_l |grad u(y_k) - t_l|^2
                + (1/L) sum_l min_k |grad u(y_k) - t_l|^2 ]

    over the interior points ``x_j``, the boundary points ``y_k`` of ``X``
    and the points ``t_l`` on the boundary of ``Y``, with
    ``C = boundary_weight`` and ``g`` the target density. The first term is
    the paper's ``E_PDE`` for its equation ``det D^2 u = f / g(grad u)``,
    eq. (3.3); the bracket is eq. (3.4), the discrete form of the condition
    ``grad u(dX) = dY`` through the Hausdorff distance: its first sum keeps
    the image of each boundary point near ``dY`` (the paper's injectivity
    term), its second leaves no point of ``dY`` far from the image
    (surjectivity). Both terms are means, as the paper prints them. The
    terms are logged as ``equation``, ``into`` (the first sum) and ``onto``
    (the second); the squared distances come from
    :func:`~maesolvers.neural.functional.nearest_squared_distances`.

    The loss declares the equation form ``target_density`` (ADR 0009). For
    the uniform density, ``Transport.density`` None, the residual is
    ``det D^2 u - f``. For a ``Transport.density``, a numpy function,
    ``g(grad u)`` enters through its linearisation at the detached current
    ``grad u`` (:func:`~maesolvers.neural.functional.linearised`), rebuilt
    at every evaluation of the loss: exact in value and in the first
    derivative in the network's parameters, which is all the optimizers
    use. A subclass handles the density only if it declares
    ``forms = frozenset({"target_density"})`` itself.

    Parameters
    ----------
    boundary_weight
        ``C``, positive (1 in the paper): with no other boundary condition,
        this term alone imposes the transport condition.

    Raises
    ------
    TypeError, ValueError
        On construction, for a weight that is not a positive real.
    ValueError
        When called on a batch without boundary points or without target
        boundary points (the sampler must draw both, as
        :class:`~maesolvers.neural.samplers.TransportSampler` does), so at
        the first training step, or on a batch with a ``density`` and no
        ``density_gradient``.
    """

    forms = frozenset({"target_density"})

    boundary_weight: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "boundary_weight", positive("boundary_weight", self.boundary_weight)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is a transport problem.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return isinstance(problem.boundary, Transport)

    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return ``loss``, ``equation``, ``into`` and ``onto``.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The collocation points, the data there and the target boundary
            points.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If the batch has no boundary points or no target boundary points,
            or a ``density`` without a ``density_gradient``.
        """
        from maesolvers.neural import functional

        target = batch.target_boundary
        if batch.boundary.shape[0] == 0 or target is None:
            raise ValueError(
                "HausdorffLoss needs boundary points and target boundary points; "
                "use a sampler that draws both, such as TransportSampler"
            )
        hess = functional.hessian(u, batch.interior)
        f = batch.f
        if batch.density is not None:
            if batch.density_gradient is None:
                raise ValueError(
                    "HausdorffLoss needs batch.density_gradient with a density; "
                    "pass target_density_gradient for central differences"
                )
            transported = functional.gradient(u, batch.interior)
            density = functional.linearised(
                batch.density, batch.density_gradient, transported
            )
            f = f / density
        image = functional.gradient(u, batch.boundary)
        into, onto = functional.nearest_squared_distances(image, target)
        terms = {
            "equation": functional.monge_ampere_residual(hess, f).pow(2).mean(),
            "into": into.mean(),
            "onto": onto.mean(),
        }
        loss = terms["equation"] + self.boundary_weight * (
            terms["into"] + terms["onto"]
        )
        return {"loss": loss, **terms}


@dataclass(frozen=True, kw_only=True)
class CordesLoss(Loss):
    """The Cordes loss of a Newton linearisation: C-PINN for ``det D^2 u = f``.

    Hu, Jin and Li 2026 (arXiv 2604.25606v2), Section 3.2, eq. (3.7). The
    training is a dual loop on the shared training loop: a warm-up, then
    Newton linearisations, each held fixed for ``newton_steps`` steps. In
    linearisation ``k`` the coefficients are frozen at the network
    ``u_k`` of the step that starts it,

        A_k = cof(D^2 u_k),   f_k = f - det(D^2 u_k) + A_k : D^2 u_k,

    the Newton step ``det(D^2 u_k) - f + A_k : (D^2 u - D^2 u_k) = 0``
    written as the linear equation ``A_k : D^2 u = f_k`` (eqs. (3.5),
    (3.6)), and the loss is the mean over the interior points ``x_j`` of
    the squared residual of that equation, scaled by the Cordes multiplier
    (:func:`~maesolvers.neural.functional.cordes_weight`):

        L = (1/M) sum_j | w_j (A_k(x_j) : D^2 u(x_j) - f_k(x_j)) |^2,
        w_j = tr(A_k) / (tr(A_k^2) + delta)   at x_j.

    The paper's warm-up ("Global Warm-up (C-PINN)", Figure 3.2) is not
    specified; here it is the same loss with ``A = I`` and the right-hand
    side ``d f^(1/d)``, the Poisson equation ``laplace u = d f^(1/d)``,
    which a paraboloid with ``det D^2 u = f`` solves, so that the first
    linearisation starts from a network near a convex function. With
    ``warmup_steps = 0`` the first linearisation is at the initial network.

    Steps count the updates of the parameters (:meth:`Loss.prepare`), so
    the schedule is the same under any optimizer: the warm-up takes steps
    ``0`` to ``warmup_steps - 1``, and linearisation ``k = 1, 2, ...``
    takes the ``newton_steps`` steps from ``warmup_steps + (k - 1)
    newton_steps``. The coefficients live in :attr:`Batch.frozen`, under
    ``coefficients`` (``A_k``), ``source`` (``f_k``, not to be confused
    with :attr:`Batch.rhs`, the problem's right-hand side) and ``weight``
    (the multiplier ``w``); called on a batch without them, as when the
    solver reports the trained network's loss terms, the loss linearises at
    the network itself, where ``A : D^2 u - f_k = det D^2 u - f``: it is
    then the weighted residual of the Monge-Ampere equation, not the loss
    of the last step. The terms are logged as ``loss`` and ``equation``,
    the plain mean squared residual ``(1/M) sum_j (det D^2 u(x_j) -
    f(x_j))^2`` of the network, which the training does not minimise
    directly.

    A training that replaces its batch through the training loop's
    ``refresh``, as :class:`~maesolvers.neural.splitting.SplittingSolver`
    does, gets a fresh batch with ``frozen`` None, which :meth:`prepare`
    returns unchanged until the next linearisation; until then every
    evaluation linearises at the current network, in the warm-up too. The
    frozen tensors are not carried over: they belong to the old collocation
    points and cannot be moved to the new ones. ``CPINN`` does not refresh.

    The loss reads no boundary data: the network must meet the boundary
    condition itself, as
    :class:`~maesolvers.neural.networks.TransfiniteDirichlet` does.

    Parameters
    ----------
    warmup_steps
        Steps of the warm-up, at least 0 (1000: inferred from the paper's
        Table 4.8, which gives no number; ``docs/methods/c_pinn.md``).
    newton_steps
        Steps per linearisation, at least 1 (1000, inferred the same way).
    delta
        Added to ``tr(A^2)`` in the multiplier, positive; the paper calls
        it "a small threshold ensuring numerical stability" and gives no
        value.

    Raises
    ------
    TypeError, ValueError
        On construction, for a step count that is not an integer or is out
        of range, or a ``delta`` that is not a positive real.
    """

    warmup_steps: int = 1000
    newton_steps: int = 1000
    delta: float = 1e-8

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "warmup_steps", integer("warmup_steps", self.warmup_steps, 0)
        )
        object.__setattr__(
            self, "newton_steps", integer("newton_steps", self.newton_steps, 1)
        )
        object.__setattr__(self, "delta", positive("delta", self.delta))

    def linearisation(self, step: int) -> int:
        """Which linearisation a training step belongs to: 0 for the warm-up.

        Parameters
        ----------
        step
            The number of steps that updated the parameters before it, at
            least 0.

        Returns
        -------
        int
            0 during the warm-up, else ``k`` for linearisation ``k``.
        """
        if step < self.warmup_steps:
            return 0
        return (step - self.warmup_steps) // self.newton_steps + 1

    def prepare(self, u: "torch.nn.Module", batch: Batch, step: int) -> Batch:
        """Freeze the warm-up's coefficients at step 0, a linearisation's at its first step.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The batch of the previous step.
        step
            The number of steps that updated the parameters so far.

        Returns
        -------
        Batch
            With new coefficients in ``frozen`` at the first step of the
            warm-up and of every linearisation; ``batch`` itself otherwise.
        """
        from maesolvers.neural import functional

        if step == 0 and self.warmup_steps > 0:
            return dataclasses.replace(batch, frozen=self._poisson(batch))
        since = step - self.warmup_steps
        if since >= 0 and since % self.newton_steps == 0:
            hess = functional.hessian(u, batch.interior, create_graph=False)
            frozen = self._linearised(hess.detach(), batch.f)
            return dataclasses.replace(batch, frozen=frozen)
        return batch

    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return ``loss`` and ``equation``.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The collocation points and the data there, with the frozen
            coefficients if :meth:`prepare` set them.

        Returns
        -------
        dict
        """
        from maesolvers.neural import functional

        hess = functional.hessian(u, batch.interior)
        frozen = batch.frozen
        if frozen is None:
            frozen = self._linearised(hess.detach(), batch.f)
        linear = (frozen["coefficients"] * hess).sum(dim=(-2, -1)) - frozen["source"]
        return {
            "loss": (frozen["weight"] * linear).pow(2).mean(),
            "equation": functional.monge_ampere_residual(hess, batch.f).pow(2).mean(),
        }

    def _frozen(
        self, coefficients: "torch.Tensor", source: "torch.Tensor"
    ) -> "dict[str, torch.Tensor]":
        """Name the coefficients, the right-hand side and their Cordes multiplier."""
        from maesolvers.neural import functional

        weight = functional.cordes_weight(coefficients, self.delta)
        return {"coefficients": coefficients, "source": source, "weight": weight}

    def _poisson(self, batch: Batch) -> "dict[str, torch.Tensor]":
        """Return the warm-up's coefficients: ``A = I``, right-hand side ``d f^(1/d)``."""
        import torch

        points, dim = batch.interior.shape
        eye = torch.eye(dim, dtype=batch.f.dtype, device=batch.f.device)
        source = dim * batch.f.clamp(min=0.0).pow(1.0 / dim)
        return self._frozen(eye.expand(points, dim, dim).clone(), source)

    def _linearised(
        self, hess: "torch.Tensor", f: "torch.Tensor"
    ) -> "dict[str, torch.Tensor]":
        """Return eq. (3.6) at the Hessians ``hess`` of the frozen network."""
        import torch

        from maesolvers.neural import functional

        coefficients = functional.cofactor(hess)
        source = f - torch.linalg.det(hess) + (coefficients * hess).sum(dim=(-2, -1))
        return self._frozen(coefficients, source)


def _boundary_terms(
    u: "torch.nn.Module", batch: Batch, name: str
) -> "dict[str, torch.Tensor]":
    """Return the boundary terms of a Ritz loss: the Dirichlet misfit or the transport terms.

    For Dirichlet data the mean squared misfit, logged as ``boundary``; for a
    transport problem the two halves of the Hausdorff-type distance of
    Caboussat-Peruso 2025, eq. (3.4), logged as ``into`` and ``onto``.
    """
    from maesolvers.neural import functional

    if batch.boundary.shape[0] == 0:
        raise ValueError(f"{name} needs boundary points; the sampler gave none")
    if batch.g is not None:
        return {"boundary": functional.mean_squared_misfit(u(batch.boundary), batch.g)}
    if batch.target is None or batch.target_boundary is None:
        raise ValueError(
            f"{name} needs Dirichlet data, or a transport target with points on "
            "its boundary (a sampler such as TransportSampler)"
        )
    image = functional.gradient(u, batch.boundary)
    into, onto = functional.nearest_squared_distances(image, batch.target_boundary)
    return {"into": into.mean(), "onto": onto.mean()}


def _boundary_supports(problem: Problem) -> bool:
    """Dirichlet or Transport: the boundary conditions of :func:`_boundary_terms`."""
    return isinstance(problem.boundary, (Dirichlet, Transport))


@dataclass(frozen=True, kw_only=True)
class RitzLoss(Loss):
    """The Deep Ritz loss of the linear step of a least-squares splitting.

    Caboussat-Leclercq-Peruso 2026 (arXiv 2604.27731), eq. (4.1) and its
    Monte Carlo form: the Hessian of ``u`` fitted to the matrix field ``P``
    of the splitting (``batch.hessian_target``) in the Frobenius norm, plus
    ``C`` times a boundary term::

        E = sum_j w_j |D^2 u(x_j) - P(x_j)|^2 + C B(u)

    with the weights ``w_j = 1/M`` of the mean over the ``M`` interior
    points, or ``batch.weights`` after an adaptive resampling (the paper's
    ``L~_PDE``). ``B`` is the mean squared misfit ``u - g`` at the boundary
    points for a Dirichlet problem (``L_BC``), and for a transport problem
    the Hausdorff-type distance between ``grad u`` of the boundary points
    and the target's boundary points, the two sums of eq. (4.3), as in
    :class:`HausdorffLoss`. The terms are logged as ``hessian`` and
    ``boundary``, or ``into`` and ``onto``.

    Parameters
    ----------
    boundary_weight
        ``C``, positive: the paper's ``lambda``. The default, 100, which the
        preset :class:`~maesolvers.neural.DeepRitzSplitting` keeps, is our
        reading of Section 6.1, whose ``lambda = 100`` may set the weight of
        the PINN it compares with alone; Section 6.4 sets ``lambda = 1000``
        for the same loss on Pucci's equation. The reading was fixed before
        the runs, and ``benchmarks/deep_ritz_splitting.md``, Finding 3,
        records what 1000 and 10000 give (#186).

    Raises
    ------
    TypeError, ValueError
        On construction, for a weight that is not a positive real.
    ValueError
        When called on a batch without ``hessian_target``, without boundary
        points, or with neither Dirichlet data nor target boundary points.
    """

    boundary_weight: float = 100.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "boundary_weight", positive("boundary_weight", self.boundary_weight)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is Dirichlet or Transport.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return _boundary_supports(problem)

    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return ``loss``, ``hessian`` and the boundary terms.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The collocation points, the data there and ``hessian_target``.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If the batch has no ``hessian_target``, or lacks what the boundary
            term needs.
        """
        from maesolvers.neural import functional

        if batch.hessian_target is None:
            raise ValueError(
                "RitzLoss fits the Hessian to batch.hessian_target, which only a "
                "splitting solver sets"
            )
        hess = functional.hessian(u, batch.interior)
        density = (hess - batch.hessian_target).pow(2).sum(dim=(-2, -1))
        weights = batch.weights
        fit = density.mean() if weights is None else (weights * density).sum()
        terms = {"hessian": fit, **_boundary_terms(u, batch, "RitzLoss")}
        boundary = sum(value for name, value in terms.items() if name != "hessian")
        return {"loss": fit + self.boundary_weight * boundary, **terms}


@dataclass(frozen=True, kw_only=True)
class PoissonRitzLoss(Loss):
    """The Deep Ritz energy of the Poisson start of a splitting: ``Delta u = d f^(1/d)``.

    Caboussat-Leclercq-Peruso 2026, eq. (2.6) and Section 5: the splitting
    starts from the solution of ``Delta u_0 = 2 sqrt f`` (in 2D), which is
    exact where the two eigenvalues of ``D^2 u`` agree, trained by the Deep
    Ritz method. The energy is the mean over the interior points of
    ``|grad u|^2 / 2 + d f^(1/d) u``, whose minimiser solves the equation,
    plus ``C`` times the mean squared misfit to the Dirichlet data at the
    boundary points, the same boundary penalty as :class:`RitzLoss`. In
    ``d`` dimensions the right-hand side is ``d f^(1/d)``, ``2 sqrt f`` in
    2D. The terms are logged as ``energy`` and ``boundary``.

    Parameters
    ----------
    boundary_weight
        ``C``, positive.

    Raises
    ------
    TypeError, ValueError
        On construction, for a weight that is not a positive real.
    ValueError
        When called on a batch without boundary points or Dirichlet data.
    """

    boundary_weight: float = 100.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "boundary_weight", positive("boundary_weight", self.boundary_weight)
        )

    def __call__(self, u: "torch.nn.Module", batch: Batch) -> "dict[str, torch.Tensor]":
        """Return ``loss``, ``energy`` and ``boundary``.

        Parameters
        ----------
        u
            The module being trained.
        batch
            The collocation points and the data there.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If the batch has no boundary points or no Dirichlet data.
        """
        from maesolvers.neural import functional

        if batch.g is None:
            raise ValueError("PoissonRitzLoss needs Dirichlet data")
        dim = batch.interior.shape[-1]
        x = batch.interior
        values = u(x)
        grad = functional.gradient(u, x)
        source = dim * batch.f.pow(1.0 / dim)
        energy = (0.5 * grad.pow(2).sum(dim=-1) + source * values).mean()
        terms = {"energy": energy, **_boundary_terms(u, batch, "PoissonRitzLoss")}
        return {"loss": energy + self.boundary_weight * terms["boundary"], **terms}
