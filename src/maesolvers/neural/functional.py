"""Pure torch kernels of the neural solvers: derivatives and loss terms.

Every function here takes tensors (and, for :func:`signed_distance`, the
target set) and returns tensors, with no state, so a loss of your own builds
on them and a test checks them without a solver (ADR 0004). Points are
tensors of shape ``(M, d)`` and a network maps them to values of shape
``(M,)``. This module imports torch.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from maesolvers.core.domains import Domain, Field
from maesolvers.core.problem import RHS
from maesolvers.core.transport import closest_boundary_point

Function = Callable[[torch.Tensor], torch.Tensor]
"""Maps points of shape ``(M, d)`` to values of shape ``(M,)``, such as a network."""


def gradient(u: Function, x: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """Gradient of ``u`` at each point, by automatic differentiation.

    The transport map ``grad u`` of a transport problem, for a loss on the
    transport condition or for :func:`maesolvers.metrics.gradient_map_error`.

    Parameters
    ----------
    u
        A differentiable function of the points, such as a network.
    x
        Points of shape ``(M, d)``; not changed.
    create_graph
        Keep the graph, so that a loss built on the gradient can be
        differentiated with respect to the network's parameters. False for
        evaluation only.

    Returns
    -------
    torch.Tensor
        Shape ``(M, d)``; zero for a ``u`` that depends on its parameters
        but not on ``x``.
    """
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        (grad,) = torch.autograd.grad(
            u(x).sum(), x, create_graph=create_graph, allow_unused=True
        )
    return torch.zeros_like(x) if grad is None else grad


def signed_distance(target: Domain, y: torch.Tensor) -> torch.Tensor:
    """Signed distance to the target's boundary, differentiable in ``y``.

    The torch form of :func:`maesolvers.core.transport.signed_distance`, with
    its sign (positive outside the target) and its targets (``Box``,
    ``Disk``, ``Ellipse``), for a loss on the transport condition
    ``signed_distance(target, grad u) = 0`` on the boundary. The nearest
    boundary point ``p`` and the outward unit normal ``nu`` there come from
    the numpy function, outside the graph, and the result is
    ``(y - p) . nu``: its value is the signed distance, and its gradient in
    ``y`` is ``nu``, the gradient of the signed distance wherever the
    nearest point is unique, so a loss trains through it with no NaN on the
    boundary. Its second derivatives in ``y`` are zero, not the curvature.

    Each call copies ``y`` to the CPU and the nearest points back, so on a
    GPU it waits for the device once per loss evaluation; the ellipse takes
    up to 64 bisection steps in numpy. Torch closed forms for ``Box`` and
    ``Disk``, which would avoid the copy, are left to the first loss that
    needs the speed.

    Parameters
    ----------
    target
        A :class:`~maesolvers.core.domains.Box`,
        :class:`~maesolvers.core.domains.Disk` or
        :class:`~maesolvers.core.domains.Ellipse`.
    y
        Points of shape ``(M, d)``, on any device.

    Returns
    -------
    torch.Tensor
        Shape ``(M,)``, on the device and in the dtype of ``y``.

    Raises
    ------
    TypeError
        For another kind of target.
    """
    foot, normal = closest_boundary_point(target, y.detach().cpu().double().numpy())
    foot_t = torch.as_tensor(foot, dtype=y.dtype, device=y.device)
    normal_t = torch.as_tensor(normal, dtype=y.dtype, device=y.device)
    return ((y - foot_t) * normal_t).sum(dim=-1)


def linearised(field: Field, gradient: Field, x: torch.Tensor) -> torch.Tensor:
    """Evaluate a numpy function at tensor points, differentiable through its linearisation.

    ADR 0009's linearisation at the detached points ``x0``: the result is
    ``field(x0) + gradient(x0) . (x - x0)`` at ``x = x0``, so its value is
    ``field(x0)`` and its derivative in ``x``, and through ``x`` in a
    network's parameters, is ``gradient(x0)``, the exact first derivative of
    ``field``. That is all a training step uses: every optimizer takes the
    gradient of the loss in the parameters, never its second derivative, so
    a loss evaluates a numpy function, such as a target density at
    ``grad u``, through this at every evaluation (a line search evaluates
    the loss several times per step). Its second derivatives in ``x`` are
    zero, not those of ``field``. Each call copies ``x`` to the CPU and the
    values back, as :func:`signed_distance` does.

    Parameters
    ----------
    field
        Maps points of shape ``(M, d)`` (a float64 numpy array) to values of
        shape ``(M,)``.
    gradient
        The gradient of ``field``, mapping points of shape ``(M, d)`` to
        gradients of shape ``(M, d)``; for a target density,
        :func:`~maesolvers.core.transport.target_density_gradient`.
    x
        Points of shape ``(M, d)``, on any device, such as ``grad u`` at the
        collocation points with its graph.

    Returns
    -------
    torch.Tensor
        Shape ``(M,)``, on the device and in the dtype of ``x``.

    Raises
    ------
    ValueError
        If ``field`` or ``gradient`` returns another shape.
    """
    x0 = x.detach()
    points = x0.cpu().double().numpy()
    value = np.asarray(field(points), dtype=float)
    slope = np.asarray(gradient(points), dtype=float)
    if value.shape != points.shape[:-1] or slope.shape != points.shape:
        raise ValueError(
            f"linearised: for points of shape {points.shape} the field returned "
            f"shape {value.shape} and the gradient {slope.shape}"
        )
    value_t = torch.as_tensor(value, dtype=x.dtype, device=x.device)
    slope_t = torch.as_tensor(slope, dtype=x.dtype, device=x.device)
    return value_t + ((x - x0) * slope_t).sum(dim=-1)


def linearised_rhs(
    rhs: RHS, x: torch.Tensor, u: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
    """Evaluate a numpy right-hand side ``F(x, u, p)``, differentiable through its linearisation.

    ADR 0009's linearisation at the detached values ``u0``, ``p0``::

        F(x, u0, p0) + F_u(x, u0, p0) (u - u0) + F_p(x, u0, p0) . (p - p0)

    with ``F_u`` and ``F_p`` from :meth:`RHS.derivatives
    <maesolvers.core.problem.RHS.derivatives>` (given, or central
    differences). At ``u = u0``, ``p = p0`` its value is ``F`` and its
    derivative in ``u`` and ``p``, and through them in a network's
    parameters, is that of ``F``, exactly when the derivatives are given
    and to the central differences' error otherwise; its second derivatives
    are not those of ``F``. A loss calls it at every evaluation, as
    :func:`linearised` for a target density; ``x`` carries no derivative.
    Each call copies the arguments to the CPU and the values back.

    Parameters
    ----------
    rhs
        The problem's :class:`~maesolvers.core.problem.RHS`.
    x
        Points of shape ``(M, d)``.
    u
        The network's values there, shape ``(M,)``, with their graph.
    p
        Its gradients there, shape ``(M, d)``, with their graph.

    Returns
    -------
    torch.Tensor
        Shape ``(M,)``, on the device and in the dtype of ``u``.

    Raises
    ------
    ValueError
        If the shapes disagree, or ``F`` or a given derivative returns
        another shape.
    """
    u0, p0 = u.detach(), p.detach()
    arguments = [t.detach().cpu().double().numpy() for t in (x, u0, p0)]
    value = rhs.values(*arguments)
    du, dp = rhs.derivatives(*arguments)

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=u.dtype, device=u.device)

    return tensor(value) + tensor(du) * (u - u0) + (tensor(dp) * (p - p0)).sum(dim=-1)


def rhs_values(
    rhs: RHS, x: torch.Tensor, u: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
    """Evaluate a right-hand side ``F(x, u, p)`` for a loss.

    ``RHS.torch_function`` when it is given, with its full graph (the fast
    path, and the one with the second derivatives of ``F``); otherwise the
    numpy ``F`` through :func:`linearised_rhs`.

    Parameters
    ----------
    rhs
        The problem's :class:`~maesolvers.core.problem.RHS`.
    x
        Points of shape ``(M, d)``.
    u
        Values there, shape ``(M,)``.
    p
        Gradients there, shape ``(M, d)``.

    Returns
    -------
    torch.Tensor
        Shape ``(M,)``.

    Raises
    ------
    ValueError
        If ``torch_function`` returns another shape, or as
        :func:`linearised_rhs` raises.
    """
    if rhs.torch_function is None:
        return linearised_rhs(rhs, x, u, p)
    out = rhs.torch_function(x, u, p)
    if tuple(out.shape) != tuple(u.shape):
        raise ValueError(
            f"RHS.torch_function returned shape {tuple(out.shape)} for points of "
            f"shape {tuple(x.shape)}"
        )
    return out


def derivatives(
    u: Function, x: torch.Tensor, create_graph: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Values, gradient and Hessian of ``u`` at each point, from one pass.

    The pass of :func:`hessian`, which computes ``u`` and its gradient on the
    way, returning them too: what a loss needs whose right-hand side
    depends on ``u`` and ``grad u`` (:func:`rhs_values`). The Hessian
    equals that of :func:`hessian` bit for bit.

    Parameters
    ----------
    u
        A twice differentiable function of the points, such as a network.
    x
        Points of shape ``(M, d)``; not changed.
    create_graph
        Keep the graph of the second derivatives, as in :func:`hessian`; the
        values and the gradient keep theirs always.

    Returns
    -------
    tuple of torch.Tensor
        Shapes ``(M,)``, ``(M, d)`` and ``(M, d, d)``.
    """
    x = x.detach().requires_grad_(True)
    m, d = x.shape
    with torch.enable_grad():
        values = u(x)
        (grad,) = torch.autograd.grad(
            values.sum(), x, create_graph=True, allow_unused=True
        )
        if grad is None:  # u does not depend on x
            return values, x.new_zeros(m, d), x.new_zeros(m, d, d)
        if not grad.requires_grad:  # u is affine in x
            return values, grad, x.new_zeros(m, d, d)
        rows = [
            torch.autograd.grad(
                grad[:, i].sum(),
                x,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=True,
            )[0]
            for i in range(d)
        ]
    hess = torch.stack(
        [x.new_zeros(m, d) if row is None else row for row in rows], dim=1
    )
    return values, grad, hess


def nearest_squared_distances(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared distance from each point of one set to the nearest point of the other.

    The two halves of the discrete Hausdorff-type distance of
    Caboussat-Peruso 2025, eq. (3.4): ``min_j |a_i - b_j|^2`` for each
    ``a_i`` and ``min_i |a_i - b_j|^2`` for each ``b_j``. The squares come
    from the differences themselves, with no square root and no expansion
    ``|a|^2 + |b|^2 - 2 a . b``, so they are never negative and their
    gradient is finite where two points coincide; where several points tie
    for the nearest, the gradient goes to one of them. The work and memory
    grow as ``M K d``.

    Parameters
    ----------
    a
        Points of shape ``(M, d)``, ``M >= 1``.
    b
        Points of shape ``(K, d)``, ``K >= 1``, on the device and in the
        dtype of ``a``.

    Returns
    -------
    tuple of torch.Tensor
        Shapes ``(M,)`` and ``(K,)``.

    Raises
    ------
    ValueError
        If a set is empty: the distance to no points is not defined.
    """
    if a.shape[0] == 0 or b.shape[0] == 0:
        raise ValueError(
            "nearest_squared_distances needs two non-empty sets, "
            f"got {a.shape[0]} and {b.shape[0]} points"
        )
    squared = (a[:, None, :] - b[None, :, :]).pow(2).sum(dim=-1)
    return squared.min(dim=1).values, squared.min(dim=0).values


def hessian(u: Function, x: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """Hessian of ``u`` at each point, by automatic differentiation.

    Parameters
    ----------
    u
        A twice differentiable function of the points, such as a network.
    x
        Points of shape ``(M, d)``; not changed.
    create_graph
        Keep the graph of the derivatives, so that a loss built on the
        Hessian can be differentiated with respect to the network's
        parameters. False for evaluation only.

    Returns
    -------
    torch.Tensor
        Shape ``(M, d, d)``, row ``i`` the gradient of ``du/dx_i``.
    """
    x = x.detach().requires_grad_(True)
    m, d = x.shape
    with torch.enable_grad():
        (gradient,) = torch.autograd.grad(
            u(x).sum(), x, create_graph=True, allow_unused=True
        )
        if gradient is None or not gradient.requires_grad:  # u is affine in x
            return x.new_zeros(m, d, d)
        rows = [
            torch.autograd.grad(
                gradient[:, i].sum(),
                x,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=True,
            )[0]
            for i in range(d)
        ]
    return torch.stack(
        [x.new_zeros(m, d) if row is None else row for row in rows], dim=1
    )


def monge_ampere_residual(hess: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Pointwise residual ``det D^2 u - f``.

    Parameters
    ----------
    hess
        Hessians, shape ``(M, d, d)``.
    f
        Right-hand side at the same points, shape ``(M,)``.

    Returns
    -------
    torch.Tensor
        Shape ``(M,)``.
    """
    return torch.linalg.det(hess) - f


def cofactor(hess: torch.Tensor) -> torch.Tensor:
    """Cofactor matrix ``cof(H)`` of each matrix, from its minors.

    Entry ``(i, j)`` is ``(-1)^(i + j)`` times the determinant of ``H``
    without row ``i`` and column ``j``, so ``cof(H)`` is defined for a
    singular ``H`` too, where ``det(H) H^(-T)`` is not. By Jacobi's formula
    it is the derivative of the determinant, ``d det(H) = cof(H) : dH``,
    and ``cof(H) : H = d det(H)`` for ``d x d`` matrices. In 2D,
    ``cof([[a, b], [c, e]]) = [[e, -c], [-b, a]]``. The work grows as
    ``d^2`` determinants of order ``d - 1``.

    Parameters
    ----------
    hess
        Matrices, shape ``(..., d, d)``, ``d >= 1``.

    Returns
    -------
    torch.Tensor
        Shape ``(..., d, d)``; all ones for ``d = 1``, the derivative of
        the determinant of a ``1 x 1`` matrix.
    """
    d = hess.shape[-1]
    if d == 1:
        return torch.ones_like(hess)
    rows = []
    for i in range(d):
        others = [k for k in range(d) if k != i]
        without_row = hess[..., others, :]
        entries = []
        for j in range(d):
            minor = without_row[..., [k for k in range(d) if k != j]]
            entries.append((-1) ** (i + j) * torch.linalg.det(minor))
        rows.append(torch.stack(entries, dim=-1))
    return torch.stack(rows, dim=-2)


def cordes_weight(coefficients: torch.Tensor, delta: float) -> torch.Tensor:
    """Cordes multiplier ``tr(A) / (tr(A^2) + delta)`` of each matrix ``A``.

    Hu, Jin and Li 2026, eqs. (2.9), (3.7): the pointwise factor that
    scales a non-divergence operator ``A : D^2`` toward the Laplacian
    (``lambda = tr(A) / tr(A^2)`` of their Lemma 2.1, with ``delta`` added
    to the denominator, "a small threshold ensuring numerical stability").
    For ``A = c I`` in ``d`` dimensions it is ``d c / (d c^2 + delta)``,
    about ``1 / c``; it is 0 where ``A = 0``.

    Parameters
    ----------
    coefficients
        Matrices ``A``, shape ``(..., d, d)``.
    delta
        Added to ``tr(A^2)``, positive.

    Returns
    -------
    torch.Tensor
        Shape ``(...)``.
    """
    trace = torch.diagonal(coefficients, dim1=-2, dim2=-1).sum(dim=-1)
    square = torch.einsum("...ij,...ji->...", coefficients, coefficients)
    return trace / (square + delta)


def diagonal_convexity_penalty(hess: torch.Tensor) -> torch.Tensor:
    """Mean over the points of ``sum_i min(0, u_{x_i x_i})^2``.

    Nystrom-Vestberg 2023, eq. (3.4). In 2D a symmetric matrix with a
    nonnegative determinant is positive semidefinite exactly when both
    diagonal entries are nonnegative, so together with the equation term
    the penalty pushes towards a convex solution; in higher dimensions it
    does not. The equation term keeps the determinant near ``f``, so where
    ``f = 0`` (T4, T5, T20) a saddle with a slightly negative determinant
    and a nonnegative diagonal is not penalised.

    Parameters
    ----------
    hess
        Hessians, shape ``(M, d, d)``.

    Returns
    -------
    torch.Tensor
        A scalar, zero when every diagonal entry is nonnegative.
    """
    diagonal = torch.diagonal(hess, dim1=-2, dim2=-1)
    return torch.clamp(diagonal, max=0.0).pow(2).sum(dim=-1).mean()


def mean_squared_misfit(values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean of ``(values - target)^2``.

    Parameters
    ----------
    values, target
        Tensors of the same shape, such as ``u`` and ``g`` at boundary points.

    Returns
    -------
    torch.Tensor
        A scalar.

    Raises
    ------
    ValueError
        For empty tensors: a misfit at no points is no constraint, so a loss
        term built on it would drop out silently.
    """
    if values.numel() == 0:
        raise ValueError("mean_squared_misfit of empty tensors: there are no points")
    return (values - target).pow(2).mean()
