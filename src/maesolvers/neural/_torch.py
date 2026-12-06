"""The torch side of the neural parts: modules, the least-squares fit, numpy wrappers.

Imported only inside methods that run during a solve, so that
``import maesolvers`` and the part classes need no torch (ADR 0006).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager

import numpy as np
import torch

from maesolvers.neural import functional

_ACTIVATIONS = {
    "sigmoid": torch.nn.Sigmoid,
    "tanh": torch.nn.Tanh,
    "softplus": torch.nn.Softplus,
    "silu": torch.nn.SiLU,
}

_CHUNK = 16384
"""Points per forward pass when a result is evaluated."""


class _Squeeze(torch.nn.Module):
    """Drop the last axis if it has length 1: values of shape ``(M,)``, not ``(M, 1)``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(-1)


def mlp(
    dim: int,
    width: int,
    depth: int,
    activation: str,
    outputs: int = 1,
    init: str = "normal",
) -> torch.nn.Sequential:
    """Make a feed-forward network with seeded initial weights and biases.

    Parameters
    ----------
    dim
        Input dimension.
    width, depth
        Units per hidden layer and number of hidden layers.
    activation
        A key of the activations: ``"sigmoid"``, ``"tanh"``, ``"softplus"``,
        ``"silu"``.
    outputs
        Output units of the linear output layer.
    init
        ``"normal"``: every weight and bias from the standard normal
        distribution; ``"xavier"``: the weights of each layer from the
        Glorot (Xavier) normal distribution, standard deviation
        ``sqrt(2 / (fan_in + fan_out))``, the biases 0.

    Returns
    -------
    torch.nn.Sequential
        Maps ``(M, dim)`` to ``(M,)`` for one output, to ``(M, outputs)``
        for more; its last but one module is the linear output layer.
    """
    sizes = [dim] + [width] * depth
    layers: list[torch.nn.Module] = []
    for fan_in, fan_out in itertools.pairwise(sizes):
        layers += [torch.nn.Linear(fan_in, fan_out), _ACTIVATIONS[activation]()]
    layers += [torch.nn.Linear(width, outputs), _Squeeze()]
    network = torch.nn.Sequential(*layers)
    with torch.no_grad():
        if init == "xavier":
            for layer in network:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.xavier_normal_(layer.weight)
                    torch.nn.init.zeros_(layer.bias)
        else:
            for parameter in network.parameters():
                parameter.normal_()
    return network


def _minimise(
    module: torch.nn.Module,
    misfit: Callable[[], torch.Tensor],
    max_steps: int,
    tol: float,
) -> dict[str, float | int | bool]:
    """Minimise the mean square of ``misfit()`` over the module's parameters by L-BFGS.

    Full batch, strong Wolfe line search, 100 curvature pairs; stops after
    ``max_steps`` iterations or when the largest gradient component is at
    most ``tol``. Returns what :func:`fit` reports.
    """
    parameters = list(module.parameters())
    optimizer = torch.optim.LBFGS(
        parameters,
        max_iter=max_steps,
        max_eval=2 * max_steps,
        tolerance_grad=tol,
        tolerance_change=0.0,
        history_size=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = misfit().pow(2).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    mse = float(closure())
    max_gradient = max(
        (float(p.grad.abs().max()) for p in parameters if p.grad is not None),
        default=0.0,
    )
    optimizer.zero_grad()
    largest = float(misfit().detach().abs().max())
    return {
        "iterations": int(optimizer.state[parameters[0]].get("n_iter", 0)),
        "max_gradient": max_gradient,
        "converged": max_gradient <= tol,
        "mse": mse,
        "max_misfit": largest,
    }


def fit(
    module: torch.nn.Module, x: np.ndarray, y: np.ndarray, max_steps: int, tol: float
) -> dict[str, float | int | bool]:
    """Fit ``module(x)`` to ``y`` by L-BFGS on the mean squared error, in place.

    Full batch, strong Wolfe line search; stops after ``max_steps``
    iterations or when the largest gradient component is at most ``tol``.

    Parameters
    ----------
    module
        Maps ``(M, d)`` to ``(M,)``; its parameters are changed.
    x, y
        Points of shape ``(M, d)`` and target values of shape ``(M,)``.
    max_steps
        Most L-BFGS iterations.
    tol
        Stop when the largest component of the gradient is at most this.

    Returns
    -------
    dict
        How the fit ended: ``iterations`` (L-BFGS iterations taken),
        ``max_gradient`` (largest gradient component at the end),
        ``converged`` (``max_gradient <= tol``), ``mse`` (the mean squared
        error) and ``max_misfit`` (the largest ``|module(x) - y|``).
    """
    dtype = next(module.parameters()).dtype
    points = torch.tensor(np.asarray(x), dtype=dtype)
    target = torch.tensor(np.asarray(y), dtype=dtype)
    return _minimise(module, lambda: module(points) - target, max_steps, tol)


def fit_gradient(
    module: torch.nn.Module,
    x: np.ndarray,
    gradient: np.ndarray,
    max_steps: int,
    tol: float,
) -> dict[str, float | int | bool]:
    """Fit the gradient of ``module`` at ``x`` to ``gradient`` by L-BFGS, in place.

    The objective is the mean over the points and the components of
    ``(d module / dx_i - gradient_i)^2``; otherwise as :func:`fit`.

    Parameters
    ----------
    module
        Maps ``(M, d)`` to ``(M,)``; its parameters are changed.
    x, gradient
        Points and target gradients, both of shape ``(M, d)``.
    max_steps
        Most L-BFGS iterations.
    tol
        Stop when the largest component of the gradient of the objective is
        at most this.

    Returns
    -------
    dict
        As :func:`fit`, ``max_misfit`` the largest misfit of one component.
    """
    dtype = next(module.parameters()).dtype
    points = torch.tensor(np.asarray(x), dtype=dtype)
    target = torch.tensor(np.asarray(gradient), dtype=dtype)
    return _minimise(
        module,
        lambda: functional.gradient(module, points) - target,
        max_steps,
        tol,
    )


class InputConvex(torch.nn.Module):
    """An input convex network (Amos et al. 2017; Nystrom-Vestberg 2023, eq. (3.7)).

    ``z_1 = s(L_0 x + b_0)``, ``z_{j+1} = s(W_j z_j + L_j x + b_j)`` for the
    later hidden layers, and the output ``W_k z_k + L_k x + b_k``, with
    ``s`` the softplus, plus ``alpha |x|^2 / 2`` when ``alpha > 0``. Each
    ``W_j`` is the elementwise square of the trained parameter ``V_j``, so
    it is non-negative whatever ``V_j`` is; the ``L_j`` and ``b_j`` are
    free. Every parameter starts from the normal distribution with mean 0
    and standard deviation ``std``.

    Parameters
    ----------
    dim
        Input dimension.
    width, depth
        Units per hidden layer and number of hidden layers.
    std
        Standard deviation of the initial parameters.
    alpha
        Coefficient of the added ``|x|^2 / 2``, at least 0; with 0 nothing
        is added.
    """

    def __init__(
        self, dim: int, width: int, depth: int, std: float, alpha: float = 0.0
    ) -> None:
        super().__init__()
        self.inputs = torch.nn.ModuleList(
            [torch.nn.Linear(dim, width) for _ in range(depth)]
            + [torch.nn.Linear(dim, 1)]
        )
        self.roots = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.empty(width, width)) for _ in range(depth - 1)]
            + [torch.nn.Parameter(torch.empty(1, width))]
        )
        self.alpha = alpha
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(std=std)

    def weights(self) -> list[torch.Tensor]:
        """Return the hidden-to-hidden and hidden-to-output weights ``W_j = V_j^2``."""
        return [root.square() for root in self.roots]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, *later = self.inputs
        z = torch.nn.functional.softplus(first(x))
        weights = self.weights()
        for layer, (inputs, weight) in enumerate(zip(later, weights, strict=True)):
            z = z @ weight.T + inputs(x)
            if layer < len(later) - 1:
                z = torch.nn.functional.softplus(z)
        u = z.squeeze(-1)
        if self.alpha > 0.0:
            u = u + 0.5 * self.alpha * x.pow(2).sum(dim=-1)
        return u


def legendre(z: torch.Tensor, degree: int) -> torch.Tensor:
    """Legendre polynomials ``P_0(z), ..., P_degree(z)``, stacked on a new last axis.

    By the three-term recurrence ``(n + 1) P_{n+1} = (2 n + 1) z P_n - n P_{n-1}``
    from ``P_0 = 1`` and ``P_1 = z`` (Hu-Jin-Li 2025, eq. (2.8)).

    Parameters
    ----------
    z
        Any shape; the polynomials are orthogonal on ``[-1, 1]``.
    degree
        The highest degree, at least 0.

    Returns
    -------
    torch.Tensor
        Shape ``(*z.shape, degree + 1)``.
    """
    p = [torch.ones_like(z)]
    if degree >= 1:
        p.append(z)
    for n in range(1, degree):
        p.append(((2 * n + 1) * z * p[n] - n * p[n - 1]) / (n + 1))
    return torch.stack(p, dim=-1)


class LegendreLayer(torch.nn.Module):
    """One Kolmogorov-Arnold layer with Legendre series on its edges.

    ``y_j = sum_i sum_n c_ijn P_n(tanh(x_i))``: each input is mapped into
    ``(-1, 1)`` by ``tanh`` (Hu-Jin-Li 2025, eq. (2.10)) and each edge
    ``i -> j`` is the series ``sum_n c_ijn P_n`` (eq. (2.11)). The
    coefficients start from the normal distribution with mean 0 and standard
    deviation ``1 / (inputs (degree + 1))``.

    Parameters
    ----------
    inputs, outputs
        Width of the input and of the output.
    degree
        The highest degree of the series.
    """

    def __init__(self, inputs: int, outputs: int, degree: int) -> None:
        super().__init__()
        self.degree = degree
        self.coefficients = torch.nn.Parameter(torch.empty(inputs, outputs, degree + 1))
        with torch.no_grad():
            self.coefficients.normal_(std=1.0 / (inputs * (degree + 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        basis = legendre(torch.tanh(x), self.degree)  # (M, inputs, degree + 1)
        return torch.einsum("min,ion->mo", basis, self.coefficients)


def legendre_kan(dim: int, width: int, depth: int, degree: int) -> torch.nn.Sequential:
    """Make a Legendre-KAN of widths ``[dim, width, ..., width, 1]``.

    ``depth`` hidden layers of ``width`` units, so ``depth + 1``
    :class:`LegendreLayer` and ``(dim width + (depth - 1) width^2 + width)
    (degree + 1)`` parameters.

    Parameters
    ----------
    dim
        Input dimension.
    width, depth
        Units per hidden layer and number of hidden layers.
    degree
        The highest degree of the series on every edge.

    Returns
    -------
    torch.nn.Sequential
        Maps ``(M, dim)`` to ``(M,)``.
    """
    sizes = [dim] + [width] * depth + [1]
    layers: list[torch.nn.Module] = [
        LegendreLayer(fan_in, fan_out, degree)
        for fan_in, fan_out in itertools.pairwise(sizes)
    ]
    return torch.nn.Sequential(*layers, _Squeeze())


class Switching(torch.optim.Optimizer):
    """Delegate each ``step`` to one torch optimizer for a number of calls, then to another.

    Both optimizers are built over the same parameters before the first
    step; each keeps its own state, so the second starts fresh when it takes
    over.

    Parameters
    ----------
    params
        The parameters, in one group.
    first, then
        The torch optimizers over ``params``.
    after
        The number of calls of :meth:`step` that go to ``first``.
    """

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        first: torch.optim.Optimizer,
        then: torch.optim.Optimizer,
        after: int,
    ) -> None:
        super().__init__(params, {})
        self.first, self.then, self.after = first, then, after
        self.calls = 0

    # torch types the closure as returning a float; the loss here is a tensor.
    def step(self, closure: Callable[[], torch.Tensor]) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
        """Take one step of ``first`` for the first ``after`` calls, of ``then`` after.

        Parameters
        ----------
        closure
            Zeroes the gradients, evaluates the loss, back-propagates it and
            returns it.

        Returns
        -------
        torch.Tensor
            What the optimizer's step returns.
        """
        optimizer = self.first if self.calls < self.after else self.then
        self.calls += 1
        return optimizer.step(closure)  # pyright: ignore[reportCallIssue, reportArgumentType]  # ty: ignore[no-matching-overload]


class Ansatz(torch.nn.Module):
    """``u = G + D N`` with ``G`` and ``D`` frozen: the module of HardDirichlet.

    Parameters
    ----------
    lift, distance, network
        ``G``, ``D`` and ``N``, each mapping ``(M, d)`` to ``(M,)``.
    report
        How the fits of ``G`` and ``D`` ended; the solver records it as
        ``Result.info["network"]``.
    """

    def __init__(
        self,
        lift: torch.nn.Module,
        distance: torch.nn.Module,
        network: torch.nn.Module,
        report: dict,
    ) -> None:
        super().__init__()
        self.lift = lift.requires_grad_(False)
        self.distance = distance.requires_grad_(False)
        self.network = network
        self.report = report

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lift(x) + self.distance(x) * self.network(x)


class BoxDistance(torch.nn.Module):
    """``D(x) = prod_i (x_i - lo_i)(hi_i - x_i)``: zero on the boundary of a box.

    The distance function of Hu, Jin and Li 2026, Table A.1, for every box
    there (``x_1 (1 - x_1) x_2 (1 - x_2)`` on the unit square); positive
    inside the box. It has no parameters.

    Parameters
    ----------
    lo, hi
        The box's corners.
    """

    lo: torch.Tensor
    hi: torch.Tensor

    def __init__(self, lo: Sequence[float], hi: Sequence[float]) -> None:
        super().__init__()
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float64))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.lo) * (self.hi - x)).prod(dim=-1)


def lobatto(degree: int) -> np.ndarray:
    """Return the ``degree + 1`` Chebyshev-Lobatto points on ``[0, 1]``, ends included."""
    return (1.0 - np.cos(np.pi * np.arange(degree + 1) / degree)) / 2.0


def chebyshev_coefficients(values: np.ndarray) -> np.ndarray:
    """Return the coefficients of the Chebyshev interpolant through values at :func:`lobatto`.

    The discrete cosine transform of type I: with ``K`` the degree and
    ``y_j = 2 t_j - 1 = -cos(pi j / K)``, ``c_k = (2 / K) sum_j'' v_j
    T_k(y_j)``, the end terms of the sum and ``c_0``, ``c_K`` halved, so
    that ``sum_k c_k T_k(y_j) = v_j``.

    Parameters
    ----------
    values
        Shape ``(K + 1,)``: the values at the ``K + 1`` points, ``K >= 1``.

    Returns
    -------
    numpy.ndarray
        Shape ``(K + 1,)``.
    """
    degree = len(values) - 1
    k = np.arange(degree + 1)
    theta = np.pi * k / degree
    ends = np.ones(degree + 1)
    ends[[0, -1]] = 0.5
    basis = (-1.0) ** k[:, None] * np.cos(np.outer(k, theta))  # T_k(y_j)
    coefficients = (2.0 / degree) * basis @ (ends * values)
    coefficients[[0, -1]] /= 2.0
    return coefficients


def chebyshev(t: torch.Tensor, degree: int) -> torch.Tensor:
    """Chebyshev polynomials ``T_0`` to ``T_degree`` of ``2 t - 1``.

    As ``T_k(y) = cos(k arccos y)``: three element-wise operations for all
    degrees, where the three-term recurrence takes ``degree``, each a kernel
    launch on a GPU. ``t`` outside ``[0, 1]`` (by rounding) is clamped.

    Parameters
    ----------
    t
        Points of shape ``(...)`` in ``[0, 1]``.
    degree
        The highest degree, at least 1.

    Returns
    -------
    torch.Tensor
        Shape ``(..., degree + 1)``.
    """
    angle = torch.acos((2.0 * t - 1.0).clamp(-1.0, 1.0))
    k = torch.arange(degree + 1, dtype=t.dtype, device=t.device)
    return torch.cos(angle[..., None] * k)


def derivative_chain(coefficients: np.ndarray) -> np.ndarray:
    """Coefficients of a Chebyshev series in ``t`` and of all its derivatives in ``t``.

    Parameters
    ----------
    coefficients
        Shape ``(K + 1,)``: ``p(t) = sum_k c_k T_k(2 t - 1)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(K + 1, K + 1)``: row ``m`` holds the coefficients of
        ``d^m p / dt^m``, zero-padded, so row 0 is ``coefficients``; the
        derivatives of order above ``K`` are zero.
    """
    degree = len(coefficients) - 1
    chain = np.zeros((degree + 1, degree + 1))
    for m in range(degree + 1):
        derivative = np.polynomial.chebyshev.chebder(coefficients, m, scl=2.0)
        chain[m, : len(derivative)] = derivative
    return chain


class ChebyshevSeries(torch.autograd.Function):
    """Chebyshev series and their derivatives at points, by one autograd function.

    ``apply(t, chains, m)`` is the ``m``-th derivative of each series whose
    :func:`derivative_chain` is a row of ``chains``, at the points ``t``;
    its backward is the same function one order up, so derivatives of any
    order exist, and each is one evaluation of the basis and one product.
    Autograd through the basis instead would differentiate its operations
    once per order.
    """

    @staticmethod
    def forward(ctx, t: torch.Tensor, chains: torch.Tensor, order: int) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx.save_for_backward(t)
        ctx.chains, ctx.order = chains, order
        if order >= chains.shape[1]:
            return t.new_zeros(*t.shape, chains.shape[0])
        return chebyshev(t, chains.shape[-1] - 1) @ chains[:, order].T

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
        (t,) = ctx.saved_tensors
        derivative = series(t, ctx.chains, ctx.order + 1)
        return (grad * derivative).sum(dim=-1), None, None


def series(t: torch.Tensor, chains: torch.Tensor, order: int = 0) -> torch.Tensor:
    """Return :class:`ChebyshevSeries` at ``t``: derivative ``order`` of each series.

    Parameters
    ----------
    t
        Points of shape ``(...)`` in ``[0, 1]``.
    chains
        Shape ``(E, K + 1, K + 1)``: ``E`` :func:`derivative_chain` results,
        on the device of ``t``.
    order
        The derivative, at least 0.

    Returns
    -------
    torch.Tensor
        Shape ``(..., E)``.
    """
    out = ChebyshevSeries.apply(t, chains, order)
    assert isinstance(out, torch.Tensor)
    return out


class TransfiniteLift(torch.nn.Module):
    """The transfinite (Coons) interpolation of boundary data on a rectangle.

    With ``s = (x - lo) / (hi - lo)`` in the unit square and ``g_W``,
    ``g_E``, ``g_S``, ``g_N`` the data on the edges ``s_1 = 0``,
    ``s_1 = 1``, ``s_2 = 0``, ``s_2 = 1``::

        G = (1 - s_1) g_W(s_2) + s_1 g_E(s_2) + (1 - s_2) g_S(s_1) + s_2 g_N(s_1)
            - [(1 - s_1)(1 - s_2) g(0, 0) + s_1 (1 - s_2) g(1, 0)
               + (1 - s_1) s_2 g(0, 1) + s_1 s_2 g(1, 1)],

    which equals the data on every edge. Each edge's data is replaced by
    its Chebyshev interpolant of degree ``degree`` at the Chebyshev-Lobatto
    points, which include the corners, so the four interpolants agree
    there, and ``G`` is a polynomial in ``x``, smooth, with a Hessian by
    automatic differentiation (:class:`ChebyshevSeries`). The data are read
    at the edge points only. It has no parameters.

    Parameters
    ----------
    lo, hi
        The rectangle's corners.
    g
        The boundary data: a numpy function of points ``(K, 2)``.
    degree
        Degree of each edge's interpolant, at least 1.
    """

    lo: torch.Tensor
    hi: torch.Tensor
    chains: torch.Tensor
    corners: torch.Tensor

    def __init__(
        self,
        lo: Sequence[float],
        hi: Sequence[float],
        g: Callable[[np.ndarray], np.ndarray],
        degree: int,
    ) -> None:
        super().__init__()
        self.degree = degree
        t = lobatto(degree)
        (a, c), (b, e) = lo, hi
        x, y = a + (b - a) * t, c + (e - c) * t
        edges = [  # s_1 = 0, s_1 = 1 (along s_2), s_2 = 0, s_2 = 1 (along s_1)
            np.stack([np.full_like(y, a), y], axis=-1),
            np.stack([np.full_like(y, b), y], axis=-1),
            np.stack([x, np.full_like(x, c)], axis=-1),
            np.stack([x, np.full_like(x, e)], axis=-1),
        ]
        values = [np.asarray(g(points), dtype=float) for points in edges]
        chains = [derivative_chain(chebyshev_coefficients(v)) for v in values]
        corners = [[values[0][0], values[0][-1]], [values[1][0], values[1][-1]]]
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float64))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float64))
        self.register_buffer(
            "chains", torch.tensor(np.stack(chains), dtype=torch.float64)
        )
        # corners[i][j]: g at s_1 = i, s_2 = j
        self.register_buffer("corners", torch.tensor(corners, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = (x - self.lo) / (self.hi - self.lo)
        s1, s2 = s[..., 0], s[..., 1]
        west, east = series(s2, self.chains[:2]).unbind(dim=-1)
        south, north = series(s1, self.chains[2:]).unbind(dim=-1)
        c = self.corners
        bilinear = (
            (1 - s1) * (1 - s2) * c[0, 0]
            + s1 * (1 - s2) * c[1, 0]
            + (1 - s1) * s2 * c[0, 1]
            + s1 * s2 * c[1, 1]
        )
        edges = (1 - s1) * west + s1 * east + (1 - s2) * south + s2 * north
        return edges - bilinear


@contextmanager
def building(seed: int) -> Generator[None, None, None]:
    """Build modules in float64 from a seeded generator, leaving torch's state as it was.

    Parameters
    ----------
    seed
        Seeds torch's CPU generator inside the block; the generator's state
        outside is restored afterwards. The CUDA generators are not touched
        (``torch.manual_seed`` would seed them too), since the modules are
        built on the CPU.
    """
    default = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        torch.set_default_dtype(torch.float64)
        try:
            yield
        finally:
            torch.set_default_dtype(default)


def trainable(module: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return the parameters of ``module`` that require a gradient."""
    return [p for p in module.parameters() if p.requires_grad]


def flat_grad(params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Concatenate the gradients of ``params`` into one vector.

    A parameter without a gradient (one the loss does not reach, such as the
    output bias of a network whose Hessian is all the loss sees) contributes
    zeros.

    Parameters
    ----------
    params
        The parameters, in the order of the vector.

    Returns
    -------
    torch.Tensor
        Shape ``(n,)`` for ``n`` parameter entries.
    """
    return torch.cat(
        [
            torch.zeros_like(p).view(-1) if p.grad is None else p.grad.view(-1)
            for p in params
        ]
    )


def _chunks(points: np.ndarray, dim: int) -> tuple[Iterator[torch.Tensor], tuple]:
    """Flat float64 tensors of at most ``_CHUNK`` points, and the leading shape."""
    x = np.asarray(points, dtype=float)
    if x.ndim == 0 or x.shape[-1] != dim:
        raise ValueError(f"points must have shape (..., {dim}), got {x.shape}")
    flat = torch.tensor(x.reshape(-1, dim), dtype=torch.float64)
    return iter(torch.split(flat, _CHUNK)), x.shape[:-1]


def values(module: torch.nn.Module, points: np.ndarray, dim: int) -> np.ndarray:
    """Evaluate ``module`` at points of shape ``(..., dim)``; float64 of shape ``(...)``."""
    chunks, shape = _chunks(points, dim)
    with torch.no_grad():
        out = [module(chunk) for chunk in chunks]
    return torch.cat(out).numpy().reshape(shape) if out else np.empty(shape)


def hessians(module: torch.nn.Module, points: np.ndarray, dim: int) -> np.ndarray:
    """Return the Hessian of ``module`` at points ``(..., dim)``: ``(..., dim, dim)``."""
    chunks, shape = _chunks(points, dim)
    out = [
        functional.hessian(module, chunk, create_graph=False).detach()
        for chunk in chunks
    ]
    if not out:
        return np.empty((*shape, dim, dim))
    return torch.cat(out).numpy().reshape(*shape, dim, dim)
