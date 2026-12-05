"""Bernstein-Bezier polynomials on simplices: the numerics of the spline element method.

A polynomial of degree ``d`` on a simplex ``T = [v_0, ..., v_D]`` in
dimension ``D`` is written in the Bernstein basis of its barycentric
coordinates ``lambda_0, ..., lambda_D``,

    p = sum_{|alpha| = d} c_alpha B_alpha,
    B_alpha = d! / (alpha_0! ... alpha_D!) lambda_0^alpha_0 ... lambda_D^alpha_D,

one coefficient per domain point ``xi_alpha = sum_k alpha_k v_k / d``
(Lai-Schumaker 2007, Chapter 2). Since ``d B_alpha / d lambda_k = d
B_{alpha - e_k}`` at degree ``d - 1``, the derivatives of ``p`` are those of
the barycentric coordinates, constant on an affine simplex, times Bernstein
polynomials of lower degree: :func:`tables` evaluates the basis with its
first and second barycentric derivatives at given points once per degree,
and :func:`physical` turns them into gradients and Hessians on a simplex.

Everything here is numpy and scipy: the multi-indices, the basis tables,
the collapsed Gauss-Jacobi quadrature on a simplex of any dimension, and the
geometry of affine simplices.
"""

from __future__ import annotations

import math
from functools import cache
from typing import NamedTuple

import numpy as np
from scipy.special import roots_jacobi


@cache
def _indices(vertices: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """Return the multi-indices of length ``vertices`` and sum ``degree``, descending."""
    if vertices == 1:
        return ((degree,),)
    return tuple(
        (first, *rest)
        for first in range(degree, -1, -1)
        for rest in _indices(vertices - 1, degree - first)
    )


def multi_indices(dim: int, degree: int) -> np.ndarray:
    """Return the multi-indices of the Bernstein basis of a degree on a simplex.

    Parameters
    ----------
    dim
        Dimension ``D`` of the simplex, which has ``D + 1`` vertices.
    degree
        Polynomial degree ``d``, at least 0.

    Returns
    -------
    numpy.ndarray
        Shape ``(m, D + 1)``, integer: every ``alpha`` with ``|alpha| = d``,
        in descending lexicographic order, ``m = binom(d + D, D)``.
    """
    return np.array(_indices(dim + 1, degree), dtype=int).reshape(-1, dim + 1)


def _position(dim: int, degree: int) -> dict[tuple[int, ...], int]:
    """Return the row of each multi-index in :func:`multi_indices`."""
    return {alpha: i for i, alpha in enumerate(_indices(dim + 1, degree))}


def bernstein(lam: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate the Bernstein basis of a degree at points in barycentric coordinates.

    Parameters
    ----------
    lam
        Shape ``(m, D + 1)``: barycentric coordinates (they need not lie in
        the simplex, the polynomials extend).
    degree
        Polynomial degree ``d``; a negative degree has no basis polynomials.

    Returns
    -------
    numpy.ndarray
        Shape ``(m, binom(d + D, D))``: ``B_alpha(lam)`` in the order of
        :func:`multi_indices`.
    """
    lam = np.asarray(lam, dtype=float)
    dim = lam.shape[-1] - 1
    if degree < 0:
        return np.zeros((len(lam), 0))
    alpha = multi_indices(dim, degree)
    scale = math.factorial(degree) / np.prod(
        [[math.factorial(int(k)) for k in row] for row in alpha], axis=1
    )
    powers = lam[:, :, None] ** np.arange(degree + 1)
    values = np.ones((len(lam), len(alpha)))
    for k in range(dim + 1):
        values *= powers[:, k, alpha[:, k]]
    return values * scale


class Tables(NamedTuple):
    """The Bernstein basis and its barycentric derivatives at some points.

    Attributes
    ----------
    value : numpy.ndarray
        Shape ``(q, m)``: ``B_alpha`` at each point.
    first : numpy.ndarray
        Shape ``(q, m, D + 1)``: ``d B_alpha / d lambda_k``.
    second : numpy.ndarray
        Shape ``(q, m, D + 1, D + 1)``: ``d^2 B_alpha / d lambda_k d lambda_l``.
    """

    value: np.ndarray
    first: np.ndarray
    second: np.ndarray


def _lowered(dim: int, degree: int, steps: int) -> np.ndarray:
    """Row of ``alpha - e_k (- e_l)`` in the basis of ``degree - steps``, or -1.

    Shape ``(m,) + (D + 1,) * steps``.
    """
    alpha = multi_indices(dim, degree)
    lower = _position(dim, degree - steps) if degree >= steps else {}
    shape = (len(alpha),) + (dim + 1,) * steps
    out = np.full(shape, -1, dtype=int)
    for i, row in enumerate(alpha):
        for ks in np.ndindex(*(dim + 1,) * steps):
            reduced = list(row)
            for k in ks:
                reduced[k] -= 1
            out[(i, *ks)] = lower.get(tuple(reduced), -1)
    return out


def tables(lam: np.ndarray, degree: int) -> Tables:
    """Evaluate the Bernstein basis and its barycentric derivatives at points.

    ``d B_alpha / d lambda_k = d B_{alpha - e_k}`` and
    ``d^2 B_alpha / d lambda_k d lambda_l = d (d - 1) B_{alpha - e_k - e_l}``,
    the lower-degree polynomials taken as zero where an index is negative.

    Parameters
    ----------
    lam
        Shape ``(q, D + 1)``: barycentric coordinates of the points.
    degree
        Polynomial degree ``d``, at least 0.

    Returns
    -------
    Tables
    """
    lam = np.asarray(lam, dtype=float)
    dim = lam.shape[-1] - 1
    value = bernstein(lam, degree)
    out = []
    for steps in (1, 2):
        lower = bernstein(lam, degree - steps)
        index = _lowered(dim, degree, steps)
        padded = np.concatenate([lower, np.zeros((len(lam), 1))], axis=1)
        factor = math.prod(range(degree - steps + 1, degree + 1))
        out.append(factor * padded[:, index])
    return Tables(value, out[0], out[1])


def physical(table: Tables, gradients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn barycentric derivatives into gradients and Hessians on one simplex.

    Parameters
    ----------
    table
        From :func:`tables`.
    gradients
        Shape ``(D + 1, D)``: the gradient of each barycentric coordinate on
        the simplex (constant on an affine one).

    Returns
    -------
    tuple of numpy.ndarray
        The gradients, shape ``(q, m, D)``, and the Hessians, shape
        ``(q, m, D, D)``, of the basis polynomials at the points.
    """
    grad = table.first @ gradients
    hess = np.einsum("qakl,ki,lj->qaij", table.second, gradients, gradients)
    return grad, hess


def simplex_quadrature(dim: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a quadrature rule on a simplex, exact for polynomials of an order.

    The collapsed (Stroud conical product) rule: the simplex is the image of
    the unit cube under ``x_1 = s_1``, ``x_2 = (1 - s_1) s_2``, ...; the
    Jacobian ``prod_i (1 - s_i)^(D - i)`` goes into Gauss-Jacobi weights,
    ``m`` points along each axis with ``2 m - 1 >= order``.

    Parameters
    ----------
    dim
        Dimension of the simplex, at least 1.
    order
        Total degree integrated exactly, at least 0.

    Returns
    -------
    tuple of numpy.ndarray
        The points in barycentric coordinates, shape ``(m^D, D + 1)``, and
        the weights, shape ``(m^D,)``, positive and summing to 1, so that the
        integral over a simplex is its volume times the weighted sum.
    """
    m = max(1, (order + 2) // 2)
    nodes, weights = [], []
    for i in range(dim):
        exponent = dim - 1 - i
        xi, w = roots_jacobi(m, exponent, 0)
        nodes.append(0.5 * (1.0 + xi))
        weights.append(w / 2.0 ** (exponent + 1))
    s = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1).reshape(-1, dim)
    w = np.prod(
        np.stack(np.meshgrid(*weights, indexing="ij"), axis=-1).reshape(-1, dim),
        axis=-1,
    )
    x = np.empty_like(s)
    rest = np.ones(len(s))
    for i in range(dim):
        x[:, i] = rest * s[:, i]
        rest = rest * (1.0 - s[:, i])
    lam = np.column_stack([rest, x])
    return lam, w / np.sum(w)


def domain_points(dim: int, degree: int) -> np.ndarray:
    """Return the domain points ``alpha / d`` in barycentric coordinates.

    Parameters
    ----------
    dim
        Dimension of the simplex.
    degree
        Polynomial degree ``d``, at least 1.

    Returns
    -------
    numpy.ndarray
        Shape ``(m, D + 1)``, in the order of :func:`multi_indices`.
    """
    return multi_indices(dim, degree) / degree


def geometry(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the barycentric gradients and the volumes of affine simplices.

    Parameters
    ----------
    corners
        Shape ``(E, D + 1, D)``: the vertices of each simplex.

    Returns
    -------
    tuple of numpy.ndarray
        The gradients of the barycentric coordinates, shape
        ``(E, D + 1, D)``, and the volumes, shape ``(E,)``.

    Raises
    ------
    ValueError
        If a simplex is degenerate.
    """
    corners = np.asarray(corners, dtype=float)
    dim = corners.shape[-1]
    edges = corners[:, 1:] - corners[:, :1]  # (E, D, D): row j is v_{j+1} - v_0
    det = np.linalg.det(edges)
    if np.any(np.abs(det) <= 1e-14 * np.max(np.abs(edges)) ** dim):
        raise ValueError("a simplex of the mesh is degenerate")
    # lambda_{1..D}(x) = (x - v_0) @ inv(edges), so grad lambda_j = column j.
    inverse = np.linalg.inv(edges)
    grads = np.swapaxes(inverse, -1, -2)
    first = -np.sum(grads, axis=1, keepdims=True)
    return np.concatenate([first, grads], axis=1), np.abs(det) / math.factorial(dim)


def barycentric(x: np.ndarray, origin: np.ndarray, gradients: np.ndarray) -> np.ndarray:
    """Return the barycentric coordinates of points with respect to simplices.

    Parameters
    ----------
    x
        Shape ``(m, D)``: the points.
    origin
        Shape ``(m, D)``: the first vertex ``v_0`` of each point's simplex.
    gradients
        Shape ``(m, D + 1, D)``: the barycentric gradients of each point's
        simplex, from :func:`geometry`.

    Returns
    -------
    numpy.ndarray
        Shape ``(m, D + 1)``.
    """
    lam = np.einsum("mkd,md->mk", gradients, x - origin)
    lam[:, 0] += 1.0
    return lam


def adjugate(hess: np.ndarray) -> np.ndarray:
    """Return the cofactor matrices of symmetric 2 x 2 or 3 x 3 matrices.

    For a symmetric matrix the cofactor matrix is the adjugate, ``det(H)
    H^{-1}`` where ``H`` is invertible; computed from the minors, so it is
    defined for singular ``H`` too.

    Parameters
    ----------
    hess
        Shape ``(..., D, D)``, ``D`` 2 or 3, symmetric.

    Returns
    -------
    numpy.ndarray
        Shape ``(..., D, D)``.

    Raises
    ------
    ValueError
        For another ``D``.
    """
    dim = hess.shape[-1]
    if dim == 2:
        out = np.empty_like(hess)
        out[..., 0, 0] = hess[..., 1, 1]
        out[..., 1, 1] = hess[..., 0, 0]
        out[..., 0, 1] = -hess[..., 0, 1]
        out[..., 1, 0] = -hess[..., 1, 0]
        return out
    if dim == 3:
        out = np.empty_like(hess)
        for i in range(3):
            for j in range(3):
                rows = [r for r in range(3) if r != j]
                cols = [c for c in range(3) if c != i]
                minor = (
                    hess[..., rows[0], cols[0]] * hess[..., rows[1], cols[1]]
                    - hess[..., rows[0], cols[1]] * hess[..., rows[1], cols[0]]
                )
                out[..., i, j] = (-1) ** (i + j) * minor
        return out
    raise ValueError(f"adjugate takes 2 x 2 or 3 x 3 matrices, got {dim} x {dim}")


def determinant(hess: np.ndarray) -> np.ndarray:
    """Return the determinants of 2 x 2 or 3 x 3 matrices, ``(..., D, D) -> (...)``."""
    if hess.shape[-1] == 2:
        return hess[..., 0, 0] * hess[..., 1, 1] - hess[..., 0, 1] * hess[..., 1, 0]
    return np.einsum("...ij,...ij->...", hess, adjugate(hess).swapaxes(-1, -2)) / 3.0
