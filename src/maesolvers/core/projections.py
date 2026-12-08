"""The pointwise projection onto ``det Q = f``, shared by the splitting methods.

The least-squares splitting of Caboussat-Glowinski-Sorensen 2013 and the
augmented Lagrangian of Dean-Glowinski 2006 both take, at each point, the
symmetric positive semidefinite matrix with determinant ``f`` closest to a
given one in the Frobenius norm: :func:`monge_ampere_projection`. The part
:class:`~maesolvers.neural.MongeAmpereProjection` of the neural splitting
and the mixed finite elements of :mod:`maesolvers.fem.dean_glowinski` call
it from here, so neither family loads the other; :mod:`maesolvers.neural`
re-exports it. Everything here needs numpy only.
"""

from __future__ import annotations

import numpy as np

_POLISH = 3
"""Newton steps that polish the root of the quartic after the eigenvalue solve."""


def _scaled_branch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the ``t >= 1`` that minimises ``(1/t - a)^2 + (t - b)^2``, point by point.

    The global minimiser over ``[1, inf)``: ``t = 1`` or a real root of the
    stationarity condition ``t^4 - b t^3 + a t - 1 = 0``, whichever gives
    the smaller value; the roots come from the eigenvalues of the companion
    matrices, then a few safeguarded Newton steps polish the chosen one.
    """
    m = a.shape[0]
    companion = np.zeros((m, 4, 4))
    companion[:, 0, 0] = b  # t^4 + c3 t^3 + c2 t^2 + c1 t + c0, first row -c
    companion[:, 0, 2] = -a
    companion[:, 0, 3] = 1.0
    companion[:, 1, 0] = companion[:, 2, 1] = companion[:, 3, 2] = 1.0
    roots = np.linalg.eigvals(companion)
    candidates = np.concatenate(
        [np.ones((m, 1)), np.maximum(np.real(roots), 1.0)], axis=1
    )  # every candidate is feasible; a complex root only adds a harmless one

    def objective(t: np.ndarray) -> np.ndarray:
        return (1.0 / t - a[..., None]) ** 2 + (t - b[..., None]) ** 2

    t = candidates[np.arange(m), np.argmin(objective(candidates), axis=1)]
    for _ in range(_POLISH):
        value = ((t - b) * t + 0.0) * t * t + a * t - 1.0
        slope = (4.0 * t - 3.0 * b) * t * t + a
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(slope != 0.0, value / slope, 0.0)
        polished = np.maximum(t - step, 1.0)
        better = objective(polished[:, None])[:, 0] <= objective(t[:, None])[:, 0]
        t = np.where(better & np.isfinite(polished), polished, t)
    return t


def monge_ampere_projection(hessians: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Return the symmetric positive semidefinite ``Q`` with ``det Q = f`` closest to each Hessian.

    Eq. (2.4) of Caboussat-Leclercq-Peruso 2026 for the Monge-Ampere
    constraint ``det Q = f``, in the Frobenius norm, at each point, in 2D.
    The constraint depends on the eigenvalues only, so the closest ``Q``
    shares the eigenvectors of the Hessian ``H`` (Caboussat-Glowinski-
    Sorensen 2013) and its eigenvalues ``l_1 <= l_2`` are those closest to
    the eigenvalues ``m_1 <= m_2`` of ``H`` on the branch ``l_1 l_2 = f``,
    ``l_i > 0``, in the same order: with ``l_1 = sqrt(f) / t`` and
    ``l_2 = sqrt(f) t``, ``t >= 1`` minimises
    ``(1/t - m_1/sqrt f)^2 + (t - m_2/sqrt f)^2``, at ``t = 1`` or at a root
    of the quartic ``t^4 - (m_2/sqrt f) t^3 + (m_1/sqrt f) t - 1``. Taking the
    order of ``H``'s eigenvalues loses nothing: the swapped pair is never
    closer. Where ``f = 0`` the closest is ``l_1 = 0``,
    ``l_2 = max(m_2, 0)``. Where ``H`` already satisfies the constraint
    (positive definite, ``det H = f``), ``Q = H``.

    The paper takes this step from the local solvers of its references [26,
    30] (Caboussat-Glowinski-Gourzoulidis 2018, Sorensen-Glowinski 2010);
    this is our solution of the same minimisation, not their algorithm.
    Where the eigenvalues of ``H`` are far apart from the branch, near
    ``m_1 = m_2 > 2 sqrt f``, the minimiser jumps between two branches; the
    order rule picks one.

    Parameters
    ----------
    hessians
        Symmetric matrices, shape ``(M, 2, 2)``.
    f
        Right-hand side at the same points, shape ``(M,)``, non-negative.

    Returns
    -------
    numpy.ndarray
        Shape ``(M, 2, 2)``, float64, symmetric positive semidefinite, with
        determinant ``f`` up to rounding.

    Raises
    ------
    ValueError
        For matrices that are not ``2 x 2``, a mismatch in the number of
        points, or an ``f`` that is negative or NaN.
    """
    h = np.asarray(hessians, dtype=float)
    f = np.asarray(f, dtype=float)
    if h.ndim != 3 or h.shape[1:] != (2, 2):
        raise ValueError(f"hessians must have shape (M, 2, 2), got {h.shape}")
    if f.shape != h.shape[:1]:
        raise ValueError(f"f must have shape ({h.shape[0]},), got {f.shape}")
    if np.any(np.isnan(f)) or np.any(f < 0.0):
        raise ValueError("f must be non-negative")
    mu, vectors = np.linalg.eigh(0.5 * (h + np.swapaxes(h, -1, -2)))
    lam = np.empty_like(mu)
    positive = f > 0.0
    root = np.sqrt(f[positive])
    t = _scaled_branch(mu[positive, 0] / root, mu[positive, 1] / root)
    lam[positive, 0] = root / t
    lam[positive, 1] = root * t
    lam[~positive, 0] = 0.0
    lam[~positive, 1] = np.maximum(mu[~positive, 1], 0.0)
    return np.einsum("mij,mj,mkj->mik", vectors, lam, vectors)
