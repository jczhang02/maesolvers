"""Samplers: the part of a neural solver that picks the collocation points.

A sampler (ADR 0004) draws the collocation points of one problem from a
random generator: points inside the domain, where the loss evaluates the
equation, and points on the boundary, where it evaluates the boundary
condition. :class:`~maesolvers.neural.solver.NeuralSolver` seeds the
generator, so the points are drawn from the seed by the sampler. The
collocation set is per sampler and seed, regenerated deterministically from
the pair and identified by the SHA-256 fingerprint in
``Result.info["collocation"]``; it is not persisted (ADR 0008). A
resampler (:class:`Resampler`) redraws the interior points during a
training, from a local indicator of the loss, as the adaptive sampling of
Caboussat-Leclercq-Peruso 2026 (Section 4.3) does with Voronoi cells
(:class:`VoronoiResampler`). Everything here needs numpy and scipy only.
"""

# No `from __future__ import annotations` in this module: jsonargparse reads the
# field types of the parts (ADR 0005); see maesolvers.classical.iterations.

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from maesolvers.core._params import integer
from maesolvers.core.boundary import Transport
from maesolvers.core.domains import BoundarySampling, Box, Domain
from maesolvers.core.problem import Problem

_REJECTION_ROUNDS = 1000
"""Rounds of rejection sampling before a domain counts as too thin to sample."""


@dataclass(frozen=True, eq=False)
class Collocation:
    """The collocation points of one problem.

    Stored as read-only float copies, so the points of a solve cannot change
    after the sampler drew them.

    Parameters
    ----------
    interior
        Shape ``(M, d)``: points in the open domain.
    boundary
        Shape ``(K, d)``: points on the boundary; ``K`` may be 0.
    target_boundary
        Shape ``(J, d)``: points on the boundary of the target set of a
        :class:`~maesolvers.core.boundary.Transport` problem, for a loss on
        the transport condition; empty by default. Any empty array is
        stored with shape ``(0, d)``.

    Raises
    ------
    ValueError
        If the arrays are not two-dimensional with the same number of columns,
        or ``interior`` is empty.
    """

    interior: np.ndarray
    boundary: np.ndarray
    target_boundary: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    def __post_init__(self) -> None:
        interior = _read_only(self.interior)
        if interior.ndim != 2 or interior.shape[0] == 0:
            raise ValueError(
                f"Collocation.interior must have shape (M, d), M >= 1, "
                f"got {interior.shape}"
            )
        dim = interior.shape[1]
        target = _read_only(self.target_boundary)
        arrays = {
            "boundary": _read_only(self.boundary),
            "target_boundary": target.reshape(0, dim) if target.size == 0 else target,
        }
        for name, array in arrays.items():
            if array.ndim != 2 or array.shape[1] != dim:
                raise ValueError(
                    f"Collocation.{name} must have shape (K, {dim}), got {array.shape}"
                )
            object.__setattr__(self, name, array)
        object.__setattr__(self, "interior", interior)

    def fingerprint(self) -> str:
        """Return the SHA-256 of the points, to check that two solves share them.

        Returns
        -------
        str
            Hexadecimal digest of the interior points, the boundary points
            and the target boundary points, in this order, as little-endian
            float64 bytes; no target boundary points add no bytes, so a set
            without them has the digest it had before the field existed.
        """
        digest = hashlib.sha256()
        for points in (self.interior, self.boundary, self.target_boundary):
            digest.update(np.ascontiguousarray(points, dtype="<f8").tobytes())
        return digest.hexdigest()


def _read_only(array: object) -> np.ndarray:
    """Return a read-only float copy of ``array``."""
    out = np.array(array, dtype=float)
    out.setflags(write=False)
    return out


def sample_interior(domain: Domain, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` uniform points in the open domain by rejection from its bounding box.

    Parameters
    ----------
    domain
        Any domain.
    n
        Number of points, at least 1.
    rng
        The random generator; the points depend on it alone.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, d)``, in the order they were accepted.

    Raises
    ------
    ValueError
        If fewer than ``n`` points are accepted after many rounds, as for a
        domain with no interior.
    """
    box = domain.bbox
    accepted: list[np.ndarray] = []
    count = 0
    for _ in range(_REJECTION_ROUNDS):
        draw = rng.uniform(box.lo, box.hi, size=(max(2 * (n - count), 64), domain.dim))
        inside = draw[domain.interior(draw)]
        accepted.append(inside)
        count += len(inside)
        if count >= n:
            return np.concatenate(accepted)[:n]
    raise ValueError(
        f"rejection sampling found {count} of {n} interior points of "
        f"{type(domain).__name__}"
    )


class Sampler(ABC):
    """Base class of every sampler (ADR 0004).

    A subclass is decorated with ``@dataclass(frozen=True, kw_only=True)``;
    its fields are its hyperparameters, so a solver's
    :attr:`~maesolvers.core.solver.Solver.hparams` record it and jsonargparse
    builds it from a ``class_path`` (ADR 0005). It implements
    :meth:`sample`, and overrides :meth:`supports` if it does not handle
    every domain.
    """

    def supports(self, problem: Problem) -> bool:
        """Whether the sampler can draw points for the problem's domain; True by default.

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
    def sample(self, problem: Problem, rng: np.random.Generator) -> Collocation:
        """Draw the collocation points of a problem.

        Parameters
        ----------
        problem
            A problem the sampler supports.
        rng
            The random generator, seeded by the solver; the points must
            depend on it and the sampler's fields alone.

        Returns
        -------
        Collocation
        """


@dataclass(frozen=True, kw_only=True)
class UniformSampler(Sampler):
    """Uniform random points inside the domain and on its boundary.

    The interior points come from rejection sampling in the bounding box
    (:func:`sample_interior`), the boundary points from the domain's
    :meth:`~maesolvers.core.domains.BoundarySampling.sample_boundary`, each
    piece of the boundary getting points in proportion to its length, as in
    Nystrom-Vestberg 2023, Section 4.

    Parameters
    ----------
    interior_points
        Number of points inside the domain, at least 1.
    boundary_points
        Number of points on the boundary, at least 0. With 0 the sampler
        supports any domain.

    Raises
    ------
    TypeError, ValueError
        On construction, for a count that is not an integer or is too small.
    """

    interior_points: int = 3000
    boundary_points: int = 400

    def __post_init__(self) -> None:
        for name, minimum in (("interior_points", 1), ("boundary_points", 0)):
            value = integer(name, getattr(self, name), minimum)
            object.__setattr__(self, name, value)

    def supports(self, problem: Problem) -> bool:
        """Whether the domain samples its boundary, or no boundary points are wanted.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return self.boundary_points == 0 or isinstance(problem.domain, BoundarySampling)

    def sample(self, problem: Problem, rng: np.random.Generator) -> Collocation:
        """Draw the interior points, then the boundary points, from ``rng``.

        Parameters
        ----------
        problem
            A problem the sampler supports.
        rng
            The random generator.

        Returns
        -------
        Collocation
        """
        domain = problem.domain
        interior = sample_interior(domain, self.interior_points, rng)
        if self.boundary_points == 0:
            boundary = np.empty((0, domain.dim))
        else:
            assert isinstance(domain, BoundarySampling)  # supports checked it
            boundary = domain.sample_boundary(self.boundary_points, rng)
        return Collocation(interior=interior, boundary=boundary)


@dataclass(frozen=True, kw_only=True)
class GridSampler(Sampler):
    """The nodes of a uniform grid on a closed box: interior and boundary points.

    ``points_per_side`` equally spaced nodes on each side of a
    :class:`~maesolvers.core.domains.Box`, the ends included, so
    ``points_per_side^d`` nodes in all; those on a face of the box are the
    boundary points, the others the interior points, each in C order (the
    last coordinate fastest). The points do not depend on the random
    generator, so every seed trains on the same points.

    ``DirichletKAN`` reads the "100 x 100 sampling points" of Hu-Jin-Li
    2025 (Table 4.1) as ``points_per_side=100``: 9604 interior and 396
    boundary points in 2D. Their Section 3.2 calls both point sets randomly
    sampled, but their Figure 3.1 draws a lattice on the unit square, with
    the boundary points along its sides, for Examples 4.1 and 4.3; the
    closed grid, its side nodes the boundary points, follows the figure
    (``docs/methods/kan.md``, Differences from the paper).

    Parameters
    ----------
    points_per_side
        Nodes on each side, at least 3, so that there is an interior node.

    Raises
    ------
    TypeError, ValueError
        On construction, for a count that is not an integer or is less than 3.
    """

    points_per_side: int = 100

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "points_per_side", integer("points_per_side", self.points_per_side, 3)
        )

    def supports(self, problem: Problem) -> bool:
        """Whether the domain is a :class:`~maesolvers.core.domains.Box`.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        return isinstance(problem.domain, Box)

    def sample(self, problem: Problem, rng: np.random.Generator) -> Collocation:
        """Return the grid's interior nodes and boundary nodes; ``rng`` is not used.

        Parameters
        ----------
        problem
            A problem on a box.
        rng
            Not used: the grid is the same for every seed.

        Returns
        -------
        Collocation
        """
        box = problem.domain
        assert isinstance(box, Box)  # supports checked it
        axes = [
            np.linspace(lo, hi, self.points_per_side)
            for lo, hi in zip(box.lo, box.hi, strict=True)
        ]
        nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        nodes = nodes.reshape(-1, box.dim)
        last = self.points_per_side - 1
        index = np.stack(
            np.meshgrid(*[np.arange(self.points_per_side)] * box.dim, indexing="ij"),
            axis=-1,
        ).reshape(-1, box.dim)
        on_face = np.any((index == 0) | (index == last), axis=-1)
        return Collocation(interior=nodes[~on_face], boundary=nodes[on_face])


@dataclass(frozen=True, kw_only=True)
class TransportSampler(Sampler):
    """Uniform random points inside the domain, on its boundary and on the target's.

    For a :class:`~maesolvers.core.boundary.Transport` problem: the interior
    and boundary points as :class:`UniformSampler` draws them, in the same
    order from the same generator, then ``target_points`` points on the
    boundary of the target set, from its
    :meth:`~maesolvers.core.domains.BoundarySampling.sample_boundary`, for a
    loss that compares ``grad u`` on the boundary with the target's
    boundary (:class:`~maesolvers.neural.losses.HausdorffLoss`). The
    defaults are the 800 and 800 points of Caboussat-Peruso 2025 (Section
    4.1), and as many target points, which the paper does not give
    separately. The target points are independent of the boundary points,
    so even the exact map leaves a Hausdorff-type distance between the two
    sets, of the order of the squared spacing of the points (about 1e-4 on
    T12 with 800 points each). That is the loss of one map, not a bound: a
    trained network can bend its boundary images toward the drawn points
    and end slightly below it (``benchmarks/icnn.md``, Finding 3).

    Parameters
    ----------
    interior_points
        Number of points inside the domain, at least 1.
    boundary_points
        Number of points on the domain's boundary, at least 1.
    target_points
        Number of points on the target's boundary, at least 1.

    Raises
    ------
    TypeError, ValueError
        On construction, for a count that is not an integer or is less than 1.
    """

    interior_points: int = 800
    boundary_points: int = 800
    target_points: int = 800

    def __post_init__(self) -> None:
        for name in ("interior_points", "boundary_points", "target_points"):
            object.__setattr__(self, name, integer(name, getattr(self, name), 1))

    def supports(self, problem: Problem) -> bool:
        """Whether the problem is Transport and both its domain and target sample their boundary.

        Parameters
        ----------
        problem
            Any problem.

        Returns
        -------
        bool
        """
        boundary = problem.boundary
        return (
            isinstance(boundary, Transport)
            and isinstance(problem.domain, BoundarySampling)
            and isinstance(boundary.target, BoundarySampling)
        )

    def sample(self, problem: Problem, rng: np.random.Generator) -> Collocation:
        """Draw the interior points, the boundary points, then the target's, from ``rng``.

        Parameters
        ----------
        problem
            A problem the sampler supports.
        rng
            The random generator.

        Returns
        -------
        Collocation
            With ``target_boundary`` set.
        """
        boundary = problem.boundary
        assert isinstance(boundary, Transport)  # supports checked it
        assert isinstance(boundary.target, BoundarySampling)
        base = UniformSampler(
            interior_points=self.interior_points, boundary_points=self.boundary_points
        ).sample(problem, rng)
        return Collocation(
            interior=base.interior,
            boundary=base.boundary,
            target_boundary=boundary.target.sample_boundary(self.target_points, rng),
        )


def _largest_remainder(total: int, shares: np.ndarray) -> np.ndarray:
    """Integer counts proportional to ``shares`` that add up to ``total``.

    The floors of ``total * shares``, plus one for the cells with the largest
    remainders until the sum is ``total`` (ties to the lower index).
    """
    exact = total * shares / shares.sum()
    counts = np.floor(exact).astype(int)
    missing = total - int(counts.sum())
    if missing > 0:
        order = np.argsort(-(exact - counts), kind="stable")
        counts[order[:missing]] += 1
    return counts


class Resampler(ABC):
    """Base class of every resampling part (ADR 0004).

    A resampler redraws the interior collocation points of a training from
    an error indicator of the current network, where a :class:`Sampler`
    draws the points of a solve once, from the seed alone. It returns
    quadrature weights with the points, so that the weighted sum of a
    pointwise loss over them estimates its mean over the domain whatever
    density drew them. A subclass is decorated with
    ``@dataclass(frozen=True, kw_only=True)``; its fields are its
    hyperparameters (ADR 0005). It implements :meth:`due` and
    :meth:`resample`, and overrides :meth:`supports` if it does not handle
    every domain.
    """

    def supports(self, problem: Problem) -> bool:
        """Whether the resampler can draw points in the problem's domain; True by default.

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
    def due(self, epoch: int) -> bool:
        """Tell whether the points are redrawn before an epoch of a training.

        Parameters
        ----------
        epoch
            The epoch, from 1; the points of epoch 1 are the sampler's.

        Returns
        -------
        bool
        """

    @abstractmethod
    def resample(
        self,
        domain: Domain,
        count: int,
        indicator: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``count`` interior points from the indicator, with their weights.

        Parameters
        ----------
        domain
            The domain.
        count
            Number of points, at least 1.
        indicator
            Maps points of shape ``(K, d)`` to a non-negative error
            indicator of shape ``(K,)``, such as the local loss density.
        rng
            The random generator; the points depend on it, the indicator and
            the fields alone.

        Returns
        -------
        tuple of numpy.ndarray
            The points, shape ``(count, d)``, and their weights, shape
            ``(count,)``, non-negative: the weighted sum of a function over
            the points estimates its mean over the domain.
        """


@dataclass(frozen=True, kw_only=True)
class VoronoiResampler(Resampler):
    """Importance sampling on the Voronoi cells of random seeds.

    The adaptive sampling of Caboussat-Leclercq-Peruso 2026 (arXiv
    2604.27731, Section 4.3, after Nabian et al. 2021): ``cells`` seed points
    ``X_s``, drawn uniformly in the domain, split it into the Voronoi cells
    ``C_s`` of the nearest seed; cell ``s`` gets
    ``n_s = count d(X_s) / sum_j d(X_j)`` points, uniform in it, where ``d``
    is the indicator at the seed, and each point of the cell the weight
    ``|C_s| / n_s``, ``|C_s|`` the cell's share of the domain's volume, so
    that the weighted sum estimates the mean over the domain (the paper's
    ``L~_PDE``, divided by the volume). The counts are the largest-remainder
    rounding of the shares; a cell whose share rounds to no point drops out
    of the sum. The volumes come from ``pool`` uniform points, which also
    supply the cells' points, with more uniform points drawn for a cell that
    needs more than the pool holds. When the indicator is zero at every
    seed, or not finite, the counts follow the volumes, the uniform case.

    Parameters
    ----------
    cells
        ``S``, the number of seeds and cells, at least 1 (30, 60 and 150 in
        the paper's Table 2).
    every
        Epochs between two updates, at least 1 (10, from the arXiv v1 of
        the paper, Section 6.1; v2 does not say).
    pool
        Uniform points that estimate the cell volumes, at least 1; the
        paper does not give the number.

    Raises
    ------
    TypeError, ValueError
        On construction, for a count that is not an integer or is less than 1.
    """

    cells: int = 30
    every: int = 10
    pool: int = 30_000

    def __post_init__(self) -> None:
        for name in ("cells", "every", "pool"):
            object.__setattr__(self, name, integer(name, getattr(self, name), 1))

    def due(self, epoch: int) -> bool:
        """Tell whether the points are redrawn before an epoch: epochs ``1 + k every``, ``k >= 1``.

        Parameters
        ----------
        epoch
            The epoch, from 1.

        Returns
        -------
        bool
        """
        return epoch > 1 and (epoch - 1) % self.every == 0

    def resample(
        self,
        domain: Domain,
        count: int,
        indicator: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw the seeds, then the pool, then the points of each cell, from ``rng``.

        Parameters
        ----------
        domain
            The domain.
        count
            Number of points, at least 1.
        indicator
            The error indicator at points ``(K, d)``, shape ``(K,)``.
        rng
            The random generator.

        Returns
        -------
        tuple of numpy.ndarray
            The points, ``(count, d)``, grouped by cell, and their weights.

        Raises
        ------
        ValueError
            If the rejection sampling of the domain or of a cell fails.
        """
        from scipy.spatial import KDTree

        count = integer("count", count, 1)
        seeds = sample_interior(domain, self.cells, rng)
        density = np.asarray(indicator(seeds), dtype=float)
        uniform = sample_interior(domain, self.pool, rng)
        tree = KDTree(seeds)
        cell = tree.query(uniform)[1]
        volume = np.bincount(cell, minlength=self.cells) / self.pool
        usable = volume > 0.0
        if np.all(np.isfinite(density)) and np.sum(density[usable]) > 0.0:
            shares = np.where(usable, np.maximum(density, 0.0), 0.0)
        else:
            shares = volume
        counts = _largest_remainder(count, shares)
        chosen: list[list[np.ndarray]] = [[] for _ in range(self.cells)]
        have = np.zeros(self.cells, dtype=int)
        draw, labels = uniform, cell
        for _ in range(_REJECTION_ROUNDS):
            for s in np.flatnonzero(have < counts):
                points = draw[labels == s][: counts[s] - have[s]]
                chosen[s].append(points)
                have[s] += len(points)
            if np.all(have >= counts):
                break
            draw = sample_interior(domain, self.pool, rng)
            labels = tree.query(draw)[1]
        else:
            raise ValueError(
                f"rejection sampling filled {int(np.sum(have >= counts))} of "
                f"{self.cells} Voronoi cells"
            )
        filled = np.flatnonzero(counts > 0)
        points = np.concatenate([np.concatenate(chosen[s]) for s in filled])
        weights = np.repeat(volume[filled] / counts[filled], counts[filled])
        return points, weights
