"""Domains: validation, membership, bounding boxes, boundary sampling and distance."""

import numpy as np
import pytest
from scipy.spatial import KDTree

from maesolvers.core import (
    BoundaryDistance,
    BoundarySampling,
    Box,
    ConvexPolygon,
    CutQuarterDisk,
    Disk,
    DiskUnionSquare,
    Domain,
    Ellipse,
    Ellipsoid,
    HalfDisk,
)
from maesolvers.core.domains import _allocate

HEXAGON = ConvexPolygon(((1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1)))
"""The domain of T3c: the square (-1, 1)^2 cut by -1 < x + y < 1."""


@pytest.mark.parametrize(
    "domain",
    [
        Box((0, 0), (1, 1)),
        Box((0,) * 3, (1,) * 3),
        Disk((0, 0), 1),
        Ellipse((0, 0), (2, 1)),
        Ellipsoid((0, 0, 0), (1, 0.5, 0.5)),
        CutQuarterDisk(),
        DiskUnionSquare(),
        HalfDisk(),
        HEXAGON,
    ],
)
def test_every_domain_satisfies_the_protocol(domain):
    assert isinstance(domain, Domain)


def test_box_is_d_dimensional_and_stores_floats():
    box = Box((0, 0, 0, 0), (1, 2, 3, 4))
    assert box.dim == 4
    assert box.lo == (0.0, 0.0, 0.0, 0.0)
    assert all(isinstance(v, float) for v in box.hi)
    assert box.bbox is box


@pytest.mark.parametrize(
    ("lo", "hi", "message"),
    [
        ((0, 0), (1,), "same length"),
        ((), (), "one or more"),
        ((0, 1), (1, 1), "lo < hi"),
        ((0, np.inf), (1, 2), "finite"),
    ],
)
def test_box_rejects_bad_corners(lo, hi, message):
    with pytest.raises(ValueError, match=message):
        Box(lo, hi)


@pytest.mark.parametrize("lo", [0.0, "01", (0, True), (0, "1")])
def test_box_rejects_non_numbers(lo):
    with pytest.raises(TypeError, match="sequence of numbers"):
        Box(lo, (1.0, 1.0))


def test_box_membership_closed_and_open():
    box = Box((0, 0, 0), (1, 1, 1))
    points = np.array([[0.5, 0.5, 0.5], [1.0, 0.5, 0.0], [1.5, 0.5, 0.5]])
    assert box.contains(points).tolist() == [True, True, False]
    assert box.interior(points).tolist() == [True, False, False]


def test_membership_keeps_the_leading_shape():
    box = Box((0, 0), (1, 1))
    assert box.contains(np.zeros((3, 4, 2))).shape == (3, 4)


def test_membership_rejects_points_of_the_wrong_dimension():
    with pytest.raises(ValueError, match=r"\(\.\.\., 2\)"):
        Box((0, 0), (1, 1)).contains(np.zeros((5, 3)))


def test_disk_membership_and_bbox():
    disk = Disk((1, 0), 2)
    assert disk.dim == 2
    assert disk.bbox == Box((-1, -2), (3, 2))
    points = np.array([[1.0, 0.0], [3.0, 0.0], [3.1, 0.0]])
    assert disk.contains(points).tolist() == [True, True, False]
    assert disk.interior(points).tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("center", "radius", "message"),
    [((0, 0), 0.0, "positive"), ((0, 0), -1.0, "positive"), ((0, 0, 0), 1.0, "2D")],
)
def test_disk_rejects_bad_parameters(center, radius, message):
    with pytest.raises(ValueError, match=message):
        Disk(center, radius)


def test_ellipse_membership_and_bbox():
    ellipse = Ellipse((3.5, 0), (2, 0.5))
    assert ellipse.bbox == Box((1.5, -0.5), (5.5, 0.5))
    assert ellipse.contains(np.array([5.5, 0.0])) and not ellipse.interior(
        np.array([5.5, 0.0])
    )


def test_ellipsoid_membership_and_bbox():
    # T27's domain, x^2 + 4 y^2 + 4 z^2 <= 1, moved off the origin.
    ellipsoid = Ellipsoid((1, 0, -1), (1, 0.5, 0.25))
    assert ellipsoid.dim == 3
    assert ellipsoid.bbox == Box((0.0, -0.5, -1.25), (2.0, 0.5, -0.75))
    on = np.array([[2.0, 0.0, -1.0], [1.0, -0.5, -1.0], [1.0, 0.0, -0.75]])
    assert np.all(ellipsoid.contains(on)) and not np.any(ellipsoid.interior(on))
    inside = np.array([1.5, 0.3, -1.1])  # level 0.25 + 0.36 + 0.16 = 0.77
    assert ellipsoid.contains(inside) and ellipsoid.interior(inside)
    outside = np.array([1.5, 0.4, -1.15])  # level 0.25 + 0.64 + 0.36 = 1.25
    assert not ellipsoid.contains(outside)
    assert ellipsoid.contains(np.full((4, 5, 3), (1.0, 0.0, -1.0))).shape == (4, 5)
    with pytest.raises(ValueError, match="shape"):
        ellipsoid.contains(np.zeros((2, 2)))


def test_half_disk_is_the_right_half_of_the_unit_disk():
    domain = HalfDisk()
    assert domain.dim == 2 and domain.bbox == Box((0, -1), (1, 1))
    # The straight side x = 0 and the arc are boundary, the rest inside.
    edge = np.array([[0.0, 0.5], [0.0, -1.0], [1.0, 0.0], [0.6, 0.8]])
    assert np.all(domain.contains(edge)) and not np.any(domain.interior(edge))
    # Neither capability of the neural solvers: they do not claim it.
    assert not isinstance(domain, BoundarySampling)
    assert not isinstance(domain, BoundaryDistance)


@pytest.mark.parametrize(
    ("point", "inside"),
    [
        ((0.5, 0.0), True),
        ((0.1, -0.9), True),
        ((-0.1, 0.0), False),  # the left half
        ((0.8, 0.7), False),  # outside the circle
        ((0.5, 1.0), False),
    ],
)
def test_half_disk_membership(point, inside):
    domain = HalfDisk()
    assert domain.contains(np.array(point)) == inside
    assert domain.interior(np.array(point)) == inside


@pytest.mark.parametrize(
    ("center", "axes", "message"),
    [
        ((0, 0, 0), (1, 1, 0), "positive"),
        ((0, 0, 0), (1, 1), "3D"),
        ((0, 0), (1, 1, 1), "3D"),
    ],
)
def test_ellipsoid_rejects_bad_parameters(center, axes, message):
    with pytest.raises(ValueError, match=message):
        Ellipsoid(center, axes)


def test_cut_quarter_disk_bbox_touches_the_domain_on_every_side():
    domain = CutQuarterDisk()
    root7 = np.sqrt(7.0)
    assert domain.dim == 2
    assert domain.bbox == Box((0, 0), ((1 + root7) / 4, 1))
    # (1/2, 0), where the cut meets the x axis, and (0, 1) lie on the
    # boundary; the corner where the cut meets the circle, which fixes the
    # right side of the bbox, does too up to rounding.
    edge = np.array([[0.5, 0.0], [0.0, 1.0]])
    assert np.all(domain.contains(edge)) and not np.any(domain.interior(edge))
    corner = np.array([(1 + root7) / 4, (root7 - 1) / 4])
    assert domain.interior(corner - np.array([1e-9, 0.0]))
    assert not domain.contains(corner + np.array([1e-9, 0.0]))


@pytest.mark.parametrize(
    ("point", "inside"),
    [
        ((0.3, 0.3), True),
        ((0.8, 0.2), False),  # below the cut y = x - 1/2
        ((0.7, 0.75), False),  # outside the unit circle
        ((-0.1, 0.5), False),
        ((0.3, -0.1), False),
    ],
)
def test_cut_quarter_disk_membership(point, inside):
    domain = CutQuarterDisk()
    assert domain.contains(np.array(point)) == inside
    assert domain.interior(np.array(point)) == inside


def test_disk_union_square_is_the_hull_of_the_disk_and_the_corner():
    domain = DiskUnionSquare()
    assert domain.dim == 2 and domain.bbox == Box((-1, -1), (1, 1))
    # The sides of the square touch the circle at (1, 0) and (0, 1), so
    # those points lie on the boundary, as does the corner (1, 1).
    edge = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.5], [-1.0, 0.0]])
    assert np.all(domain.contains(edge)) and not np.any(domain.interior(edge))


@pytest.mark.parametrize(
    ("point", "inside"),
    [
        ((0.9, 0.9), True),  # in the square, outside the disk
        ((-0.6, -0.6), True),  # in the disk, outside the square
        ((0.0, 0.5), True),  # on a side of the square, inside the disk
        ((0.9, -0.5), False),  # below the square, outside the disk
        ((1.1, 0.5), False),
        ((-0.9, 0.9), False),
    ],
)
def test_disk_union_square_membership(point, inside):
    domain = DiskUnionSquare()
    assert domain.contains(np.array(point)) == inside
    assert domain.interior(np.array(point)) == inside


@pytest.mark.parametrize(
    ("center", "axes", "message"),
    [((0, 0), (1, 0), "positive"), ((0, 0), (1,), "2D"), ((0,), (1, 1), "2D")],
)
def test_ellipse_rejects_bad_parameters(center, axes, message):
    with pytest.raises(ValueError, match=message):
        Ellipse(center, axes)


def test_domains_are_frozen_and_hashable():
    box = Box((0, 0), (1, 1))
    with pytest.raises(AttributeError):
        box.lo = (1, 1)  # ty: ignore[invalid-assignment]
    assert len({box, Box((0.0, 0.0), (1.0, 1.0)), Disk((0, 0), 1)}) == 2


SAMPLED = [
    Box((0, 0), (1, 1)),
    Box((0, -1, 2), (1, 2, 2.5)),
    Box((-1,), (3,)),
    Disk((1, -1), 2),
    CutQuarterDisk(),
    DiskUnionSquare(),
    HEXAGON,
]


def _on_the_boundary(domain, points):
    """Whether every point is in the closed domain up to rounding, at distance 0."""
    near = domain.contains(points) | (domain.boundary_distance(points) > -1e-12)
    return bool(np.all(near) and np.allclose(domain.boundary_distance(points), 0.0))


@pytest.mark.parametrize("domain", SAMPLED)
def test_sampled_boundary_points_lie_on_the_boundary(domain):
    assert isinstance(domain, BoundarySampling)
    assert isinstance(domain, BoundaryDistance)
    points = domain.sample_boundary(500, np.random.default_rng(0))
    assert points.shape == (500, domain.dim)
    assert _on_the_boundary(domain, points)


@pytest.mark.parametrize("domain", SAMPLED)
def test_boundary_points_depend_on_the_generator_alone(domain):
    first = domain.sample_boundary(50, np.random.default_rng(3))
    again = domain.sample_boundary(50, np.random.default_rng(3))
    other = domain.sample_boundary(50, np.random.default_rng(4))
    np.testing.assert_array_equal(first, again)
    assert np.array_equal(first, other) == (domain.dim == 1)  # 1D: two end points


@pytest.mark.parametrize("domain", SAMPLED)
def test_no_boundary_points_is_an_empty_array(domain):
    assert domain.sample_boundary(0, np.random.default_rng(0)).shape == (0, domain.dim)


def test_the_number_of_boundary_points_is_checked():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="n must be at least 0"):
        Box((0, 0), (1, 1)).sample_boundary(-1, rng)
    with pytest.raises(TypeError, match="n must be an integer"):
        CutQuarterDisk().sample_boundary(2.5, rng)  # ty: ignore[invalid-argument-type]


def test_box_faces_get_points_in_proportion_to_their_area():
    box = Box((0, 0, 0), (1, 2, 3))  # face areas 6, 6, 3, 3, 2, 2 for x, y, z
    points = box.sample_boundary(220, np.random.default_rng(0))
    on_face = [
        np.sum(points[:, axis] == end)
        for axis in range(3)
        for end in (box.lo[axis], box.hi[axis])
    ]
    assert on_face == [60, 60, 30, 30, 20, 20]


def test_cut_quarter_disk_sides_get_points_in_proportion_to_their_length():
    domain = CutQuarterDisk()
    points = domain.sample_boundary(1000, np.random.default_rng(0))
    x, y = points[:, 0], points[:, 1]
    bottom, left = np.sum(y == 0.0), np.sum(x == 0.0)
    arc = np.sum(np.isclose(x**2 + y**2, 1.0) & (x > 0) & (y > 0))
    cut = np.sum(np.isclose(y, x - 0.5) & (y > 0))
    cut_length = (np.sqrt(7.0) - 1.0) / (2.0 * np.sqrt(2.0))
    corner_angle = np.arctan2((np.sqrt(7.0) - 1.0) / 4.0, (1.0 + np.sqrt(7.0)) / 4.0)
    lengths = np.array([0.5, cut_length, np.pi / 2 - corner_angle, 1.0])
    expected = 1000 * lengths / lengths.sum()
    assert (bottom, cut, arc, left) == tuple(int(v) for v in _allocate(1000, lengths))
    np.testing.assert_allclose([bottom, cut, arc, left], expected, atol=1.0)


def test_disk_union_square_pieces_get_points_in_proportion_to_their_length():
    points = DiskUnionSquare().sample_boundary(1000, np.random.default_rng(0))
    x, y = points[:, 0], points[:, 1]
    on_arc = np.isclose(x**2 + y**2, 1.0) & ((x < 0) | (y < 0))
    arc, right, top = (int(np.sum(on)) for on in (on_arc, x == 1.0, y == 1.0))
    assert arc + right + top == 1000  # every point on one piece
    lengths = np.array([1.5 * np.pi, 1.0, 1.0])
    assert (arc, right, top) == tuple(int(v) for v in _allocate(1000, lengths))
    # Uniform in angle from pi/2 to 2 pi: a third of the arc's points in each
    # of the second, third and fourth quadrants.
    angle = np.mod(np.arctan2(y[on_arc], x[on_arc]), 2.0 * np.pi)
    quadrant = (angle // (np.pi / 2.0)).astype(int)
    share = np.bincount(quadrant, minlength=4) / arc
    np.testing.assert_allclose(share, [0.0, 1 / 3, 1 / 3, 1 / 3], atol=0.05)
    # Uniform along each side: about half of its points on either half.
    np.testing.assert_allclose(np.mean(y[x == 1.0] < 0.5), 0.5, atol=0.1)
    np.testing.assert_allclose(np.mean(x[y == 1.0] < 0.5), 0.5, atol=0.1)


def test_disk_union_square_sides_are_uniform_in_every_quarter():
    """A quarter of each side's points in each quarter of the side, which halves
    alone do not check: a side squeezed into its middle half keeps half of its
    points on either half (#169). About 1190 points per side, so a share within
    0.05 of 1/4 is four standard deviations."""
    points = DiskUnionSquare().sample_boundary(8000, np.random.default_rng(0))
    x, y = points[:, 0], points[:, 1]
    for along in (y[x == 1.0], x[y == 1.0]):
        quarters = np.histogram(along, bins=4, range=(0.0, 1.0))[0]
        np.testing.assert_allclose(quarters / along.size, 0.25, atol=0.05)


def test_polygon_edges_get_points_in_proportion_to_their_length():
    points = HEXAGON.sample_boundary(1000, np.random.default_rng(0))
    x, y = points[:, 0], points[:, 1]
    sides = np.sum(np.isclose(np.abs(x), 1.0) | np.isclose(np.abs(y), 1.0))
    cuts = np.sum(np.isclose(np.abs(x + y), 1.0))
    # The edges in vertex order: side, cut, side, side, cut, side.
    lengths = np.array([1.0, np.sqrt(2.0), 1.0, 1.0, np.sqrt(2.0), 1.0])
    counts = _allocate(1000, lengths)
    assert (sides, cuts) == (counts[[0, 2, 3, 5]].sum(), counts[[1, 4]].sum())


@pytest.mark.parametrize(
    ("point", "inside"),
    [
        ((0.0, 0.0), True),
        ((0.9, -0.9), True),
        ((0.6, 0.6), False),  # beyond the cut x + y = 1
        ((-0.6, -0.6), False),
        ((-0.99, 0.99), True),
        ((1.0, -0.5), False),  # on the side x = 1: closed, not open
    ],
)
def test_polygon_membership(point, inside):
    assert bool(HEXAGON.interior(np.array(point))) == inside
    assert bool(HEXAGON.contains(np.array([1.0, -0.5])))


def test_polygon_bbox_and_stored_vertices():
    assert HEXAGON.bbox == Box((-1, -1), (1, 1))
    assert HEXAGON.dim == 2
    assert HEXAGON.vertices[0] == (1.0, -1.0)
    assert all(isinstance(c, float) for v in HEXAGON.vertices for c in v)


@pytest.mark.parametrize(
    ("vertices", "message"),
    [
        (((0, 0), (1, 0)), "three or more vertices"),
        (((0, 0, 0), (1, 0, 0), (0, 1, 0)), "three or more vertices"),
        (((0, 0), (0, 1), (1, 0)), "counterclockwise"),  # clockwise
        (((0, 0), (1, 0), (2, 0), (0, 1)), "counterclockwise"),  # collinear
        (((0, 0), (2, 0), (2, 2), (1, 0.5), (0, 2)), "counterclockwise"),  # concave
    ],
)
def test_polygon_rejects_bad_vertices(vertices, message):
    with pytest.raises(ValueError, match=message):
        ConvexPolygon(vertices)


def test_allocation_adds_up_and_rounds_by_largest_remainder():
    counts = _allocate(10, np.array([1.0, 1.0, 1.0]))
    assert counts.tolist() == [4, 3, 3]
    assert _allocate(0, np.array([2.0, 1.0])).tolist() == [0, 0]
    assert _allocate(7, np.array([0.5, 0.25, 0.25])).sum() == 7


@pytest.mark.parametrize(
    ("domain", "point", "distance"),
    [
        (Box((0, 0), (1, 2)), (0.25, 1.5), 0.25),
        (Box((0, 0, 0), (1, 1, 1)), (0.5, 0.5, 0.9), 0.1),
        (Disk((1, 0), 2), (0.5, 0.0), 1.5),
        (CutQuarterDisk(), (0.1, 0.5), 0.1),  # the y axis is nearest
        (CutQuarterDisk(), (0.5, 0.1), 0.1 / np.sqrt(2.0)),  # the cut
        (CutQuarterDisk(), (0.3, 0.8), 1.0 - np.hypot(0.3, 0.8)),  # the arc
        (DiskUnionSquare(), (0.9, 0.6), 0.1),  # the side x = 1, outside the disk
        (DiskUnionSquare(), (0.2, 0.7), 0.3),  # the side y = 1, inside the disk
        (DiskUnionSquare(), (-0.3, 0.4), 0.5),  # the arc, in the second quadrant
        (DiskUnionSquare(), (0.6, -0.8), 0.0),  # on the arc
        (DiskUnionSquare(), (0.0, 0.0), 1.0),
        (HEXAGON, (0.0, 0.0), 1.0 / np.sqrt(2.0)),  # the two cuts
        (HEXAGON, (-0.8, 0.5), 0.2),  # the side x = -1
        (HEXAGON, (0.5, 0.3), 0.2 / np.sqrt(2.0)),  # the cut x + y = 1
    ],
)
def test_boundary_distance_is_the_distance_to_the_nearest_side(domain, point, distance):
    assert domain.boundary_distance(np.array(point)) == pytest.approx(distance)


def _disk_union_square_boundary(count):
    """``count`` evenly spaced points on each of its three pieces, ends included."""
    s = np.linspace(0.0, 1.0, count)[:, None]
    theta = np.linspace(np.pi / 2.0, 2.0 * np.pi, count)[:, None]
    return np.concatenate(
        [
            np.hstack([np.cos(theta), np.sin(theta)]),
            np.hstack([np.ones_like(s), s]),
            np.hstack([s, np.ones_like(s)]),
        ]
    )


def test_disk_union_square_distance_is_the_brute_force_distance():
    """Against the nearest of many points on the boundary, all four quadrants."""
    domain = DiskUnionSquare()
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, size=(4000, 2))
    x = x[domain.contains(x)]
    assert all(
        np.any((x[:, 0] * sx > 0) & (x[:, 1] * sy > 0))
        for sx in (-1, 1)
        for sy in (-1, 1)
    )
    count = 20_001
    nearest, _ = KDTree(_disk_union_square_boundary(count)).query(x)
    # The nearest boundary point lies within half a spacing of a sampled one.
    spacing = 1.5 * np.pi / (count - 1)
    distance = domain.boundary_distance(x)
    assert np.all(distance <= nearest + 1e-12)
    np.testing.assert_allclose(distance, nearest, rtol=0.0, atol=spacing / 2.0)


def test_boundary_distance_keeps_the_leading_shape():
    assert CutQuarterDisk().boundary_distance(np.full((3, 4, 2), 0.2)).shape == (3, 4)


def test_ellipse_samples_its_boundary_but_does_not_know_its_distance():
    ellipse = Ellipse((0, 0), (2, 1))
    assert isinstance(ellipse, BoundarySampling)
    assert not isinstance(ellipse, BoundaryDistance)


def test_ellipse_boundary_points_lie_on_it_uniform_in_arc_length():
    ellipse = Ellipse((3.5, 0), (2, 0.5))  # T12's target
    points = ellipse.sample_boundary(20_000, np.random.default_rng(0))
    assert points.shape == (20_000, 2)
    level = np.sum(((points - (3.5, 0)) / (2, 0.5)) ** 2, axis=-1)
    np.testing.assert_allclose(level, 1.0, rtol=1e-12)
    # The arc |y_2| < 0.25 is the two ends near (1.5, 0) and (5.5, 0); its
    # share of the length, by quadrature of the speed, is about 0.18, while a
    # sample uniform in the parameter would put a third of the points there.
    t = np.linspace(0.0, 2.0 * np.pi, 200_001)
    speed = np.hypot(2 * np.sin(t), 0.5 * np.cos(t))
    share = np.sum(speed[np.abs(0.5 * np.sin(t)) < 0.25]) / np.sum(speed)
    assert np.mean(np.abs(points[:, 1]) < 0.25) == pytest.approx(share, abs=0.01)
    again = ellipse.sample_boundary(20_000, np.random.default_rng(0))
    np.testing.assert_array_equal(points, again)
    assert ellipse.sample_boundary(0, np.random.default_rng(0)).shape == (0, 2)
