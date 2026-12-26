import math

import pytest

from LiquidRed.collision import AABB, OBB, Circle, Hit, collide, resolve, sweep_circle


def test_circle_circle_separated_and_touching():
    assert collide(Circle(0.0, 0.0, 1.0), Circle(3.0, 0.0, 1.0)) is None
    assert collide(Circle(0.0, 0.0, 1.0), Circle(2.0, 0.0, 1.0)) is None


def test_circle_circle_overlap_and_resolve():
    a = Circle(0.0, 0.0, 1.0)
    b = Circle(1.5, 0.0, 1.0)
    hit = collide(a, b)
    assert hit == Hit(normal=(1.0, 0.0), depth=pytest.approx(0.5))

    ra, rb = resolve(a, b, hit, mass_a=1.0, mass_b=1.0)
    assert isinstance(ra, Circle) and isinstance(rb, Circle)
    assert collide(ra, rb) is None
    assert ra.x == pytest.approx(-0.25)
    assert rb.x == pytest.approx(1.75)


def test_aabb_aabb_overlap_and_resolve():
    a = AABB(0.0, 2.0, 0.0, 2.0)
    b = AABB(1.5, 4.0, 0.0, 2.0)
    hit = collide(a, b)
    assert hit is not None
    assert hit.normal == (1.0, 0.0)
    assert hit.depth == pytest.approx(0.5)

    ra, rb = resolve(a, b, hit, mass_a=1.0, mass_b=3.0)
    assert collide(ra, rb) is None


def test_circle_aabb_symmetry_and_inside_case():
    box = AABB(0.0, 4.0, 0.0, 4.0)
    c_out = Circle(-0.5, 2.0, 1.0)
    h_ca = collide(c_out, box)
    h_ac = collide(box, c_out)
    assert h_ca is not None and h_ac is not None
    assert h_ca.depth == pytest.approx(0.5)
    assert h_ca.normal == (-h_ac.normal[0], -h_ac.normal[1])

    c_in = Circle(3.5, 2.0, 1.0)
    h_in = collide(c_in, box)
    assert h_in is not None
    assert h_in.normal == (-1.0, 0.0)
    assert h_in.depth == pytest.approx(1.5)


@pytest.mark.parametrize("angle", [0.0, math.pi / 4, math.pi / 2])
def test_circle_obb_rotated(angle):
    box = OBB(0.0, 0.0, 2.0, 0.5, angle)
    distance = 2.2
    circle = Circle(
        distance * math.cos(angle),
        -distance * math.sin(angle),
        0.5,
    )

    hit = collide(circle, box)

    assert hit is not None
    assert hit.depth == pytest.approx(0.3)
    assert hit.normal == pytest.approx(
        (-math.cos(angle), math.sin(angle))
    )


def test_obb_zero_angle_matches_aabb():
    aabb_a = AABB(0.0, 2.0, 0.0, 2.0)
    aabb_b = AABB(1.5, 3.5, 0.0, 2.0)

    obb_a = OBB(1.0, 1.0, 1.0, 1.0)
    obb_b = OBB(2.5, 1.0, 1.0, 1.0)

    assert collide(obb_a, obb_b) == collide(aabb_a, aabb_b)


def test_obb_obb_rotated_collision():
    a = OBB(0.0, 0.0, 2.0, 0.5, math.pi / 4)
    b = OBB(0.0, 1.0, 2.0, 0.5, math.pi / 4)

    assert collide(a, b) is not None


def test_obb_obb_projection_radii_follow_engine_yaw():
    angle = math.pi / 4
    distance = 3.0

    a = OBB(0.0, 0.0, 2.0, 0.5, angle)
    b = OBB(
        distance * math.cos(angle),
        -distance * math.sin(angle),
        2.0,
        0.5,
        angle,
    )

    hit = collide(a, b)

    assert hit is not None
    assert hit.depth == pytest.approx(1.0)


def test_obb_collision_symmetry():
    a = OBB(0.0, 0.0, 2.0, 1.0, math.pi / 4)
    b = OBB(1.0, 0.0, 2.0, 1.0, 0.0)

    hit_ab = collide(a, b)
    hit_ba = collide(b, a)

    assert hit_ab is not None
    assert hit_ba is not None
    assert hit_ab.depth == pytest.approx(hit_ba.depth)
    assert hit_ab.normal == pytest.approx(
        (-hit_ba.normal[0], -hit_ba.normal[1])
    )


def test_sweep_circle_hits_thin_aabb_without_tunnelling():
    circle = Circle(-10.0, 0.0, 0.5)
    wall = AABB(-0.1, 0.1, -5.0, 5.0)

    result = sweep_circle(circle, 20.0, 0.0, wall)

    assert result is not None
    assert result.time == pytest.approx(0.47)
    assert result.hit.normal == (1.0, 0.0)


def test_sweep_circle_returns_earliest_circle_contact():
    circle = Circle(0.0, 0.0, 1.0)
    target = Circle(5.0, 0.0, 1.0)

    result = sweep_circle(circle, 10.0, 0.0, target)

    assert result is not None
    assert result.time == pytest.approx(0.3)


def test_sweep_circle_against_rotated_obb():
    circle = Circle(-5.0, 0.0, 0.5)
    wall = OBB(0.0, 0.0, 0.1, 3.0, math.pi / 4)

    result = sweep_circle(circle, 10.0, 0.0, wall)

    assert result is not None
    assert 0.0 <= result.time <= 1.0


def test_sweep_circle_stationary_overlap():
    circle = Circle(0.0, 0.0, 1.0)
    target = AABB(-0.5, 0.5, -0.5, 0.5)

    result = sweep_circle(circle, 0.0, 0.0, target)

    assert result is not None
    assert result.time == 0.0


def test_sweep_circle_does_not_hit_aabb_corner_when_it_misses():
    circle = Circle(-2.0, -0.6, 0.5)
    box = AABB(0.0, 1.0, 0.0, 1.0)

    assert sweep_circle(circle, 4.0, 0.0, box) is None


def test_sweep_zero_radius_circle_against_aabb():
    circle = Circle(-2.0, 0.5, 0.0)
    box = AABB(0.0, 1.0, 0.0, 1.0)

    result = sweep_circle(circle, 4.0, 0.0, box)

    assert result is not None
    assert result.time == pytest.approx(0.5)


def test_sweep_circle_circle_touching_and_moving_inward():
    circle = Circle(0.0, 0.0, 1.0)
    target = Circle(2.0, 0.0, 1.0)

    result = sweep_circle(circle, 1.0, 0.0, target)

    assert result is not None
    assert result.time == 0.0


def test_obb_collides_with_aabb():
    obb = OBB(0.0, 0.0, 2.0, 0.5, math.pi / 4)
    aabb = AABB(0.5, 1.5, 0.0, 1.0)

    assert collide(obb, aabb) is not None
    assert collide(aabb, obb) is not None


def test_resolve_preserves_obb_rotation():
    obb = OBB(0.0, 0.0, 2.0, 0.5, math.pi / 4)
    other = Circle(0.0, 0.0, 1.0)
    hit = collide(other, obb)

    assert hit is not None

    resolved_other, resolved_obb = resolve(other, obb, hit)

    assert resolved_obb.angle == pytest.approx(math.pi / 4)


def _separated(a, b):
    hit = collide(a, b)
    # Shapes pushed apart can be left touching with a tiny overlap from floating-point rounding.
    return hit is None or hit.depth < 1e-9


def test_aabb_inside_aabb_depth_is_push_out_distance():
    outer = AABB(0.0, 10.0, 0.0, 10.0)
    inner = AABB(4.0, 6.0, 3.0, 7.0)
    hit = collide(outer, inner)

    assert hit is not None
    assert hit.depth == pytest.approx(6.0)

    ra, rb = resolve(outer, inner, hit, mass_a=0.0)
    assert ra == outer
    assert _separated(ra, rb)


def test_aabb_sticking_through_aabb_pushes_out_along_z():
    a = AABB(0.0, 10.0, 0.0, 2.0)
    b = AABB(4.0, 6.0, -1.0, 5.0)
    hit = collide(a, b)

    assert hit is not None
    assert hit.normal[0] == 0.0
    assert hit.depth == pytest.approx(3.0)

    ra, rb = resolve(a, b, hit)
    assert _separated(ra, rb)


def test_circle_inside_circle_separates():
    a = Circle(0.0, 0.0, 1.0)
    b = Circle(0.2, 0.0, 3.0)
    hit = collide(a, b)

    assert hit is not None
    assert hit.depth == pytest.approx(3.8)

    ra, rb = resolve(a, b, hit)
    assert _separated(ra, rb)


def test_circle_at_centre_of_aabb_separates():
    circle = Circle(5.0, 5.0, 1.0)
    box = AABB(0.0, 10.0, 0.0, 10.0)
    hit = collide(circle, box)

    assert hit is not None
    assert hit.depth == pytest.approx(6.0)

    rc, rb = resolve(circle, box, hit, mass_b=0.0)
    assert rb == box
    assert _separated(rc, rb)


@pytest.mark.parametrize(
    ("circle", "normal"),
    [
        (Circle(9.0, 5.0, 1.0), (-1.0, 0.0)),
        (Circle(1.0, 5.0, 1.0), (1.0, 0.0)),
        (Circle(5.0, 9.5, 1.0), (0.0, -1.0)),
        (Circle(5.0, 0.5, 1.0), (0.0, 1.0)),
    ],
)
def test_off_centre_circle_inside_aabb_is_pushed_out_through_nearest_side(circle, normal):
    box = AABB(0.0, 10.0, 0.0, 10.0)
    hit = collide(circle, box)

    assert hit is not None
    assert hit.normal == normal

    rc, rb = resolve(circle, box, hit, mass_b=0.0)
    assert _separated(rc, rb)
    # The circle leaves through the side it was nearest to, not the far one.
    assert rc.x == pytest.approx(circle.x - normal[0] * hit.depth)
    assert rc.z == pytest.approx(circle.z - normal[1] * hit.depth)


@pytest.mark.parametrize("angle", [0.3, math.pi / 4, 2.0])
def test_circle_inside_rotated_obb_separates(angle):
    box = OBB(0.0, 0.0, 4.0, 1.5, angle)
    # 3 units along the box's local x axis, (cos a, -sin a): inside, near the short end.
    circle = Circle(3.0 * math.cos(angle), -3.0 * math.sin(angle), 0.5)
    hit = collide(circle, box)

    assert hit is not None

    rc, rb = resolve(circle, box, hit, mass_b=0.0)
    assert _separated(rc, rb)
