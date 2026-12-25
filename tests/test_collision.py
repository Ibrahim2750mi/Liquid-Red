import pytest

from LiquidRed.collision import AABB, Circle, Hit, collide, resolve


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
    assert h_in.normal == (1.0, 0.0)
    assert h_in.depth == pytest.approx(1.5)
