import math

import numpy as np
import pytest

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d, point_position_wrt_line
from LiquidRed.grid import Renderer
from LiquidRed.mesh import Mesh

COLOR = (200, 120, 60)


def _renderer(position=(0.0, 0.0, 0.0), target=None, width=96, height=64):
    camera = Camera(position=position, fov=75.0)
    if target is not None:
        camera.look_at(target)
    renderer = Renderer(camera, np.array([0.3, -1.0, -0.4]), width, height)
    renderer.clear_grid(background=(5, 5, 5))
    return renderer


def _viewpoints(count=40, distance=6.0, seed=7):
    """Camera positions on a sphere around the origin (all outside a small object)."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        yield tuple(direction * distance)


def _triangle(front=True):
    """A triangle 5 units in front of a camera at the origin looking along +z."""
    a, b, c = Point3d(-1.0, -1.0, 5.0), Point3d(-1.0, 1.0, 5.0), Point3d(1.0, -1.0, 5.0)
    return (a, b, c) if front else (a, c, b)


def _covered(renderer):
    """Pixels that differ from the background (meshes are lit, so they are not exactly COLOR)."""
    return (renderer.color != 5).any(axis=2)


def test_front_facing_is_counter_clockwise_on_screen_with_positive_area():
    renderer = _renderer()
    p = [renderer.plot_point(v) for v in _triangle(front=True)]
    # top-left -> bottom-left -> top-right is counter-clockwise on screen (y points down)
    assert point_position_wrt_line(p[0], p[1], p[2].x, p[2].y) > 0
    q = [renderer.plot_point(v) for v in _triangle(front=False)]
    assert point_position_wrt_line(q[0], q[1], q[2].x, q[2].y) < 0


def test_draw_triangle_default_draws_both_sides():
    for front in (True, False):
        renderer = _renderer()
        renderer.draw_triangle(*_triangle(front), color=COLOR)
        assert _covered(renderer).sum() > 20


def test_draw_triangle_cull_back_keeps_front_and_skips_back():
    front = _renderer()
    front.draw_triangle(*_triangle(True), color=COLOR, cull="back")
    reference = _renderer()
    reference.draw_triangle(*_triangle(True), color=COLOR)
    np.testing.assert_array_equal(front.color, reference.color)
    assert _covered(front).sum() > 20

    back = _renderer()
    back.draw_triangle(*_triangle(False), color=COLOR, cull="back")
    assert not _covered(back).any()


def test_cull_accepts_positional_argument():
    renderer = _renderer()
    renderer.draw_triangle(*_triangle(False), None, COLOR, True, "back")
    assert not _covered(renderer).any()


def test_clipped_triangle_keeps_its_winding_when_culling():
    # A large triangle that crosses the near plane is split into pieces, which must all keep
    # the original facing.
    big_front = (Point3d(-6.0, -6.0, 0.05), Point3d(-6.0, 6.0, 6.0), Point3d(6.0, -6.0, 6.0))
    big_back = (big_front[0], big_front[2], big_front[1])
    for triangle, should_draw in ((big_front, True), (big_back, False)):
        none = _renderer()
        none.draw_triangle(*triangle, color=COLOR)
        culled = _renderer()
        culled.draw_triangle(*triangle, color=COLOR, cull="back")
        assert _covered(none).sum() > 50
        if should_draw:
            np.testing.assert_array_equal(culled.color, none.color)
        else:
            assert not _covered(culled).any()


def test_draw_plane_cull_back():
    corners = [Point3d(-1.0, -1.0, 5.0), Point3d(-1.0, 1.0, 5.0), Point3d(1.0, 1.0, 5.0), Point3d(1.0, -1.0, 5.0)]
    for order, should_draw in ((corners, True), (corners[::-1], False)):
        for two_sided in (False, True):  # lighting must not change which side is the front
            plain = _renderer()
            plain.draw_plane(*order, color=COLOR, two_sided=two_sided)
            culled = _renderer()
            culled.draw_plane(*order, color=COLOR, two_sided=two_sided, cull="back")
            assert (plain.color != 5).any()
            if should_draw:
                np.testing.assert_array_equal(culled.color, plain.color)
            else:
                np.testing.assert_array_equal(culled.color, _renderer().color)


def test_mesh_plane_faces_up_and_is_only_visible_from_above():
    plane = Mesh.plane(4.0, 4.0)
    above = _renderer(position=(0.0, -3.0, -4.0), target=(0.0, 0.0, 0.0))  # up is negative y
    above.draw_mesh(plane, color=COLOR, cull="back")
    assert _covered(above).sum() > 50
    below = _renderer(position=(0.0, 3.0, -4.0), target=(0.0, 0.0, 0.0))
    below.draw_mesh(plane, color=COLOR, cull="back")
    assert not _covered(below).any()
    below_none = _renderer(position=(0.0, 3.0, -4.0), target=(0.0, 0.0, 0.0))
    below_none.draw_mesh(plane, color=COLOR)
    assert _covered(below_none).sum() > 50


class _Spy:
    """Count how many triangles reach the rasterizer."""

    def __init__(self, renderer, monkeypatch):
        self.count = 0
        original = renderer._rasterize_triangle

        def spy(*args, **kwargs):
            self.count += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(renderer, "_rasterize_triangle", spy)


def test_closed_cube_draws_at_most_6_of_12_triangles_from_any_viewpoint(monkeypatch):
    # Count triangles through the per-triangle path; with numba they go to the batch kernel instead.
    monkeypatch.setattr("LiquidRed.grid.njit", None)
    cube = Mesh.box(2.0, 2.0, 2.0)
    assert len(cube.faces) == 12
    for position in _viewpoints():
        renderer = _renderer(position=position, target=(0.0, 0.0, 0.0))
        spy = _Spy(renderer, monkeypatch)
        renderer.draw_mesh(cube, color=COLOR, cull="back")
        assert 1 <= spy.count <= 6

        everything = _renderer(position=position, target=(0.0, 0.0, 0.0))
        spy_all = _Spy(everything, monkeypatch)
        everything.draw_mesh(cube, color=COLOR)
        assert spy_all.count == 12


@pytest.mark.parametrize("mesh", [Mesh.box(2.0, 1.0, 3.0), Mesh.sphere(1.5, 12)], ids=["box", "sphere"])
def test_nothing_visibly_disappears_from_closed_objects(mesh):
    for position in _viewpoints(count=30):
        none = _renderer(position=position, target=(0.0, 0.0, 0.0))
        none.draw_mesh(mesh, color=COLOR)
        culled = _renderer(position=position, target=(0.0, 0.0, 0.0))
        culled.draw_mesh(mesh, color=COLOR, cull="back")
        assert _covered(none).sum() > 30
        np.testing.assert_array_equal(culled.color, none.color)
        np.testing.assert_array_equal(culled.z_buffer, none.z_buffer)


@pytest.mark.parametrize("mesh", [Mesh.box(2.0, 2.0, 2.0), Mesh.sphere(1.5, 10)], ids=["box", "sphere"])
def test_projected_area_sign_matches_the_outward_normal(mesh):
    """Positive projected area <=> the triangle's outward normal points toward the camera."""
    checked = 0
    for position in _viewpoints(count=20):
        renderer = _renderer(position=position, target=(0.0, 0.0, 0.0))
        eye = np.array(position)
        for face, normal in zip(mesh.faces, mesh.face_normals, strict=True):
            tri = mesh.vertices[face]
            facing = float(np.dot(normal, eye - tri.mean(axis=0)))
            if abs(facing) < 1e-3:
                continue
            p = [renderer.plot_point(Point3d(*v)) for v in tri]
            area = point_position_wrt_line(p[0], p[1], p[2].x, p[2].y)
            assert (area > 0) == (facing > 0)
            checked += 1
    assert checked > 100


def test_cull_none_is_the_default_so_existing_code_is_unchanged():
    cube = Mesh.box(2.0, 2.0, 2.0)
    default = _renderer(position=(3.0, -4.0, -5.0), target=(0.0, 0.0, 0.0))
    default.draw_mesh(cube, color=COLOR)
    explicit = _renderer(position=(3.0, -4.0, -5.0), target=(0.0, 0.0, 0.0))
    explicit.draw_mesh(cube, color=COLOR, cull="none")
    np.testing.assert_array_equal(default.color, explicit.color)


@pytest.mark.parametrize("bad", ["front", "BACK", "", None, 1])
def test_invalid_cull_values_raise_value_error(bad):
    renderer = _renderer()
    with pytest.raises(ValueError):
        renderer.draw_triangle(*_triangle(), color=COLOR, cull=bad)
    with pytest.raises(ValueError):
        renderer.draw_plane(*_triangle(), Point3d(1.0, 1.0, 5.0), color=COLOR, cull=bad)
    with pytest.raises(ValueError):
        renderer.draw_mesh(Mesh.box(1.0, 1.0, 1.0), color=COLOR, cull=bad)


def test_character_path_is_culled_too():
    renderer = Renderer(Camera(position=(0.0, 0.0, 0.0), fov=75.0), np.array([0.3, -1.0, -0.4]), 96, 64)
    renderer.clear_grid()
    renderer.draw_triangle(*_triangle(False), char="*", cull="back")
    assert (renderer.grid == " ").all()
    renderer.draw_triangle(*_triangle(True), char="*", cull="back")
    assert (renderer.grid == "*").sum() > 20


def test_view_from_inside_a_closed_box_sees_nothing_with_culling():
    # Documented trade-off: from inside a closed object every face is a back face.
    renderer = _renderer(position=(0.0, 0.0, 0.0), target=(0.0, 0.0, 5.0))
    renderer.draw_mesh(Mesh.box(10.0, 10.0, 10.0), color=COLOR, cull="back")
    assert not _covered(renderer).any()
    plain = _renderer(position=(0.0, 0.0, 0.0), target=(0.0, 0.0, 5.0))
    plain.draw_mesh(Mesh.box(10.0, 10.0, 10.0), color=COLOR)
    assert _covered(plain).sum() > 100
    assert math.isfinite(plain.z_buffer[plain.z_buffer < np.inf].max())
