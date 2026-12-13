import random
import warnings

import numpy as np
import pytest

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d, point_position_wrt_line
from LiquidRed.grid import (
    Renderer,
    clip_triangle_attributes,
    clip_triangle_near,
    interpolate_attribute,
)
from LiquidRed.objects import Cube


def _make_renderer(position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, fov=75.0, width=64, height=48, near=0.1):
    cam = Camera(position=position, yaw=yaw, pitch=pitch, fov=fov)
    return Renderer(cam, np.array([0.0, 0.0, -1.0]), width, height, near=near)


def _reference_project_3d(renderer, point):
    """Verbatim pre-clipping Renderer.project_3d for pixel-equivalence checks."""
    fov_deg = renderer.camera.effective_fov(renderer.canvas_width)
    focal_px = (renderer.canvas_width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    base = max(point.z, 0.01)

    screen_x = point.x * focal_px / base + renderer.canvas_width / 2.0
    screen_y = point.y * focal_px / base + renderer.canvas_height / 2.0

    return Point3d(screen_x, screen_y, point.z)


def _reference_plot_point(renderer, p):
    """Verbatim pre-clipping Renderer.plot_point for pixel-equivalence checks."""
    p = _reference_project_3d(
        renderer,
        renderer.camera.pitch(
            renderer.camera.yaw(
                Point3d(p.x - renderer.camera.x, p.y - renderer.camera.y, p.z - renderer.camera.z),
            )
        ),
    )
    return Point3d(p.x, p.y, p.z)


def _reference_draw_triangle(renderer, w1, w2, w3, char=None, color=None):
    """Verbatim pre-clipping Renderer.draw_triangle for pixel-equivalence checks."""
    v1 = _reference_plot_point(renderer, w1)
    v2 = _reference_plot_point(renderer, w2)
    v3 = _reference_plot_point(renderer, w3)

    min_x = int(max(0, np.floor(min(v1.x, v2.x, v3.x))))
    max_x = int(min(renderer.canvas_width - 1, np.ceil(max(v1.x, v2.x, v3.x))))
    min_y = int(max(0, np.floor(min(v1.y, v2.y, v3.y))))
    max_y = int(min(renderer.canvas_height - 1, np.ceil(max(v1.y, v2.y, v3.y))))

    if min_x >= max_x or min_y >= max_y:
        return

    xs = np.arange(min_x, max_x + 1)
    ys = np.arange(min_y, max_y + 1)
    gx, gy = np.meshgrid(xs, ys)

    area = point_position_wrt_line(v1, v2, v3.x, v3.y)
    if area == 0:
        return

    w1_b = point_position_wrt_line(v2, v3, gx, gy) / area
    w2_b = point_position_wrt_line(v3, v1, gx, gy) / area
    w3_b = point_position_wrt_line(v1, v2, gx, gy) / area

    eps = -1e-9
    inside = (w1_b >= eps) & (w2_b >= eps) & (w3_b >= eps)

    z = w1_b * v1.z + w2_b * v2.z + w3_b * v3.z

    abs_gy = gy[inside]
    abs_gx = gx[inside]
    abs_z = z[inside]
    if char is None and color is None:
        char = "#"
    visible = renderer.is_visible(abs_gx, abs_gy, abs_z, char or "+")
    if char is not None:
        renderer.grid[abs_gy[visible], abs_gx[visible]] = char
    if color is not None:
        renderer.color[abs_gy[visible], abs_gx[visible]] = color


def test_renderer_near_default_and_setter():
    default_renderer = Renderer(Camera(), np.array([0.0, 0.0, -1.0]), 32, 24)
    assert default_renderer.near == pytest.approx(0.1)

    custom_renderer = _make_renderer(near=0.25)
    assert custom_renderer.near == pytest.approx(0.25)

    custom_renderer.near = 0.5
    assert custom_renderer.near == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bad_near",
    [
        0,
        0.0,
        -0.1,
        True,
        False,
        np.bool_(True),
        None,
        "0.1",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_renderer_near_rejects_invalid_values(bad_near):
    with pytest.raises(ValueError, match="near"):
        Renderer(Camera(), np.array([0.0, 0.0, -1.0]), 32, 24, near=bad_near)

    renderer = _make_renderer()
    with pytest.raises(ValueError, match="near"):
        renderer.near = bad_near
    assert renderer.near == pytest.approx(0.1)


def test_world_to_camera_matches_camera_transform():
    poses = [
        ((0.0, 0.0, 0.0), 0.0, 0.0),
        ((2.5, -1.5, -4.0), 0.7, -0.2),
        ((-3.0, 1.0, 5.0), -1.2, 0.4),
    ]
    world_pts = [Point3d(1.0, -2.0, 3.0), Point3d(-4.0, 0.5, -2.0), Point3d(2.5, -1.5, -4.0)]

    for pos, yaw, pitch in poses:
        renderer = _make_renderer(position=pos, yaw=yaw, pitch=pitch)
        cam = renderer.camera
        for pt in world_pts:
            expected_cam = cam.pitch(cam.yaw(Point3d(pt.x - cam.x, pt.y - cam.y, pt.z - cam.z)))
            assert renderer.world_to_camera(pt) == expected_cam
            if expected_cam.z > 0.0:
                assert renderer.plot_point(pt) == renderer.project_3d(expected_cam)


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clip_triangle_near not implemented")
def test_clip_triangle_all_inside():
    tri = (Point3d(-1.0, 0.0, 1.0), Point3d(1.0, 0.0, 2.0), Point3d(0.0, 1.0, 3.0))
    assert clip_triangle_near(*tri, near=0.5) == [tri]


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clip_triangle_near not implemented")
def test_clip_triangle_all_outside():
    tri = (Point3d(-1.0, 0.0, -2.0), Point3d(1.0, 0.0, 0.0), Point3d(0.0, 1.0, 0.05))
    assert clip_triangle_near(*tri, near=0.1) == []


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clip_triangle_near not implemented")
def test_clip_triangle_one_vertex_outside_produces_two_triangles():
    a = Point3d(-2.0, 0.0, 5.0)
    b = Point3d(2.0, 0.0, 5.0)
    c = Point3d(0.0, 4.0, -3.0)
    orig_normal = np.cross(
        np.array([b.x - a.x, b.y - a.y, b.z - a.z]),
        np.array([c.x - a.x, c.y - a.y, c.z - a.z]),
    )

    clipped = clip_triangle_near(a, b, c, near=0.4)
    assert len(clipped) == 2

    all_z = [pt.z for tri in clipped for pt in tri]
    assert min(all_z) >= 0.4
    on_plane = [
        (round(pt.x, 6), round(pt.y, 6), round(pt.z, 6)) for tri in clipped for pt in tri if abs(pt.z - 0.4) < 1e-9
    ]
    assert (0.85, 2.3, 0.4) in on_plane
    assert (-0.85, 2.3, 0.4) in on_plane

    for p0, p1, p2 in clipped:
        normal = np.cross(
            np.array([p1.x - p0.x, p1.y - p0.y, p1.z - p0.z]),
            np.array([p2.x - p0.x, p2.y - p0.y, p2.z - p0.z]),
        )
        assert float(np.dot(normal, orig_normal)) > 0.0


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clip_triangle_near not implemented")
def test_clip_triangle_two_vertices_outside_produces_one_triangle():
    a = Point3d(0.0, 0.0, 2.0)
    b = Point3d(2.0, 0.0, -2.0)
    c = Point3d(-2.0, 2.0, -2.0)
    clipped = clip_triangle_near(a, b, c, near=1.0)
    assert len(clipped) == 1
    p0, p1, p2 = clipped[0]
    for pt in (p0, p1, p2):
        assert pt.z >= 1.0


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clip_triangle_near not implemented")
def test_clip_triangle_vertex_exactly_on_plane():
    near = 0.5
    # 1 on plane + 2 inside -> 1 unchanged triangle
    tri_on_in = (Point3d(-1.0, 0.0, near), Point3d(1.0, 0.0, 2.0), Point3d(0.0, 1.0, 3.0))
    assert len(clip_triangle_near(*tri_on_in, near=near)) == 1

    # 1 on plane + 1 inside + 1 outside -> 1 non-degenerate triangle (no duplicate sliver)
    tri_mixed = (Point3d(0.0, 0.0, near), Point3d(2.0, 0.0, 1.5), Point3d(0.0, 2.0, -0.5))
    clipped_mixed = clip_triangle_near(*tri_mixed, near=near)
    assert len(clipped_mixed) == 1
    assert len(set(clipped_mixed[0])) == 3

    # 1 on plane + 2 outside -> []
    assert (
        clip_triangle_near(Point3d(0.0, 0.0, near), Point3d(1.0, 0.0, -1.0), Point3d(0.0, 1.0, -2.0), near=near) == []
    )

    # 2 on plane + 1 outside -> []
    assert (
        clip_triangle_near(Point3d(0.0, 0.0, near), Point3d(1.0, 0.0, near), Point3d(0.0, 1.0, -1.0), near=near) == []
    )


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: interpolate_attribute not implemented")
def test_interpolate_attribute_scalars_tuples_and_uint8_arrays():
    assert interpolate_attribute(5.0, -3.0, 0.575) == pytest.approx(0.4)
    assert interpolate_attribute((0.0, 1.0), (1.0, 0.0), 0.25) == pytest.approx((0.25, 0.75))

    c_a = np.array([20, 100, 200], dtype=np.uint8)
    c_b = np.array([200, 50, 100], dtype=np.uint8)
    np.testing.assert_allclose(interpolate_attribute(c_a, c_b, 0.5), [110.0, 75.0, 150.0])

    with pytest.raises(ValueError):
        interpolate_attribute((1.0, 2.0), (1.0, 2.0, 3.0), 0.5)


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clip_triangle_attributes not implemented")
def test_clip_triangle_attributes_interpolates_color_and_uv():
    a = Point3d(-2.0, 0.0, 5.0)
    b = Point3d(2.0, 0.0, 5.0)
    c = Point3d(0.0, 4.0, -3.0)
    uvs = ((0.0, 0.0), (1.0, 0.0), (0.5, 1.0))

    clipped = clip_triangle_attributes(a, b, c, uvs, near=0.4)
    assert len(clipped) == 2
    on_plane_uvs = {
        (round(uv[0], 6), round(uv[1], 6))
        for tri, tri_uvs in clipped
        for pt, uv in zip(tri, tri_uvs, strict=True)
        if abs(pt.z - 0.4) < 1e-9
    }
    assert on_plane_uvs == {(0.7125, 0.575), (0.2875, 0.575)}

    colors = (
        np.array([0, 100, 200], dtype=np.uint8),
        np.array([200, 100, 0], dtype=np.uint8),
        np.array([100, 200, 100], dtype=np.uint8),
    )
    clipped_colors = clip_triangle_attributes(a, b, c, colors, near=0.4)
    assert len(clipped_colors) == 2
    p1_colors = [
        np.round(col, 4).tolist()
        for tri, tri_cols in clipped_colors
        for pt, col in zip(tri, tri_cols, strict=True)
        if abs(pt.x - 0.85) < 1e-9 and abs(pt.z - 0.4) < 1e-9
    ]
    assert p1_colors and p1_colors[0] == [142.5, 157.5, 57.5]


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: project_3d clamp removal pending")
def test_project_3d_and_plot_point_behavior_for_z_le_zero():
    renderer = _make_renderer(position=(0.0, 0.0, 0.0), fov=90.0, width=64, height=32)
    focal_px = (renderer.canvas_width / 2.0) / np.tan(np.radians(90.0) / 2.0)

    behind = renderer.project_3d(Point3d(1.0, 0.0, -3.0))
    assert behind.x == pytest.approx(1.0 * focal_px / -3.0 + 32.0)
    assert behind.y == pytest.approx(16.0)
    assert behind.z == pytest.approx(-3.0)

    behind_world = renderer.plot_point(Point3d(1.0, 0.0, -3.0))
    assert behind_world == behind

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        on_eye = renderer.project_3d(Point3d(1.0, -2.0, 0.0))
        origin_eye = renderer.project_3d(Point3d(0.0, 0.0, 0.0))
    assert np.isinf(on_eye.x) and on_eye.x > 0
    assert np.isinf(on_eye.y) and on_eye.y < 0
    assert np.isnan(origin_eye.x) and np.isnan(origin_eye.y)
    assert len(caught) > 0


def test_in_front_triangles_match_reference_draw_triangle_pixels():
    rng = random.Random(18)
    actual = _make_renderer(position=(0.5, -0.5, -2.0), yaw=0.25, pitch=-0.1, fov=75.0, width=80, height=50)
    ref = _make_renderer(position=(0.5, -0.5, -2.0), yaw=0.25, pitch=-0.1, fov=75.0, width=80, height=50)

    for _ in range(40):
        pts = tuple(Point3d(rng.uniform(-4.0, 4.0), rng.uniform(-3.0, 3.0), rng.uniform(2.0, 12.0)) for _ in range(3))
        color = (rng.randint(20, 255), rng.randint(20, 255), rng.randint(20, 255))
        actual.draw_triangle(*pts, char="*", color=color)
        _reference_draw_triangle(ref, *pts, char="*", color=color)

    np.testing.assert_array_equal(actual.grid, ref.grid)
    np.testing.assert_array_equal(actual.color, ref.color)
    np.testing.assert_array_equal(actual.z_buffer, ref.z_buffer)


def _brute_force_ground_mask(width, height, fov, x0, x1, z0, z1, ground_y, near, pitch=0.0, tol=1e-9):
    """Return boolean coverage mask of pixels whose camera view ray hits the in-front quad."""
    focal_px = (width / 2.0) / np.tan(np.radians(fov) / 2.0)
    mask = np.zeros((height, width), dtype=bool)
    cp, sp = np.cos(pitch), np.sin(pitch)
    for row in range(height):
        for col in range(width):
            dx = (col - width / 2.0) / focal_px
            dy = (row - height / 2.0) / focal_px
            dz = 1.0
            # Invert Camera.pitch: world_y = dy*cos + dz*sin, world_z = -dy*sin + dz*cos
            wy = dy * cp + dz * sp
            wz = -dy * sp + dz * cp
            wx = dx
            if wy <= 1e-12:
                continue
            t = ground_y / wy
            if t <= 0.0:
                continue
            hx, hz = t * wx, t * wz
            if (x0 - tol <= hx <= x1 + tol) and (z0 - tol <= hz <= z1 + tol) and (t >= near - tol):
                mask[row, col] = True
    return mask


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clipping not wired into @project")
def test_ground_quad_extending_behind_camera_draws_correctly():
    # Poses spanning level, pitched down toward the floor, and pitched up away from the floor.
    # Without clipping, behind-camera vertices smear 1,772 pixels across the pitched-up view
    # and miss 466 visible floor pixels when pitched down.
    cases = [
        (0.0, -1.5, 1.5, -5.0, 10.0, 1.5, 0.5),
        (0.4, -2.0, 2.0, -5.0, 10.0, 1.0, 0.5),
        (-0.3, -2.0, 2.0, -5.0, 10.0, 0.5, 0.5),
    ]
    width, height, fov = 64, 32, 75.0
    for pitch, x0, x1, z0, z1, ground_y, near in cases:
        renderer = _make_renderer(position=(0.0, 0.0, 0.0), pitch=pitch, fov=fov, width=width, height=height, near=near)
        renderer.draw_plane_xz(x0, x1, z0, z1, ground_y, char=".")

        actual_mask = renderer.grid == "."
        expected_mask = _brute_force_ground_mask(width, height, fov, x0, x1, z0, z1, ground_y, near, pitch=pitch)
        np.testing.assert_array_equal(actual_mask, expected_mask)
        if actual_mask.any():
            assert (renderer.z_buffer[actual_mask] >= near - 1e-9).all()

    # Explicitly assert pitched-up view stays completely empty (no smeared behind-camera pixels)
    pitched_up = _make_renderer(position=(0.0, 0.0, 0.0), pitch=-0.3, fov=fov, width=width, height=height, near=0.5)
    pitched_up.draw_plane_xz(-2.0, 2.0, -5.0, 10.0, 0.5, char=".")
    assert not (pitched_up.grid == ".").any()


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: clipping not wired into @project")
def test_walking_camera_through_cube_and_wall_no_full_screen_artifacts():
    cube = Cube(4.0, cx=0.0, cy=0.0, cz=2.0)
    for cam_z in (-2.0, 0.0, 1.95, 2.0, 3.95, 4.5):
        renderer = _make_renderer(position=(0.0, 0.0, cam_z), fov=75.0, width=64, height=32, near=0.1)
        for face in cube.faces:
            renderer.draw_plane(*face)
        for i, j in cube.edges:
            renderer.draw_line(cube.vertices[i], cube.vertices[j], char="@")
        renderer.draw_plane_xy(-3, 3, -3, 3, 2.05, char="#")
        written = renderer.grid != " "
        if written.any():
            assert (renderer.z_buffer[written] >= renderer.near - 1e-9).all()


@pytest.mark.xfail(strict=True, reason="Pending Checkpoint 2: draw_line behind-near guard pending")
def test_draw_line_skips_endpoint_behind_near():
    renderer = _make_renderer(position=(0.0, 0.0, 0.0), fov=75.0, width=64, height=32, near=0.1)
    renderer.draw_line(Point3d(-1.0, 0.0, -1.0), Point3d(1.0, 0.0, 3.0), char="@", color=(255, 0, 0))
    assert (renderer.grid == " ").all()
    assert not renderer.color.any()
