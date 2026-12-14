import math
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
    project,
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


def test_clip_triangle_all_inside():
    tri = (Point3d(-1.0, 0.0, 1.0), Point3d(1.0, 0.0, 2.0), Point3d(0.0, 1.0, 3.0))
    assert clip_triangle_near(*tri, near=0.5) == [tri]


def test_clip_triangle_all_outside():
    tri = (Point3d(-1.0, 0.0, -2.0), Point3d(1.0, 0.0, 0.0), Point3d(0.0, 1.0, 0.05))
    assert clip_triangle_near(*tri, near=0.1) == []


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


def test_clip_triangle_two_vertices_outside_produces_one_triangle():
    a = Point3d(0.0, 0.0, 2.0)
    b = Point3d(2.0, 0.0, -2.0)
    c = Point3d(-2.0, 2.0, -2.0)
    clipped = clip_triangle_near(a, b, c, near=1.0)
    assert len(clipped) == 1
    p0, p1, p2 = clipped[0]
    for pt in (p0, p1, p2):
        assert pt.z >= 1.0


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


def test_interpolate_attribute_scalars_tuples_and_uint8_arrays():
    assert interpolate_attribute(5.0, -3.0, 0.575) == pytest.approx(0.4)
    assert interpolate_attribute((0.0, 1.0), (1.0, 0.0), 0.25) == pytest.approx((0.25, 0.75))

    c_a = np.array([20, 100, 200], dtype=np.uint8)
    c_b = np.array([200, 50, 100], dtype=np.uint8)
    np.testing.assert_allclose(interpolate_attribute(c_a, c_b, 0.5), [110.0, 75.0, 150.0])

    with pytest.raises(ValueError):
        interpolate_attribute((1.0, 2.0), (1.0, 2.0, 3.0), 0.5)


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


def _point_to_vec(point: Point3d) -> np.ndarray:
    return np.array([point.x, point.y, point.z], dtype=float)


def _triangle_normal_3d(p0: Point3d, p1: Point3d, p2: Point3d) -> np.ndarray:
    v0 = _point_to_vec(p0)
    return np.cross(_point_to_vec(p1) - v0, _point_to_vec(p2) - v0)


def _triangle_area_3d(p0: Point3d, p1: Point3d, p2: Point3d) -> float:
    return 0.5 * float(np.linalg.norm(_triangle_normal_3d(p0, p1, p2)))


def _analytical_clipped_area_3d(v1: Point3d, v2: Point3d, v3: Point3d, near: float) -> float:
    """Compute exact analytical 3D area of triangle (v1, v2, v3) in half-space z >= near."""
    total_area = _triangle_area_3d(v1, v2, v3)
    verts = (v1, v2, v3)
    inside = [v for v in verts if v.z >= near]
    outside = [v for v in verts if v.z < near]

    if len(inside) == 3:
        return total_area
    if len(inside) == 0:
        return 0.0
    if len(inside) == 1:
        a = inside[0]
        b, c = outside
        t_ab = (a.z - near) / (a.z - b.z)
        t_ac = (a.z - near) / (a.z - c.z)
        return t_ab * t_ac * total_area

    a, b = inside
    c = outside[0]
    t_ca = (near - c.z) / (a.z - c.z)
    t_cb = (near - c.z) / (b.z - c.z)
    return (1.0 - t_ca * t_cb) * total_area


def _barycentric_coords_3d(pt: Point3d, p0: Point3d, p1: Point3d, p2: Point3d) -> tuple[float, float, float] | None:
    """Return 3D barycentric weights (w0, w1, w2) of pt wrt (p0, p1, p2), or None if degenerate."""
    n = _triangle_normal_3d(p0, p1, p2)
    n_sq = float(np.dot(n, n))
    if n_sq <= 1e-24:
        return None
    pv = _point_to_vec(pt)
    v0 = _point_to_vec(p0)
    v1 = _point_to_vec(p1)
    v2 = _point_to_vec(p2)
    w0 = float(np.dot(np.cross(v2 - v1, pv - v1), n)) / n_sq
    w1 = float(np.dot(np.cross(v0 - v2, pv - v2), n)) / n_sq
    w2 = float(np.dot(np.cross(v1 - v0, pv - v0), n)) / n_sq
    return (w0, w1, w2)


def _point_in_triangle_3d(pt: Point3d, p0: Point3d, p1: Point3d, p2: Point3d, eps: float = 1e-9) -> bool:
    weights = _barycentric_coords_3d(pt, p0, p1, p2)
    if weights is None:
        return False
    return all(w >= -eps for w in weights)


def _find_edge_intersection_entry(clipped_with_attrs, a: Point3d, b: Point3d, near: float):
    """Locate the unique clipped vertex lying on edge (a, b) at z == near."""
    t_approx = (near - a.z) / (b.z - a.z)
    approx_x = a.x + t_approx * (b.x - a.x)
    approx_y = a.y + t_approx * (b.y - a.y)
    matches = [
        (pt, attr)
        for tri, tri_attrs in clipped_with_attrs
        for pt, attr in zip(tri, tri_attrs, strict=True)
        if abs(pt.z - near) < 1e-12 and abs(pt.x - approx_x) < 1e-6 and abs(pt.y - approx_y) < 1e-6
    ]
    assert matches
    return matches[0]


def test_interpolate_and_clip_none_and_nested_attributes():
    assert interpolate_attribute(None, None, 0.4) is None

    nested_a = (np.array([20, 100, 200], dtype=np.uint8), (0.0, 1.0))
    nested_b = (np.array([200, 50, 100], dtype=np.uint8), (1.0, 0.0))
    interp = interpolate_attribute(nested_a, nested_b, 0.25)
    assert isinstance(interp, tuple) and len(interp) == 2
    np.testing.assert_allclose(interp[0], [65.0, 87.5, 175.0])
    assert interp[1] == pytest.approx((0.25, 0.75))

    a = Point3d(-2.0, 0.0, 5.0)
    b = Point3d(2.0, 0.0, 5.0)
    c = Point3d(0.0, 4.0, -3.0)

    clipped_none = clip_triangle_attributes(a, b, c, (None, None, None), near=0.4)
    assert len(clipped_none) == 2
    for _, tri_attrs in clipped_none:
        assert tri_attrs == (None, None, None)

    nested_attrs = (
        (np.array([0, 100, 200], dtype=np.uint8), (0.0, 0.0)),
        (np.array([200, 100, 0], dtype=np.uint8), (1.0, 0.0)),
        (np.array([100, 200, 100], dtype=np.uint8), (0.5, 1.0)),
    )
    clipped_nested = clip_triangle_attributes(a, b, c, nested_attrs, near=0.4)
    assert len(clipped_nested) == 2
    p1_attrs = [
        attr
        for tri, tri_attrs in clipped_nested
        for pt, attr in zip(tri, tri_attrs, strict=True)
        if abs(pt.x - 0.85) < 1e-9 and abs(pt.z - 0.4) < 1e-9
    ]
    assert p1_attrs
    np.testing.assert_allclose(p1_attrs[0][0], [142.5, 157.5, 57.5])
    assert p1_attrs[0][1] == pytest.approx((0.7125, 0.575))


@pytest.mark.parametrize(
    "bad_near",
    [0, 0.0, -1, -0.5, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), None],
)
def test_clip_functions_reject_invalid_near(bad_near):
    tri = (Point3d(-1.0, 0.0, 1.0), Point3d(1.0, 0.0, 2.0), Point3d(0.0, 1.0, 3.0))
    with pytest.raises(ValueError):
        clip_triangle_near(*tri, near=bad_near)
    with pytest.raises(ValueError):
        clip_triangle_attributes(*tri, (1.0, 2.0, 3.0), near=bad_near)


@pytest.mark.parametrize(
    "bad_attrs",
    [None, 42, (1.0, 2.0), (1.0, 2.0, 3.0, 4.0)],
)
def test_clip_triangle_attributes_rejects_invalid_attrs(bad_attrs):
    tri = (Point3d(-1.0, 0.0, 1.0), Point3d(1.0, 0.0, 2.0), Point3d(0.0, 1.0, 3.0))
    with pytest.raises(ValueError):
        clip_triangle_attributes(*tri, attrs=bad_attrs, near=0.1)


@pytest.mark.parametrize("bad_coord", [float("nan"), float("inf"), float("-inf")])
def test_clip_triangle_non_finite_coordinates_return_empty(bad_coord):
    base = [Point3d(-1.0, 0.0, 1.0), Point3d(1.0, 0.0, 2.0), Point3d(0.0, 1.0, 3.0)]
    for vertex_idx in range(3):
        for axis in ("x", "y", "z"):
            pts = list(base)
            coords = {"x": pts[vertex_idx].x, "y": pts[vertex_idx].y, "z": pts[vertex_idx].z}
            coords[axis] = bad_coord
            pts[vertex_idx] = Point3d(**coords)
            assert clip_triangle_near(*pts, near=0.1) == []
            assert clip_triangle_attributes(*pts, (1.0, 2.0, 3.0), near=0.1) == []


def test_clip_triangle_degenerate_collinear_and_equal_vertices():
    near = 0.5
    cases = [
        (Point3d(1.0, 2.0, 1.0), Point3d(1.0, 2.0, 1.0), Point3d(1.0, 2.0, 1.0)),
        (Point3d(1.0, 2.0, -1.0), Point3d(1.0, 2.0, -1.0), Point3d(1.0, 2.0, -1.0)),
        (Point3d(1.0, 2.0, near), Point3d(1.0, 2.0, near), Point3d(1.0, 2.0, near)),
        (Point3d(0.0, 0.0, 1.0), Point3d(0.0, 0.0, 1.0), Point3d(0.0, 0.0, -1.0)),
        (Point3d(1.0, 0.0, -1.0), Point3d(1.0, 0.0, -1.0), Point3d(0.0, 1.0, 2.0)),
        (Point3d(-1.0, -1.0, -1.0), Point3d(0.0, 0.0, near), Point3d(1.0, 1.0, 2.0)),
        (Point3d(0.0, 0.0, 1.0), Point3d(1.0, 1.0, 2.0), Point3d(2.0, 2.0, 3.0)),
    ]
    for tri in cases:
        clipped = clip_triangle_near(*tri, near=near)
        clipped_attrs = clip_triangle_attributes(*tri, (0.0, 0.5, 1.0), near=near)
        assert [t for t, _ in clipped_attrs] == clipped
        for out_tri in clipped:
            assert len(out_tri) == 3
            assert all(pt.z >= near for pt in out_tri)


def test_clip_triangle_canonical_shared_edge_symmetry():
    near = 0.3
    a = Point3d(-1.3, 0.7, -0.4)
    b = Point3d(2.1, -1.9, 1.7)
    c1 = Point3d(5.0, 4.0, 2.5)
    c2_out = Point3d(-5.0, -4.0, -1.2)
    c2_in = Point3d(-5.0, -4.0, 2.2)

    attr_a = (1.7, (0.125, 0.875), np.array([17, 133, 241], dtype=np.uint8))
    attr_b = (-3.4, (0.625, 0.375), np.array([211, 49, 88], dtype=np.uint8))
    attr_c1 = (9.1, (0.9, 0.1), np.array([50, 100, 150], dtype=np.uint8))
    attr_c2 = (4.2, (0.2, 0.4), np.array([120, 200, 30], dtype=np.uint8))

    for c2 in (c2_out, c2_in):
        for tri1, tri2 in (
            ((a, b, c1), (b, a, c2)),
            ((c1, a, b), (c2, b, a)),
            ((b, c1, a), (a, c2, b)),
        ):
            geom1 = clip_triangle_near(*tri1, near=near)
            geom2 = clip_triangle_near(*tri2, near=near)
            pt1, _ = _find_edge_intersection_entry([(t, (None, None, None)) for t in geom1], a, b, near)
            pt2, _ = _find_edge_intersection_entry([(t, (None, None, None)) for t in geom2], a, b, near)
            assert pt1.x == pt2.x and pt1.y == pt2.y and pt1.z == pt2.z

            attrs1 = tuple({a: attr_a, b: attr_b, c1: attr_c1}[v] for v in tri1)
            attrs2 = tuple({a: attr_a, b: attr_b, c2: attr_c2}[v] for v in tri2)
            res1 = clip_triangle_attributes(*tri1, attrs1, near=near)
            res2 = clip_triangle_attributes(*tri2, attrs2, near=near)
            rpt1, rattr1 = _find_edge_intersection_entry(res1, a, b, near)
            rpt2, rattr2 = _find_edge_intersection_entry(res2, a, b, near)
            assert rpt1.x == rpt2.x and rpt1.y == rpt2.y and rpt1.z == rpt2.z
            assert rattr1[0] == rattr2[0]
            assert rattr1[1] == rattr2[1]
            np.testing.assert_array_equal(rattr1[2], rattr2[2])


def _assert_attrs_match_barycentric(
    weights: tuple[float, float, float],
    scalar_val,
    uv_val,
    rgb_val,
    scalars: tuple[float, float, float],
    uvs: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    colors: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    w0, w1, w2 = weights
    exp_s = w0 * scalars[0] + w1 * scalars[1] + w2 * scalars[2]
    exp_uv = (
        w0 * uvs[0][0] + w1 * uvs[1][0] + w2 * uvs[2][0],
        w0 * uvs[0][1] + w1 * uvs[1][1] + w2 * uvs[2][1],
    )
    exp_rgb = w0 * colors[0].astype(float) + w1 * colors[1].astype(float) + w2 * colors[2].astype(float)
    assert scalar_val == pytest.approx(exp_s, abs=1e-9)
    assert uv_val == pytest.approx(exp_uv, abs=1e-9)
    np.testing.assert_allclose(rgb_val, exp_rgb, atol=1e-9, rtol=1e-9)


def test_clip_triangle_seeded_fuzz_invariants():
    rng = random.Random(18)
    near_values = (0.05, 0.1, 0.75)

    for idx in range(200):
        near = near_values[idx % len(near_values)]
        while True:
            pts = [Point3d(rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0), rng.uniform(-1.5, 2.5)) for _ in range(3)]
            if idx < 9:
                pts[0] = Point3d(pts[0].x, pts[0].y, near)
            if idx < 3:
                pts[1] = Point3d(pts[1].x, pts[1].y, near)
            v1, v2, v3 = pts
            if _triangle_area_3d(v1, v2, v3) > 1e-4:
                break

        scalars = tuple(rng.uniform(-10.0, 10.0) for _ in range(3))
        uvs = tuple((rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)) for _ in range(3))
        colors = tuple(np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.uint8) for _ in range(3))

        clipped = clip_triangle_near(v1, v2, v3, near=near)
        clipped_s = clip_triangle_attributes(v1, v2, v3, scalars, near=near)
        clipped_uv = clip_triangle_attributes(v1, v2, v3, uvs, near=near)
        clipped_rgb = clip_triangle_attributes(v1, v2, v3, colors, near=near)

        assert [tri for tri, _ in clipped_s] == clipped
        assert [tri for tri, _ in clipped_uv] == clipped
        assert [tri for tri, _ in clipped_rgb] == clipped
        assert len(clipped) <= 2

        orig_verts = (v1, v2, v3)
        orig_normal = _triangle_normal_3d(v1, v2, v3)

        for tri in clipped:
            for pt in tri:
                assert pt.z >= near
                if pt not in orig_verts:
                    assert pt.z == near
            tri_normal = _triangle_normal_3d(*tri)
            if np.linalg.norm(tri_normal) > 1e-12:
                assert float(np.dot(tri_normal, orig_normal)) > 0.0

        clipped_area = sum(_triangle_area_3d(*tri) for tri in clipped)
        expected_area = _analytical_clipped_area_3d(v1, v2, v3, near)
        assert math.isclose(clipped_area, expected_area, rel_tol=1e-9, abs_tol=1e-12)

        for _ in range(12):
            r0, r1, r2 = rng.uniform(0.05, 1.0), rng.uniform(0.05, 1.0), rng.uniform(0.05, 1.0)
            total = r0 + r1 + r2
            w0, w1, w2 = r0 / total, r1 / total, r2 / total
            sample = Point3d(
                w0 * v1.x + w1 * v2.x + w2 * v3.x,
                w0 * v1.y + w1 * v2.y + w2 * v3.y,
                w0 * v1.z + w1 * v2.z + w2 * v3.z,
            )
            if sample.z > near + 1e-6:
                assert any(_point_in_triangle_3d(sample, *tri) for tri in clipped)
            elif sample.z < near - 1e-6:
                assert not any(_point_in_triangle_3d(sample, *tri) for tri in clipped)

        for (_, tri_s), (_, tri_uv), (tri, tri_rgb) in zip(clipped_s, clipped_uv, clipped_rgb, strict=True):
            for pt, vs, vuv, vrgb in zip(tri, tri_s, tri_uv, tri_rgb, strict=True):
                weights = _barycentric_coords_3d(pt, v1, v2, v3)
                assert weights is not None
                _assert_attrs_match_barycentric(weights, vs, vuv, vrgb, scalars, uvs, colors)

            if _triangle_area_3d(*tri) > 1e-8:
                b0, b1, b2 = 0.25, 0.35, 0.40
                q = Point3d(
                    b0 * tri[0].x + b1 * tri[1].x + b2 * tri[2].x,
                    b0 * tri[0].y + b1 * tri[1].y + b2 * tri[2].y,
                    b0 * tri[0].z + b1 * tri[1].z + b2 * tri[2].z,
                )
                q_weights = _barycentric_coords_3d(q, v1, v2, v3)
                assert q_weights is not None
                interp_s = b0 * tri_s[0] + b1 * tri_s[1] + b2 * tri_s[2]
                interp_uv = (
                    b0 * tri_uv[0][0] + b1 * tri_uv[1][0] + b2 * tri_uv[2][0],
                    b0 * tri_uv[0][1] + b1 * tri_uv[1][1] + b2 * tri_uv[2][1],
                )
                interp_rgb = (
                    b0 * np.asarray(tri_rgb[0], dtype=float)
                    + b1 * np.asarray(tri_rgb[1], dtype=float)
                    + b2 * np.asarray(tri_rgb[2], dtype=float)
                )
                _assert_attrs_match_barycentric(q_weights, interp_s, interp_uv, interp_rgb, scalars, uvs, colors)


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


def test_draw_line_skips_endpoint_behind_near():
    renderer = _make_renderer(position=(0.0, 0.0, 0.0), fov=75.0, width=64, height=32, near=0.1)
    renderer.draw_line(Point3d(-1.0, 0.0, -1.0), Point3d(1.0, 0.0, 3.0), char="@", color=(255, 0, 0))
    assert (renderer.grid == " ").all()
    assert not renderer.color.any()


def test_project_decorator_forwards_extra_args_and_kwargs():
    class ProbeRenderer(Renderer):
        def __init__(self, cam, light, w, h, near=0.1):
            super().__init__(cam, light, w, h, near=near)
            self.tri_calls = []
            self.line_calls = []

        @project
        def draw_triangle(self, v1, v2, v3, char=None, color=None, cull="none"):
            self.tri_calls.append(((v1, v2, v3), char, color, cull))

        @project
        def draw_line(self, v1, v2, char=None, color=None, tag=None):
            self.line_calls.append(((v1, v2), char, color, tag))

    renderer = ProbeRenderer(Camera(position=(0.0, 0.0, 0.0), fov=75.0), np.array([0.0, 0.0, -1.0]), 64, 48, near=0.5)

    # Fast path (all vertices in front of near)
    renderer.draw_triangle(
        Point3d(-1.0, 1.0, 2.0), Point3d(1.0, 1.0, 2.0), Point3d(0.0, -1.0, 2.0), "+", (10, 20, 30), cull="back"
    )
    assert len(renderer.tri_calls) == 1
    assert renderer.tri_calls[0][1:] == ("+", (10, 20, 30), "back")

    # Clipped path yielding 2 fan sub-triangles (keyword-passed vertices + cull kwarg)
    renderer.tri_calls.clear()
    renderer.draw_triangle(
        v1=Point3d(-1.0, 1.0, 2.0),
        v2=Point3d(1.0, 1.0, 2.0),
        v3=Point3d(0.0, -1.0, -1.0),
        char="*",
        color=(40, 50, 60),
        cull="front",
    )
    assert len(renderer.tri_calls) == 2
    for call in renderer.tri_calls:
        assert call[1:] == ("*", (40, 50, 60), "front")

    # draw_line fast path + skip guard forwarding
    renderer.draw_line(Point3d(-1.0, 0.0, 2.0), Point3d(1.0, 0.0, 2.0), char="-", color=(1, 2, 3), tag="visible")
    renderer.draw_line(Point3d(-1.0, 0.0, 0.2), Point3d(1.0, 0.0, 2.0), char="-", tag="clipped")
    assert len(renderer.line_calls) == 1
    assert renderer.line_calls[0][1:] == ("-", (1, 2, 3), "visible")


def test_project_projects_shared_clipped_vertex_once(monkeypatch):
    renderer = _make_renderer(position=(0.0, 0.0, 0.0), fov=75.0, width=64, height=48, near=0.5)
    projected_points = []
    orig_project_3d = renderer.project_3d

    def spying_project_3d(point):
        projected_points.append((point.x, point.y, point.z))
        return orig_project_3d(point)

    monkeypatch.setattr(renderer, "project_3d", spying_project_3d)
    # 1 vertex behind near -> quad -> 2 fan triangles sharing 2 vertices (4 unique vertices total)
    renderer.draw_triangle(Point3d(-1.0, 1.0, 2.0), Point3d(1.0, 1.0, 2.0), Point3d(0.0, -1.0, -1.0), char="#")
    assert len(projected_points) == 4


def _brute_force_ground_mask_pose(width, height, fov, cam_pos, yaw, pitch, x0, x1, z0, z1, ground_y, near, tol=1e-9):
    """Return (strict_interior_mask, outer_allowed_mask) for a horizontal ground quad."""
    focal_px = (width / 2.0) / np.tan(np.radians(fov) / 2.0)
    interior = np.zeros((height, width), dtype=bool)
    allowed = np.zeros((height, width), dtype=bool)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cx0, cy0, cz0 = cam_pos
    for row in range(height):
        for col in range(width):
            dx_c = (col - width / 2.0) / focal_px
            dy_c = (row - height / 2.0) / focal_px
            dz_c = 1.0
            # Invert Camera.pitch then Camera.yaw
            wy1 = dy_c * cp + dz_c * sp
            wz1 = -dy_c * sp + dz_c * cp
            wx1 = dx_c
            wx = wx1 * cy + wz1 * sy
            wy = wy1
            wz = -wx1 * sy + wz1 * cy
            if abs(wy) <= 1e-12:
                continue
            t = (ground_y - cy0) / wy
            if t <= 0.0:
                continue
            hx, hz = cx0 + t * wx, cz0 + t * wz
            in_strict = (x0 + 0.05 <= hx <= x1 - 0.05) and (z0 + 0.05 <= hz <= z1 - 0.05) and (t >= near + 0.02)
            in_allowed = (x0 - tol <= hx <= x1 + tol) and (z0 - tol <= hz <= z1 + tol) and (t >= near - tol)
            if in_strict:
                interior[row, col] = True
            if in_allowed:
                allowed[row, col] = True
    return interior, allowed


@pytest.mark.parametrize(
    "label,pos,yaw,pitch,x0,x1,z0,z1,ground_y,near",
    [
        # Camera completely outside/in front of quad (no clipping)
        ("outside", (0.0, 0.0, -4.0), 0.15, 0.25, -2.5, 2.5, 1.0, 7.0, 1.5, 0.5),
        # Camera straddling quad edge obliquely across the shared diagonal v0->v2
        ("straddling_diagonal", (-1.0, 0.0, 0.0), 0.45, 0.25, -3.0, 3.0, -3.0, 3.0, 1.5, 0.5),
        # Camera directly above interior of quad looking down-right across the diagonal
        ("inside_quad", (0.2, 0.0, 0.1), -0.6, 0.35, -4.0, 4.0, -4.0, 4.0, 1.2, 0.5),
    ],
)
def test_draw_plane_shared_diagonal_has_no_cracks_after_clipping(
    label, pos, yaw, pitch, x0, x1, z0, z1, ground_y, near
):
    width, height, fov = 80, 48, 75.0
    renderer = _make_renderer(position=pos, yaw=yaw, pitch=pitch, fov=fov, width=width, height=height, near=near)
    renderer.draw_plane_xz(x0, x1, z0, z1, ground_y, char=".")

    actual_mask = renderer.grid == "."
    interior_mask, allowed_mask = _brute_force_ground_mask_pose(
        width, height, fov, pos, yaw, pitch, x0, x1, z0, z1, ground_y, near, tol=0.05
    )
    assert interior_mask.any(), f"{label}: test setup should put interior plane pixels in view"
    # Every interior pixel (including right across the shared diagonal) must be filled: zero cracks
    assert actual_mask[interior_mask].all(), f"{label}: found crack(s) in draw_plane_xz shared diagonal / interior"
    # No pixels outside the in-front quad may be drawn
    assert not (actual_mask & ~allowed_mask).any(), f"{label}: found smeared pixels outside clipped quad"
    assert (renderer.z_buffer[actual_mask] >= near - 1e-9).all()
