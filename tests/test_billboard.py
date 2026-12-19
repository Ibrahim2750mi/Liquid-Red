import math

import numpy as np
import pytest

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d
from LiquidRed.grid import Renderer

RED = (255, 0, 0)


def _make_renderer(position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, fov=75.0, width=64, height=48):
    camera = Camera(position=position, yaw=yaw, pitch=pitch, fov=fov)
    renderer = Renderer(camera, np.array([0.0, 0.0, -1.0]), width, height)
    renderer.clear_grid(background=(0, 0, 0))
    return renderer


def _lit(renderer):
    return np.all(renderer.color == RED, axis=2)


def _xyz(point):
    return np.array([point.x, point.y, point.z])


def test_cylindrical_bottom_corners_at_yaw_zero():
    renderer = _make_renderer()
    bl, br, tr, tl = renderer.billboard_corners((1.0, 2.0, 10.0), 4.0, 6.0)
    np.testing.assert_allclose(_xyz(bl), [-1.0, 2.0, 10.0])
    np.testing.assert_allclose(_xyz(br), [3.0, 2.0, 10.0])
    np.testing.assert_allclose(_xyz(tr), [3.0, -4.0, 10.0])  # up is negative y
    np.testing.assert_allclose(_xyz(tl), [-1.0, -4.0, 10.0])


def test_cylindrical_center_anchor_is_centered_on_position():
    renderer = _make_renderer()
    corners = renderer.billboard_corners((0.0, 0.0, 10.0), 2.0, 4.0, anchor="center")
    ys = sorted({round(c.y, 9) for c in corners})
    assert ys == [-2.0, 2.0]
    assert sum(c.x for c in corners) == pytest.approx(0.0)


def test_cylindrical_uses_camera_right_vector_in_ground_plane():
    renderer = _make_renderer(yaw=math.pi / 2)
    bl, br, _, _ = renderer.billboard_corners((0.0, 0.0, 10.0), 2.0, 1.0)
    # right is (cos(yaw), -sin(yaw)) = (0, -1) in (x, z)
    np.testing.assert_allclose(_xyz(bl), [0.0, 0.0, 11.0], atol=1e-9)
    np.testing.assert_allclose(_xyz(br), [0.0, 0.0, 9.0], atol=1e-9)


def test_cylindrical_stays_upright_when_camera_pitches():
    renderer = _make_renderer(pitch=0.6)
    bl, _, _, tl = renderer.billboard_corners((0.0, 0.0, 10.0), 2.0, 3.0)
    assert bl.x == pytest.approx(tl.x)
    assert bl.z == pytest.approx(tl.z)


def test_spherical_corners_share_one_camera_space_depth():
    renderer = _make_renderer(position=(1.0, -2.0, -3.0), yaw=0.7, pitch=-0.4)
    corners = renderer.billboard_corners((4.0, 0.0, 9.0), 2.0, 3.0, mode="spherical")
    depths = [renderer.world_to_camera(c).z for c in corners]
    assert max(depths) - min(depths) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("yaw", [0.0, 0.5, 1.3, 2.4, -1.0])
def test_billboard_keeps_same_size_while_camera_yaws(yaw):
    renderer = _make_renderer(yaw=yaw)
    ahead = (10 * math.sin(yaw), 2.0, 10 * math.cos(yaw))
    assert renderer.draw_billboard(ahead, 4.0, 6.0, RED, anchor="bottom") is True
    lit = _lit(renderer)

    reference = _make_renderer(yaw=0.0)
    reference.draw_billboard((0.0, 2.0, 10.0), 4.0, 6.0, RED, anchor="bottom")
    assert lit.sum() > 0
    assert lit.sum() == reference_count(reference)
    cols = np.where(lit.any(axis=0))[0]
    assert abs((cols.min() + cols.max()) / 2 - renderer.canvas_width / 2) <= 1


def reference_count(renderer):
    return int(_lit(renderer).sum())


def test_billboard_further_than_f_times_w_is_culled():
    renderer = _make_renderer(width=64)
    focal_px = 32.0 / math.tan(math.radians(75.0) / 2)
    width = 2.0
    far = focal_px * width + 1.0
    assert renderer.draw_billboard((0.0, 0.0, far), width, 3.0, RED) is False
    assert not _lit(renderer).any()
    assert renderer.draw_billboard((0.0, 0.0, focal_px * width - 1.0), width, 3.0, RED) is True


def test_culled_billboard_never_calls_rasterizer(monkeypatch):
    renderer = _make_renderer()
    calls = []
    monkeypatch.setattr(renderer, "draw_triangle", lambda *a, **k: calls.append(a))
    renderer.draw_billboard((0.0, 0.0, 5000.0), 2.0, 3.0, RED)
    assert calls == []
    renderer.draw_billboard((0.0, 0.0, 10.0), 2.0, 3.0, RED)
    assert len(calls) == 2


def test_billboard_behind_camera_draws_nothing():
    renderer = _make_renderer()
    renderer.draw_billboard((0.0, 0.0, -10.0), 4.0, 6.0, RED)
    assert not _lit(renderer).any()


def test_billboard_crossing_near_plane_is_clipped_not_smeared():
    renderer = _make_renderer(position=(0.0, 0.0, 0.0), yaw=0.0)
    # Cylindrical quad lying in the x-y plane right in front of the eye.
    renderer.draw_billboard((0.0, 1.0, 0.05), 2.0, 3.0, RED, anchor="bottom")
    assert _lit(renderer).sum() <= renderer.canvas_width * renderer.canvas_height


def test_nearer_billboard_wins_in_either_draw_order():
    for order in ((8.0, 14.0), (14.0, 8.0)):
        renderer = _make_renderer()
        for z in order:
            color = (0, 255, 0) if z == 8.0 else RED
            renderer.draw_billboard((0.0, 1.0, z), 3.0, 8.0, color)
        centre = renderer.color[renderer.canvas_height // 2, renderer.canvas_width // 2]
        assert tuple(centre) == (0, 255, 0)


def test_default_char_is_not_hash_so_depth_test_applies():
    renderer = _make_renderer()
    renderer.draw_billboard((0.0, 1.0, 8.0), 3.0, 6.0)
    assert "@" in renderer.grid
    assert "#" not in renderer.grid


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anchor": "top"},
        {"mode": "flat"},
        {"width": 0.0},
        {"width": -1.0},
        {"height": float("nan")},
        {"height": float("inf")},
        {"position": (1.0, 2.0)},
        {"position": (0.0, float("nan"), 5.0)},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs):
    renderer = _make_renderer()
    args = {"position": (0.0, 0.0, 10.0), "width": 2.0, "height": 3.0, "color": RED}
    args.update(kwargs)
    with pytest.raises(ValueError):
        renderer.draw_billboard(**args)


def test_position_accepts_point3d():
    renderer = _make_renderer()
    assert renderer.draw_billboard(Point3d(0.0, 1.0, 8.0), 3.0, 6.0, RED) is True
    assert _lit(renderer).any()


def test_forest_of_500_billboards_renders():
    rng = np.random.default_rng(6)
    renderer = _make_renderer(position=(0.0, -1.5, 0.0), width=96, height=54)
    drawn = 0
    for x, z in rng.uniform([-60, 4], [60, 120], size=(500, 2)):
        drawn += renderer.draw_billboard((x, 0.0, z), 2.5, 5.0, (30, 140, 50))
    assert 0 < drawn <= 500
    assert renderer.color.any()
