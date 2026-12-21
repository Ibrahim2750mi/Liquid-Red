import numpy as np
import pytest

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d
from LiquidRed.grid import Renderer

FLOOR = (200, 100, 50)


def _scene(position=(0.0, -3.0, -6.0), yaw=0.0, pitch=0.0, floor=True, background=(10, 10, 10)):
    camera = Camera(position=position, yaw=yaw, pitch=pitch, fov=75.0)
    renderer = Renderer(camera, np.array([0.3, -1.0, -0.4]), 96, 64)
    renderer.clear_grid(background=background)
    if floor:
        renderer.draw_plane_xz(-30, 30, -10, 40, 0.0, color=FLOOR)
    return renderer


def _changed(renderer, before):
    return (renderer.color != before).any(axis=2)


def test_shadow_halves_the_floor_color_by_default():
    renderer = _scene()
    before = renderer.color.copy()
    count = renderer.draw_shadow((0.0, -1.0, 5.0), 3.0, soft=False)
    changed = _changed(renderer, before)
    assert count == changed.sum() > 20
    expected = np.rint(before[changed] * 0.5).astype(np.uint8)
    np.testing.assert_array_equal(renderer.color[changed], expected)


def test_pixels_outside_the_shadow_are_untouched():
    renderer = _scene()
    before = renderer.color.copy()
    renderer.draw_shadow((0.0, -1.0, 5.0), 3.0)
    changed = _changed(renderer, before)
    np.testing.assert_array_equal(renderer.color[~changed], before[~changed])


def test_darkness_controls_the_amount():
    for darkness, factor in ((0.25, 0.75), (0.8, 0.2)):
        renderer = _scene()
        before = renderer.color.copy()
        renderer.draw_shadow((0.0, -1.0, 5.0), 3.0, darkness=darkness, soft=False)
        changed = _changed(renderer, before)
        expected = np.rint(before[changed] * factor).astype(np.uint8)
        np.testing.assert_array_equal(renderer.color[changed], expected)


def test_zero_darkness_draws_nothing_and_full_darkness_is_black():
    renderer = _scene()
    before = renderer.color.copy()
    assert renderer.draw_shadow((0.0, -1.0, 5.0), 3.0, darkness=0.0) == 0
    np.testing.assert_array_equal(renderer.color, before)
    renderer.draw_shadow((0.0, -1.0, 5.0), 3.0, darkness=1.0, soft=False)
    changed = _changed(renderer, before)
    assert changed.any()
    assert not renderer.color[changed].any()


def test_soft_disc_is_darkest_in_the_middle_and_lighter_on_the_rim():
    renderer = _scene(position=(0.0, -6.0, -2.0), pitch=0.5)
    before = renderer.color.copy()
    renderer.draw_shadow((0.0, -1.0, 6.0), 8.0, darkness=0.6)
    changed = _changed(renderer, before)
    ratio = renderer.color.astype(float).sum(axis=2) / np.maximum(before.astype(float).sum(axis=2), 1)
    values = np.round(ratio[changed], 1)
    assert values.min() == pytest.approx(0.4, abs=0.1)  # 1 - darkness in the middle
    assert values.max() == pytest.approx(0.6, abs=0.1)  # sqrt(0.4) on the rim
    assert values.min() < values.max()


def test_quad_shape_is_a_filled_square_on_the_ground():
    renderer = _scene()
    before = renderer.color.copy()
    renderer.draw_shadow((0.0, -1.0, 8.0), 4.0, shape="quad")
    changed = _changed(renderer, before)
    rows = np.where(changed.any(axis=1))[0]
    cols = np.where(changed.any(axis=0))[0]
    assert changed[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1].sum() >= changed.sum()
    assert changed.sum() > 30


@pytest.mark.parametrize(
    "position,yaw",
    [((0.0, -3.0, -6.0), 0.0), ((4.0, -3.0, -2.0), -0.5), ((-5.0, -4.0, 3.0), 0.9), ((2.0, -3.0, -12.0), 0.2)],
)
def test_shadow_stays_under_its_object_while_the_camera_moves(position, yaw):
    renderer = _scene(position=position, yaw=yaw, pitch=0.2)
    before = renderer.color.copy()
    obj = (1.0, -1.0, 6.0)
    renderer.draw_shadow(obj, 2.0)
    ys, xs = np.where(_changed(renderer, before))
    assert len(xs) > 5
    expected = renderer.plot_point(Point3d(obj[0], 0.0, obj[2]))
    assert abs(xs.mean() - expected.x) < 2.0
    assert abs(ys.mean() - expected.y) < 2.0


def test_height_of_the_object_does_not_move_the_shadow():
    low, high = _scene(), _scene()
    low.draw_shadow((0.0, -0.5, 6.0), 2.0)
    high.draw_shadow((0.0, -30.0, 6.0), 2.0)
    np.testing.assert_array_equal(low.color, high.color)


def test_ground_y_moves_the_shadow_plane():
    renderer = _scene(floor=False)
    renderer.draw_plane_xz(-30, 30, -10, 40, 2.0, color=FLOOR)
    before = renderer.color.copy()
    assert renderer.draw_shadow((0.0, 0.0, 6.0), 2.0, ground_y=2.0) > 5
    assert _changed(renderer, before).any()
    other = _scene(floor=False)
    other.draw_plane_xz(-30, 30, -10, 40, 2.0, color=FLOOR)
    # a shadow plane below the floor (larger y is lower) is behind it, so the depth test hides it
    assert other.draw_shadow((0.0, 0.0, 6.0), 2.0, ground_y=4.0) == 0


def test_shadow_does_not_write_the_depth_buffer_or_change_state():
    renderer = _scene()
    depth = renderer.z_buffer.copy()
    grid, mask, z_buffer = renderer.grid, renderer.color_mask, renderer.z_buffer
    renderer.draw_shadow((0.0, -1.0, 5.0), 3.0)
    np.testing.assert_array_equal(renderer.z_buffer, depth)
    assert renderer.grid is grid and renderer.color_mask is mask and renderer.z_buffer is z_buffer
    assert renderer.overlay_mask is None
    assert renderer.color_mask.all()


def test_overlay_state_is_restored():
    renderer = _scene()
    renderer.begin_overlay()
    overlay = renderer.overlay_mask
    renderer.draw_shadow((0.0, -1.0, 5.0), 3.0)
    assert renderer.overlay_mask is overlay


def test_objects_drawn_after_the_shadow_still_cover_it():
    renderer = _scene()
    renderer.draw_shadow((0.0, -1.0, 5.0), 4.0, darkness=1.0, soft=False)
    renderer.draw_plane_xy(-3, 3, -6, 0, 3.0, color=(0, 255, 0), two_sided=True)  # a wall in front of it
    wall = np.all(renderer.color == renderer.color[20, 48], axis=2)
    assert wall.sum() > 100
    assert renderer.color[20, 48].any()


def test_a_nearer_object_drawn_before_hides_the_shadow():
    renderer = _scene()
    renderer.draw_plane_xy(-3, 3, -6, 0, 3.0, color=(0, 255, 0), two_sided=True)
    covered_before = renderer.color.copy()
    renderer.draw_shadow((0.0, -1.0, 5.0), 4.0, soft=False)
    changed = _changed(renderer, covered_before)
    wall_pixels = np.all(covered_before == covered_before[20, 48], axis=2)
    assert not (changed & wall_pixels).any()


def test_nothing_is_darkened_where_nothing_was_drawn():
    renderer = _scene(floor=False)
    before = renderer.color.copy()
    assert renderer.draw_shadow((0.0, -1.0, 5.0), 3.0) == 0
    np.testing.assert_array_equal(renderer.color, before)


def test_character_path_uses_the_darkest_shade():
    camera = Camera(position=(0.0, -3.0, -6.0), fov=75.0)
    renderer = Renderer(camera, np.array([0.3, -1.0, -0.4]), 96, 64)
    renderer.clear_grid()
    renderer.draw_plane_xz(-30, 30, -10, 40, 0.0)  # characters only, no RGB
    before = renderer.grid.copy()
    count = renderer.draw_shadow((0.0, -1.0, 5.0), 3.0, soft=False)
    changed = renderer.grid != before
    assert count > 20
    assert set(renderer.grid[changed]) == {"."}
    assert not renderer.color_mask.any()


def test_shadow_behind_the_camera_or_across_the_near_plane_is_safe():
    renderer = _scene()
    assert renderer.draw_shadow((0.0, -1.0, -50.0), 3.0) == 0
    renderer.draw_shadow((0.0, -1.0, -6.0), 20.0)  # huge shadow under the camera


@pytest.mark.parametrize(
    "kwargs",
    [
        {"size": 0.0},
        {"size": -1.0},
        {"size": float("nan")},
        {"size": True},
        {"darkness": -0.1},
        {"darkness": 1.5},
        {"darkness": float("nan")},
        {"ground_y": float("inf")},
        {"shape": "star"},
        {"segments": 2},
        {"position": (1.0, 2.0)},
        {"position": (0.0, 0.0, float("nan"))},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs):
    renderer = _scene()
    args = {"position": (0.0, -1.0, 5.0), "size": 3.0}
    args.update(kwargs)
    with pytest.raises(ValueError):
        renderer.draw_shadow(**args)


def test_position_accepts_point3d():
    renderer = _scene()
    assert renderer.draw_shadow(Point3d(0.0, -1.0, 5.0), 3.0) > 5


def test_many_shadows_run():
    renderer = _scene()
    rng = np.random.default_rng(3)
    for x, z in rng.uniform([-10, 1], [10, 30], size=(40, 2)):
        renderer.draw_shadow((x, -1.0, z), 1.5)
    assert renderer.color.any()
