import numpy as np
import pytest

from LiquidRed import Camera, Renderer

FILL = (40, 210, 150)
TRACK = (32, 45, 60)
BORDER = (210, 230, 255)


@pytest.fixture
def renderer():
    return Renderer(Camera(), np.array([0, 0, -1]), 12, 8)


@pytest.mark.parametrize(("value", "filled"), [(-0.5, 0), (0, 0), (0.5, 4), (1, 8), (1.5, 8)])
def test_bar_fills_exact_width(renderer, value, filled):
    renderer.begin_overlay()
    renderer.draw_bar(2, 3, 8, 2, value, FILL, TRACK)

    expected = np.zeros_like(renderer.color)
    expected[3:5, 2:10] = TRACK
    expected[3:5, 2 : 2 + filled] = FILL
    np.testing.assert_array_equal(renderer.color, expected)


def test_clipping_does_not_rescale_bar(renderer):
    renderer.begin_overlay()
    renderer.draw_bar(-3, 1, 8, 2, 0.5, FILL, TRACK)

    expected = np.zeros_like(renderer.color)
    expected[1:3, 0] = FILL
    expected[1:3, 1:5] = TRACK
    np.testing.assert_array_equal(renderer.color, expected)


def test_rectangles_clip_at_both_corners(renderer):
    renderer.begin_overlay()
    renderer.draw_rect(-2, -1, 5, 3, FILL)
    renderer.draw_rect(10, 7, 6, 5, TRACK)

    expected = np.zeros_like(renderer.color)
    expected[:2, :3] = FILL
    expected[7:, 10:] = TRACK
    np.testing.assert_array_equal(renderer.color, expected)


@pytest.mark.parametrize(
    "bounds", [(-6, 1, 4, 2), (1, -5, 3, 2), (12, 2, 3, 3), (1, 8, 2, 4), (2, 2, 0, 3), (1, 1, 5, 0)]
)
def test_invisible_shapes_leave_canvas_untouched(renderer, bounds):
    renderer.begin_overlay()
    renderer.draw_rect(*bounds, FILL)
    renderer.draw_bar(*bounds, 0.5, FILL, TRACK)
    renderer.draw_panel(*bounds, TRACK, border=BORDER)
    assert not renderer.color.any()


def test_clipped_panel_keeps_original_border_positions(renderer):
    renderer.begin_overlay()
    renderer.draw_panel(-1, 2, 6, 4, TRACK, border=BORDER)

    expected = np.zeros_like(renderer.color)
    expected[2:6, :5] = BORDER
    expected[3:5, :4] = TRACK
    np.testing.assert_array_equal(renderer.color, expected)


def test_single_pixel_panel_is_all_border(renderer):
    renderer.draw_panel(0, 0, 1, 1, TRACK, border=BORDER)
    expected = np.zeros_like(renderer.color)
    expected[0, 0] = BORDER
    np.testing.assert_array_equal(renderer.color, expected)


def test_overlay_ignores_depth_until_next_frame(renderer):
    x, y, z = np.array([3]), np.array([2]), np.array([10.0])
    renderer.z_buffer[:] = 1
    renderer.begin_overlay()
    assert renderer.is_visible(x, y, z).all()
    renderer.draw_panel(1, 1, 5, 4, TRACK)
    renderer.draw_rect(3, 2, 1, 1, FILL)
    np.testing.assert_array_equal(renderer.color[2, 3], FILL)
    np.testing.assert_array_equal(renderer.color[1, 1], TRACK)
    assert (renderer.z_buffer == 1).all()

    renderer.clear_grid()
    assert not renderer.color.any()
    assert renderer.is_visible(x, y, z).all()
    assert not renderer.is_visible(x, y, z + 1).any()
