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


def test_minimap_fits_wide_track_without_stretching(renderer):
    points = [(-3, 5), (1, 5), (1, 6), (-3, 6), (-3, 5)]
    renderer.draw_minimap(points, 1, 0, 11, 7, color=TRACK)

    expected = np.zeros_like(renderer.color)
    expected[2, 2:11] = expected[4, 2:11] = TRACK
    expected[3, 2] = expected[3, 10] = TRACK
    np.testing.assert_array_equal(renderer.color, expected)


def test_minimap_fits_tall_track_and_keeps_every_point_inside(renderer):
    points = np.array([[2, -6], [6, -2], [2, 2]])
    renderer.draw_minimap(points, 2, 0, 9, 7, color=TRACK)

    rows, cols = np.nonzero(renderer.overlay_mask)
    assert (cols.min(), cols.max()) == (5, 7)
    assert (rows.min(), rows.max()) == (1, 5)
    assert renderer.overlay_mask[[1, 3, 5], [5, 7, 5]].all()
    np.testing.assert_array_equal(renderer.color_mask, renderer.overlay_mask)


@pytest.mark.parametrize("clock", [0.25, 0.75])
def test_minimap_markers_share_track_scale_and_blink(renderer, monkeypatch, clock):
    monkeypatch.setattr("LiquidRed.grid.monotonic", lambda: clock)
    renderer.z_buffer[:] = 1
    markers = [(0, 0, FILL), (4, 2, BORDER, True), (100, 100, FILL)]
    renderer.draw_minimap([(0, 0), (4, 2)], 1, 0, 11, 7, markers, color=TRACK)

    np.testing.assert_array_equal(renderer.color[1, 2], FILL)
    np.testing.assert_array_equal(renderer.color[5, 10], BORDER if clock < 0.5 else TRACK)
    assert not renderer.overlay_mask[:, 0].any()
    assert not renderer.overlay_mask[7].any()
    assert (renderer.z_buffer == 1).all()


@pytest.mark.parametrize("points", [[(2, 3)], [(2, 3), (2, 3)]])
def test_minimap_centers_a_single_location(renderer, points):
    renderer.draw_minimap(points, 1, 1, 7, 5, color=TRACK)
    assert renderer.overlay_mask.sum() == 1
    np.testing.assert_array_equal(renderer.color[3, 4], TRACK)


def test_minimap_clips_without_refitting(renderer):
    renderer.draw_minimap([(0, 2), (6, 2)], -3, 1, 9, 5, color=TRACK)
    expected = np.zeros_like(renderer.color)
    expected[3, :5] = TRACK
    np.testing.assert_array_equal(renderer.color, expected)


def test_minimap_empty_and_offscreen_inputs_draw_nothing(renderer):
    renderer.draw_minimap([], 0, 0, 6, 6)
    renderer.draw_minimap([(0, 0)], 0, 0, 0, 5)
    renderer.draw_minimap([(0, 0)], 12, 1, 4, 5)
    assert renderer.overlay_mask is None


def test_minimap_ignores_height_and_clips_dots_to_small_box(renderer):
    renderer.draw_minimap([(0, 9, 0), (0, -3, 2)], 3, 2, 1, 3, [(0, 0, FILL)], color=TRACK)
    expected = np.zeros_like(renderer.color)
    expected[2:4, 3] = FILL
    expected[4, 3] = TRACK
    np.testing.assert_array_equal(renderer.color, expected)


@pytest.mark.parametrize("points", [[(1,)], [(1, 2, 3, 4)], [(0, np.nan)], [(np.inf, 1)]])
def test_minimap_rejects_invalid_points(renderer, points):
    with pytest.raises(ValueError, match="points"):
        renderer.draw_minimap(points, 0, 0, 8, 6)


@pytest.mark.parametrize("marker", [(1, 2), (np.nan, 2, FILL)])
def test_minimap_rejects_invalid_markers(renderer, marker):
    with pytest.raises(ValueError, match="marker"):
        renderer.draw_minimap([(0, 0), (2, 2)], 0, 0, 8, 6, [marker])


@pytest.mark.parametrize(
    ("text", "scale", "expected"),
    [("", 1, 0), ("A", 1, 3), ("HELLO", 1, 19), ("LAP 1/3", 2, 54)],
)
def test_text_width(renderer, text, scale, expected):
    assert renderer.text_width(text, scale) == expected


@pytest.mark.parametrize("scale", [0, -1, 1.5, True])
def test_text_width_rejects_invalid_scale(renderer, scale):
    with pytest.raises(ValueError, match="scale"):
        renderer.text_width("HELLO", scale)


def test_text_width_rejects_unsupported_characters(renderer):
    with pytest.raises(ValueError, match="Unsupported character"):
        renderer.text_width("HELLO?")


def test_draw_text_renders_a_glyph(renderer):
    renderer.draw_text(2, 1, "A", color=FILL)

    expected = np.zeros_like(renderer.color)
    expected[1, 3] = FILL
    expected[2, 2] = FILL
    expected[2, 4] = FILL
    expected[3, 2:5] = FILL
    expected[4, 2] = FILL
    expected[4, 4] = FILL
    expected[5, 2] = FILL
    expected[5, 4] = FILL

    np.testing.assert_array_equal(renderer.color, expected)

@pytest.mark.parametrize(
    ("anchor", "x", "expected_left"),
    [("left", 2, 2), ("center", 6, 5), ("right", 8, 5)],
)
def test_draw_text_respects_anchor(renderer, anchor, x, expected_left):
    renderer.draw_text(x, 1, "A", color=FILL, anchor=anchor)

    rows, cols = np.where(renderer.color_mask)
    assert cols.min() == expected_left
    assert cols.max() == expected_left + 2


def test_draw_text_draws_shadow_behind_foreground(renderer):
    renderer.draw_text(2, 1, "A", color=FILL, shadow=TRACK)

    np.testing.assert_array_equal(renderer.color[3, 5], TRACK)
    np.testing.assert_array_equal(renderer.color[3, 3], FILL)


def test_draw_text_clips_at_screen_edges(renderer):
    renderer.draw_text(-2, -2, "A", color=FILL)
    renderer.draw_text(100, 100, "A", color=TRACK)

    assert renderer.color_mask.any()
    assert not renderer.color_mask[-1, -1]
    assert not renderer.color_mask[0, -1]
    assert not renderer.color_mask[-1, 0]


def test_draw_text_does_not_modify_depth_buffer(renderer):
    renderer.z_buffer[:] = 5
    renderer.draw_text(1, 1, "HELLO", color=FILL, shadow=TRACK)

    assert (renderer.z_buffer == 5).all()
