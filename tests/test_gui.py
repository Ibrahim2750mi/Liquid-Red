# ruff: noqa: I001
import os
from unittest.mock import patch

import numpy as np
import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"

sdl2 = pytest.importorskip("sdl2")

# noqa: I001
from LiquidRed.camera import Camera  # noqa: E402
from LiquidRed.grid import Renderer  # noqa: E402
from LiquidRed.gui import Window  # noqa: E402

@pytest.fixture
def window():
    camera = Camera()
    light_direction = np.array([0, 0, -1])
    renderer = Renderer(camera, light_direction, 20, 20)

    win = Window(renderer)
    yield win
    win.close()

def push_key_event(event_type, key):
    event = sdl2.SDL_Event()
    event.type = event_type
    event.key.keysym.sym = key

    sdl2.SDL_PushEvent(event)

def test_just_pressed(window):
    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_w)

    window.poll()
    assert window.held("w")
    assert window.just_pressed("w")
    assert not window.just_released("w")
def test_held_for_multiple_frames(window):
    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_w)

    window.poll()
    assert window.held("w")
    window.poll()
    assert window.held("w")
    assert not window.just_pressed("w")

def test_just_released(window):
    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_w)
    window.poll()

    push_key_event(sdl2.SDL_KEYUP, sdl2.SDLK_w)
    window.poll()
    assert not window.held("w")
    assert window.just_released("w")
    assert not window.just_pressed("w")

def test_custom_key_binding(window):
    window.bind(sdl2.SDLK_r, "restart")

    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_r)
    window.poll()
    assert window.held("restart")
    assert window.just_pressed("restart")

def test_unbind_key(window):
    window.bind(sdl2.SDLK_r, "restart")
    window.unbind(sdl2.SDLK_r)

    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_r)
    window.poll()

    assert not window.held("restart")

def test_tap_within_one_frame_is_pressed_and_released(window):
    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_w)
    push_key_event(sdl2.SDL_KEYUP, sdl2.SDLK_w)
    window.poll()

    assert window.just_pressed("w")
    assert window.just_released("w")
    assert not window.held("w")

    window.poll()
    assert not window.just_pressed("w")
    assert not window.just_released("w")

def test_two_keys_bound_to_one_name_do_not_cancel(window):
    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_j)
    window.poll()

    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_SPACE)
    push_key_event(sdl2.SDL_KEYUP, sdl2.SDLK_SPACE)
    window.poll()

    assert window.held("j")
    assert not window.just_released("j")
    assert not window.just_pressed("j")

    push_key_event(sdl2.SDL_KEYUP, sdl2.SDLK_j)
    window.poll()
    assert not window.held("j")
    assert window.just_released("j")

def test_unbinding_a_held_key_does_not_leave_it_stuck(window):
    window.bind(sdl2.SDLK_r, "restart")

    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_r)
    window.poll()
    assert window.held("restart")

    window.unbind(sdl2.SDLK_r)
    push_key_event(sdl2.SDL_KEYUP, sdl2.SDLK_r)
    window.poll()

    assert not window.held("restart")
    assert window.just_released("restart")

    window.poll()
    assert not window.held("restart")

def test_focus_lost_releases_held_keys(window):
    push_key_event(sdl2.SDL_KEYDOWN, sdl2.SDLK_w)
    window.poll()

    event = sdl2.SDL_Event()
    event.type = sdl2.SDL_WINDOWEVENT
    event.window.event = sdl2.SDL_WINDOWEVENT_FOCUS_LOST
    sdl2.SDL_PushEvent(event)
    window.poll()

    assert not window.held("w")
    assert window.just_released("w")


def test_rgb_scene_and_character_share_frame(window):
    from LiquidRed.geometry import Point3d

    renderer = window.renderer
    renderer.clear_grid(background=(12, 24, 36))
    center = Point3d(0, 0, 5)
    renderer.draw_line(center, center, color=(10, 200, 60))
    renderer.draw_line(Point3d(-1, 0, 5), Point3d(-1, 1, 5), char="@")
    renderer.draw_rect(0, 0, 2, 2, (0, 0, 0))
    rgb = window.to_rgb()
    np.testing.assert_array_equal(rgb[10, 10], (10, 200, 60))
    np.testing.assert_array_equal(rgb[19, 19], (12, 24, 36))
    np.testing.assert_array_equal(rgb[0, 0], (0, 0, 0))
    assert np.any(renderer.grid == "@")
    assert (rgb[renderer.grid == "@"] == window.lut[ord("@")]).all()
    window.present()


def test_visible_pixel_selects_rgb_or_palette(window):
    from LiquidRed.geometry import Point3d

    renderer = window.renderer
    for depth, char, color in [(4, "@", None), (3, "@", (0, 0, 0)), (2, None, (45, 20, 35)), (1, "+", None)]:
        point = Point3d(0, 0, depth)
        renderer.draw_line(point, point, char=char, color=color)
        expected = color if color is not None else window.lut[ord(char)]
        np.testing.assert_array_equal(window.to_rgb()[10, 10], expected)


@pytest.mark.parametrize("depth_test", [True, False])
def test_triangle_color_follows_visible_pixels(window, depth_test):
    from LiquidRed.geometry import Point3d

    renderer = window.renderer
    renderer.grid[:] = "@"
    triangle = (Point3d(-1, -1, 3), Point3d(1, -1, 3), Point3d(0, 1, 3))
    renderer.draw_triangle(*triangle, color=(0, 0, 0), depth_test=depth_test)
    rgb = window.to_rgb()
    np.testing.assert_array_equal(rgb[10, 10], (0, 0, 0))
    np.testing.assert_array_equal(rgb[0, 0], window.lut[ord("@")])

    behind = (Point3d(-1, -1, 4), Point3d(1, -1, 4), Point3d(0, 1, 4))
    renderer.draw_triangle(*behind, char="+", depth_test=depth_test)
    expected = (0, 0, 0) if depth_test else window.lut[ord("+")]
    np.testing.assert_array_equal(window.to_rgb()[10, 10], expected)


def test_window_reads_rgb_buffer_and_falls_back_without_it(window):
    window.renderer.color[:] = (25, 30, 125)
    assert (window.to_rgb() == (25, 30, 125)).all()
    del window.renderer.color
    window.renderer.grid[:] = "@"
    assert (window.to_rgb() == window.lut[ord("@")]).all()


def test_overlay_preserves_palette_outside_hud(window):
    renderer = window.renderer
    renderer.grid[:] = "@"
    scene = window.to_rgb()
    renderer.begin_overlay()
    renderer.draw_bar(1, 2, 8, 3, 0.5, (0, 255, 120), (0, 0, 0))

    expected = scene.copy()
    expected[2:5, 1:5] = (0, 255, 120)
    expected[2:5, 5:9] = (0, 0, 0)
    np.testing.assert_array_equal(window.to_rgb(), expected)

    renderer.clear_grid()
    renderer.grid[:] = "@"
    np.testing.assert_array_equal(window.to_rgb(), scene)


def test_tick_returns_elapsed_time(window):
    with patch("LiquidRed.gui.time.perf_counter") as mock_time:
        mock_time.side_effect = [10.0, 10.05]

        window._t0 = 10.0
        dt = window.tick()

    assert dt == pytest.approx(0.05)
    assert window._t0 == 10.05


def push_mouse_button_event(event_type, button, x=0, y=0):
    event = sdl2.SDL_Event()
    event.type = event_type
    event.button.button = button
    event.button.x = x
    event.button.y = y
    sdl2.SDL_PushEvent(event)


def push_mouse_motion_event(x, y, xrel=0, yrel=0):
    event = sdl2.SDL_Event()
    event.type = sdl2.SDL_MOUSEMOTION
    event.motion.x = x
    event.motion.y = y
    event.motion.xrel = xrel
    event.motion.yrel = yrel
    sdl2.SDL_PushEvent(event)


def push_mouse_wheel_event(x=0, y=0, direction=None):
    event = sdl2.SDL_Event()
    event.type = sdl2.SDL_MOUSEWHEEL
    event.wheel.x = x
    event.wheel.y = y
    event.wheel.direction = sdl2.SDL_MOUSEWHEEL_NORMAL if direction is None else direction
    sdl2.SDL_PushEvent(event)


def test_mouse_button_just_pressed_held_and_released(window):
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_LEFT)
    window.poll()
    assert window.mouse.held("left")
    assert window.mouse.just_pressed("left")
    assert not window.mouse.just_released("left")
    assert "left" in window.mouse.buttons

    window.poll()
    assert window.mouse.held("left")
    assert not window.mouse.just_pressed("left")

    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONUP, sdl2.SDL_BUTTON_LEFT)
    window.poll()
    assert not window.mouse.held("left")
    assert not window.mouse.just_pressed("left")
    assert window.mouse.just_released("left")

    window.poll()
    assert not window.mouse.just_released("left")


def test_mouse_click_within_one_frame_is_pressed_and_released(window):
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_LEFT)
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONUP, sdl2.SDL_BUTTON_LEFT)
    window.poll()

    assert window.mouse.just_pressed("left")
    assert window.mouse.just_released("left")
    assert not window.mouse.held("left")

    window.poll()
    assert not window.mouse.just_pressed("left")
    assert not window.mouse.just_released("left")


def test_mouse_delta_accumulates_and_resets(window):
    push_mouse_motion_event(10, 10, xrel=3, yrel=-2)
    push_mouse_motion_event(11, 14, xrel=1, yrel=4)
    window.poll()
    assert window.mouse.delta == (4, 2)

    window.poll()
    assert window.mouse.delta == (0, 0)


def test_mouse_wheel_accumulates_flipped_and_resets(window):
    push_mouse_wheel_event(x=0, y=1)
    push_mouse_wheel_event(x=1, y=-2, direction=sdl2.SDL_MOUSEWHEEL_FLIPPED)
    window.poll()
    assert window.mouse.wheel == (-1, 3)

    window.poll()
    assert window.mouse.wheel == (0, 0)


def test_mouse_focus_lost_clears_buttons(window):
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_RIGHT)
    window.poll()
    assert window.mouse.held("right")

    event = sdl2.SDL_Event()
    event.type = sdl2.SDL_WINDOWEVENT
    event.window.event = sdl2.SDL_WINDOWEVENT_FOCUS_LOST
    sdl2.SDL_PushEvent(event)
    window.poll()
    assert window.mouse.buttons == set()
    assert not window.mouse.held("right")


def test_mouse_ignores_unmapped_button(window):
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_X1)
    window.poll()
    assert window.mouse.buttons == set()


def test_mouse_position_maps_window_pixels_to_canvas_cells(window):
    # fixture canvas is 20x20; default scale = max(1, 768 // 20) = 38 -> 760x760 window
    window.present()
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_LEFT, x=38 * 10 + 5, y=38 * 5 + 5)
    window.poll()
    assert window.mouse.position == (10, 5)


def test_mouse_position_accounts_for_letterboxing_and_returns_none_in_bars(window):
    sdl2.SDL_SetWindowSize(window._win, 400, 200)
    window.present()

    # 20x20 logical size inside 400x200 window -> 200x200 centered at x in [100, 300)
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_LEFT, x=200, y=100)
    window.poll()
    assert window.mouse.position == (10, 10)

    # Left letterbox bar
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_LEFT, x=50, y=100)
    window.poll()
    assert window.mouse.position is None

    # Right letterbox bar
    push_mouse_button_event(sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_BUTTON_LEFT, x=350, y=100)
    window.poll()
    assert window.mouse.position is None


def test_mouse_position_negative_subpixel_returns_none(window):
    def fake_to_logical(ren, wx, wy, lx_ptr, ly_ptr):
        lx_ptr._obj.value = -0.3
        ly_ptr._obj.value = 5.0

    with patch("LiquidRed.gui.sdl2.SDL_RenderWindowToLogical", side_effect=fake_to_logical):
        push_mouse_motion_event(0, 50)
        window.poll()

    assert window.mouse.position is None


def test_set_relative_mouse_toggles_sdl_mode(window):
    with patch("LiquidRed.gui.sdl2.SDL_SetRelativeMouseMode") as mock_set:
        window.set_relative_mouse(True)
        window.set_relative_mouse(False)

    mock_set.assert_any_call(sdl2.SDL_TRUE)
    mock_set.assert_any_call(sdl2.SDL_FALSE)

def test_fog_applies_to_palette_pixels_and_preserves_hud(window):
    from LiquidRed import Fog

    renderer = window.renderer
    renderer.clear_grid()
    renderer.fog = Fog((180, 190, 210), near=10, far=100)

    # A character pixel at depth 55.
    renderer.grid[10, 10] = "@"
    renderer.z_buffer[10, 10] = 55

    # A HUD pixel at the same depth must not be fogged.
    renderer.begin_overlay()
    renderer.draw_rect(11, 10, 1, 1, (20, 40, 60))
    renderer.z_buffer[10, 11] = 55

    rgb = window.to_rgb()

    expected_palette = window.lut[ord("@")].astype(float)
    expected_palette = np.rint(
        expected_palette * 0.5 + np.array([180, 190, 210]) * 0.5
    ).astype(np.uint8)

    np.testing.assert_array_equal(rgb[10, 10], expected_palette)
    np.testing.assert_array_equal(rgb[10, 11], (20, 40, 60))
