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
