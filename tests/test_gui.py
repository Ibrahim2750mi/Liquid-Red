import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pytest
sdl2 = pytest.importorskip("sdl2")

from LiquidRed.camera import Camera
from LiquidRed.grid import Renderer
from LiquidRed.gui import Window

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
