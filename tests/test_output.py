import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from LiquidRed import Camera, Renderer
from LiquidRed.geometry import Point3d


def make_renderer(width=8, height=6):
    return Renderer(Camera(position=(0, 0, 0), fov=90), np.array([0, 0, -1]), width, height)


def test_image_is_an_independent_rgb_snapshot():
    renderer = make_renderer()
    renderer.clear_grid(background=(8, 16, 32))
    renderer.draw_triangle(Point3d(-2, -2, 2), Point3d(2, -2, 2), Point3d(0, 2, 2), color=(23, 90, 255))
    renderer.draw_rect(0, 0, 2, 1, (0, 0, 0))
    image = renderer.to_image()
    assert image.shape == (6, 8, 3)
    assert image.dtype == np.uint8
    np.testing.assert_array_equal(image, renderer.color)
    renderer.clear_grid()
    np.testing.assert_array_equal(image[3, 4], (23, 90, 255))
    np.testing.assert_array_equal(image[0, 0], (0, 0, 0))
    np.testing.assert_array_equal(image[5, 7], (8, 16, 32))


def test_headless_frame_checksum():
    renderer = make_renderer()
    renderer.clear_grid(background=(10, 20, 30))
    renderer.draw_triangle(Point3d(-1, -1, 2), Point3d(1, -1, 2), Point3d(0, 1, 2), color=(200, 64, 32))
    renderer.draw_bar(0, 0, 8, 1, 0.5, (0, 255, 180), (0, 0, 0))
    digest = hashlib.sha256(renderer.to_image().tobytes()).hexdigest()
    assert digest == "61e62093fffad9434aa1ee744a7ee4c901e216d27d2d5b9becfa66c3ece211da"


def test_png_example_without_sdl(tmp_path):
    image = pytest.importorskip("PIL.Image")
    example = Path(__file__).resolve().parents[1] / "examples" / "headless.py"
    script = (
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1], run_name='__main__'); "
        "assert 'sdl2' not in sys.modules and 'pynput' not in sys.modules"
    )
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    subprocess.run([sys.executable, "-c", script, str(example)], cwd=tmp_path, env=env, check=True)
    with image.open(tmp_path / "frame.png") as frame:
        assert frame.mode == "RGB"
        assert frame.getpixel((0, 0)) != frame.getpixel((frame.width // 2, frame.height // 2))


def test_truecolor_uses_luminance_and_resets_color(monkeypatch, capsys):
    renderer = make_renderer(3, 1)
    renderer.color[0] = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    renderer.show_grid(color=True)
    output = capsys.readouterr().out
    assert "\033[38;2;255;0;0m:" in output
    assert "\033[38;2;0;255;0m*" in output
    assert "\033[38;2;0;0;255m." in output
    assert "\033[0m |" in output


@pytest.mark.parametrize("reason", ["redirected", "no_color", "unsupported", "dumb"])
def test_monochrome_fallback_preserves_brightness(monkeypatch, capsys, reason):
    renderer = make_renderer(2, 1)
    renderer.color[0] = [(255, 255, 255), (0, 0, 0)]
    monkeypatch.setattr(sys.stdout, "isatty", lambda: reason != "redirected")
    monkeypatch.delenv("WT_SESSION", raising=False)
    monkeypatch.setenv("TERM", "dumb" if reason == "dumb" else "xterm")
    monkeypatch.setenv("COLORTERM", "24bit" if reason != "unsupported" else "")
    monkeypatch.setenv("NO_COLOR", "1" if reason == "no_color" else "")
    renderer.show_grid(color=True)
    output = capsys.readouterr().out
    assert "| @   |" in output
    assert "\033[38;" not in output
    if reason in ("redirected", "dumb"):
        assert "\033" not in output


def test_default_terminal_keeps_character_grid(capsys):
    renderer = make_renderer(2, 1)
    renderer.grid[0] = ["X", "Y"]
    renderer.show_grid()
    assert "| X Y |" in capsys.readouterr().out
