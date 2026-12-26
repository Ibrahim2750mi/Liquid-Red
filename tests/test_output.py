import hashlib
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from LiquidRed import Camera, Renderer
from LiquidRed.geometry import Point3d
from LiquidRed.image import load_png, png_bytes, save_png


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


def _read_png(path):
    """Decode an 8-bit RGB PNG with no filters, as written by LiquidRed.image."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks[kind] = chunks.get(kind, b"") + body
        pos += 12 + length
    width, height, depth, color_type = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (depth, color_type) == (8, 2)
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), dtype=np.uint8).reshape(height, width * 3 + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(height, width, 3)


def test_save_png_round_trips_pixels(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (7, 5, 3), dtype=np.uint8)
    save_png(tmp_path / "a.png", rgb)
    np.testing.assert_array_equal(_read_png(tmp_path / "a.png"), rgb)

    assert png_bytes(rgb.astype(float)) == png_bytes(rgb)


def test_renderer_save_image_matches_to_image(tmp_path):
    renderer = make_renderer()
    renderer.clear_grid(background=(10, 20, 30))
    renderer.draw_triangle(Point3d(-1, -1, 2), Point3d(1, -1, 2), Point3d(0, 1, 2), color=(200, 64, 32))
    renderer.save_image(tmp_path / "frame.png")
    np.testing.assert_array_equal(_read_png(tmp_path / "frame.png"), renderer.to_image())


@pytest.mark.parametrize("bad", [np.zeros((4, 4)), np.zeros((0, 4, 3)), np.zeros((2, 2, 4)), np.full((2, 2, 3), 300)])
def test_save_png_rejects_bad_images(tmp_path, bad):
    with pytest.raises(ValueError):
        save_png(tmp_path / "bad.png", bad)


def test_png_matches_pillow_if_installed(tmp_path):
    image = pytest.importorskip("PIL.Image")
    rgb = np.random.default_rng(1).integers(0, 256, (9, 11, 3), dtype=np.uint8)
    save_png(tmp_path / "b.png", rgb)
    with image.open(tmp_path / "b.png") as frame:
        np.testing.assert_array_equal(np.asarray(frame.convert("RGB")), rgb)


def test_png_example_without_sdl(tmp_path):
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
    frame = _read_png(tmp_path / "frame.png")
    assert frame.shape == (320, 480, 3)
    assert tuple(frame[0, 0]) != tuple(frame[frame.shape[0] // 2, frame.shape[1] // 2])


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


def _png_with_filters(rgba, filters):
    """Encode an RGBA image as PNG, using the given row filter type for each row."""
    height, width, _ = rgba.shape
    bpp = 4
    raw = rgba.reshape(height, width * 4).astype(int)
    out = b""
    for y in range(height):
        kind = filters[y % len(filters)]
        row, prev = raw[y], raw[y - 1] if y else np.zeros_like(raw[0])
        left = np.concatenate([np.zeros(bpp, int), row[:-bpp]])
        up_left = np.concatenate([np.zeros(bpp, int), prev[:-bpp]])
        if kind == 0:
            pred = np.zeros_like(row)
        elif kind == 1:
            pred = left
        elif kind == 2:
            pred = prev
        elif kind == 3:
            pred = (left + prev) // 2
        else:
            pa, pb, pc = np.abs(prev - up_left), np.abs(left - up_left), np.abs(left + prev - 2 * up_left)
            pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, up_left))
        out += bytes([kind]) + ((row - pred) % 256).astype(np.uint8).tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(out)) + chunk(b"IEND", b"")


def test_load_png_round_trips_save_png(tmp_path):
    rgb = np.random.default_rng(3).integers(0, 256, (6, 9, 3), dtype=np.uint8)
    save_png(tmp_path / "a.png", rgb)
    np.testing.assert_array_equal(load_png(tmp_path / "a.png"), rgb)


@pytest.mark.parametrize("filters", [[0], [1], [2], [3], [4], [0, 1, 2, 3, 4]])
def test_load_png_undoes_every_row_filter_and_drops_alpha(tmp_path, filters):
    rgba = np.random.default_rng(len(filters) * 7 + filters[0]).integers(0, 256, (7, 5, 4), dtype=np.uint8)
    (tmp_path / "f.png").write_bytes(_png_with_filters(rgba, filters))
    np.testing.assert_array_equal(load_png(tmp_path / "f.png"), rgba[:, :, :3])


def test_load_png_reads_a_4_bit_palette_image(tmp_path):
    palette = np.array([(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)], dtype=np.uint8)
    indices = np.array([[0, 1, 2], [3, 2, 1]], dtype=np.uint8)
    rows = b"".join(b"\x00" + bytes([(r[0] << 4) | r[1], r[2] << 4]) for r in indices)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 2, 4, 3, 0, 0, 0))
        + chunk(b"PLTE", palette.tobytes())
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    (tmp_path / "p.png").write_bytes(data)
    np.testing.assert_array_equal(load_png(tmp_path / "p.png"), palette[indices])


def test_load_png_rejects_non_png_and_interlaced(tmp_path):
    (tmp_path / "x.png").write_bytes(b"not a png")
    with pytest.raises(ValueError):
        load_png(tmp_path / "x.png")
    data = bytearray(png_bytes(np.zeros((2, 2, 3), dtype=np.uint8)))
    data[28] = 1  # interlace byte of IHDR
    (tmp_path / "i.png").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="interlaced"):
        load_png(tmp_path / "i.png")
