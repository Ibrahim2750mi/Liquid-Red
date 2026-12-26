import numpy as np
import pytest

import LiquidRed.grid as grid_module
from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d
from LiquidRed.grid import Renderer


def make_renderer(width=64, height=48):
    camera = Camera(position=(0, 0, 0))
    light = np.array([0.0, 0.0, -1.0])
    return Renderer(camera, light, width, height)


def render_individually(renderer, verts, colors, depth_test=True):
    for triangle, color in zip(verts, colors, strict=False):
        points = [Point3d(*vertex) for vertex in triangle]
        renderer.draw_triangle(
            *points,
            color=tuple(int(channel) for channel in color),
            depth_test=depth_test,
        )


def assert_renderers_match(batch_renderer, individual_renderer):
    np.testing.assert_array_equal(batch_renderer.color, individual_renderer.color)
    np.testing.assert_array_equal(batch_renderer.color_mask, individual_renderer.color_mask)
    np.testing.assert_allclose(
        batch_renderer.z_buffer,
        individual_renderer.z_buffer,
        rtol=1e-6,
        atol=1e-6,
    )


def test_batch_matches_individual_triangles():
    verts = np.array([
        [[-1, -1, 5], [1, -1, 5], [0, 1, 5]],
        [[-2, -1, 8], [0, 2, 8], [2, -1, 8]],
        [[-1, -1, 3], [1, -1, 3], [0, 1, 3]],
    ], dtype=float)

    colors = np.array([
        [220, 30, 40],
        [30, 140, 220],
        [40, 200, 80],
    ], dtype=np.uint8)

    batch_renderer = make_renderer()
    individual_renderer = make_renderer()

    batch_renderer.draw_triangles(verts, colors)
    render_individually(individual_renderer, verts, colors)

    assert_renderers_match(batch_renderer, individual_renderer)


def test_batch_preserves_depth_order():
    verts = np.array([
        [[-1, -1, 10], [1, -1, 10], [0, 1, 10]],
        [[-1, -1, 5], [1, -1, 5], [0, 1, 5]],
    ], dtype=float)

    colors = np.array([
        [30, 140, 220],
        [220, 30, 40],
    ], dtype=np.uint8)

    batch_renderer = make_renderer()
    individual_renderer = make_renderer()

    batch_renderer.draw_triangles(verts, colors)
    render_individually(individual_renderer, verts, colors)

    assert_renderers_match(batch_renderer, individual_renderer)


def test_batch_matches_individual_near_plane_clipping():
    verts = np.array([
        [[-1, -1, 0.05], [1, -1, 2], [0, 1, 2]],
        [[-1, -1, 4], [1, -1, 4], [0, 1, 4]],
    ], dtype=float)

    colors = np.array([
        [220, 30, 40],
        [30, 140, 220],
    ], dtype=np.uint8)

    batch_renderer = make_renderer()
    individual_renderer = make_renderer()

    batch_renderer.draw_triangles(verts, colors)
    render_individually(individual_renderer, verts, colors)

    assert_renderers_match(batch_renderer, individual_renderer)


def test_empty_batch_does_nothing():
    renderer = make_renderer()
    original_color = renderer.color.copy()
    original_z_buffer = renderer.z_buffer.copy()

    renderer.draw_triangles(
        np.empty((0, 3, 3)),
        np.empty((0, 3)),
    )

    np.testing.assert_array_equal(renderer.color, original_color)
    np.testing.assert_array_equal(renderer.z_buffer, original_z_buffer)


@pytest.mark.parametrize(
    ("verts", "colors"),
    [
        (np.zeros((3, 3)), np.zeros((1, 3))),
        (np.zeros((1, 3, 2)), np.zeros((1, 3))),
        (np.zeros((2, 3, 3)), np.zeros((1, 3))),
        (np.zeros((1, 3, 3)), np.zeros((1, 4))),
    ],
)
def test_invalid_batch_shapes_raise_value_error(verts, colors):
    renderer = make_renderer()

    with pytest.raises(ValueError):
        renderer.draw_triangles(verts, colors)


def test_batch_matches_individual_without_depth_testing():
    verts = np.array([
        [[-1, -1, 10], [1, -1, 10], [0, 1, 10]],
        [[-1, -1, 5], [1, -1, 5], [0, 1, 5]],
    ], dtype=float)

    colors = np.array([
        [30, 140, 220],
        [220, 30, 40],
    ], dtype=np.uint8)

    batch_renderer = make_renderer()
    individual_renderer = make_renderer()

    batch_renderer.draw_triangles(verts, colors, depth_test=False)
    render_individually(
        individual_renderer, verts, colors, depth_test=False
    )

    assert_renderers_match(batch_renderer, individual_renderer)


def test_batch_matches_individual_in_overlay_mode():
    verts = np.array([
        [[-1, -1, 10], [1, -1, 10], [0, 1, 10]],
        [[-1, -1, 5], [1, -1, 5], [0, 1, 5]],
    ], dtype=float)

    colors = np.array([
        [30, 140, 220],
        [220, 30, 40],
    ], dtype=np.uint8)

    batch_renderer = make_renderer()
    individual_renderer = make_renderer()

    for renderer in (batch_renderer, individual_renderer):
        renderer.draw_rect(0, 0, 5, 5, (10, 20, 30))
        renderer.z_buffer.fill(2.0)

    original_depth = batch_renderer.z_buffer.copy()

    batch_renderer.draw_triangles(verts, colors)
    render_individually(individual_renderer, verts, colors)

    assert_renderers_match(batch_renderer, individual_renderer)
    np.testing.assert_array_equal(batch_renderer.z_buffer, original_depth)


def test_numpy_fallback_matches_individual_triangles(monkeypatch):
    monkeypatch.setattr(grid_module, "njit", None)

    verts = np.array([
        [[-1, -1, 5], [1, -1, 5], [0, 1, 5]],
        [[-2, -1, 8], [0, 2, 8], [2, -1, 8]],
        [[-1, -1, 0.05], [1, -1, 2], [0, 1, 2]],
    ], dtype=float)

    colors = np.array([
        [220, 30, 40],
        [30, 140, 220],
        [40, 200, 80],
    ], dtype=np.uint8)

    batch_renderer = make_renderer()
    individual_renderer = make_renderer()

    batch_renderer.draw_triangles(verts, colors)
    render_individually(individual_renderer, verts, colors)

    assert_renderers_match(batch_renderer, individual_renderer)
