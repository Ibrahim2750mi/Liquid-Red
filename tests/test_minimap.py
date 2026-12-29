
import numpy as np
import pytest

from LiquidRed import Camera, Renderer
from LiquidRed.geometry import Point3d


@pytest.fixture
def renderer():
    return Renderer(Camera(), np.array([0, 0, -1]), 20, 15)


def test_draw_minimap_starts_overlay(renderer):
    points = [
        Point3d(0, 0, 0),
        Point3d(10, 0, 0),
        Point3d(10, 0, 20),
        Point3d(0, 0, 20),
    ]

    renderer.draw_minimap(points, 2, 2, 12, 10, [])

    assert renderer.overlay_mask is not None


def test_minimap_markers_use_their_colors(renderer):
    points = [
        Point3d(0, 0, 0),
        Point3d(10, 0, 0),
        Point3d(10, 0, 20),
        Point3d(0, 0, 20),
    ]
    marker_color = (255, 0, 0)
    markers = [(Point3d(5, 0, 10), marker_color)]

    renderer.draw_minimap(points, 2, 2, 12, 10, markers)

    assert np.any(np.all(renderer.color == marker_color, axis=2))


def test_minimap_does_not_draw_outside_its_box(renderer):
    points = [
        Point3d(0, 0, 0),
        Point3d(10, 0, 0),
        Point3d(10, 0, 20),
        Point3d(0, 0, 20),
    ]

    renderer.draw_minimap(points, 3, 2, 10, 8, [])

    outside = renderer.color.copy()
    outside[2:10, 3:13] = 0

    assert not outside.any()
