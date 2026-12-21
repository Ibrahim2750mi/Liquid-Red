"""Tests for batched draw_triangles (Issue #26)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from LiquidRed import Camera, Renderer  # noqa: E402
from LiquidRed.geometry import Point3d  # noqa: E402


class TestDrawTriangles(unittest.TestCase):
    """Test batched draw_triangles method."""

    def setUp(self):
        """Create a renderer with a simple camera."""
        self.camera = Camera(position=(0, 0, 0), fov=75.0)
        self.renderer = Renderer(self.camera, np.array([0, 0, -1.0]), 64, 32)

    def test_draw_triangles_basic(self):
        """Test basic batch triangle drawing."""
        # Create 3 triangles in front of camera
        verts = np.array([
            [[0, 0, 10], [2, 0, 10], [1, 2, 10]],   # Triangle 1
            [[-2, 0, 10], [0, 0, 10], [-1, 2, 10]], # Triangle 2
            [[-1, -2, 10], [1, -2, 10], [0, 0, 10]], # Triangle 3
        ], dtype=np.float64)

        colors = np.array([
            [255, 0, 0],   # Red
            [0, 255, 0],   # Green
            [0, 0, 255],   # Blue
        ], dtype=np.uint8)

        self.renderer.clear_grid()
        self.renderer.draw_triangles(verts, colors)

        drawn = np.sum(self.renderer.grid != " ")
        self.assertGreater(drawn, 0, "Should have drawn pixels")

        # Check that colors were applied
        colored = np.any(self.renderer.color_mask)
        self.assertTrue(colored, "Color mask should be set")

    def test_draw_triangles_no_colors(self):
        """Test batch drawing without colors."""
        verts = np.array([
            [[0, 0, 10], [2, 0, 10], [1, 2, 10]],
            [[-2, 0, 10], [0, 0, 10], [-1, 2, 10]],
        ], dtype=np.float64)

        self.renderer.clear_grid()
        self.renderer.draw_triangles(verts)

        drawn = np.sum(self.renderer.grid != " ")
        self.assertGreater(drawn, 0, "Should have drawn pixels")

    def test_draw_triangles_depth_test(self):
        """Test depth testing in batch mode."""
        # Two triangles at different depths
        verts = np.array([
            [[0, 0, 5], [2, 0, 5], [1, 2, 5]],    # Closer
            [[0, 0, 15], [2, 0, 15], [1, 2, 15]], # Further
        ], dtype=np.float64)

        self.renderer.clear_grid()
        self.renderer.draw_triangles(verts, depth_test=True)

        # Both should be visible (non-overlapping in xy)
        drawn = np.sum(self.renderer.grid != " ")
        self.assertGreater(drawn, 0)

    def test_draw_triangles_no_depth_test(self):
        """Test batch drawing without depth testing."""
        verts = np.array([
            [[0, 0, 5], [2, 0, 5], [1, 2, 5]],
            [[0, 0, 15], [2, 0, 15], [1, 2, 15]],
        ], dtype=np.float64)

        self.renderer.clear_grid()
        self.renderer.draw_triangles(verts, depth_test=False)

        drawn = np.sum(self.renderer.grid != " ")
        self.assertGreater(drawn, 0)

    def test_draw_triangles_overlapping(self):
        """Test overlapping triangles with depth test."""
        # Two triangles at same position, different depths
        verts = np.array([
            [[0, 0, 5], [2, 0, 5], [1, 2, 5]],    # Closer
            [[0, 0, 15], [2, 0, 15], [1, 2, 15]], # Behind
        ], dtype=np.float64)
        colors = np.array([
            [255, 0, 0],  # Red for front
            [0, 0, 255],  # Blue for back
        ], dtype=np.uint8)

        self.renderer.clear_grid()
        self.renderer.draw_triangles(verts, colors, depth_test=True)

        # Should see red (front) not blue (back)
        red_pixels = np.any(np.all(self.renderer.color == [255, 0, 0], axis=-1))
        blue_pixels = np.any(np.all(self.renderer.color == [0, 0, 255], axis=-1))

        self.assertTrue(red_pixels, "Front triangle (red) should be visible")
        self.assertFalse(blue_pixels, "Back triangle (blue) should be occluded")

    def test_draw_triangles_empty(self):
        """Test empty batch."""
        verts = np.empty((0, 3, 3), dtype=np.float64)
        self.renderer.clear_grid()
        self.renderer.draw_triangles(verts)
        # Should not crash

    def test_draw_triangles_invalid_shape(self):
        """Test invalid verts shape raises error."""
        verts = np.array([[[0, 0, 10], [2, 0, 10]]])  # Wrong shape (1, 2, 3)
        with self.assertRaises(ValueError):
            self.renderer.draw_triangles(verts)

        # Wrong number of vertices per triangle
        verts = np.array([[[0, 0, 10], [2, 0, 10], [1, 2, 10], [3, 3, 10]]])  # 4 vertices
        with self.assertRaises(ValueError):
            self.renderer.draw_triangles(verts)

    def test_draw_triangles_colors_shape_mismatch(self):
        """Test colors shape mismatch raises error."""
        verts = np.array([
            [[0, 0, 10], [2, 0, 10], [1, 2, 10]],
            [[-2, 0, 10], [0, 0, 10], [-1, 2, 10]],
        ], dtype=np.float64)
        colors = np.array([[255, 0, 0]])  # Only 1 color for 2 triangles
        with self.assertRaises(ValueError):
            self.renderer.draw_triangles(verts, colors)

    def test_draw_triangles_deterministic(self):
        """Test that batch rendering is deterministic."""
        verts = np.array([
            [[0, 0, 10], [2, 0, 10], [1, 2, 10]],
            [[-2, 0, 10], [0, 0, 10], [-1, 2, 10]],
            [[-1, -2, 10], [1, -2, 10], [0, 0, 10]],
        ], dtype=np.float64)
        colors = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
        ], dtype=np.uint8)

        # Render twice
        renderer1 = Renderer(Camera(position=(0, 0, 0), fov=75.0), np.array([0, 0, -1.0]), 64, 32)
        renderer1.clear_grid()
        renderer1.draw_triangles(verts, colors)

        renderer2 = Renderer(Camera(position=(0, 0, 0), fov=75.0), np.array([0, 0, -1.0]), 64, 32)
        renderer2.clear_grid()
        renderer2.draw_triangles(verts, colors)

        # Results should be identical
        np.testing.assert_array_equal(renderer1.grid, renderer2.grid)
        np.testing.assert_array_equal(renderer1.color, renderer2.color)
        np.testing.assert_array_equal(renderer1.z_buffer, renderer2.z_buffer)


if __name__ == "__main__":
    unittest.main()