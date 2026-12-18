"""Tests for view-frustum culling (Issue #36)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from LiquidRed import Camera, Renderer  # noqa: E402
from LiquidRed.geometry import Point3d  # noqa: E402


class TestFrustumCulling(unittest.TestCase):
    """Test Camera.can_see() for view-frustum culling."""

    def setUp(self):
        """Create a camera and renderer for testing."""
        self.camera = Camera(position=(0, 0, 0), fov=75.0)
        self.renderer = Renderer(self.camera, np.array([0, 0, -1.0]), 64, 32)

    def test_object_in_front_visible(self):
        """Object directly in front of camera should be visible."""
        visible = self.camera.can_see(Point3d(0, 0, 10), 1.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertTrue(visible, "Object in front should be visible")

    def test_object_behind_camera_invisible(self):
        """Object behind camera should be invisible."""
        visible = self.camera.can_see(Point3d(0, 0, -10), 1.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertFalse(visible, "Object behind camera should not be visible")

    def test_object_off_left_invisible(self):
        """Object far to the left (outside horizontal FOV) should be invisible."""
        visible = self.camera.can_see(Point3d(-100, 0, 10), 1.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertFalse(visible, "Object far left should not be visible")

    def test_object_off_right_invisible(self):
        """Object far to the right (outside horizontal FOV) should be invisible."""
        visible = self.camera.can_see(Point3d(100, 0, 10), 1.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertFalse(visible, "Object far right should not be visible")

    def test_object_off_top_invisible(self):
        """Object far up (outside vertical FOV) should be invisible."""
        visible = self.camera.can_see(Point3d(0, -100, 10), 1.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertFalse(visible, "Object far up should not be visible")

    def test_object_off_bottom_invisible(self):
        """Object far down (outside vertical FOV) should be invisible."""
        visible = self.camera.can_see(Point3d(0, 100, 10), 1.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertFalse(visible, "Object far down should not be visible")

    def test_object_at_near_plane_visible(self):
        """Object touching near plane should be visible (conservative)."""
        visible = self.camera.can_see(Point3d(0, 0, -4.9), 0.1, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertTrue(visible, "Object at near plane should be visible (conservative)")

    def test_object_behind_near_plane_invisible(self):
        """Object completely behind near plane should be invisible."""
        visible = self.camera.can_see(Point3d(0, 0, -6), 0.5, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertFalse(visible, "Object behind near plane should not be visible")

    def test_object_straddling_near_plane_visible(self):
        """Object straddling near plane should be visible (conservative)."""
        visible = self.camera.can_see(Point3d(0, 0, -5), 0.2, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertTrue(visible, "Object straddling near plane should be visible (conservative)")

    def test_camera_rotated_object_still_visible(self):
        """Object in front should be visible regardless of camera rotation."""
        camera = Camera(position=(0, 0, 0), fov=75.0)
        camera.yaw_angle = np.pi / 2
        renderer = Renderer(camera, np.array([0, 0, -1.0]), 64, 32)

        visible = camera.can_see(Point3d(10, 0, 10), 1.0, renderer.canvas_width, renderer.canvas_height)
        self.assertTrue(visible, "Object in front should be visible after rotation")

    def test_camera_rotated_object_offscreen_invisible(self):
        """Object that rotates off-screen should be invisible."""
        camera = Camera(position=(0, 0, 0), fov=75.0)
        camera.yaw_angle = np.pi / 2
        renderer = Renderer(camera, np.array([0, 0, -1.0]), 64, 32)

        # Object at world (0, 0, -50) - far behind, rotates to camera space (50, 0, 0)
        visible = camera.can_see(Point3d(0, 0, -50), 1.0, renderer.canvas_width, renderer.canvas_height)
        self.assertFalse(visible, "Object rotated to side should not be visible")

    def test_large_object_near_edge_visible(self):
        """Large object near frustum edge should be visible (conservative)."""
        visible = self.camera.can_see(Point3d(20, 0, 10), 15.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertTrue(visible, "Large object near edge should be visible (conservative)")

    def test_zero_radius_point_visible(self):
        """Point (radius=0) exactly at camera position should be handled."""
        visible = self.camera.can_see(Point3d(0, 0, 0), 0.0, self.renderer.canvas_width, self.renderer.canvas_height)
        self.assertIsInstance(visible, bool)


if __name__ == "__main__":
    unittest.main()