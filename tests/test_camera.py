import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from LiquidRed.camera import Camera  # noqa: E402
from LiquidRed.grid import Renderer  # noqa: E402
from LiquidRed.geometry import Point3d  # noqa: E402

SPEED = 0.1
YAWS = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]


def _move(yaw, key):
    """Return the (dx, dz) position delta after one update for the held key."""
    camera = Camera()
    camera.yaw_angle = yaw
    x0, z0 = camera.x, camera.z
    camera.update({key}, 0.0)
    return round(camera.x - x0, 6), round(camera.z - z0, 6)


class TestStrafe(unittest.TestCase):
    def test_right_at_all_yaws(self):
        # Right in world space is (cos yaw, -sin yaw).
        for yaw in YAWS:
            expected = (round(SPEED * np.cos(yaw), 6), round(-SPEED * np.sin(yaw), 6))
            with self.subTest(yaw=yaw):
                self.assertEqual(_move(yaw, "d"), expected)

    def test_left_is_opposite_of_right(self):
        # Left is the mirror image: (-cos yaw, +sin yaw).
        for yaw in YAWS:
            right = _move(yaw, "d")
            left = _move(yaw, "a")
            with self.subTest(yaw=yaw):
                self.assertEqual(left, tuple(-v for v in right))

    def test_forward_direction_regression(self):
        # Forward is (sin yaw, cos yaw); at yaw 90° that points along +x.
        self.assertEqual(_move(np.pi / 2, "w"), (0.1, 0.0))

    def test_right_strafe_shifts_ahead_point_left_on_screen(self):
        # Behavior-level check: project a point straight ahead through the
        # renderer for each heading, rather than comparing against the same
        # formula used in the fix. After moving right (D), that fixed point
        # should shift to the left on screen.
        for yaw in YAWS:
            camera = Camera(x=0, y=0, z=0)
            camera.yaw_angle = yaw
            renderer = Renderer(camera, np.array([0.0, 0.0, 1.0]), 40, 20)
            ahead = Point3d(np.sin(yaw) * 5.0, 0.0, np.cos(yaw) * 5.0)

            before = renderer.plot_point(ahead)
            camera.update({"d"}, 0.0)
            after = renderer.plot_point(ahead)

            with self.subTest(yaw=yaw):
                self.assertLess(after.x, before.x)


if __name__ == "__main__":
    unittest.main()
