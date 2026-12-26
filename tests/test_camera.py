import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from LiquidRed.camera import Camera, FlyController  # noqa: E402
from LiquidRed.geometry import Point3d  # noqa: E402
from LiquidRed.grid import Renderer  # noqa: E402
from LiquidRed.objects import Cube  # noqa: E402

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


class TestFlyController(unittest.TestCase):
    def test_forward_movement_is_frame_rate_independent(self):
        distances = []

        for fps in (30, 60, 144):
            camera = Camera()
            controller = FlyController(camera)

            dt = 1.0 / fps

            for _ in range(fps):
                controller.update({"w"}, dt)

            distance = np.sqrt(camera.x ** 2 + (camera.z + 1) ** 2)
            distances.append(distance)

        for distance in distances:
            self.assertAlmostEqual(distance, 6.0, delta=0.06)

    def test_backward_movement(self):
        camera = Camera()
        controller = FlyController(camera)

        controller.update({"s"}, 1.0)

        self.assertAlmostEqual(camera.x, 0.0)
        self.assertAlmostEqual(camera.z, -7.0)

    def test_strafe_directions(self):
        camera = Camera()
        controller = FlyController(camera)

        controller.update({"d"}, 1.0)
        self.assertAlmostEqual(camera.x, 6.0)
        self.assertAlmostEqual(camera.z, -1.0)

        camera = Camera()
        controller = FlyController(camera)

        controller.update({"a"}, 1.0)
        self.assertAlmostEqual(camera.x, -6.0)
        self.assertAlmostEqual(camera.z, -1.0)

    def test_turning_is_frame_rate_independent(self):
        angles = []

        for fps in (30, 60, 144):
            camera = Camera()
            controller = FlyController(camera)

            dt = 1.0 / fps

            for _ in range(fps):
                controller.update({"right"}, dt)

            angles.append(camera.yaw_angle)

        for angle in angles:
            self.assertAlmostEqual(angle, 1.8, places=6)

    def test_comma_and_period_turn_slowly(self):
        for fps in (30, 60, 144):
            camera = Camera()
            controller = FlyController(camera)

            dt = 1.0 / fps

            for _ in range(fps):
                controller.update({","}, dt)

            self.assertAlmostEqual(camera.yaw_angle, 0.12, places=6)

            for _ in range(fps):
                controller.update({"."}, dt)

            self.assertAlmostEqual(camera.yaw_angle, 0.0, places=6)

        camera = Camera()
        controller = FlyController(camera, fine_turn_rate=0.5)
        controller.update({","}, 1.0)
        self.assertAlmostEqual(camera.yaw_angle, 0.5)

    def test_jump_leaves_ground_and_lands_at_any_frame_rate(self):
        for fps in (30, 60, 144):
            camera = Camera()
            controller = FlyController(camera)

            dt = 1.0 / fps
            heights = []

            # Hold J for one simulated second, then let go until the jump is over.
            for _ in range(fps):
                controller.update({"j"}, dt)
                heights.append(camera.y)

            self.assertLess(min(heights), -0.5)

            for _ in range(2 * fps):
                controller.update(set(), dt)
                heights.append(camera.y)

            self.assertEqual(camera.y, 0)
            self.assertTrue(all(h <= 0 for h in heights))

    def test_jump_peak_does_not_depend_on_frame_rate(self):
        peaks = []

        for fps in (30, 60, 144):
            camera = Camera()
            controller = FlyController(camera)

            dt = 1.0 / fps
            controller.update({"j"}, dt)
            lowest = camera.y

            for _ in range(3 * fps):
                controller.update(set(), dt)
                lowest = min(lowest, camera.y)

            peaks.append(lowest)

        # Peak height is 5**2 / (2 * gravity) = 2.5 for the default gravity of 5.
        for peak in peaks:
            self.assertAlmostEqual(peak, -2.5, delta=0.02)

    def test_jump_lands_back_at_starting_height(self):
        camera = Camera(position=(0, -7, -3))
        controller = FlyController(camera)

        controller.update({"j"}, 0.05)
        controller.update(set(), 0.5)
        self.assertLess(camera.y, -7)

        for _ in range(100):
            controller.update(set(), 0.05)

        self.assertEqual(camera.y, -7)

    def test_jump_starts_on_the_first_frame(self):
        camera = Camera()
        controller = FlyController(camera)

        controller.update({"j"}, 0.0)
        controller.update({"j"}, 0.1)

        self.assertLess(camera.y, 0)

    def test_pitch_limits(self):
        camera = Camera()
        controller = FlyController(camera)

        for _ in range(100):
            controller.update({"up"}, 0.1)

        self.assertGreaterEqual(camera.pitch_angle, -1.4)

        camera = Camera()
        controller = FlyController(camera)

        for _ in range(100):
            controller.update({"down"}, 0.1)

        self.assertLessEqual(camera.pitch_angle, 1.4)


class TestCameraFovAndLookAt(unittest.TestCase):
    def test_fov_90_places_45_degree_ray_at_screen_edge(self):
        for width, height in ((64, 32), (128, 64), (192, 108)):
            cam = Camera(position=(0, 0, 0), fov=90)
            renderer = Renderer(cam, np.array([0.0, 0.0, -1.0]), width, height)

            right_edge = renderer.plot_point(Point3d(1.0, 0.0, 1.0))
            left_edge = renderer.plot_point(Point3d(-1.0, 0.0, 1.0))
            center = renderer.plot_point(Point3d(0.0, 0.0, 1.0))

            with self.subTest(width=width, height=height):
                self.assertAlmostEqual(right_edge.x, float(width), places=6)
                self.assertAlmostEqual(left_edge.x, 0.0, places=6)
                self.assertAlmostEqual(center.x, width / 2.0, places=6)
                self.assertAlmostEqual(center.y, height / 2.0, places=6)

    def test_look_at_projects_target_to_screen_center(self):
        width, height = 128, 72
        targets = [
            Point3d(4.0, -2.5, 10.0),
            Point3d(-6.0, 3.0, 8.0),
            (3.0, 1.5, -5.0),
        ]
        for target in targets:
            cam = Camera(position=(1.0, -1.0, -2.0), fov=75)
            cam.look_at(target)
            renderer = Renderer(cam, np.array([0.0, 0.0, -1.0]), width, height)

            p = target if isinstance(target, Point3d) else Point3d(*target)
            projected = renderer.plot_point(p)
            with self.subTest(target=target):
                self.assertAlmostEqual(projected.x, width / 2.0, places=6)
                self.assertAlmostEqual(projected.y, height / 2.0, places=6)
                self.assertGreater(projected.z, 0.0)

    def test_vertical_fov_derived_from_aspect_ratio(self):
        cam = Camera(position=(0, 0, 0), fov=90)
        renderer = Renderer(cam, np.array([0.0, 0.0, -1.0]), 160, 80)
        # aspect = 2.0, tan(hfov/2) = 1.0 -> tan(vfov/2) = 0.5
        expected_vfov = 2.0 * np.degrees(np.arctan(0.5))
        self.assertAlmostEqual(renderer.vertical_fov, expected_vfov, places=6)
        self.assertAlmostEqual(cam.vertical_fov(2.0), expected_vfov, places=6)

    def test_horizon_row_at_zero_pitch(self):
        cam = Camera(position=(0, 0, 0), fov=90)
        self.assertAlmostEqual(cam.horizon_row(80, 40), 40.0)

    def test_horizon_row_moves_with_pitch(self):
        cam = Camera(position=(0, 0, 0), fov=90)
        cam.pitch_angle = np.radians(30)

        expected = 40.0 - 40.0 * np.tan(np.radians(30))
        self.assertAlmostEqual(cam.horizon_row(80, 40), expected)

    def test_eye_at_position_for_collision_and_depth(self):
        cam = Camera(position=(0.0, 0.0, 0.0), fov=75)
        cube = Cube(2.0, cx=0.0, cy=0.0, cz=0.0)
        self.assertTrue(cube.check_collision(cam))

        cam_outside = Camera(position=(0.0, 0.0, -2.0), fov=75)
        self.assertFalse(cube.check_collision(cam_outside))

    def test_legacy_focal_length_and_zoom_deprecation_shim(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cam = Camera(focal_length=2, zoom=59.4)
            self.assertEqual(cam.focal_length, 2.0)
            self.assertEqual(cam.zoom, 59.4)

        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

        renderer = Renderer(cam, np.array([0.0, 0.0, -1.0]), 192, 108)
        # F = 2 * 59.4 = 118.8, W/2 = 96 -> fov = 2 * atan(96 / 118.8) ≈ 77.88 deg
        expected_fov = 2.0 * np.degrees(np.arctan(96.0 / 118.8))
        self.assertAlmostEqual(cam.effective_fov(192), expected_fov, places=6)

        # Projection matches F = 118.8: at z=10, x=1 -> screen_x = 11.88 + 96
        projected = renderer.project_3d(Point3d(1.0, 0.0, 10.0))
        self.assertAlmostEqual(projected.x, 118.8 / 10.0 + 96.0, places=6)

    def test_invalid_fov_raises_value_error(self):
        with self.assertRaises(ValueError):
            Camera(fov=0)
        with self.assertRaises(ValueError):
            Camera(fov=180)
        cam = Camera()
        with self.assertRaises(ValueError):
            cam.fov = -10

    def test_old_positional_xyz_gives_a_clear_error(self):
        with self.assertRaisesRegex(TypeError, r"Camera\(position=\(x, y, z\)\)"):
            Camera(0, 0, -5)
        with self.assertRaises(ValueError):
            Camera(position=(0, 0))


class TestCameraFrustumCulling(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(position=(0, 0, 0), fov=90)
        self.width = 160
        self.height = 80
        self.near = 0.1

    def can_see(self, center, radius=0.5):
        return self.camera.can_see(
            center,
            radius,
            canvas_width=self.width,
            canvas_height=self.height,
            near=self.near,
        )

    def test_sphere_in_front_of_camera_is_visible(self):
        self.assertTrue(self.can_see((0, 0, 10)))

    def test_sphere_outside_horizontal_frustum_is_not_visible(self):
        self.assertFalse(self.can_see((15, 0, 10), radius=0.5))

    def test_sphere_outside_vertical_frustum_is_not_visible(self):
        self.assertFalse(self.can_see((0, 8, 10), radius=0.5))

    def test_sphere_behind_near_plane_is_not_visible(self):
        self.assertFalse(self.can_see((0, 0, -1), radius=0.5))

    def test_sphere_intersecting_near_plane_is_visible(self):
        self.assertTrue(self.can_see((0, 0, 0.2), radius=0.2))

    def test_sphere_intersecting_horizontal_edge_is_visible(self):
        self.assertTrue(self.can_see((10.2, 0, 10), radius=0.5))

    def test_sphere_intersecting_vertical_edge_is_visible(self):
        self.assertTrue(self.can_see((0, 5.2, 10), radius=0.5))


if __name__ == "__main__":
    unittest.main()
