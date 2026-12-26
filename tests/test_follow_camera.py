import math
import unittest

from LiquidRed.camera import Camera, FollowCamera


class TestFollowCamera(unittest.TestCase):
    def test_position_is_frame_rate_independent(self):
        results = []

        for fps in (30, 60, 144):
            camera = Camera(position=(0, 0, 0))
            follow = FollowCamera(
                camera, distance=6, height=2.5, lag=7
            )

            for _ in range(fps):
                follow.update((10, 0, 10), 0, 1 / fps)

            results.append(camera.position)

        for result in results[1:]:
            for actual, expected in zip(result, results[0], strict=True):
                self.assertAlmostEqual(actual, expected, places=10)

    def test_camera_follows_behind_target(self):
        camera = Camera(position=(0, 0, 0))
        follow = FollowCamera(camera, distance=6, height=2.5, lag=7)

        follow.update((0, 0, 0), 0, 1)

        self.assertAlmostEqual(camera.x, 0)
        self.assertAlmostEqual(camera.y, 2.5 * (1 - math.exp(-7)))
        self.assertAlmostEqual(camera.z, -6 * (1 - math.exp(-7)))

    def test_heading_uses_shortest_path(self):
        camera = Camera(yaw=math.radians(179))
        follow = FollowCamera(camera, lag=7)

        follow.update(
            (0, 0, 0),
            math.radians(-179),
            1 / 60,
        )

        self.assertGreater(camera.yaw_angle, math.radians(179))
        self.assertLess(camera.yaw_angle, math.pi)

    def test_zero_dt_does_not_move_camera(self):
        camera = Camera(position=(1, 2, 3), yaw=0.5)
        follow = FollowCamera(camera)

        original_position = camera.position
        original_heading = camera.yaw_angle

        follow.update((10, 0, 10), 1.0, 0)

        self.assertEqual(camera.position, original_position)
        self.assertEqual(camera.yaw_angle, original_heading)

    def test_invalid_target_position_raises_error(self):
        camera = Camera()
        follow = FollowCamera(camera)

        with self.assertRaises(ValueError):
            follow.update((1, 2), 0, 1)

    def test_negative_dt_raises_error(self):
        camera = Camera()
        follow = FollowCamera(camera)

        with self.assertRaises(ValueError):
            follow.update((1, 2, 3), 0, -0.1)


if __name__ == "__main__":
    unittest.main()
