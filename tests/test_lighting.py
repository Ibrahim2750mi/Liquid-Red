import unittest

import numpy as np

from LiquidRed.camera import Camera
from LiquidRed.geometry import Point3d, get_lambert_char
from LiquidRed.grid import Renderer
from LiquidRed.light import Light
from LiquidRed.objects import Cube


class TestLight(unittest.TestCase):
    def test_direction_is_normalized_on_init_and_reassignment(self):
        light = Light([1, 1, 1])
        self.assertAlmostEqual(float(np.linalg.norm(light.direction)), 1.0)

        light.direction = [3, 4, 0]
        np.testing.assert_allclose(light.direction, [0.6, 0.8, 0.0])

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            Light([0, 0, 0])
        with self.assertRaises(ValueError):
            Light([1, 2])
        with self.assertRaises(ValueError):
            Light([0, 0, 1], ambient=-0.1)
        with self.assertRaises(ValueError):
            Light([0, 0, 1], ambient=1.5)
        with self.assertRaises(ValueError):
            Light([0, 0, 1], color=(1.2, 0, 0))
        with self.assertRaises(ValueError):
            Light([0, 0, 1], color=(-0.1, 0, 0))


class TestLightingModel(unittest.TestCase):
    def test_non_unit_light_vector_does_not_raise_index_error(self):
        r = Renderer(Camera(z=0), np.array([1.0, 1.0, 1.0]), 64, 48)
        r.draw_plane_xy(-1, 1, -1, 1, 5)
        self.assertEqual(get_lambert_char(1.73), "@")
        self.assertEqual(get_lambert_char(-0.5), ".")

    def test_cube_shows_three_distinct_shades_and_ambient_on_unlit_faces(self):
        # Offset the cube from the origin so 3 orthogonal faces are visible
        cam = Camera(x=0, y=0, z=0, zoom=10)
        light = Light([-1.0, -0.4, -0.2], ambient=0.25)
        r = Renderer(cam, light, 96, 72)

        cube = Cube(6.0, cx=5, cy=5, cz=10)
        for face in cube.faces:
            r.draw_plane(*face, color=(255, 255, 255))

        shades = {tuple(int(c) for c in px) for px in r.color.reshape(-1, 3)} - {(0, 0, 0)}
        self.assertGreaterEqual(len(shades), 3)

        # Unlit faces must stay at least at the ambient level, not pure black
        ambient_u8 = round((0.25 ** (1.0 / 2.2)) * 255)
        for rgb in shades:
            self.assertGreaterEqual(rgb[0], ambient_u8 - 1)

    def test_one_sided_vs_two_sided_plane(self):
        cam = Camera(z=0)
        # Normal of draw_plane_xy is (0, 0, +1); light in -z faces away from it
        light = Light([0.0, 0.0, -1.0], ambient=0.25)
        r = Renderer(cam, light, 64, 48)

        r.draw_plane_xy(-1, 1, -1, 1, 5, color=(255, 255, 255), two_sided=False)
        one_sided_px = int(r.color[24, 32, 0])

        r.clear_grid()
        r.draw_plane_xy(-1, 1, -1, 1, 5, color=(255, 255, 255), two_sided=True)
        two_sided_px = int(r.color[24, 32, 0])

        self.assertLess(one_sided_px, two_sided_px)
        self.assertAlmostEqual(one_sided_px, round((0.25 ** (1.0 / 2.2)) * 255), delta=1)
        self.assertEqual(two_sided_px, 255)

    def test_gamma_correction_toggle(self):
        cam = Camera(z=0)
        # Normal of draw_plane_xy is (0, 0, +1); light in -z faces away so I = ambient = 0.5
        light = Light([0.0, 0.0, -1.0], ambient=0.5)
        r = Renderer(cam, light, 64, 48)

        # Face pointing away from light gives I = ambient = 0.5
        r.draw_plane_xy(-1, 1, -1, 1, 5, color=(255, 255, 255), gamma=True)
        gamma_on = int(r.color[24, 32, 0])

        r.clear_grid()
        r.draw_plane_xy(-1, 1, -1, 1, 5, color=(255, 255, 255), gamma=False)
        gamma_off = int(r.color[24, 32, 0])

        self.assertAlmostEqual(gamma_on, 186, delta=1)
        self.assertAlmostEqual(gamma_off, 128, delta=1)


if __name__ == "__main__":
    unittest.main()
